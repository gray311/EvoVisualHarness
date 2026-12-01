"""The baselines' gateway (scripts/paper/baselines/gateway.py), run as its own process against a recording local
endpoint: executor calls go out with the run's settings whatever the client asks, the judge's go out unchanged, keys stay
in the gateway, slow replies keep the client's connection alive, and refusals are clean."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}


class Upstream:
    """Records (key, payload) of every request; replies "hello STOP world", or a tool call when tools are offered;
    a message saying "slow" is answered after 1.5 s."""

    def __init__(self):
        self.seen: list[tuple[str, dict]] = []
        up = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                up.seen.append((self.headers.get("Authorization", ""), body))
                if self.path.endswith(("/responses", "/messages")):
                    return self.native(body)
                if "flagme" in json.dumps(body["messages"]):
                    data = json.dumps({"error": {"message": "Invalid prompt: your prompt was flagged as potentially "
                                                            "violating our usage policy."}}).encode()
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if "slow" in json.dumps(body["messages"]):
                    time.sleep(1.5)
                msg = ({"role": "assistant", "content": None, "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "zoom", "arguments": "{\"x\": 1}"}}]}
                       if body.get("tools") else {"role": "assistant", "content": "hello STOP world"})
                data = json.dumps({"choices": [{"message": msg, "finish_reason": "stop"}],
                                   "usage": {"prompt_tokens": 7, "completion_tokens": 3}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def native(self, body):
                """Responses / Messages: one body, or three events with a 0.8 s silence before the last."""
                if not body.get("stream"):
                    data = json.dumps({"type": "message", "content": [{"type": "text", "text": "OK"}],
                                       "usage": {"input_tokens": 4, "output_tokens": 2}}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for i, event in enumerate(("message_start", "content_block_delta", "message_delta")):
                    if i == 2:
                        time.sleep(0.8)
                    data = {"type": event, "usage": {"output_tokens": 9}} if i == 2 else {"type": event}
                    self.wfile.write(f"event: {event}\ndata: {json.dumps(data)}\n\n".encode())
                    self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class GatewayTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="evh_gateway_"))
        keys = self.tmp / "keys"
        keys.write_text("real-key-1\nreal-key-2\n")
        keys.chmod(0o600)
        self.up = Upstream()
        self.log = self.tmp / "calls.jsonl"
        self.env = dict(os.environ, EVH_API_BASE=self.up.url, EVH_API_KEY_FILE=str(keys), EVH_EXECUTOR="exec-model",
                        EVH_PROPOSER="exec-model", EVH_JUDGE="judge-model", EVH_EFFORT="xhigh",
                        PYTHONPATH=str(ROOT / "src"))
        self.env.pop("EVH_API_KEY", None)
        self.procs: list[subprocess.Popen] = []

    def tearDown(self):
        for p in self.procs:
            p.terminate()
            p.wait(timeout=10)
        self.up.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def gateway(self, *args: str) -> str:
        p = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "paper" / "baselines" / "gateway.py"), "--port",
                              "0", "--log", str(self.log), "--headstart", "0.3", "--keepalive", "0.2", *args],
                             env=self.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.procs.append(p)
        line = p.stdout.readline()
        self.assertIn("gateway on", line, p.stderr.read() if p.poll() is not None else line)
        return line.split()[2]                                # http://127.0.0.1:<port>/v1

    def post(self, base: str, tag: str, **body) -> requests.Response:
        url = base.replace("/v1", f"/t/{tag}/v1") + "/chat/completions"
        return requests.post(url, json=body, headers={"Authorization": "Bearer client-dummy"}, timeout=30)

    def test_an_executor_call_goes_out_with_the_runs_settings(self):
        base = self.gateway()
        r = self.post(base, "pyvision", model="exec-model", temperature=0.6, top_p=1.0, max_tokens=10000,
                      stop=["STOP"], messages=[{"role": "user", "content": [{"type": "text", "text": "q"}, IMAGE]}])
        self.assertEqual(r.status_code, 200, r.text)
        reply = r.json()
        self.assertEqual(reply["choices"][0]["message"]["content"], "hello ")
        self.assertEqual(reply["choices"][0]["finish_reason"], "stop")
        key, sent = self.up.seen[-1]
        self.assertIn(key, ("Bearer real-key-1", "Bearer real-key-2"))
        self.assertEqual((sent["reasoning_effort"], sent["max_tokens"]), ("xhigh", 64000))
        for field in ("temperature", "top_p", "stop"):
            self.assertNotIn(field, sent)
        row = json.loads(self.log.read_text().splitlines()[-1])
        self.assertEqual((row["tag"], row["status"], row["images"], row["dropped"]),
                         ("pyvision", 200, 1, ["temperature", "top_p"]))
        text = self.log.read_text()
        self.assertNotIn("real-key", text)
        self.assertNotIn("hello", text)

    def test_the_judge_is_called_as_its_client_calls_it(self):
        base = self.gateway()
        r = self.post(base, "score", model="judge-model", temperature=0, max_tokens=512,
                      messages=[{"role": "user", "content": "judge"}])
        self.assertEqual(r.status_code, 200, r.text)
        _, sent = self.up.seen[-1]
        self.assertEqual((sent.get("temperature"), sent.get("max_tokens")), (0, 512))
        self.assertNotIn("reasoning_effort", sent)

    def test_slow_replies_keep_the_connection_alive(self):
        base = self.gateway()
        r = self.post(base, "a", model="exec-model", messages=[{"role": "user", "content": "slow"}])
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.text.startswith(" \n"), "no keep-alive before the body")
        self.assertEqual(r.json()["choices"][0]["message"]["content"], "hello STOP world")
        r = self.post(base, "a", model="exec-model", stream=True, stream_options={"include_usage": True},
                      messages=[{"role": "user", "content": "slow"}])
        events = [e for e in r.text.split("\n\n") if e]
        self.assertTrue(events[0].startswith(": keep-alive"))
        chunks = [json.loads(e[6:]) for e in events if e.startswith("data: {")]
        self.assertEqual("".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"]),
                         "hello STOP world")
        self.assertEqual(chunks[-1]["usage"]["completion_tokens"], 3)
        self.assertEqual(events[-1], "data: [DONE]")

    def test_a_streamed_tool_call(self):
        base = self.gateway()
        tools = [{"type": "function", "function": {"name": "zoom", "parameters": {"type": "object"}}}]
        r = self.post(base, "a", model="exec-model", stream=True, tools=tools, tool_choice="auto",
                      messages=[{"role": "user", "content": "q"}])
        chunks = [json.loads(e[6:]) for e in r.text.split("\n\n") if e.startswith("data: {")]
        calls = [c["choices"][0]["delta"]["tool_calls"][0] for c in chunks if c["choices"][0]["delta"].get("tool_calls")]
        self.assertEqual((calls[0]["function"]["name"], calls[0]["id"]), ("zoom", "c1"))
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(self.up.seen[-1][1]["tool_choice"], "auto")

    def test_responses_and_messages_are_relayed_with_the_runs_settings(self):
        tokfile = self.tmp / "token"
        base = self.gateway("--token-file", str(tokfile))
        token = tokfile.read_text().strip()
        root = base.replace("/v1", "/t/cc/v1")
        r = requests.post(root + "/messages", timeout=30, headers={"x-api-key": token, "anthropic-version": "2023-06-01"},
                          json={"model": "exec-model", "max_tokens": 1000, "temperature": 1, "stream": True,
                                "thinking": {"type": "enabled", "budget_tokens": 900},
                                "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(r.status_code, 200, r.text)
        events = [e for e in r.text.split("\n\n") if e]
        self.assertEqual([e.split("\n")[0] for e in events if e.startswith("event:")],
                         ["event: message_start", "event: content_block_delta", "event: message_delta"])
        self.assertIn(": keep-alive", events, "no keep-alive in the silence")
        key, sent = self.up.seen[-1]
        self.assertIn(key, ("Bearer real-key-1", "Bearer real-key-2"))
        self.assertEqual((sent["reasoning_effort"], sent["max_tokens"]), ("xhigh", 64000))
        self.assertNotIn("temperature", sent)
        self.assertNotIn("thinking", sent)
        r = requests.post(root + "/responses", timeout=30, headers={"Authorization": f"Bearer {token}"},
                          json={"model": "exec-model", "input": "hi", "reasoning": {"effort": "low", "summary": "auto"}})
        self.assertEqual(r.json()["content"][0]["text"], "OK")
        self.assertEqual(self.up.seen[-1][1]["reasoning"], {"effort": "xhigh", "summary": "auto"})
        rows = {}
        for _ in range(100):                                # the gateway logs a call after replying
            rows = {row["what"]: row for row in map(json.loads, self.log.read_text().splitlines())}   # the last of each
            if {"messages", "responses"} <= rows.keys():
                break
            time.sleep(0.1)
        self.assertEqual((rows["messages"]["completion_tokens"], rows["responses"]["completion_tokens"]), (9, 2))

    def test_a_token_guards_it_and_nothing_is_scored_by_default(self):
        tokfile = self.tmp / "token"
        base = self.gateway("--token-file", str(tokfile))
        token = tokfile.read_text().strip()
        self.assertEqual(tokfile.stat().st_mode & 0o777, 0o600)
        msgs = [{"role": "user", "content": "q"}]
        self.assertEqual(self.post(base, "a", model="exec-model", messages=msgs).status_code, 401)
        auth = {"Authorization": f"Bearer {token}"}
        r = requests.post(base.replace("/v1", "/t/a/v1") + "/chat/completions", json={"model": "exec-model",
                          "messages": msgs}, headers=auth, timeout=30)
        self.assertEqual(r.status_code, 200, r.text)
        r = requests.post(base.replace("/v1", "/t/a/score"), json={"task_id": 1, "text": "\\boxed{A}"}, headers=auth,
                          timeout=30)
        self.assertEqual(r.status_code, 403)
        self.assertNotIn(token, self.log.read_text())

    def test_rollouts_are_counted_by_alias(self):
        base = self.gateway("--alias", "bv-executor=exec-model")
        first = [{"role": "user", "content": "q"}]
        self.assertEqual(self.post(base, "gepa", model="bv-executor", messages=first).status_code, 200)
        later = first + [{"role": "assistant", "content": "a"}, {"role": "user", "content": "go on"}]
        self.assertEqual(self.post(base, "gepa", model="bv-executor", messages=later).status_code, 200)
        self.assertEqual(self.up.seen[-1][1]["model"], "exec-model")
        stats = requests.get(base.replace("/v1", "/stats"), timeout=30).json()
        self.assertEqual((stats["calls"], stats["rollouts"]), ({"gepa": 2}, {"gepa|bv-executor": 1}))

    def test_a_capped_question_answers_on_its_last_call(self):
        base = self.gateway("--alias", "bv-executor=exec-model", "--alias", "bv-aux=exec-model", "--cap", "cc-=3")
        tools = [{"name": "Bash", "input_schema": {"type": "object"}}]
        url = base.replace("/v1", "/t/cc-7/v1") + "/messages?beta=true"
        msgs = [{"role": "user", "content": [{"type": "text", "text": "q"}]}]
        for i in range(3):
            r = requests.post(url, json={"model": "bv-executor", "max_tokens": 100, "tools": tools, "messages": msgs},
                              headers={"anthropic-version": "2023-06-01"}, timeout=30)
            self.assertEqual(r.status_code, 200, r.text)
            sent = self.up.seen[-1][1]
            if i < 2:
                self.assertNotIn("tool_choice", sent)
        self.assertEqual(sent["tool_choice"], {"type": "none"})
        self.assertIn("Stop using tools and answer now", sent["messages"][-1]["content"][-1]["text"])
        r = requests.post(url, json={"model": "bv-executor", "max_tokens": 100, "messages": msgs}, timeout=30)
        self.assertEqual(r.status_code, 403)
        r = requests.post(url, json={"model": "bv-aux", "max_tokens": 100, "messages": msgs}, timeout=30)
        self.assertEqual(r.status_code, 200, "an auxiliary model is not the question's executor")
        r = self.post(base, "cc-8", model="bv-executor", messages=[{"role": "user", "content": "q"}])
        self.assertEqual(r.status_code, 200, "another question has its own calls")

    def test_a_content_policy_refusal_is_retried_then_answered_empty(self):
        base = self.gateway()
        r = self.post(base, "a", model="exec-model", messages=[{"role": "user", "content": "flagme"}])
        self.assertEqual(r.status_code, 200, r.text)
        choice = r.json()["choices"][0]
        self.assertEqual((choice["message"]["content"], choice["finish_reason"]), ("", "content_filter"))
        self.assertEqual(len(self.up.seen), 3)
        self.assertIn("content policy", json.loads(self.log.read_text().splitlines()[-1])["error"])

    def test_refusals(self):
        base = self.gateway("--max-calls", "1")
        r = self.post(base, "a", model="gpt-4o", messages=[{"role": "user", "content": "q"}])
        self.assertEqual(r.status_code, 404)
        self.assertEqual(self.post(base, "a", model="exec-model", messages=[{"role": "user", "content": "q"}])
                         .status_code, 200)
        r = self.post(base, "a", model="exec-model", messages=[{"role": "user", "content": "q"}])
        self.assertEqual(r.status_code, 403)
        self.assertEqual(len(self.up.seen), 1)


if __name__ == "__main__":
    unittest.main()
