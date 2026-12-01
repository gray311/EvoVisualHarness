#!/usr/bin/env python3
"""The one door between every Table 4 baseline and the model endpoint: an OpenAI-compatible chat-completions gateway.

Each baseline runs its own code (PyVision; GEPA and Meta-Harness in hermit; ViewCraft; VisualEvolve; Claude Code;
OpenCode) with its base URL set to this gateway, which
- sends every call to the executor or the proposer as our runtime sends its own (``inner.runtime.llm.complete``: the
  run's reasoning effort and token cap, the same timeout and retries): the baseline's sampling parameters and token
  caps are dropped, and a ``stop`` list is applied to the reply;
- passes calls to the judge on unchanged, as the BabyVision judge makes them;
- serves no other model;
- holds the keys (the key pool of ``inner.runtime.llm``), so a baseline - and any code its model writes - holds none;
- logs every call, never its content (tag, model, tokens, seconds, outcome), and refuses calls past a budget;
- with ``--score-split``, scores a reply to one of that split's BabyVision questions (``POST /t/<tag>/score``: the rule
  of ``bv_common.score``), for a baseline that scores its own candidates during its search: it learns right or wrong,
  never the answer, and no other question can be scored;
- counts, per tag and model name, the calls that open a conversation (``GET /stats``): a baseline that calls its
  executor under its own alias (``--alias bv-executor=<model>``) has its rollouts counted, so its search can be held to
  the rollout budget of the comparison.
- answers a chat call the endpoint refuses on content policy (after the client's retries) with an empty reply, which a
  harness treats as a turn that produced nothing, rather than an error that would stop its run;
- with ``--cap PREFIX=N``, holds an agent whose loop it cannot change to our runtime's call cap: a tag starting with
  PREFIX is one question's run, its N-th executor call goes out with tools disabled and our runtime's request for the
  answer appended, and a later call is refused.
The Responses API (Codex) and the Anthropic Messages API (Claude Code) are relayed to the endpoint, which serves both,
with the same settings in their own fields.

A call that reasons for minutes would trip a client's own read timeout (PyVision's is 300 s), so a reply not ready after
``--headstart`` seconds is answered 200 at once and the connection kept alive until it is: whitespace before the JSON
body, or SSE comments before the reply of a streamed request (which comes as one SSE chunk).

    python scripts/paper/baselines/gateway.py --port 8790 --log runs/paper_bv/baselines/gateway.jsonl
    # a client: base URL http://127.0.0.1:8790/t/<tag>/v1 (the tag names it in the log), any API key

Serving other jobs (``--host 0.0.0.0``), it takes only calls that carry the token it writes to ``--token-file`` (0600)
as their API key, and writes its address to ``--addr-file``; it also makes itself non-dumpable, so another process of
the same user cannot read its memory or its view of the filesystem through /proc.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import queue
import re
import secrets
import socket
import sys
import threading
import time
import urllib.parse
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import requests

os.environ.setdefault("EVH_MAX_IN_FLIGHT", "256")          # read by llm at import: the gateway serves many clients
REPO = Path(os.environ.get("EVH_ROOT") or Path(__file__).resolve().parents[3])
sys.path.insert(0, str(Path(os.environ.get("EVH_SRC") or REPO / "src")))
from inner.runtime import llm  # noqa: E402

ANSWER_NUDGE = ("Stop using tools and answer now, using the evidence you already have. "
                "Give your final answer in \\boxed{} format.")          # inner.runtime.qa.ANSWER_NUDGE, verbatim

KEPT = ("model", "messages", "tools", "tool_choice", "parallel_tool_calls", "response_format")
QUIET = ("stream", "stream_options", "max_tokens", "max_completion_tokens", "stop", "n")   # handled, not "dropped"
PATH = re.compile(r"^(?:/t/(?P<tag>[\w.-]+))?/(?:v1/(?P<what>chat/completions|models|responses|messages)|"
                  r"(?P<score>score|stats))/?$")


class Gateway:
    def __init__(self, log: Path, tag: str = "default", max_calls: int = 0, headstart: float = 20.0,
                 keepalive: float = 15.0, aliases: dict[str, str] | None = None, token: str | None = None,
                 score_split: str | None = None, caps: dict[str, int] | None = None, cap_model: str = "bv-executor"):
        self.log, self.tag, self.max_calls = log, tag, max_calls
        self.headstart, self.keepalive, self.aliases, self.token = headstart, keepalive, aliases or {}, token
        self.roles = {m: r for r, m in (("judge", os.environ.get("EVH_JUDGE", "")), ("proposer", llm.PROPOSER),
                                        ("executor", llm.EXECUTOR)) if m}
        self.calls: Counter = Counter()
        self.rollouts: Counter = Counter()                  # (tag, client model name): calls that open a conversation
        self.caps, self.cap_model = caps or {}, cap_model     # tag prefix -> model calls per tag (one question's run)
        self.turns: Counter = Counter()
        self.lock = threading.Lock()
        self.n = 0
        self.scorable: set[int] = set()
        if score_split:
            from inner.tasks import babyvision
            self.scorable = set(babyvision.split(score_split))
        log.parent.mkdir(parents=True, exist_ok=True)

    def allowed(self, authorization: str | None) -> bool:
        if not self.token:
            return True
        return secrets.compare_digest((authorization or "").removeprefix("Bearer ").strip(), self.token)

    def score(self, tag: str, body: dict) -> dict:
        """Right or wrong for a reply to a scorable question (``bv_common.score``'s rule); ``loose``: a reply that is the
        answer itself, not a text with a \\boxed{} answer."""
        task_id = int(body.get("task_id", -1))
        if task_id not in self.scorable:
            raise ValueError(f"403 question {task_id} cannot be scored here")
        from inner.tasks.babyvision import BabyVisionTask
        t, text = BabyVisionTask(task_id), body.get("text") or ""
        answer = t.extract(text) or ((text.strip() or None) if body.get("loose") else None)
        exact = bool(answer is not None and t.exact(answer))
        verdict = {} if exact or answer is None else t.judge(answer, llm.api_key())
        correct = exact or bool(verdict.get("judged") and verdict.get("llm_judge_result"))
        self.record(tag=tag, what="score", task_id=task_id, correct=correct, judged=bool(verdict.get("judged")),
                    error=verdict.get("judge_error"))
        return {"correct": correct, "answer_found": answer is not None, "judged": bool(verdict.get("judged"))}

    # --------------------------------------------------------------------------------------------------------------
    def admit(self, tag: str, name: str, opening: bool = False) -> tuple[str, str, bool]:
        """The served model a client's model name stands for, its role, and whether this is the last call a question
        may make; counts the call against the budget, and as a rollout of (tag, name) when it opens a conversation (no
        assistant turn yet: a baseline's executor alias then counts its rollouts). Under ``--cap PREFIX=N`` a tag that
        starts with PREFIX is one question's run: its N-th call of the capped model is the last, and any later one is
        refused - our runtime's rule, for an agent whose own loop cannot be told it. Raises ValueError (refused)."""
        model = self.aliases.get(name, name)
        role = self.roles.get(model)
        if role is None:
            raise ValueError(f"404 model {name!r} is not served here; served: {sorted(self.roles)}")
        cap = next((n for prefix, n in self.caps.items() if tag.startswith(prefix)), None) \
            if name == self.cap_model else None
        with self.lock:
            if self.max_calls and sum(self.calls.values()) >= self.max_calls:
                raise ValueError(f"403 the gateway's budget of {self.max_calls} calls is spent")
            if cap is not None and self.turns[tag] >= cap:
                raise ValueError(f"403 this question's {cap} model calls are spent")
            self.calls[tag] += 1
            if cap is not None:
                self.turns[tag] += 1
            if opening:
                self.rollouts[f"{tag}|{name}"] += 1
            last = cap is not None and self.turns[tag] == cap
        return model, role, last

    def stats(self) -> dict:
        with self.lock:
            return {"calls": dict(self.calls), "rollouts": dict(self.rollouts)}

    def request(self, tag: str, body: dict) -> tuple[str, dict, list[str], list[str]]:
        """The role, the payload sent upstream, the stop strings and the fields dropped; raises ValueError (refused)."""
        if int(body.get("n") or 1) != 1:
            raise ValueError("400 n > 1 is not served")
        model, role, last = self.admit(tag, body.get("model", ""), _opening(body.get("messages")))
        if role == "judge":                                  # as the judge's own client makes it
            payload = {k: v for k, v in body.items() if k not in ("stream", "stream_options")}
            return role, {**payload, "model": model}, [], []
        stop = body.get("stop") or []
        payload = {k: body[k] for k in KEPT if k in body}
        payload["model"] = model
        cap = body.get("max_completion_tokens") or body.get("max_tokens")
        if cap:
            payload["max_tokens"] = int(cap)
        dropped = sorted(set(body) - set(KEPT) - set(QUIET))
        if last:
            _last_call("chat", payload)
        return role, payload, [stop] if isinstance(stop, str) else list(stop), dropped

    @staticmethod
    def finish(body: dict, stop: list[str], model: str, n: int) -> dict:
        """The reply as a chat.completion: the stop strings applied, a finish reason, the client's model name."""
        choice = body["choices"][0]
        msg = dict(choice.get("message") or {})
        reason = choice.get("finish_reason")
        text = msg.get("content")
        if stop and isinstance(text, str):
            cut = min((i for i in (text.find(s) for s in stop if s) if i >= 0), default=-1)
            if cut >= 0:
                msg["content"], reason = text[:cut], "stop"
        reason = "tool_calls" if msg.get("tool_calls") else (reason or "stop")
        return {"id": f"chatcmpl-gw{n}", "object": "chat.completion", "created": int(time.time()), "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", **msg}, "finish_reason": reason}],
                "usage": body.get("usage") or {}}

    def native(self, kind: str, tag: str, body: dict) -> tuple[str, dict, list[str]]:
        """A Responses API (``kind`` "responses": Codex) or Anthropic Messages ("messages": Claude Code) request, with
        the run's settings for its model in that protocol's own fields: the reasoning effort and token cap, no
        sampling parameters. Returns the role, the payload and the fields dropped; raises ValueError (refused)."""
        model, role, last = self.admit(tag, body.get("model", ""), _opening(body.get("input") if kind == "responses"
                                                                           else body.get("messages")))
        payload = {**body, "model": model}
        if role == "judge":
            return role, payload, []
        dropped = [k for k in ("temperature", "top_p", "top_k") if payload.pop(k, None) is not None]
        effort = llm.effort_for(model)
        if effort and kind == "responses":
            payload["reasoning"] = {**(payload.get("reasoning") or {}), "effort": effort}
            if payload.get("max_output_tokens"):
                payload["max_output_tokens"] = max(int(payload["max_output_tokens"]), llm.EFFORT_MAX_TOKENS)
        elif effort:
            dropped += [k for k in ("thinking", "output_config") if payload.pop(k, None) is not None]
            payload["reasoning_effort"] = effort
            payload["max_tokens"] = max(int(payload.get("max_tokens") or 0), llm.EFFORT_MAX_TOKENS)
        if last:
            _last_call(kind, payload)
        return role, payload, dropped

    @staticmethod
    def relay(path: str, payload: dict, headers: dict) -> requests.Response:
        """POST ``payload`` to the endpoint's ``path`` through the key pool, retrying as our runtime does until a reply
        starts; returns the open 200 response (streamed) or raises LLMError."""
        last = ""
        for attempt in range(9):
            key = llm.POOL.next()
            try:
                r = requests.post(llm.API_BASE + path, json=payload, timeout=(30, llm.EFFORT_TIMEOUT), stream=True,
                                  headers={**headers, "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            except requests.RequestException as exc:
                last = f"request failed: {type(exc).__name__}: {exc}"[:300]
                time.sleep(min(60.0, 5.0 * 2 ** attempt))
                continue
            if r.status_code == 200:
                return r
            text = r.text[:300]
            r.close()
            if r.status_code in (401, 402, 403) or (r.status_code in (400, 429)
                                                    and any(w in text.lower() for w in llm.EXHAUSTED)):
                llm.POOL.bench(key, 6 * 3600.0, f"http {r.status_code}: {text}")
                if llm.POOL.available() == 0:
                    raise llm.LLMError(f"every key is refused or exhausted; last: http {r.status_code}: {text}")
                continue
            if r.status_code in (400, 404, 422):
                raise llm.LLMError(f"http {r.status_code}: {text}")
            last = f"http {r.status_code}: {text}"
            if r.status_code == 429:
                llm.POOL.bench(key, 30.0, "rate limited")
            time.sleep(1.0 if r.status_code == 429 and llm.POOL.available() else min(60.0, 5.0 * 2 ** attempt))
        raise llm.LLMError(last)

    def record(self, **row) -> None:
        row = {"t": time.strftime("%F %T"), **row}
        with self.lock, self.log.open("a") as f:
            f.write(json.dumps(row) + "\n")


def _events(r: requests.Response):
    """The complete SSE events of a streamed reply, each ending in a blank line."""
    buf = b""
    for chunk in r.iter_content(chunk_size=None):
        buf += chunk.replace(b"\r\n", b"\n")
        while b"\n\n" in buf:
            event, buf = buf.split(b"\n\n", 1)
            yield event + b"\n\n"
    if buf.strip():
        yield buf + b"\n\n"


def _native_usage(kind: str, data: dict, u: dict) -> None:
    """Token counts from a Responses / Anthropic reply or stream event."""
    if kind == "responses":
        usage = (data.get("response") or data).get("usage") or {}
        if usage:
            u.update(prompt_tokens=usage.get("input_tokens"), completion_tokens=usage.get("output_tokens"))
    else:
        usage = (data.get("message") or data).get("usage") or {}
        if usage.get("input_tokens") is not None:
            u["prompt_tokens"] = usage["input_tokens"]
        if usage.get("output_tokens") is not None:
            u["completion_tokens"] = usage["output_tokens"]


def _last_call(kind: str, payload: dict) -> None:
    """A question's last call, as our runtime makes it: no tool may be called, and the answer is asked for."""
    if payload.get("tools"):
        payload["tool_choice"] = {"type": "none"} if kind == "messages" else "none"
    if kind == "chat":
        payload["messages"] = [*payload["messages"], {"role": "user", "content": ANSWER_NUDGE}]
    elif kind == "responses":
        given = payload.get("input")
        payload["input"] = ([*given, {"role": "user", "content": ANSWER_NUDGE}] if isinstance(given, list)
                            else f"{given}\n\n{ANSWER_NUDGE}")
    else:                                               # Anthropic: the nudge joins the last user turn
        msgs = list(payload["messages"])
        if msgs and msgs[-1].get("role") == "user":
            content = msgs[-1]["content"]
            content = ([*content, {"type": "text", "text": ANSWER_NUDGE}] if isinstance(content, list)
                       else f"{content}\n\n{ANSWER_NUDGE}")
            msgs[-1] = {**msgs[-1], "content": content}
        else:
            msgs.append({"role": "user", "content": ANSWER_NUDGE})
        payload["messages"] = msgs


def _opening(messages) -> bool:
    """A request that opens a conversation: no assistant turn in it yet."""
    if not isinstance(messages, list):
        return True
    return not any(isinstance(m, dict) and (m.get("role") == "assistant" or m.get("type") in
                                            ("function_call", "reasoning")) for m in messages)


def _images(messages) -> int:
    return sum(1 for m in messages or [] if isinstance(m.get("content"), list)
               for p in m["content"] if isinstance(p, dict) and p.get("type") in ("image_url", "input_image"))


def _chunks(reply: dict, usage: bool) -> list[dict]:
    """A chat.completion as the SSE chunks of a streamed reply."""
    base = {k: reply[k] for k in ("id", "created", "model")} | {"object": "chat.completion.chunk"}
    msg, reason = reply["choices"][0]["message"], reply["choices"][0]["finish_reason"]
    delta = {"role": "assistant", "content": msg.get("content") or ""}
    if msg.get("reasoning_content"):
        delta["reasoning_content"] = msg["reasoning_content"]
    out = [base | {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]}]
    for i, call in enumerate(msg.get("tool_calls") or []):
        out.append(base | {"choices": [{"index": 0, "finish_reason": None, "delta": {"tool_calls": [
            {"index": i, "id": call.get("id"), "type": "function", "function": call.get("function") or {}}]}}]})
    out.append(base | {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]})
    if usage:
        out.append(base | {"choices": [], "usage": reply.get("usage") or {}})
    return out


def handler(gw: Gateway):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):                       # the call log is the gateway's record
            pass

        def _send(self, code: int, obj: dict) -> None:
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _error(self, code: int, message: str) -> None:
            self._send(code, {"error": {"message": message, "type": "gateway_error", "code": code}})

        def _body(self) -> bytes:
            if self.headers.get("Transfer-Encoding", "").lower() != "chunked":
                return self.rfile.read(int(self.headers.get("Content-Length", 0)))
            parts = []
            while size := int(self.rfile.readline().split(b";")[0].strip() or b"0", 16):
                parts.append(self.rfile.read(size))
                self.rfile.readline()
            self.rfile.readline()
            return b"".join(parts)

        def _native(self, kind: str, tag: str, body: dict, role: str, payload: dict, dropped: list[str]) -> None:
            """Relay a Responses / Anthropic Messages call: the endpoint serves both protocols, so the reply - a
            stream of events, or one body - goes to the client as it comes, with keep-alives while nothing does."""
            stream = bool(body.get("stream"))
            headers = {k: v for k, v in self.headers.items() if k.lower() in ("anthropic-version", "anthropic-beta")}
            result: dict = {}
            done = threading.Event()

            def call():
                try:
                    result["r"] = gw.relay("/" + kind, payload, headers)
                except llm.LLMError as exc:
                    result["error"] = str(exc)
                finally:
                    done.set()

            t0, u, status = time.time(), {}, 200
            threading.Thread(target=call, daemon=True).start()
            early = done.wait(gw.headstart)
            ctype = "text/event-stream" if stream else "application/json"
            try:
                if not early:
                    self.send_response(200)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    while not done.wait(gw.keepalive):
                        self.wfile.write(b": keep-alive\n\n" if stream else b" \n")
                        self.wfile.flush()
                if "error" in result:
                    code = int(m2.group(1)) if (m2 := re.match(r"http (\d{3})", result["error"])) else 502
                    err = {"type": "error", "error": {"type": "api_error", "message": result["error"][:2000],
                                                      "code": code}}
                    if early:
                        self._send(code, err)
                    else:
                        self.wfile.write((f"event: error\ndata: {json.dumps(err)}\n\n" if stream
                                          else json.dumps(err)).encode())
                    status = code
                elif stream:
                    if early:
                        self.send_response(200)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Cache-Control", "no-cache")
                        self.end_headers()
                    events: queue.Queue = queue.Queue()

                    def pump():
                        try:
                            for event in _events(result["r"]):
                                events.put(event)
                        except Exception as exc:            # the upstream stream broke off
                            events.put(exc)
                        finally:
                            events.put(None)

                    threading.Thread(target=pump, daemon=True).start()
                    while True:
                        try:
                            event = events.get(timeout=gw.keepalive)
                        except queue.Empty:
                            self.wfile.write(b": keep-alive\n\n")
                            self.wfile.flush()
                            continue
                        if event is None:
                            break
                        if isinstance(event, Exception):
                            status, result["error"] = 502, f"stream broke: {type(event).__name__}: {event}"
                            break
                        for line in event.split(b"\n"):
                            if line.startswith(b"data:"):
                                try:
                                    _native_usage(kind, json.loads(line[5:]), u)
                                except (ValueError, AttributeError):
                                    pass
                        self.wfile.write(event)
                        self.wfile.flush()
                else:
                    data = result["r"].content
                    try:
                        _native_usage(kind, json.loads(data), u)
                    except (ValueError, AttributeError):
                        pass
                    if early:
                        self.send_response(200)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                    self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                status = 499                                # the client went away
            finally:
                if "r" in result:
                    result["r"].close()
            gw.record(tag=tag, what=kind, role=role, name=body.get("model"), model=payload.get("model"), stream=stream,
                      status=status,
                      s=round(time.time() - t0, 1), prompt_tokens=u.get("prompt_tokens"),
                      completion_tokens=u.get("completion_tokens"), tools=len(payload.get("tools") or []),
                      dropped=dropped, error=(result.get("error") or "")[:300] or None)

        def _route(self, allowed: tuple[str, ...]) -> tuple[str, str] | None:
            m = PATH.match(urllib.parse.urlsplit(self.path).path)
            what = m and (m["score"] or m["what"])
            if what not in allowed:
                self._error(404, f"no route {self.path}")
                return None
            key = self.headers.get("x-api-key")             # Anthropic clients send their key here
            if not gw.allowed(self.headers.get("Authorization") or (f"Bearer {key}" if key else None)):
                self._error(401, "this gateway takes its own token as the API key")
                return None
            return m["tag"] or gw.tag, what

        def do_GET(self):
            route = self._route(("models", "stats"))
            if route is None:
                return
            if route[1] == "stats":
                return self._send(200, gw.stats())
            self._send(200, {"object": "list", "data": [{"id": name, "object": "model", "owned_by": "gateway"}
                                                        for name in sorted(gw.roles) + sorted(gw.aliases)]})

        def do_POST(self):
            raw = self._body()                              # read before any answer: an unread body resets the socket
            route = self._route(("chat/completions", "responses", "messages", "score"))
            if route is None:
                return
            tag, what = route
            body: dict = {}
            try:
                body = json.loads(raw or b"{}")
                if what == "score":
                    return self._send(200, gw.score(tag, body))
                if what in ("responses", "messages"):
                    return self._native(what, tag, body, *gw.native(what, tag, body))
                role, payload, stop, dropped = gw.request(tag, body)
            except ValueError as exc:                       # refused, or not JSON
                head, _, msg = str(exc).partition(" ")
                code, msg = (int(head), msg) if head.isdigit() else (400, str(exc))
                gw.record(tag=tag, what=what, model=body.get("model"), status=code, error=msg[:300])
                return self._error(code, msg)
            except Exception as exc:                        # the gateway's own failure: say so, do not drop the line
                gw.record(tag=tag, what=what, status=500, error=f"{type(exc).__name__}: {exc}"[:300])
                return self._error(500, f"{type(exc).__name__}: {exc}"[:300])
            with gw.lock:
                gw.n += 1
                n = gw.n
            stream = bool(body.get("stream"))
            result: dict = {}
            done = threading.Event()

            def call():
                usage = llm.Usage()
                try:
                    result["body"] = llm.complete(payload, usage=usage, label=f"gw:{tag}", as_run=role != "judge")
                except llm.LLMError as exc:
                    if str(exc).startswith("http 400 (content policy)"):
                        # the endpoint refused the prompt (after retries): the turn yields nothing - a harness that
                        # cannot answer, scored as one, not a transport failure that stops its run
                        result["body"] = {"choices": [{"message": {"role": "assistant", "content": ""},
                                                       "finish_reason": "content_filter"}], "usage": {}}
                        result["refused"] = str(exc)[:300]
                    else:
                        result["error"] = str(exc)
                finally:
                    done.set()

            t0 = time.time()
            threading.Thread(target=call, daemon=True).start()
            early = done.wait(gw.headstart)
            try:
                if not early:                                # answer now, keep the connection alive meanwhile
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    while not done.wait(gw.keepalive):
                        self.wfile.write(b": keep-alive\n\n" if stream else b" \n")
                        self.wfile.flush()
                if "error" in result:
                    code = int(m2.group(1)) if (m2 := re.match(r"http (\d{3})", result["error"])) else 502
                    err = {"error": {"message": result["error"][:2000], "type": "upstream_error", "code": code}}
                    if early:
                        self._send(code, err)
                    else:
                        self.wfile.write(((f"data: {json.dumps(err)}\n\ndata: [DONE]\n\n") if stream
                                          else json.dumps(err)).encode())
                    status, reply = code, None
                else:
                    reply = gw.finish(result["body"], stop, body.get("model", ""), n)
                    if stream:
                        if early:
                            self.send_response(200)
                            self.send_header("Content-Type", "text/event-stream")
                            self.send_header("Cache-Control", "no-cache")
                            self.end_headers()
                        usage = bool((body.get("stream_options") or {}).get("include_usage"))
                        for chunk in _chunks(reply, usage):
                            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                        self.wfile.write(b"data: [DONE]\n\n")
                    elif early:
                        self._send(200, reply)
                    else:
                        self.wfile.write(json.dumps(reply).encode())
                    status = 200
            except (BrokenPipeError, ConnectionResetError):
                status, reply = 499, None                    # the client went away; the call itself was made
            u = (reply or {}).get("usage") or (result.get("body") or {}).get("usage") or {}
            msg = ((reply or {}).get("choices") or [{}])[0].get("message") or {}
            gw.record(tag=tag, what="chat/completions", role=role, name=body.get("model"), model=payload["model"],
                      stream=stream,
                      status=status, s=round(time.time() - t0, 1), prompt_tokens=u.get("prompt_tokens"),
                      completion_tokens=u.get("completion_tokens"), images=_images(payload.get("messages")),
                      tools=len(payload.get("tools") or []), tool_calls=len(msg.get("tool_calls") or []),
                      dropped=dropped, error=(result.get("error") or result.get("refused") or "")[:300] or None)

    return Handler


def serve(gw: Gateway, port: int, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), handler(gw))
    server.daemon_threads = True
    return server


def _undumpable() -> None:
    """prctl(PR_SET_DUMPABLE, 0): /proc/<pid>/{mem,environ,root} of this process become unreadable to the user's other
    processes - among them the code a baseline's model writes."""
    try:
        ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)
    except (OSError, AttributeError):
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to serve jobs on other nodes (then --token-file)")
    ap.add_argument("--log", type=Path, required=True, help="the call log (JSON lines)")
    ap.add_argument("--tag", default="default", help="the tag of calls whose URL names none")
    ap.add_argument("--max-calls", type=int, default=0, help="refuse calls past this many (0: no budget)")
    ap.add_argument("--headstart", type=float, default=20.0)
    ap.add_argument("--keepalive", type=float, default=15.0)
    ap.add_argument("--alias", action="append", default=[], metavar="NAME=MODEL",
                    help="serve MODEL under another name too (for clients that insist on their own model names)")
    ap.add_argument("--token-file", type=Path, help="the token (made here, 0600, unless the file holds one); only "
                    "calls carrying it are served")
    ap.add_argument("--addr-file", type=Path, help="write the gateway's base URL here")
    ap.add_argument("--score-split", help="serve POST /score for this BabyVision split's questions (e.g. paper_selection)")
    ap.add_argument("--cap", action="append", default=[], metavar="PREFIX=N",
                    help="a tag starting with PREFIX is one question's run: N calls of --cap-model, the last answering")
    ap.add_argument("--cap-model", default="bv-executor")
    args = ap.parse_args()
    if args.host != "127.0.0.1" and not args.token_file:
        ap.error("serving other hosts needs --token-file")
    _undumpable()
    token = None
    if args.token_file:                   # kept across a restart (a requeued job), so the clients' token stays good
        token = args.token_file.read_text().strip() if args.token_file.is_file() else ""
        if not token:
            token = secrets.token_urlsafe(32)
            args.token_file.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(args.token_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as f:
                f.write(token + "\n")
    gw = Gateway(args.log, tag=args.tag, max_calls=args.max_calls, headstart=args.headstart, keepalive=args.keepalive,
                 aliases=dict(a.split("=", 1) for a in args.alias), token=token, score_split=args.score_split,
                 caps={c.split("=", 1)[0]: int(c.split("=", 1)[1]) for c in args.cap}, cap_model=args.cap_model)
    if not gw.roles:
        sys.exit("no model to serve: set EVH_EXECUTOR / EVH_PROPOSER / EVH_JUDGE")
    llm.POOL.keys()                                          # fail now, not on the first call, if there is no key
    server = serve(gw, args.port, args.host)
    url = f"http://{'127.0.0.1' if args.host == '127.0.0.1' else socket.gethostname()}:{server.server_address[1]}"
    if args.addr_file:
        args.addr_file.parent.mkdir(parents=True, exist_ok=True)
        args.addr_file.write_text(url + "\n")
    print(f"gateway on {url}/v1 serving {gw.roles} scoring {len(gw.scorable)} questions log {args.log}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
