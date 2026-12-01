"""A scripted OpenAI-compatible endpoint on localhost, for tests that run the real client, key pool and process pool.

Replies come from the scripted proposer and executor of ``dryrun_evolve``. The server records the key of every request
(``keys``) and answers 401 for the keys it is told to refuse.

    with FakeEndpoint(refused={"bad-key"}) as ep:
        os.environ["EVH_API_BASE"] = ep.url
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import dryrun_evolve


class FakeEndpoint:
    def __init__(self, refused=()):
        self.refused = set(refused)
        self.keys: list[str] = []
        self.lock = threading.Lock()
        endpoint = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):          # quiet
                pass

            def _send(self, code: int, obj: dict) -> None:
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                key = self.headers.get("Authorization", "").replace("Bearer ", "", 1)
                with endpoint.lock:
                    endpoint.keys.append(key)
                if key in endpoint.refused:
                    self._send(401, {"error": {"message": "invalid api key"}})
                    return
                msg = dryrun_evolve.fake_chat(body["model"], body["messages"], tools=body.get("tools"), label="")
                self._send(200, {"choices": [{"message": {"role": "assistant", **msg}, "finish_reason": "stop"}],
                                 "usage": {"prompt_tokens": 10, "completion_tokens": 5}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "FakeEndpoint":
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        self.server.server_close()
