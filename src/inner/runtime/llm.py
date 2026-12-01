"""Chat-completions client for the executor and the proposer (any OpenAI-compatible endpoint).

Configuration comes from the environment (``config/local.env``, sourced by ``config/env.sh``), which spawned rollout
processes inherit:

    EVH_API_BASE        base URL of the endpoint (default https://api.openai.com/v1)
    EVH_API_KEY_FILE    a file holding the key - or several, one per line: a key pool (keep it 0600, outside the
                        repository); else EVH_API_KEY, else OPENAI_API_KEY. Keys are never logged or put on a command line.
    EVH_EXECUTOR        the frozen executor model;  EVH_PROPOSER  the proposer model
    EVH_EFFORT          optional reasoning effort sent as ``reasoning_effort`` (e.g. "xhigh"); EVH_EXECUTOR_EFFORT and
                        EVH_PROPOSER_EFFORT set it per role (an executor may not accept the field at all: set it to "none")
    EVH_STREAM          1 = stream replies (keeps long reasoning calls alive on endpoints that drop idle connections)

Calls rotate through the key pool, so parallel rollouts spread over it and the endpoint's per-key rate limits add up; a
key that is refused (401/403, an exhausted budget) or rate limited is set aside and the call moves to the next key.
Transport failures are retried with backoff (8 attempts, honouring 429 Retry-After) and then raised as ``LLMError``: a
failed call is never scored as a wrong answer. In-flight requests per process are capped, and every retry and every slow
call is logged, so a stall is visible.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

API_BASE = os.environ.get("EVH_API_BASE", "https://api.openai.com/v1").rstrip("/")
ENDPOINT = API_BASE + "/chat/completions"
# the paper's models (DeepSeek-v4.1-flash executor; GPT-5.6 / Claude Opus 5.5 proposer) are served under site-specific
# names, so there is no default model: set EVH_EXECUTOR and EVH_PROPOSER (config/local.env)
EXECUTOR = os.environ.get("EVH_EXECUTOR", "")
PROPOSER = os.environ.get("EVH_PROPOSER", "")
EFFORT = os.environ.get("EVH_EFFORT") or None          # e.g. "xhigh": sent as reasoning_effort


def effort_for(model: str) -> str | None:
    """The reasoning effort sent with a call to ``model``: the per-role setting, else EVH_EFFORT; "none" sends none."""
    role = "EVH_PROPOSER_EFFORT" if model == PROPOSER else "EVH_EXECUTOR_EFFORT"
    value = os.environ.get(role) or EFFORT
    return None if not value or value.lower() == "none" else value
EFFORT_MAX_TOKENS = int(os.environ.get("EVH_EFFORT_MAX_TOKENS", "64000"))
EFFORT_TIMEOUT = float(os.environ.get("EVH_EFFORT_TIMEOUT", "900"))
# streamed replies (EVH_STREAM=1): some endpoints drop a non-streamed call that runs past a few minutes
STREAM = os.environ.get("EVH_STREAM", "") not in ("", "0")


class _Resp:
    """The parts of a requests.Response the retry loop reads, for a streamed reply."""

    def __init__(self, status_code: int, body: dict | None = None, text: str = "", headers=None):
        self.status_code, self._body, self.text, self.headers = status_code, body, text, headers or {}

    def json(self):
        return self._body


def _post_streamed(payload: dict, headers: dict, timeout: float) -> _Resp:
    """POST with stream=True and reassemble one chat.completion: content, tool calls, usage."""
    import json as _json
    body = {**payload, "stream": True, "stream_options": {"include_usage": True}}
    with requests.post(ENDPOINT, json=body, headers=headers, timeout=(30, timeout), stream=True) as r:
        if r.status_code != 200:
            return _Resp(r.status_code, None, r.text, r.headers)
        content, calls, usage, finish = [], {}, None, None
        for line in r.iter_lines():
            if not line or not line.startswith(b"data: "):
                continue
            data = line[6:]
            if data.strip() == b"[DONE]":
                break
            d = _json.loads(data)
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices") or []:
                delta = c.get("delta") or {}
                if delta.get("content"):
                    content.append(delta["content"])
                for tc in delta.get("tool_calls") or []:
                    slot = calls.setdefault(tc.get("index", 0),
                                            {"id": None, "type": "function", "function": {"name": "", "arguments": ""}})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    slot["function"]["name"] += fn.get("name") or ""
                    slot["function"]["arguments"] += fn.get("arguments") or ""
                finish = c.get("finish_reason") or finish
    msg: dict = {"role": "assistant", "content": "".join(content) or None}
    if calls:
        msg["tool_calls"] = [calls[i] for i in sorted(calls)]
    return _Resp(200, {"choices": [{"message": msg, "finish_reason": finish}], "usage": usage})
MAX_IN_FLIGHT = int(os.environ.get("EVH_MAX_IN_FLIGHT", "12"))
SLOW_S = 90.0
_gate = threading.BoundedSemaphore(MAX_IN_FLIGHT)


class LLMError(RuntimeError):
    """The endpoint did not produce a reply - not a model answer, and never scored as one."""


class KeyPool:
    """The keys of EVH_API_KEY_FILE (one per line; blank lines and '#' comments ignored), else EVH_API_KEY or
    OPENAI_API_KEY. ``next()`` rotates through them - from a start that depends on the process id, so parallel rollout
    processes spread over the pool - skipping keys set aside by ``bench()``. The file is re-read when it changes, so keys
    can be added or rotated while a run goes. A key is only ever named by its index and last four characters."""

    def __init__(self):
        self._lock = threading.Lock()
        self._keys: list[str] = []
        self._stamp = None
        self._i = os.getpid()
        self._benched: dict[str, float] = {}

    def keys(self) -> list[str]:
        path = os.environ.get("EVH_API_KEY_FILE")
        if path and Path(path).expanduser().is_file():
            f = Path(path).expanduser()
            stamp = (f.stat().st_mtime, f.stat().st_size)
            if stamp != self._stamp:
                self._keys = [line.strip() for line in f.read_text().splitlines()
                              if line.strip() and not line.strip().startswith("#")]
                self._stamp, self._benched = stamp, {}
            if self._keys:
                return self._keys
        key = os.environ.get("EVH_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if key:
            return [key]
        raise LLMError("no API key: set EVH_API_KEY_FILE (a 0600 file outside the repository, one key per line), "
                       "EVH_API_KEY or OPENAI_API_KEY in config/local.env")

    def next(self) -> str:
        with self._lock:
            keys = self.keys()
            now = time.time()
            for _ in range(len(keys)):
                self._i += 1
                key = keys[self._i % len(keys)]
                if self._benched.get(key, 0.0) <= now:
                    return key
            return min(keys, key=lambda k: self._benched.get(k, 0.0))      # all set aside: the one free soonest

    def bench(self, key: str, seconds: float, why: str) -> None:
        with self._lock:
            self._benched[key] = time.time() + seconds
        _note(f"key {self.name(key)} set aside for {seconds:.0f}s: {why[:120]}")

    def available(self) -> int:
        with self._lock:
            now = time.time()
            return sum(1 for k in self.keys() if self._benched.get(k, 0.0) <= now)

    def name(self, key: str) -> str:
        idx = self._keys.index(key) if key in self._keys else 0
        return f"#{idx} (...{key[-4:]})"


POOL = KeyPool()
# how endpoints word an exhausted key (OpenAI, LiteLLM-style proxies); such a key is set aside, the call moves on
EXHAUSTED = ("insufficient_quota", "exceeded your current quota", "budget has been exceeded", "exceeded budget",
             "exceededbudget", "over budget", "max budget", "credit balance")


# how the endpoint words a content-policy refusal of a prompt (retried: the flag is not always repeated)
POLICY = ("flagged as potentially violating", "content management policy", "content_filter")


def api_key() -> str:
    """One key of the pool, rotating (for callers that make their own requests, e.g. the BabyVision judge)."""
    return POOL.next()


def _note(msg: str) -> None:
    print(f"    [llm {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    errors: list[str] = field(default_factory=list)

    def add(self, usage: dict | None) -> None:
        self.calls += 1
        if usage:
            self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
            self.completion_tokens += int(usage.get("completion_tokens") or 0)

    def summary(self) -> dict[str, Any]:
        return {"calls": self.calls, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens, "errors": self.errors[-5:]}


def chat(model: str, messages: list[dict], *, tools: list[dict] | None = None,
         max_tokens: int = 8192, temperature: float | None = None, timeout: float | None = None,
         retries: int = 8, usage: Usage | None = None, label: str = "", hang_retries: int | None = None) -> dict:
    """One chat completion. Returns the assistant message dict; raises LLMError on transport failure.

    `hang_retries` caps the retries after a request that hung (no reply before the timeout) separately from
    `retries`: a prompt that made the model reason past the endpoint's ceiling once mostly does so again."""
    payload: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens}
    if tools:
        payload["tools"] = tools
    if temperature is not None:
        payload["temperature"] = temperature
    body = complete(payload, timeout=timeout, retries=retries, usage=usage, label=label, hang_retries=hang_retries)
    return body["choices"][0].get("message") or {}


def complete(payload: dict[str, Any], *, timeout: float | None = None, retries: int = 8, usage: Usage | None = None,
             label: str = "", hang_retries: int | None = None, as_run: bool = True) -> dict:
    """One chat-completions request, sent with the run's settings for its model, through the key pool and the retry
    loop. Returns the reply body (it has ``choices``); raises LLMError on transport failure.

    ``as_run``: the payload's model gets the run's reasoning effort and token cap, and loses its sampling temperature,
    as every call of ``chat`` does; False sends the payload as it is (a call made the way another program makes it, e.g.
    the BabyVision judge)."""
    model = payload.get("model") or ""
    if not model:
        raise LLMError("no model name: set EVH_EXECUTOR and EVH_PROPOSER (config/local.env)")
    explicit = timeout is not None
    if timeout is None:
        timeout = 1200.0 if model == PROPOSER else 300.0
    effort = effort_for(model) if as_run else None
    payload = dict(payload)
    if effort:
        # reasoning models: the effort is the knob; sampling temperature is not accepted, and the reasoning tokens
        # count against max_tokens, so the cap is raised. The timeout is a hang detector, not a budget.
        payload["max_tokens"] = max(int(payload.get("max_tokens") or 0), EFFORT_MAX_TOKENS)
        payload["reasoning_effort"] = effort
        payload.pop("temperature", None)
        if not explicit:
            timeout = EFFORT_TIMEOUT
    tag = f"{model.split('/')[-1]}{(' ' + label) if label else ''}"
    last = ""
    hangs = policy = 0
    for attempt in range(retries + 1):
        wait = min(60.0, 5.0 * 2 ** attempt)
        key = POOL.next()
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        t0 = time.time()
        with _gate:
            try:
                r = (_post_streamed(payload, headers, timeout) if STREAM
                     else requests.post(ENDPOINT, json=payload, headers=headers, timeout=timeout))
            except requests.RequestException as exc:
                r, last = None, f"request failed: {type(exc).__name__}: {exc}"[:300]
                hangs += isinstance(exc, requests.Timeout)
        dt = time.time() - t0
        if r is not None:
            if r.status_code == 200:
                if dt > SLOW_S:
                    _note(f"{tag}: slow call {dt:.0f}s")
                body = r.json()
                if usage is not None:
                    usage.add(body.get("usage"))
                if body.get("choices"):
                    return body
                last = f"no choices in reply: {str(body)[:200]}"
            elif r.status_code in (401, 402, 403) or (r.status_code in (400, 429)
                                                      and any(w in r.text.lower() for w in EXHAUSTED)):
                # this key is refused or out of budget: set it aside and move to the next key at once
                last = f"http {r.status_code} on key {POOL.name(key)}: {r.text[:160]}"
                POOL.bench(key, 6 * 3600.0, last)
                if POOL.available() == 0:
                    raise LLMError(f"every key is refused or exhausted; last: {last}")
                continue
            elif r.status_code == 429:
                last = f"http 429 (rate limited) on key {POOL.name(key)}: {r.text[:160]}"
                try:
                    wait = max(wait, float(r.headers.get("Retry-After", 0)))
                except ValueError:
                    pass
                POOL.bench(key, wait, "rate limited")
                if POOL.available() > 0:
                    wait = 1.0                       # another key is free: retry on it now
            elif r.status_code == 400 and any(w in r.text.lower() for w in POLICY):
                # a content-policy flag on an innocuous prompt is not always repeated: retry it, a few times
                last = f"http 400 (content policy): {r.text[:300]}"
                policy += 1
                if policy > 2:
                    raise LLMError(last)
            elif r.status_code in (400, 404, 422):
                # a request the endpoint rejects will be rejected again; do not burn retries on it
                raise LLMError(f"http {r.status_code}: {r.text[:300]}")
            else:
                last = f"http {r.status_code}: {r.text[:300]}"
        if hang_retries is not None and hangs > hang_retries:
            break
        if attempt < retries:
            _note(f"{tag}: attempt {attempt + 1} failed after {dt:.0f}s ({last[:120]}); retrying in {wait:.0f}s")
            time.sleep(wait)
    if usage is not None:
        usage.errors.append(last)
    _note(f"{tag}: GAVE UP after {attempt + 1} attempts: {last[:160]}")
    raise LLMError(last)
