"""Exit 0 if one tiny call succeeds for the executor and the proposer with the configured endpoint and key, else 1 (and say
why). Nothing is spent beyond two calls of a few tokens.

    python3 scripts/setup/ping_api.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("EVH_SRC") or str(ROOT / "src"))
from inner.runtime.llm import EXECUTOR, PROPOSER, LLMError, chat  # noqa: E402

for model in sorted({EXECUTOR, PROPOSER}):
    try:
        chat(model, [{"role": "user", "content": "Reply with the single word: ok"}], max_tokens=16, retries=0,
             timeout=180.0, label="ping")
    except LLMError as exc:
        print(f"ping failed for {model}: {str(exc)[:200]}", flush=True)
        raise SystemExit(1)
print("ping ok:", sorted({EXECUTOR, PROPOSER}), flush=True)
