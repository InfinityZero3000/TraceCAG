"""Local OpenAI-compatible endpoint that lets the official HippoRAG package use all of the benchmark's Groq keys.

Why it exists. The official `hipporag` package takes ONE API key, while the benchmark has 19 keys in 19
organizations and Groq's limits are per organization (200k tokens/day, 1,000 output tokens/minute per key).
Giving the package one key serializes indexing on a single key; giving it a different key per question was the
earlier workaround and still dropped chunks on rate limits. This proxy sits between the package and Groq:

  - rotates keys through the same pool and throttle the benchmark reader uses (`groq_key_pool`, `_throttled_post_json`);
  - clamps `max_tokens`: the package defaults to 2,048 / 4,096 for OpenIE, and Groq treats `max_tokens` as a
    reservation against the per-minute output budget (1,024 was refused outright), so a large cap is refused or
    starves the other calls on that key;
  - records every call's usage (tokens, provider time, role) to a JSONL ledger. Index tokens are the one-time
    cost of HippoRAG and a per-question cost for retrieval; the cost axis cannot be stated without them.

It forwards what the package sent and returns Groq's own response, usage included (the package fails closed on a
response without usage). It changes only `max_tokens` and `reasoning_effort`, and says so in the ledger.

    python -m benchmark.hipporag_groq_proxy --port 8765 --ledger reports/hipporag/proxy_ledger.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

# Reservation caps per call kind. The package's own defaults (2,048 / 4,096) are refused by Groq; these are above
# what an OpenIE reply needs (a NER list is ~80 tokens, a triple list for one passage ~200) and small enough to
# leave room for other calls on the same key. Overridable, because a truncated JSON reply is a lost passage.
CAPS = {"ner": 256, "triples": 640, "other": 400}
# A reply cut off by the cap is invalid JSON, and the package aborts a whole indexing call when a single passage
# fails ("Triple extraction failed for 1 chunk(s)", seen on the first live run of 20 passages). So a truncated
# OpenIE reply is asked again once with a larger cap, up to this ceiling (a reservation near Groq's 1,000/min/key
# limit; refused above it). Typical passages never need it, so the common call stays cheap.
RETRY_CAP = 960

Forward = Callable[[dict], Awaitable["tuple[int, dict]"]]


def classify(messages: list[dict]) -> str:
    """Which HippoRAG call this is, from its system prompt (the packages' own templates are stable text)."""
    first = str((messages or [{}])[0].get("content") or "")
    if "extract named entities" in first:
        return "ner"
    if "construct an RDF" in first:
        return "triples"
    return "other"


def clamp_payload(payload: dict, caps: dict[str, int]) -> tuple[dict, str, dict]:
    """The payload to send, the call kind, and what was changed (recorded, never silent)."""
    kind = classify(payload.get("messages") or [])
    out = dict(payload)
    changed: dict[str, Any] = {}
    asked = out.pop("max_completion_tokens", None) or out.get("max_tokens")
    cap = caps[kind]
    out["max_tokens"] = min(int(asked), cap) if asked else cap
    if out["max_tokens"] != asked:
        changed["max_tokens"] = [asked, out["max_tokens"]]
    if "qwen" in str(out.get("model", "")).lower() and out.get("reasoning_effort") != "none":
        changed["reasoning_effort"] = [out.get("reasoning_effort"), "none"]
        out["reasoning_effort"] = "none"
    return out, kind, changed


class Ledger:
    """Every forwarded call, in memory and appended to a JSONL file (a multi-day index must survive a restart)."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._pending: list[dict] = []
        self.total: list[dict] = []
        if path and path.exists():
            self.total = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def add(self, entry: dict) -> None:
        with self._lock:
            self._pending.append(entry)
            self.total.append(entry)
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def pop(self) -> list[dict]:
        """Entries since the last pop: how one sequential query's usage is attributed to it."""
        with self._lock:
            out, self._pending = self._pending, []
        return out

    def summary(self, entries: list[dict] | None = None) -> dict:
        rows = self.total if entries is None else entries
        by: dict[str, dict[str, int]] = {}
        for e in rows:
            r = by.setdefault(e["kind"], dict.fromkeys(("calls", "prompt_tokens", "completion_tokens", "total_tokens", "http_ms", "failed", "truncated"), 0))
            r["calls"] += 1
            r["failed"] += int(e["status"] != 200)
            r["truncated"] += int(e.get("finish_reason") == "length")
            for k in ("prompt_tokens", "completion_tokens", "total_tokens", "http_ms"):
                r[k] += int(e.get(k) or 0)
        total = {k: sum(r[k] for r in by.values()) for k in ("calls", "prompt_tokens", "completion_tokens", "total_tokens", "http_ms", "failed", "truncated")}
        return {**total, "by_kind": by}


async def groq_forward(payload: dict) -> tuple[int, dict]:
    """Send one chat completion through the benchmark's key pool. Returns (status, body)."""
    from api.core.groq_key_pool import get_available_groq_key, get_configured_key_count, record_groq_key_usage
    from api.services.trace_cag.benchmark.qa_generation import _estimate_message_tokens
    from api.services.trace_cag.llm_client import _throttled_post_json

    tries = (get_configured_key_count() or 1) + 5
    backoff = 0
    last: tuple[int, dict] = (503, {"error": {"message": "no Groq key available"}})
    for _ in range(tries):
        key = await get_available_groq_key(estimated_tokens=_estimate_message_tokens(payload.get("messages") or [], max_tokens=0))
        if not key:
            break
        resp = await _throttled_post_json(
            provider="groq", url=GROQ_URL, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            payload=payload, timeout=60.0, max_retries=1,
        )
        if resp is None:
            continue
        try:
            body = resp.json()
        except Exception:
            body = {"error": {"message": str(getattr(resp, "text", ""))[:200]}}
        if resp.status_code == 200:
            await record_groq_key_usage(key, (body.get("usage") or {}).get("total_tokens", payload.get("max_tokens", 0)))
            elapsed = getattr(resp, "elapsed", None)
            body["_http_ms"] = int(elapsed.total_seconds() * 1000) if elapsed is not None else 0
            return 200, body
        last = (resp.status_code, body)
        if resp.status_code in (401, 429):
            continue
        if resp.status_code == 503 and backoff < 5:
            backoff += 1
            await asyncio.sleep(2 ** backoff)
            continue
        break
    return last


def create_app(forward: Forward = groq_forward, ledger: Ledger | None = None, caps: dict[str, int] | None = None):
    app = FastAPI(title="hipporag-groq-proxy")
    book = ledger or Ledger()
    limits = {**CAPS, **(caps or {})}

    @app.get("/health")
    async def health() -> dict:
        return {"ok": True, "calls": len(book.total)}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        payload, kind, changed = clamp_payload(await request.json(), limits)
        retried = False
        while True:
            started = time.monotonic()
            status, body = await forward(payload)
            usage = body.get("usage") or {}
            finish = str(((body.get("choices") or [{}])[0]).get("finish_reason") or "")
            book.add({
                "ts": time.time(), "kind": kind, "status": status, "changed": changed, "finish_reason": finish, "retry_of_truncation": retried,
                "prompt_tokens": int(usage.get("prompt_tokens") or 0), "completion_tokens": int(usage.get("completion_tokens") or 0),
                "total_tokens": int(usage.get("total_tokens") or 0) or int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0),
                "http_ms": int(body.pop("_http_ms", 0) or 0), "wall_ms": int((time.monotonic() - started) * 1000),
            })
            if status == 200 and finish == "length" and kind in ("ner", "triples") and not retried and payload["max_tokens"] < RETRY_CAP:
                retried = True
                payload = {**payload, "max_tokens": RETRY_CAP}
                changed = {**changed, "max_tokens": [changed.get("max_tokens", [None, payload["max_tokens"]])[0], RETRY_CAP]}
                continue
            break
        if status == 200:
            for choice in body.get("choices") or []:
                msg = choice.get("message") or {}
                msg["content"] = re.sub(r"<think>.*?</think>\s*", "", str(msg.get("content") or ""), flags=re.DOTALL).strip()
        return JSONResponse(body, status_code=status)

    @app.post("/ledger/pop")
    async def pop() -> dict:
        entries = book.pop()
        return {"entries": len(entries), **book.summary(entries)}

    @app.get("/ledger/summary")
    async def summary() -> dict:
        return book.summary()

    return app


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--ledger", type=Path, default=Path("reports/hipporag/proxy_ledger.jsonl"))
    args = ap.parse_args(argv)
    # The key pool reads its keys from the environment the benchmark sets up; without this every call is a 503
    # "no Groq key available" (found on the first live run, where all 180 attempts failed and none was billed).
    from benchmark.tracecag_bench.config import BenchmarkConfig, load_env_file

    load_env_file()
    BenchmarkConfig.from_env(provider="groq", model=os.getenv("GROQ_MODEL", ""), seed=42, cache_repeats=1, generation_policy="auto",
                             evidence_mode="corpus", require_primary_provider=False, allow_fallback=False,
                             allow_degraded_kg=False).apply_environment()
    caps = {k: int(os.getenv(f"HIPPO_PROXY_CAP_{k.upper()}", v)) for k, v in CAPS.items()}
    uvicorn.run(create_app(ledger=Ledger(args.ledger), caps=caps), host="127.0.0.1", port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
