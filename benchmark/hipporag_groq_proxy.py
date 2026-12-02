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
# A reply that finished normally but is not the JSON the package needs (found 2026-10-25: "Tat\\u00és", a unicode escape with
# a digit missing, for one passage in ~3,500). At temperature 0 asking again returns the same bytes, so the package failed
# that passage three times and stopped the whole index day after day. A malformed reply is asked again, hotter, up to
# RETRY_INVALID times (every call billed and in the ledger); only if all fail is the broken escape dropped (`repaired`).
RETRY_INVALID = 2
RETRY_TEMPERATURE = 0.6
REPLY_FIELD = {"ner": "named_entities", "triples": "triples"}

Forward = Callable[[dict], Awaitable["tuple[int, dict]"]]


def classify(messages: list[dict]) -> str:
    """Which HippoRAG call this is, from its system prompt (the packages' own templates are stable text)."""
    first = str((messages or [{}])[0].get("content") or "")
    if "extract named entities" in first:
        return "ner"
    if "construct an RDF" in first:
        return "triples"
    return "other"


def strip_think(content: Any) -> str:
    return re.sub(r"<think>.*?</think>\s*", "", str(content or ""), flags=re.DOTALL).strip()


def openie_reply_ok(text: str, kind: str) -> bool:
    """Does the reply hold a JSON object with the list the package reads? The package's own rule, without importing it."""
    field, decoder = REPLY_FIELD.get(kind), json.JSONDecoder()
    if not field:
        return True
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            payload, _ = decoder.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and isinstance(payload.get(field), list):
            return True
    return False


def repair_escapes(text: str) -> str:
    """Drop a `\\u` escape that has fewer than four hex digits: the rest of the reply is untouched."""
    return re.sub(r"\\u(?![0-9a-fA-F]{4})[0-9a-fA-F]{0,3}", "", text)


def _closers(head: str) -> str:
    """The brackets `head` leaves open, in the order to close them; brackets inside strings do not count."""
    stack, in_str, esc = [], False, False
    for ch in head:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
    return "".join(reversed(stack))


def salvage_truncated(text: str, kind: str) -> str | None:
    """A reply cut off by the output cap, closed after the last element that was completed before the cut.

    The package's own repair cuts at the last comma anywhere, which for a long passage is a comma inside the name being
    written ("Florimond Claude, Comte de Mercy" -> an unclosed string), so it fails exactly on the passages with the most
    to extract (found 2026-10-28: 31 entities, the triple list ran past 960 tokens twice). Triples are cut only after a whole
    triple; an entity list may be cut after any whole string. The unfinished tail is lost, nothing before it is changed.
    """
    cuts, in_str, esc = [], False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
                if kind == "ner":
                    cuts.append(i + 1)
        elif ch == '"':
            in_str = True
        elif ch in "]}":
            cuts.append(i + 1)
    for end in reversed(cuts):
        head = text[:end].rstrip().rstrip(",")
        candidate = head + _closers(head)
        if openie_reply_ok(candidate, kind):
            return candidate
    return None


def rescue(text: str, kind: str) -> tuple[str, str]:
    """The last attempts at a reply the package would reject, as (content, how): repaired, salvaged, or emptied.

    `emptied` is a valid empty list: the package then indexes the passage with no graph edges (it stays retrievable by
    its embedding) instead of aborting the whole indexing call, which is what made one passage stop the campaign.
    """
    fixed = repair_escapes(text)
    if fixed != text and openie_reply_ok(fixed, kind):
        return fixed, "repaired"
    cut = salvage_truncated(fixed, kind)
    if cut:
        return cut, "salvaged"
    return json.dumps({REPLY_FIELD[kind]: []}), "emptied"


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
            r = by.setdefault(e["kind"], dict.fromkeys(("calls", "prompt_tokens", "completion_tokens", "total_tokens", "http_ms", "failed", "truncated", "invalid", "repaired", "salvaged", "emptied"), 0))
            r["calls"] += 1
            r["failed"] += int(e["status"] != 200)
            r["truncated"] += int(e.get("finish_reason") == "length")
            r["invalid"] += int(e.get("valid") is False)
            for how in ("repaired", "salvaged", "emptied"):
                r[how] += int(e.get("rescued") == how)
            for k in ("prompt_tokens", "completion_tokens", "total_tokens", "http_ms"):
                r[k] += int(e.get(k) or 0)
        total = {k: sum(r[k] for r in by.values()) for k in ("calls", "prompt_tokens", "completion_tokens", "total_tokens", "http_ms", "failed", "truncated", "invalid", "repaired", "salvaged", "emptied")}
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
        retried, invalid_retries = False, 0
        while True:
            started = time.monotonic()
            status, body = await forward(payload)
            usage = body.get("usage") or {}
            choice = (body.get("choices") or [{}])[0]
            finish = str(choice.get("finish_reason") or "")
            text = strip_think((choice.get("message") or {}).get("content"))
            judged = status == 200 and kind in REPLY_FIELD                      # only OpenIE replies are held to the package's format
            parsable = not judged or openie_reply_ok(text, kind)
            truncated = status == 200 and finish == "length"
            retry_truncated = truncated and kind in REPLY_FIELD and not retried and payload["max_tokens"] < RETRY_CAP
            retry_invalid = judged and not parsable and not truncated and invalid_retries < RETRY_INVALID
            rescued = rescue(text, kind) if judged and not parsable and not retry_truncated and not retry_invalid else None   # decided before the ledger line
            book.add({
                "ts": time.time(), "kind": kind, "status": status, "changed": changed, "finish_reason": finish, "retry_of_truncation": retried,
                "valid": parsable, "rescued": rescued[1] if rescued else None, "retry_of_invalid": invalid_retries,
                "prompt_tokens": int(usage.get("prompt_tokens") or 0), "completion_tokens": int(usage.get("completion_tokens") or 0),
                "total_tokens": int(usage.get("total_tokens") or 0) or int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0),
                "http_ms": int(body.pop("_http_ms", 0) or 0), "wall_ms": int((time.monotonic() - started) * 1000),
            })
            if retry_truncated:
                retried = True
                payload = {**payload, "max_tokens": RETRY_CAP}
                changed = {**changed, "max_tokens": [changed.get("max_tokens", [None, payload["max_tokens"]])[0], RETRY_CAP]}
                continue
            if retry_invalid:
                invalid_retries += 1
                payload = {**payload, "temperature": RETRY_TEMPERATURE}
                changed = {**changed, "temperature": [None, RETRY_TEMPERATURE]}
                continue
            break
        if status == 200:
            for c in body.get("choices") or []:
                msg = c.get("message") or {}
                msg["content"] = strip_think(msg.get("content"))
            if rescued:
                body["choices"][0]["message"]["content"] = rescued[0]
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
