"""No-LLM harness for retrieval-ranking research. Tune on dev, report on test."""
from __future__ import annotations
import hashlib, json, re, statistics
from pathlib import Path

ROOT = Path("/Users/nguyenhuuthang/Documents/RepoGitHub/LexiLingo/ai-service/model-development/datasets/benchmarks")
RANKERS = {"cag_vanilla": "flat", "hipporag_proxy": "memory", "tracecag_rapid": "graph"}


def load(name: str) -> list[dict]:
    out = []
    for line in (ROOT / name / "validation.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        md, output = row.get("metadata") or {}, row.get("output") or {}
        docs = [
            {"item_id": str(d.get("title")), "title": str(d.get("title")), "text": str(d.get("text") or "")}
            for d in (md.get("context_docs") or []) if d.get("title")
        ]
        gold = list(dict.fromkeys(
            (md.get("supporting_titles") or (output.get("supporting_facts") or {}).get("title") or [])
        ))
        answer = str(output.get("answer") or "")
        qid = str(md.get("source_id") or row.get("text", ""))
        if docs and gold:
            out.append({"dataset": name, "qid": qid, "question": row.get("text", ""),
                        "docs": docs, "gold": gold, "answer": answer})
    return out


def split(rows: list[dict], part: str) -> list[dict]:
    """Deterministic 50/50 by question id — tuning must never see test."""
    keep = 0 if part == "dev" else 1
    return [r for r in rows if int(hashlib.sha256(r["qid"].encode()).hexdigest(), 16) % 2 == keep]


def _squash(v: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", "", v.lower()).split())


BOOLEAN = {"yes", "no", "true", "false"}


def score(select, rows: list[dict], budget: int) -> dict:
    """select(question, docs, budget) -> ordered list of chosen docs."""
    all_support, ans_ctx, recall = [], [], []
    for r in rows:
        chosen = select(r["question"], [dict(d) for d in r["docs"]], budget)[:budget]
        titles = {str(d.get("title")) for d in chosen}
        gold = set(r["gold"])
        all_support.append(1.0 if gold and gold <= titles else 0.0)
        recall.append(len(gold & titles) / len(gold) if gold else 0.0)
        if r["answer"] and _squash(r["answer"]) not in BOOLEAN:
            window = " ".join(str(d.get("text") or "") for d in chosen)
            ans_ctx.append(1.0 if _squash(r["answer"]) in _squash(window) else 0.0)
    return {"n": len(rows),
            "all_support": statistics.mean(all_support) if all_support else 0.0,
            "recall": statistics.mean(recall) if recall else 0.0,
            "answer_in_ctx": statistics.mean(ans_ctx) if ans_ctx else 0.0}
