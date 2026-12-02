"""The published HippoRAG 2 "standard RAG" baseline, rebuilt on this benchmark with OUR reader.

Recipe and numbers: writing_outputs/20261005_f1_literature_survey/sources/research_20261014_hipporag2_standard_rag_recipe.json
(MuSiQue F1 with Llama-3.3-70B: none 26.1, Contriever 31.3; Contriever passage recall@5 46.6).

Arms
  contriever  facebook/contriever top-5 + the published prompt          (the published baseline)
  ours        our BM25+MiniLM+rerank top-5 + the published prompt       (isolates the retriever)
  none        no passages + the published prompt                        (closed-book control; recipe inferred)

Fidelity is checked before any quota is spent: `--retrieval-only` measures passage recall@5 on all
1,000 questions and Contriever must land near the published 46.6.

    python -m benchmark.published_baseline --retrieval-only
    python -m benchmark.published_baseline --arms contriever none --n 200 --dry-run
    python -m benchmark.published_baseline --arms contriever none --n 200 --compare fair.json.gz:rag_topk,rag_topk_ircot_think_guess_cx
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import gzip
import hashlib
import importlib.util
import json
import os
import string
import sys
import time
import re
from collections import Counter
from pathlib import Path
from string import Template

HERE = Path(__file__).resolve().parent
MODEL_DEV = HERE.parent
# Additive only: this module is also imported by tests, where deleting entries would break later imports.
# Run it as `python -m benchmark.published_baseline`; run as a script, benchmark/tracecag_bench/datasets
# would shadow HuggingFace `datasets`.
for candidate in (str(MODEL_DEV), str(MODEL_DEV.parent)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

try:
    from benchmark.tracecag_bench.metrics.text import exact_match, token_f1  # noqa: E402
except ImportError:  # inside pytest `benchmark` can resolve to benchmark/benchmark.py
    from tracecag_bench.metrics.text import exact_match, token_f1  # noqa: E402

DATASET = "musique_hipporag"
DATA = MODEL_DEV / "datasets" / "benchmarks" / DATASET
TEMPLATE_FILE = HERE / "published" / "hipporag2_rag_qa_musique.py"
TEMPLATE_SHA256 = "6d2b1fc5cf9afc86b11ccb5f4a172314a0e9dca74ffdbcaac6ae0bef13c69561"  # HippoRAG@1438aba, MIT
TOP_K = 5
PUBLISHED = {"contriever_recall_at_5": 46.6, "contriever_f1": 31.3, "none_f1": 26.1}
# NOT in the published recipe. qwen3.8-27b does not stop deliberating when the passages lack the answer, so about half
# its responses are cut at the token budget before "Answer:"; the recipe then scores the whole rambling text.
FORCE_PROMPT = 'Stop reasoning now. Reply with the final answer only, in the form "Answer: <short answer>".'


def load_template() -> list[dict]:
    spec = importlib.util.spec_from_file_location("hipporag2_rag_qa_musique", TEMPLATE_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.prompt_template


def build_messages(question: str, docs: list[str]) -> list[dict]:
    """Upstream StandardRAG.qa, line for line; every item goes through string.Template as upstream does
    (the demo's "$$94 million" becomes "$94 million")."""
    prompt_user = "".join(f"Wikipedia Title: {doc}\n\n" for doc in docs) + "Question: " + question + "\nThought: "
    return [
        {"role": m["role"], "content": Template(m["content"]).substitute(prompt_user=prompt_user)}
        for m in load_template()
    ]


def extract_answer(response: str) -> tuple[str, bool]:
    """Upstream: response.split('Answer:')[1].strip(), else the whole response."""
    try:
        return response.split("Answer:")[1].strip(), True
    except IndexError:
        return response, False


def merge_usage(first: dict | None, second: dict | None) -> dict | None:
    """Usage of two sequential calls on one question; None when either was not measured (never a partial sum)."""
    if not first or not second:
        return None
    keys = ("calls", "prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens", "http_ms", "wall_ms")
    by_role: dict[str, dict] = {r: dict(v) for r, v in (first.get("by_role") or {}).items()}
    for role, v in (second.get("by_role") or {}).items():
        have = by_role.setdefault(role, dict.fromkeys(v, 0))
        for k, n in v.items():
            have[k] = have.get(k, 0) + n
    return {**{k: first[k] + second[k] for k in keys}, "by_role": by_role, "source": "provider"}


def proxy_usage_to_ledger(usage: dict | None) -> dict | None:
    """The Groq proxy's per-query summary in the same shape as a ledger summary, so it merges with the reader's."""
    if not usage or not usage.get("calls"):
        return None
    by_role = {f"hipporag_{kind}": {k: v for k, v in row.items() if k != "failed"} for kind, row in (usage.get("by_kind") or {}).items()}
    return {"calls": usage["calls"], "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"],
            "total_tokens": usage["total_tokens"], "cached_tokens": 0, "http_ms": usage["http_ms"], "wall_ms": usage["http_ms"],
            "by_role": by_role, "source": "provider"}


def reusable(prev: dict | None, top_ids: list[str]) -> bool:
    """An earlier answer stands in for a new call only if the prompt is identical: same passages in the same
    order (the template and question are fixed), and the call succeeded. The reader runs at temperature 0."""
    return bool(prev) and not prev["error"] and prev["retrieved_ids"] == top_ids


# Answers already paid for, one line per answered question at $TRACECAG_CHECKPOINT (the campaign sets it). A run that
# reached the day's quota ceiling half way asks only what is missing next time. Keyed on the exact prompt, token cap
# and reader, so a row is reused only for the request that produced it.
def checkpoint_key(messages: list[dict], max_tokens: int, model: str) -> str:
    blob = json.dumps([model, max_tokens, messages], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def load_checkpoint(path: Path | None) -> dict[tuple[str, str, str], dict]:
    if not (path and path.exists()):
        return {}
    text = path.read_text()
    if text and not text.endswith("\n"):   # killed mid-write: keep the next append on its own line
        with path.open("a") as fh:
            fh.write("\n")
    rows = {}
    for line in text.splitlines():
        with contextlib.suppress(ValueError, KeyError):
            row = json.loads(line)
            rows[(row["mode"], row["sample_id"], row["checkpoint_key"])] = row
    return rows


def save_checkpoint(path: Path | None, key: str, row: dict) -> dict:
    if path and not row.get("error"):
        row = {**row, "checkpoint_key": key}
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
    return row


def hipporag_f1(pred: str, golds) -> float:
    """HippoRAG's own normalize_answer + QAF1Score, kept apart from the benchmark's token_f1 as a cross-check."""
    def norm(s: str) -> str:
        s = s.lower()
        s = "".join(ch for ch in s if ch not in set(string.punctuation))
        s = re.sub(r"\b(a|an|the)\b", " ", s)
        return " ".join(s.split())

    def one(gold: str) -> float:
        g, p = norm(gold).split(), norm(pred).split()
        same = sum((Counter(p) & Counter(g)).values())
        if same == 0:
            return 0.0
        precision, recall = same / len(p), same / len(g)
        return 2 * precision * recall / (precision + recall)

    return max((one(g) for g in golds), default=0.0)


class Contriever:
    """src/hipporag/embedding_model/Contriever.py: mean pooling over the attention mask, then L2 normalisation."""

    # Neither repo ships safetensors, and transformers refuses to unpickle pytorch_model.bin on torch < 2.6
    # (CVE-2025-32434) while the service venv is on 2.2. SFconvertbot's conversions load without executing
    # anything; each is pinned to its commit. Fidelity is checked by recall@5 against the paper.
    REVISIONS = {
        "facebook/contriever": "970b380340c2e3fac6eba814e23e906e3635c8ae",          # PR #1
        "facebook/contriever-msmarco": "287db3b2d7662e688c051c351a0739de4ef2d6d7",  # PR #2
    }

    def __init__(self, name: str, device: str = "cpu") -> None:
        # CPU by default. Encoding the whole corpus on MPS corrupted a different ~14% of rows on each run (cosine to
        # the CPU result down to 0.12) although the same rows encoded alone were exact; all-MiniLM on MPS was exact.
        # Cause not isolated (the 1,983 s encode points at memory pressure), so the reference is the slow device.
        self.NAME, self.REVISION = name, self.REVISIONS[name]
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(self.NAME)
        self.model = AutoModel.from_pretrained(self.NAME, revision=self.REVISION, use_safetensors=True).eval().to(self.device)

    def encode(self, texts: list[str], batch: int = 16):
        import numpy as np

        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), batch):
                inputs = self.tokenizer(texts[i:i + batch], padding=True, truncation=True, max_length=512,
                                        return_tensors="pt").to(self.device)
                hidden = self.model(**inputs)[0].masked_fill(~inputs["attention_mask"][..., None].bool(), 0.0)
                out.append((hidden.sum(dim=1) / inputs["attention_mask"].sum(dim=1)[..., None]).cpu().numpy())
        emb = np.concatenate(out)
        return (emb.T / np.linalg.norm(emb, axis=1)).T


def gold_ids(raw_question: dict, key: dict) -> set[str]:
    return {key[(p["title"].strip(), " ".join(p["paragraph_text"].split()))]
            for p in raw_question["paragraphs"] if p.get("is_supporting")}


def recall_at_k(top_ids: list[str], gold: set[str]) -> float:
    return len(gold & set(top_ids)) / len(gold) if gold else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["contriever", "none"], choices=["contriever", "ours", "none", "hipporag"])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=320, help="a reservation against Groq's 1,000 output tokens/min/key, not a cap on use")
    ap.add_argument("--concurrency", type=int, default=int(os.getenv("TRACECAG_BENCHMARK_CONCURRENCY", "7")))
    ap.add_argument("--contriever-model", default="facebook/contriever", choices=sorted(Contriever.REVISIONS),
                    help="the paper says only 'Contriever'; which variant reproduces its recall@5 is measured, not assumed")
    ap.add_argument("--reuse-from", type=Path, help="earlier report: answers whose prompt is byte-identical are copied, not re-asked")
    ap.add_argument("--resume", type=Path, help="reuse the answers of arms already in this report; only missing arms call the API")
    ap.add_argument("--force-answer", action="store_true",
                    help="for responses that never reach 'Answer:', ask the reader to conclude; kept as separate <arm>_forced arms")
    ap.add_argument("--device", default="cpu", choices=["cpu", "mps"], help="Contriever device; see Contriever.__init__")
    ap.add_argument("--hipporag-retrieval", type=Path,
                    help="retrieval.json written by baselines/hipporag_real/adapter_pooled.py (official HippoRAG 2 over the pooled corpus); needed by --arms hipporag")
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--compare", help="REPORT[.gz]:mode,mode  paired against the first arm (other run, same questions)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--figures-dir", type=Path, help="default: <report folder>/figures/<report name>")
    ap.add_argument("--stats-dir", type=Path, help="also copy the statistical figures here as <report>__<figure>.png, e.g. docs/figures/stats")
    args = ap.parse_args()

    import hashlib
    import numpy as np

    assert hashlib.sha256(TEMPLATE_FILE.read_bytes()).hexdigest() == TEMPLATE_SHA256, "vendored prompt was edited"
    from benchmark.tracecag_bench.catalog import get_dataset
    from benchmark.tracecag_bench.corpus import build_corpus, corpus_version, get_retriever
    from benchmark.tracecag_bench.datasets.public_qa import load_public_qa

    passages = build_corpus(DATA / "validation.jsonl")
    key = {(p.title, p.text): p.item_id for p in passages}
    raw = {q["id"]: q for q in json.loads((DATA / "raw_musique.json").read_text())}
    gold = {qid: gold_ids(q, key) for qid, q in raw.items()}
    docs_of = {p.item_id: f"{p.title}\n{p.text}" for p in passages}
    samples = load_public_qa(get_dataset(DATASET).path, dataset=DATASET, n=args.n, seed=args.seed)

    # ---- retrievers, measured offline first
    tops: dict[str, dict[str, list[str]]] = {}   # arm -> sample_id -> top-5 passage ids
    recall: dict[str, dict[str, float]] = {}
    questions = {"all1000": [(qid, q["question"]) for qid, q in raw.items()], "sample": [(s.sample_id, s.question) for s in samples]}
    # Ours first. After Contriever has encoded the whole corpus in the same process, the rerank stage below
    # measured 56.2 and 53.9 recall@5 instead of 57.8 (clean process, and cached embeddings: 57.8 every time).
    if "ours" in args.arms:
        retriever = get_retriever(DATA / "validation.jsonl", cache_dir=str(MODEL_DEV / ".cache" / "bench_embed"))
        tops["ours"] = {qid: [p.item_id for p, _ in retriever.search(question, k=TOP_K)] for qid, question in questions["all1000"]}
    if "contriever" in args.arms:
        cache = MODEL_DEV / ".cache" / "bench_embed" / f"contriever-{args.contriever_model.split('/')[1]}-{args.device}-{corpus_version(passages)}.npy"
        model = Contriever(args.contriever_model, args.device)
        if cache.exists():
            emb = np.load(cache)
        else:
            emb = model.encode([docs_of[p.item_id] for p in passages])
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache, emb)
        tops["contriever"] = {}
        for qid, question in questions["all1000"]:
            tops["contriever"][qid] = [passages[int(i)].item_id for i in np.argsort(-(emb @ model.encode([question])[0]))[:TOP_K]]
    hippo: dict = {}
    if "hipporag" in args.arms:
        assert args.hipporag_retrieval, "--arms hipporag needs --hipporag-retrieval (run baselines/hipporag_real/adapter_pooled.py first)"
        hippo = json.loads(args.hipporag_retrieval.read_text())
        missing = [s.sample_id for s in samples if s.sample_id not in hippo["queries"]]
        assert not missing, f"{len(missing)} sampled questions have no HippoRAG retrieval (first: {missing[0]})"
        unmapped = sum(x["item_id"] is None for r in hippo["queries"].values() for x in r["top"])
        assert not unmapped, f"{unmapped} HippoRAG passages did not map back to a corpus item_id: the index and the corpus disagree"
        tops["hipporag"] = {sid: [x["item_id"] for x in r["top"]] for sid, r in hippo["queries"].items()}
    for arm, per_q in tops.items():
        ids_sample = [qid for qid, _ in questions["sample"]]
        recall[arm] = {"all1000": 100 * sum(recall_at_k(per_q[q], gold[q]) for q in per_q) / len(per_q),
                       "sample": 100 * sum(recall_at_k(per_q[q], gold[q]) for q in ids_sample) / len(ids_sample)}
        print(f"retrieval {arm:10s} passage recall@5: {recall[arm]['all1000']:.1f} on all {len(per_q)} questions, "
              f"{recall[arm]['sample']:.1f} on this sample" + (f"  (published Contriever {PUBLISHED['contriever_recall_at_5']})" if arm == "contriever" else ""))
    if args.retrieval_only:
        return 0

    # ---- reader
    from benchmark.tracecag_bench.config import BenchmarkConfig, load_env_file
    from api.services.trace_cag.benchmark.qa_generation import (
        _estimate_message_tokens, _groq_chat_with_retry, summarize_usage_ledger, usage_ledger,
    )

    load_env_file()
    BenchmarkConfig.from_env(provider="groq", model=os.getenv("GROQ_MODEL", ""), seed=args.seed, cache_repeats=1,
                             generation_policy="auto", evidence_mode="corpus", require_primary_provider=False,
                             allow_fallback=False, allow_degraded_kg=False).apply_environment()
    old_rows: dict = {}
    if args.reuse_from:
        earlier = json.loads((gzip.open if str(args.reuse_from).endswith(".gz") else open)(args.reuse_from, "rt").read())
        assert earlier["max_tokens"] == args.max_tokens, "reuse needs the same token budget: a different cap changes the answers"
        old_rows = {(o["mode"], o["sample_id"]): o for o in earlier["observations"]}

    plan = {s.sample_id: {arm: [docs_of[i] for i in tops[arm][s.sample_id]] if arm != "none" else [] for arm in args.arms} for s in samples}
    fresh = lambda arm, s: not (arm in tops and reusable(old_rows.get((arm, s.sample_id)), tops[arm][s.sample_id]))
    est = {arm: sum(_estimate_message_tokens(build_messages(s.question, plan[s.sample_id][arm]), max_tokens=0) + 120
                    for s in samples if fresh(arm, s)) for arm in args.arms}
    print("prompts that must be asked again:", {arm: f"{sum(fresh(arm, s) for s in samples)}/{len(samples)}" for arm in args.arms})
    print("projected tokens:", {arm: f"{t:,}" for arm, t in est.items()}, "| total", f"{sum(est.values()):,}", "(a day's quota is ~1.4M over 7 orgs)")
    if args.dry_run:
        print("\n--- first prompt, as it would be sent ---")
        for m in build_messages(samples[0].question, plan[samples[0].sample_id][args.arms[0]]):
            print(f"[{m['role']}] {m['content'][:300]!r}{'...' if len(m['content']) > 300 else ''}")
        return 0

    ckpt_path = Path(os.environ["TRACECAG_CHECKPOINT"]) if os.getenv("TRACECAG_CHECKPOINT") else None
    checkpoint = load_checkpoint(ckpt_path)
    if checkpoint:
        print(f"checkpoint: {len(checkpoint)} answers restored from {ckpt_path}", flush=True)
    reader_model = os.getenv("GROQ_MODEL", "")

    observations, summaries = [], {}
    def summarize(rows: list[dict], n: int) -> dict:
        ok = [r for r in rows if not r["error"]]
        return {
            "n_total": n, "errors": n - len(ok),
            "exact_match": sum(exact_match(r["answer"], tuple(r["gold_answers"])) for r in ok) / n,
            "token_f1": sum(token_f1(r["answer"], tuple(r["gold_answers"])) for r in ok) / n,
            "hipporag_eval_f1": sum(hipporag_f1(r["answer"], r["gold_answers"]) for r in ok) / n,
            "answer_parse_failures": sum(not r["answer_parsed"] for r in ok),
        }

    def show(arm: str, s_: dict) -> None:
        print(f"{arm:18s} EM={s_['exact_match']:.3f} F1={s_['token_f1']:.3f} (HippoRAG scorer {s_['hipporag_eval_f1']:.3f}) "
              f"errors={s_['errors']} no-'Answer:'={s_['answer_parse_failures']}", flush=True)

    async def run_arm(arm: str) -> None:
        gate = asyncio.Semaphore(args.concurrency)
        failed = answered = streak = 0

        async def one(s):
            nonlocal failed, answered, streak
            prev = old_rows.get((arm, s.sample_id))
            if arm in tops and reusable(prev, tops[arm][s.sample_id]):
                answered += 1
                return {**prev, "reused": True}
            docs = plan[s.sample_id][arm]
            messages = build_messages(s.question, docs)
            ck = checkpoint_key(messages, args.max_tokens, reader_model)
            if (saved := checkpoint.get((arm, s.sample_id, ck))) is not None:
                answered += 1
                return saved
            async with gate:
                # The provider is down, or every organization has spent its day: stop spending quota. What was
                # answered is in the checkpoint, so the next run asks only the rest.
                if failed >= 10 and (answered == 0 or streak >= 10):
                    return None
                call_started = time.monotonic()
                with usage_ledger() as ledger:
                    raw_text, model_used = await _groq_chat_with_retry(
                        messages, args.max_tokens, estimated_tokens=_estimate_message_tokens(messages, max_tokens=0),
                        reasoning_effort="none", ledger_role="reader")
                call_ms = int((time.monotonic() - call_started) * 1000)
            if not raw_text:
                failed += 1
                streak += 1
                return {"mode": arm, "sample_id": s.sample_id, "answer": "", "raw_response": "", "answer_parsed": False,
                        "gold_answers": list(s.answers), "retrieved_ids": tops.get(arm, {}).get(s.sample_id, []),
                        "error": "Primary benchmark provider returned no response", "is_warm": False}
            answered += 1
            streak = 0
            answer, parsed = extract_answer(raw_text)
            return save_checkpoint(ckpt_path, ck, {"mode": arm, "sample_id": s.sample_id, "answer": answer, "raw_response": raw_text, "answer_parsed": parsed,
                    "gold_answers": list(s.answers), "retrieved_ids": tops.get(arm, {}).get(s.sample_id, []),
                    "error": "", "is_warm": False, "model": model_used,
                    # Every provider call of this question (cost), and its wall time (speed; see reporting/three_axis.py).
                    "llm_usage": merge_usage(proxy_usage_to_ledger(hippo["queries"][s.sample_id]["usage"]), summarize_usage_ledger(ledger))
                    if arm == "hipporag" else summarize_usage_ledger(ledger),
                    "latency_ms": call_ms + (hippo["queries"][s.sample_id]["wall_ms"] if arm == "hipporag" else 0)})

        started = time.monotonic()
        rows = [r for r in await asyncio.gather(*(one(s) for s in samples)) if r]
        # One more try, one at a time, for what the provider never answered: the same second chance the public-qa
        # protocol gives every arm, so a busy minute is not scored as a wrong answer.
        by_id = {s.sample_id: s for s in samples}
        for i, r in enumerate(rows):
            if r["error"] and answered:
                await asyncio.sleep(5)
                again = await one(by_id[r["sample_id"]])
                if again and not again["error"]:
                    failed -= 1
                    rows[i] = again
        observations.extend(rows)
        summaries[arm] = {**summarize(rows, len(samples)), "reused_answers": sum(bool(r.get("reused")) for r in rows),
                          "elapsed_s": round(time.monotonic() - started, 1)}
        show(arm, summaries[arm])

    async def force_arm(arm: str) -> None:
        gate = asyncio.Semaphore(args.concurrency)
        by_id = {s.sample_id: s for s in samples}

        async def one(row: dict) -> dict:
            if row["error"] or row["answer_parsed"]:
                return {**row, "mode": arm + "_forced", "forced": False}
            old_forced = old_rows.get((arm + "_forced", row["sample_id"]))
            if row.get("reused") and old_forced and not old_forced["error"]:   # same thought, same follow-up prompt
                return {**old_forced, "reused": True}
            q = by_id[row["sample_id"]]
            messages = build_messages(q.question, plan[q.sample_id][arm]) + [
                {"role": "assistant", "content": row["raw_response"]}, {"role": "user", "content": FORCE_PROMPT}]
            ck = checkpoint_key(messages, 80, reader_model)
            if (saved := checkpoint.get((arm + "_forced", row["sample_id"], ck))) is not None:
                return saved
            async with gate:
                call_started = time.monotonic()
                with usage_ledger() as ledger:
                    text, _ = await _groq_chat_with_retry(
                        messages, 80, estimated_tokens=_estimate_message_tokens(messages, max_tokens=0),
                        reasoning_effort="none", ledger_role="force")
                call_ms = int((time.monotonic() - call_started) * 1000)
            if not text:
                return {**row, "mode": arm + "_forced", "forced": True, "error": "no response to the forced-answer request"}
            answer, parsed = extract_answer(text)
            # The forced variant costs the base call plus the extra turn; merge_usage gives None, not a partial sum, when either is unmeasured.
            return save_checkpoint(ckpt_path, ck, {**row, "mode": arm + "_forced", "forced": True, "answer": answer, "answer_parsed": parsed, "raw_response_forced": text,
                    "llm_usage": merge_usage(row.get("llm_usage"), summarize_usage_ledger(ledger)),
                    "latency_ms": row["latency_ms"] + call_ms if row.get("latency_ms") is not None else None})

        rows = await asyncio.gather(*(one(r) for r in [o for o in observations if o["mode"] == arm]))
        observations.extend(rows)
        summaries[arm + "_forced"] = {**summarize(rows, len(samples)),
                                      "forced_calls": sum(r["forced"] and not r.get("reused") for r in rows)}
        show(arm + "_forced", summaries[arm + "_forced"])

    prior = json.loads(args.resume.read_text()) if args.resume else None

    async def go() -> None:
        for arm in args.arms:
            for name in (arm, arm + "_forced"):   # a resumed arm keeps its forced variant too: no repeat calls
                if prior and name in prior["summaries"]:
                    observations.extend(o for o in prior["observations"] if o["mode"] == name)
                    summaries[name] = prior["summaries"][name]
                    show(name + " (resumed)", summaries[name])
            if arm not in summaries:
                await run_arm(arm)
        if args.force_answer:
            for arm in args.arms:
                if arm + "_forced" not in summaries:
                    await force_arm(arm)

    asyncio.run(go())

    # ---- paired comparison against another run on the same questions (arms there are not one-field changes)
    from benchmark.tracecag_bench.reporting.paired import paired_deltas

    other_modes: list[str] = []
    if args.compare:
        path, _, modes = args.compare.partition(":")
        other = json.loads((gzip.open if path.endswith(".gz") else open)(path, "rt").read())
        other_modes = [m for m in modes.split(",") if m]
        observations += [o for o in other["observations"] if o["mode"] in other_modes]
        for m in other_modes:
            summaries[m] = {**other["summaries"][m], "from_other_run": path}
    # Contriever first. When our retriever is also under the published prompt, it is a baseline too: the other run's
    # arms against it separate what the retriever contributes from what IRCoT, reasoning and no-abstain add.
    names = [args.arms[0]] + (["ours"] if "ours" in args.arms else [])
    baselines = names + ([n + "_forced" for n in names] if args.force_answer else [])
    deltas, seen = [], set()
    own = {"strict": set(args.arms), "forced": {a + "_forced" for a in args.arms}}
    for b in baselines:   # strict recipe first, then the forced variant; never a strict arm against a forced one
        allowed = own["forced" if b.endswith("_forced") else "strict"] | set(other_modes)
        pool = [o for o in observations if o["mode"] in allowed]
        for d in paired_deltas(pool, {"baseline": b, "comparisons": []}):
            a_, _, b_ = d["comparison_id"].partition("__minus__")
            if frozenset((a_, b_)) not in seen:   # x-y and y-x are the same comparison
                seen.add(frozenset((a_, b_)))
                deltas.append(d)
    for d in deltas:
        print(f"  {d['comparison_id']:70s} {d['mean_delta']:+.4f} CI[{d['ci_low']:+.4f},{d['ci_high']:+.4f}] p={d['p_value']:.4f} n={d['n']}")

    # Cost, speed and accuracy side by side. Rows answered from an earlier report (`--reuse-from`) carry no ledger, so
    # their cost is "missing" in the table rather than a guess; a run meant to show cost must not reuse answers.
    from benchmark.tracecag_bench.reporting.three_axis import render_markdown, three_axis_table

    first = next(iter(dict.fromkeys(o["mode"] for o in observations)), None)
    offline = {"hipporag": hippo["meta"]["index"]["usage"]} if hippo and (hippo.get("meta") or {}).get("index") else None
    axes = three_axis_table(observations, {"baseline": first, "comparisons": []}, args.concurrency, offline=offline)
    print("\nCost, speed, accuracy:\n" + render_markdown(axes))
    out = args.out or MODEL_DEV / "reports" / "benchmarks" / f"published-baseline-{DATASET}-{time.strftime('%Y%m%dT%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    from benchmark.tracecag_bench.reporting.json_report import implementation_sha256

    dataset_path = DATA / "validation.jsonl"
    dataset_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    sample_ids = [s.sample_id for s in samples]
    configuration = {
        "provider": "groq", "model": reader_model, "seed": args.seed,
        "max_tokens": args.max_tokens, "concurrency": args.concurrency,
        "force_answer": bool(args.force_answer), "arms": list(args.arms),
        "require_primary_provider": True, "allow_fallback": False,
    }
    config_hash = hashlib.sha256(json.dumps(configuration, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    forced_comparisons = [
        {"from": arm, "to": arm + "_forced", "varying": {"force_answer": ["False", "True"]},
         "n_varying": 1, "attributable": True}
        for arm in args.arms if args.force_answer
    ]
    fairness = {
        "baseline": args.arms[0], "comparisons": forced_comparisons,
        "all_attributable": len(args.arms) == 1, "n_modes": len(summaries),
        "overall_varying": ({"retrieval_policy": list(args.arms)} if len(args.arms) > 1 else {}) |
                           ({"force_answer": ["False", "True"]} if args.force_answer else {}),
    }
    reader_policy = {
        arm: {"prompt": "HippoRAG2 StandardRAG", "force_answer": arm.endswith("_forced"),
              "allow_abstain": not arm.endswith("_forced"), "max_tokens": args.max_tokens}
        for arm in summaries
    }
    failures = {mode: int(summary.get("errors") or 0) for mode, summary in summaries.items()}
    violations = [f"{mode}: {count}/{args.n} unanswered (>5%)" for mode, count in failures.items() if count > 0.05 * args.n]
    report = {
        "schema_version": 3, "protocol": "published_baseline", "run_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dataset": {"name": DATASET, "path": str(dataset_path), "sha256": dataset_hash},
        "configuration": configuration, "fairness": fairness,
        "provenance": {
            "dataset_sha256": dataset_hash,
            "sample_ids_sha256": hashlib.sha256(json.dumps(sample_ids, separators=(",", ":")).encode()).hexdigest(),
            "configuration_sha256": config_hash, "implementation_sha256": implementation_sha256(),
            "prompt_sha256": TEMPLATE_SHA256, "provider": "groq", "model": reader_model, "seed": args.seed,
            "concurrency": args.concurrency, "reader_policy": reader_policy,
            "generated_by": "benchmark.published_baseline.v3",
        },
        "run_validation": {"passed": not violations, "violations": violations, "max_error_rate": 0.05},
        "n": args.n, "seed": args.seed, "max_tokens": args.max_tokens, "published": PUBLISHED,
        "recipe": {"template_sha256": TEMPLATE_SHA256, "source": "OSU-NLP-Group/HippoRAG@1438aba3fc44ff10573e5a5e1e7cc3c7f9794aff"},
        "retrieval_recall_at_5": recall, "summaries": summaries, "observations": observations, "paired_deltas": deltas,
        "three_axis": axes, "concurrency": args.concurrency,
    }
    out.write_text(json.dumps(report, ensure_ascii=False))
    print("Report:", out)

    # Same export as the CLI, so this run also leaves its statistical figure behind.
    try:
        from benchmark.tracecag_bench.cli import _export_figures
        from benchmark.tracecag_bench.reporting.figure_summary import build_figure_summary

        summary = build_figure_summary(
            result={"figure_metrics": {"methods": [], "paired_deltas": deltas}, "observations": observations},
            config={"model": os.getenv("GROQ_MODEL"), "provider": "groq", "evidence_mode": "corpus", "seed": args.seed,
                    "modes": list(summaries)},
            dataset_path=DATA / "validation.jsonl", dataset_id=DATASET, run_id=out.stem, stage_id="final",
            suite_id=f"publicqa_{DATASET}",
        )
        _export_figures({"figure_summary": summary, "run_validation": report["run_validation"]}, out,
                        argparse.Namespace(no_figures=False, figures_dir=args.figures_dir, stats_dir=args.stats_dir))
    except Exception as exc:
        print(f"Figures: SKIPPED ({type(exc).__name__}: {exc})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
