"""Official HippoRAG 2 over the POOLED MuSiQue corpus, used as a retriever: index once, retrieve per question.

The earlier `adapter.py` indexed each question's own 10 documents separately (HotpotQA, n=64), which is a
reading-comprehension setting and not comparable with retrieval over a pooled corpus. This one follows the setting
of the HippoRAG 2 paper: one index over every passage (11,655), top-5 for each question.

HippoRAG supplies the retrieval only. Answering is done outside, by the benchmark's reader with the same pinned
prompt as every other arm (benchmark/published_baseline.py), so the reader is held constant and its usage is
measured by the same ledger. The LLM calls that HippoRAG itself makes (OpenIE at index time, fact recognition at
query time) go through the Groq proxy (benchmark/hipporag_groq_proxy.py), which rotates the benchmark's keys and
records every call's usage; that is where `index_tokens` and the per-question retrieval cost come from.

    python adapter_pooled.py index    --corpus corpus.jsonl  --save-dir /data/index --proxy http://host.docker.internal:8765
    python adapter_pooled.py retrieve --queries queries.jsonl --save-dir /data/index --proxy ... --out retrieval.json
"""
import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

PIN = "1438aba3fc44ff10573e5a5e1e7cc3c7f9794aff"   # the commit whose prompts benchmark/published/ vendors


def proxy_call(base: str, path: str, data: bytes | None = None) -> dict:
    req = urllib.request.Request(base.rstrip("/") + path, data=data, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())


def build(args):
    from hipporag import HippoRAG
    from hipporag.embedding_model.Contriever import ContrieverModel
    from hipporag.utils.config_utils import BaseConfig

    # The pinned HippoRAG image hard-codes device_map="auto" for Contriever even though this image runs CPU-only.
    # Under temporary Docker memory pressure Accelerate then assigns some weights to "disk", but transformers refuses
    # that map because HippoRAG provides no offload_folder. Contriever fits when placed wholly on CPU, so make the
    # placement deterministic instead of letting unrelated containers decide whether this benchmark can start.
    if not getattr(ContrieverModel, "_tracecag_cpu_device_map", False):
        original_init_embedding_config = ContrieverModel._init_embedding_config

        def cpu_init_embedding_config(self):
            original_init_embedding_config(self)
            self.embedding_config.model_init_params["device_map"] = "cpu"

        ContrieverModel._init_embedding_config = cpu_init_embedding_config
        ContrieverModel._tracecag_cpu_device_map = True

    os.environ.setdefault("OPENAI_API_KEY", "proxy")   # the proxy holds the real keys
    config = BaseConfig(
        llm_name=args.model, llm_base_url=args.proxy.rstrip("/") + "/v1", embedding_model_name=args.embedder,
        save_dir=args.save_dir, retrieval_top_k=args.top_k, linking_top_k=5, qa_top_k=args.top_k,
        max_retry_attempts=8, openie_max_workers=args.workers,
        # Groq reserves max_tokens against a per-minute output budget; the proxy clamps again, this states the intent.
        openie_ner_max_tokens=args.ner_tokens, openie_triple_max_tokens=args.triple_tokens,
    )
    return HippoRAG(global_config=config), config


def read_jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def drop_unusable_cache(save_dir: str) -> int:
    """Remove cached LLM replies the package cannot parse. It caches every reply by request, so a truncated or malformed
    OpenIE reply would be served again on every retry and fail the same passage forever (found with a stub provider)."""
    import sqlite3

    from hipporag.information_extraction.openie_openai import _extract_json_list_field
    from hipporag.utils.llm_utils import fix_broken_generated_json

    def usable(message: str, metadata: str) -> bool:
        text = fix_broken_generated_json(message) if json.loads(metadata or "{}").get("finish_reason") == "length" else message
        for field in ("named_entities", "triples", "fact"):
            try:
                _extract_json_list_field(text or "", field)
                return True
            except Exception:
                pass
        return False

    dropped = 0
    for db in Path(save_dir, "llm_cache").glob("*.sqlite"):
        with sqlite3.connect(db) as conn:
            bad = [key for key, msg, meta in conn.execute("SELECT key, message, metadata FROM cache") if not usable(msg, meta)]
            conn.executemany("DELETE FROM cache WHERE key = ?", [(k,) for k in bad])
            dropped += len(bad)
    if dropped:
        print(f"[index] dropped {dropped} unusable cached replies; they will be asked again", flush=True)
    return dropped


def index_usage(summary: dict) -> dict:
    """The index's one-time cost: the OpenIE calls (NER and triples) of the whole ledger, every unit and retry included."""
    kinds = {k: v for k, v in summary.get("by_kind", {}).items() if k in ("ner", "triples")}
    total = {f: sum(int(v.get(f) or 0) for v in kinds.values()) for f in ("calls", "prompt_tokens", "completion_tokens", "total_tokens", "http_ms", "failed", "truncated", "invalid", "repaired", "salvaged", "emptied")}
    return {**total, "by_kind": kinds}


def index(args) -> None:
    rows = read_jsonl(args.corpus)
    # Each campaign unit indexes its own slice; the package skips passages that already have OpenIE, so a slice that
    # is run twice (a retried unit) only pays for what the first run did not finish.
    rows = rows[args.offset: args.offset + args.limit] if args.limit else rows[args.offset:]
    hippo, _ = build(args)
    drop_unusable_cache(args.save_dir)          # left by a unit that failed on an earlier day
    if not hippo._graph_state_available:
        # A first index call that fails after embedding its passages leaves no graph yet, and the package then refuses
        # every later call, the retry included ("Graph state is missing"). With no graph saved there is nothing to lose,
        # and the flag keeps the embedding and OpenIE stores: it only allows the graph to be built from them.
        hippo.global_config.force_index_from_scratch = True
    docs = [f"{r['title']}\n{r['text']}" for r in rows]   # the format of HippoRAG's own main.py
    started = time.time()
    proxy_call(args.proxy, "/ledger/pop", b"")             # anything before this point is not the index's
    for i in range(0, len(docs), args.chunk):
        chunk = docs[i:i + args.chunk]
        # Incremental: passages already indexed are skipped, and OpenIE is saved when a call finishes. The package
        # aborts the whole call if one passage's extraction fails, losing that call's tokens, so a call is kept small
        # (--chunk) and retried; if it still fails the run stops here and can be resumed from this chunk.
        for attempt in (1, 2, 3):
            try:
                hippo.index(docs=chunk)
                break
            except RuntimeError as exc:
                print(f"[index] chunk at {i} failed (attempt {attempt}): {str(exc)[:160]}", flush=True)
                if attempt == 3:
                    raise
                drop_unusable_cache(args.save_dir)
        usage = proxy_call(args.proxy, "/ledger/summary")
        print(f"[index] {min(i + args.chunk, len(docs))}/{len(docs)}  llm_calls={usage['calls']} failed={usage['failed']} tokens={usage['total_tokens']}", flush=True)
    meta = {"passages": len(hippo.chunk_embedding_store.get_all_ids()), "seconds_last_run": round(time.time() - started, 1),
            "usage": index_usage(proxy_call(args.proxy, "/ledger/summary")), "pin": PIN,
            "embedder": args.embedder, "model": args.model, "save_dir": args.save_dir}
    Path(args.save_dir, "index_meta.json").write_text(json.dumps(meta, indent=2))
    print("[index] done", json.dumps(meta["usage"]["by_kind"]), flush=True)


def retrieve(args) -> None:
    corpus = read_jsonl(args.corpus)
    by_text = {f"{r['title']}\n{r['text']}": r["item_id"] for r in corpus}
    queries = read_jsonl(args.queries)
    hippo, config = build(args)
    indexed = len(hippo.chunk_embedding_store.get_all_ids())
    if indexed < len(corpus):   # a slice that never finished: retrieval over part of the corpus is not HippoRAG's number
        sys.exit(f"index incomplete: {indexed}/{len(corpus)} passages; finish (or retry) the index units first")
    out = {"meta": {"pin": PIN, "embedder": args.embedder, "model": args.model, "top_k": args.top_k, "config": {
        k: getattr(config, k) for k in ("linking_top_k", "damping", "passage_node_weight", "synonymy_edge_sim_threshold", "synonymy_edge_topk")}},
        "queries": {}}
    if args.resume and Path(args.out).exists():
        out = json.loads(Path(args.out).read_text())
    index_meta = Path(args.save_dir, "index_meta.json")
    if index_meta.exists():
        out["meta"]["index"] = json.loads(index_meta.read_text())   # what building the index cost: kept with the retrieval it produced
    unmapped = 0
    done_now = 0
    for i, q in enumerate(queries):
        if q["sample_id"] in out["queries"]:
            continue
        if args.max_queries and done_now >= args.max_queries:
            break   # a session's share: the rest is picked up by the next run with --resume
        done_now += 1
        proxy_call(args.proxy, "/ledger/pop", b"")
        started = time.monotonic()
        (solution,) = hippo.retrieve(queries=[q["question"]], num_to_retrieve=args.top_k)
        wall_ms = int((time.monotonic() - started) * 1000)
        usage = proxy_call(args.proxy, "/ledger/pop", b"")   # the LLM calls this one retrieval made
        ids = [by_text.get(d) for d in solution.docs]
        unmapped += sum(x is None for x in ids)
        out["queries"][q["sample_id"]] = {
            "top": [{"item_id": x, "score": float(s)} for x, s in zip(ids, solution.doc_scores)],
            "usage": usage, "wall_ms": wall_ms,
        }
        if (i + 1) % 10 == 0 or i + 1 == len(queries):
            Path(args.out).write_text(json.dumps(out))
            print(f"[retrieve] {i + 1}/{len(queries)}  unmapped_docs={unmapped}", flush=True)
    out["meta"]["unmapped_docs"] = unmapped
    out["meta"]["queries_done"] = len(out["queries"])
    Path(args.out).write_text(json.dumps(out))
    print(f"[retrieve] saved {len(out['queries'])}/{len(queries)} queries", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["index", "retrieve"])
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--queries")
    ap.add_argument("--save-dir", required=True)
    ap.add_argument("--out")
    ap.add_argument("--proxy", default="http://host.docker.internal:8765")
    ap.add_argument("--model", default="qwen/qwen3.8-27b")
    ap.add_argument("--embedder", default="facebook/contriever")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=100, help="passages per index() call; a failed call loses its tokens, so keep it small")
    ap.add_argument("--offset", type=int, default=0, help="first passage of this run's slice of the corpus")
    ap.add_argument("--limit", type=int, default=0, help="index at most N passages from --offset (0 = to the end)")
    ap.add_argument("--ner-tokens", type=int, default=256)
    ap.add_argument("--triple-tokens", type=int, default=640)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-queries", type=int, default=0, help="retrieve at most N new queries in this run (0 = all); use with --resume")
    a = ap.parse_args()
    if a.command == "retrieve" and not (a.queries and a.out):
        sys.exit("retrieve needs --queries and --out")
    (index if a.command == "index" else retrieve)(a)
