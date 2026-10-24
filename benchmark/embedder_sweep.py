"""Which dense embedder should the shared retriever use?

HippoRAG 2 (ICML 2025) moved MuSiQue F1 from 31.3 to 45.7 by changing ONLY the
embedder (Contriever -> NV-Embed-v2), same reader, same protocol. Our dense arm
is all-MiniLM-L6-v2 (22M params) and our recall@5 on HippoRAG's question set is
0.556 against NV-Embed-v2's 0.697. NV-Embed-v2 (7B) does not fit this machine's
MPS budget, so this measures the embedders that do.

Gold is matched at PASSAGE level (title + text), not by title: an article has
several distinct paragraphs, and title matching counts the wrong one as a hit.

Each model gets its own query/passage prefixes -- e5 and Qwen3-Embedding are
trained with them, and encoding without them would understate them, which is
the kind of unfair comparison this benchmark is meant to remove.

Costs no provider quota.

    python benchmark/embedder_sweep.py --n 200 --models minilm bge-large e5-large
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_DEV = HERE.parent
sys.path = [p for p in sys.path if p not in {str(HERE), ""} and not p.endswith("tracecag_bench")]
for candidate in (str(MODEL_DEV), str(MODEL_DEV.parent)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from benchmark.tracecag_bench.corpus import build_corpus  # noqa: E402

DATA = MODEL_DEV / "datasets" / "benchmarks" / "musique_hipporag"

# name -> (hf id, query prefix, passage prefix, extra kwargs)
MODELS = {
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "", "", {}),
    "bge-base": ("BAAI/bge-base-en-v1.5", "Represent this sentence for searching relevant passages: ", "", {}),
    "bge-large": ("BAAI/bge-large-en-v1.5", "Represent this sentence for searching relevant passages: ", "", {}),
    "e5-large": ("intfloat/e5-large-v2", "query: ", "passage: ", {}),
    "qwen3-0.6b": (
        "Qwen/Qwen3-Embedding-0.6B",
        "Instruct: Given a multi-hop question, retrieve Wikipedia passages that help answer it\nQuery: ",
        "",
        {},
    ),
}


def gold_ids(question: dict, key: dict) -> set[str]:
    return {
        key[(p["title"].strip(), " ".join(p["paragraph_text"].split()))]
        for p in question["paragraphs"]
        if p.get("is_supporting")
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42, help="matches load_public_qa's shuffle")
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import numpy as np
    from sentence_transformers import SentenceTransformer

    passages = build_corpus(DATA / "validation.jsonl")
    key = {(p.title, p.text): p.item_id for p in passages}
    raw = json.loads((DATA / "raw_musique.json").read_text())
    order = list(range(len(raw)))
    random.Random(args.seed).shuffle(order)
    sample = [raw[i] for i in order[: args.n]]
    print(f"corpus {len(passages)} đoạn | {len(sample)} câu (seed {args.seed})", flush=True)

    results = {}
    for name in args.models:
        hf_id, qp, pp, kw = MODELS[name]
        t0 = time.time()
        try:
            model = SentenceTransformer(hf_id, device="mps", trust_remote_code=True, **kw)
        except Exception as exc:  # a model that will not load is reported, not hidden
            print(f"{name:12s} KHÔNG NẠP ĐƯỢC: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
            continue
        cache = MODEL_DEV / ".cache" / "bench_embed" / f"hippo_{hf_id.replace('/', '_')}.npy"
        if cache.exists():
            emb = np.load(cache)
        else:
            emb = model.encode(
                [f"{pp}{p.title}. {p.text}" for p in passages],
                batch_size=16, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False,
            )
            np.save(cache, emb)
        index_s = time.time() - t0
        by = defaultdict(lambda: [0, 0, 0, 0])
        tot = hit = full = 0
        for q in sample:
            g = gold_ids(q, key)
            v = model.encode([f"{qp}{q['question']}"], convert_to_numpy=True,
                             normalize_embeddings=True, show_progress_bar=False)[0]
            top = {passages[int(i)].item_id for i in np.argsort(-(emb @ v))[:5]}
            h = re.match(r"(\d)hop", q["id"]).group(1)
            b = by[h]
            b[0] += len(g); b[1] += len(g & top); b[2] += g <= top; b[3] += 1
            tot += len(g); hit += len(g & top); full += g <= top
        r5 = hit / tot
        hops = {h: round(by[h][1] / by[h][0], 3) for h in sorted(by)}
        results[name] = {"hf_id": hf_id, "recall@5": round(r5, 4), "allsup@5": round(full / len(sample), 4),
                         "recall@5_by_hop": hops, "index_seconds": round(index_s, 1)}
        print(f"{name:12s} Recall@5={r5:.3f}  allsup@5={full/len(sample):.3f}  theo hop={hops}  "
              f"(index {index_s:.0f}s)", flush=True)
        del model

    print("\nđối chiếu (HippoRAG 2, cùng 1000 câu): NV-Embed-v2 0.697 · HippoRAG 2 0.747")
    if args.out:
        Path(args.out).write_text(json.dumps({"n": len(sample), "seed": args.seed, "results": results}, indent=2))


if __name__ == "__main__":
    main()
