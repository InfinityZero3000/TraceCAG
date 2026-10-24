"""Corpus-level retrieval for the public-QA protocol.

Replaces `evidence_mode="candidate_pool"`, which handed each question its own
20 gold+distractor passages. Measured on 500 MuSiQue questions, the answer was
present in that pool 100% of the time, so retrieval was not being tested at
all and every mode differed only in how it reordered a pool that always
contained the answer. Pooling all passages into one corpus restores the task
the benchmark is supposed to measure.

Fusion is Reciprocal Rank Fusion with the published k=60. RRF is used rather
than a weighted blend on purpose: the previous ranker scored candidates with a
`max()` over eight hand-tuned linear combinations of the same five lexical
features, which is a tuning artifact, not a retrieval function. RRF has one
constant and needs no per-dataset fitting.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

RRF_K = 60
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_DEPTH = 50


@dataclass(frozen=True)
class Passage:
    item_id: str
    title: str
    text: str


def build_corpus(dataset_path: str | Path) -> list[Passage]:
    """Every distinct passage across the dataset, keyed by (title, text).

    MuSiQue repeats passages across questions, so a question's own gold
    passages are indistinguishable from another question's distractors once
    pooled -- which is the point.

    Keyed by title alone, this kept one text per title and threw the rest away.
    MuSiQue draws distractors from the SAME articles as the gold passages, so a
    title commonly has several distinct paragraphs ('FC Barcelona' has 11 in
    HippoRAG's corpus). Measured on HippoRAG 2's 1,000 questions: title keying
    kept 9,838 of 11,655 passages, deleted 23.9% of gold passages, and left
    46.8% of questions missing at least one -- unanswerable by any retriever.
    Keyed by (title, text) the result is HippoRAG's published corpus exactly.
    """
    seen: dict[tuple[str, str], None] = {}
    for line in Path(dataset_path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for doc in (row.get("metadata") or {}).get("context_docs") or []:
            title = str(doc.get("title") or "").strip()
            text = " ".join(str(doc.get("text") or "").split())
            if title and text:
                seen.setdefault((title, text), None)
    pairs = sorted(seen)
    per_title: dict[str, int] = {}
    for title, _ in pairs:
        per_title[title] = per_title.get(title, 0) + 1
    passages, nth = [], {}
    for title, text in pairs:
        # The bare title for a title that occurs once, so title-level gold
        # matching keeps working there; a suffix only where it would collide.
        k = nth[title] = nth.get(title, 0) + 1
        item_id = title.lower() if per_title[title] == 1 else f"{title.lower()} #{k}"
        passages.append(Passage(item_id=item_id, title=title, text=text))
    return passages


def corpus_version(passages: list[Passage]) -> str:
    """Content hash, so a cache or a hop signature cannot outlive its corpus."""
    digest = hashlib.sha256()
    for p in passages:
        digest.update(p.item_id.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(p.text.encode("utf-8"))
        digest.update(b"\x00")
    return f"musique-corpus-{len(passages)}-{digest.hexdigest()[:16]}"


def _tokenize(text: str) -> list[str]:
    return [t for t in "".join(c.lower() if c.isalnum() else " " for c in text).split() if t]


def embeddings_agree(a, b, tol: float = 0.999) -> bool:
    """Row-wise cosine of two L2-normalised encodings of the same texts."""
    import numpy as np

    return bool(np.all((np.asarray(a) * np.asarray(b)).sum(axis=1) >= tol))


class HybridRetriever:
    """BM25 + dense embeddings fused by RRF.

    Both arms are local: rank_bm25 in process and all-MiniLM-L6-v2 on MPS, so
    building the index costs no provider quota. Embeddings are cached per
    corpus version, keyed by content, so a changed corpus cannot silently reuse
    a stale index.
    """

    def __init__(
        self,
        passages: list[Passage],
        *,
        cache_dir: str | Path | None = None,
        model_name: str = DEFAULT_MODEL,
        dense: bool = True,
        rerank: bool | None = None,
    ) -> None:
        if not passages:
            raise ValueError("HybridRetriever needs a non-empty corpus")
        self.passages = passages
        self.version = corpus_version(passages)
        self._by_id = {p.item_id: p for p in passages}

        from rank_bm25 import BM25Okapi

        self._bm25 = BM25Okapi([_tokenize(f"{p.title} {p.text}") for p in passages])
        self._dense = None
        self._embeddings = None
        if dense:
            self._init_dense(model_name, Path(cache_dir) if cache_dir else None)
        # Measured on 200 MuSiQue questions: fusing then cross-encoding the top
        # 50 lifts all-support@5 from 0.175 to 0.260. That metric is the ceiling
        # on reader F1 -- it is how often the whole support chain is visible at
        # all -- so this stage is on by default and the flag exists to ablate it.
        self._rerank = _env_flag("TRACECAG_RERANK", True) if rerank is None else rerank
        self._cross = None

    def _init_dense(self, model_name: str, cache_dir: Path | None) -> None:
        try:
            import numpy as np
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            logger.warning("[corpus] dense arm unavailable (%s); BM25 only", exc)
            return

        cache_file = None
        if cache_dir:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tag = model_name.replace("/", "_")
            cache_file = cache_dir / f"{self.version}.{tag}.npy"

        if cache_file and cache_file.exists():
            self._embeddings = np.load(cache_file)
            if self._embeddings.shape[0] != len(self.passages):
                logger.warning("[corpus] cached embeddings do not match corpus; re-encoding")
                self._embeddings = None

        device = os.getenv("TRACECAG_EMBED_DEVICE") or ("mps" if _mps() else "cpu")
        self._dense = SentenceTransformer(model_name, device=device)
        if self._embeddings is None:
            logger.info("[corpus] encoding %d passages on %s", len(self.passages), device)
            texts = [f"{p.title}. {p.text}" for p in self.passages]
            self._embeddings = self._dense.encode(
                texts, batch_size=64, convert_to_numpy=True, normalize_embeddings=True,
                show_progress_bar=False,
            )
            if device != "cpu":
                # Encoding a whole corpus on MPS once corrupted ~14% of a Contriever index (different rows each run,
                # cosine to the CPU result down to 0.12) while the same rows encoded alone were exact. A 256-row
                # CPU spot check costs seconds; a corrupted index silently lowers every number built on it.
                rows = np.random.default_rng(0).choice(len(texts), min(256, len(texts)), replace=False)
                cpu = SentenceTransformer(model_name, device="cpu")
                reference = cpu.encode([texts[i] for i in rows], convert_to_numpy=True, normalize_embeddings=True,
                                       show_progress_bar=False)
                if not embeddings_agree(self._embeddings[rows], reference):
                    logger.warning("[corpus] %s on %s disagrees with CPU; re-encoding the corpus on CPU", model_name, device)
                    self._embeddings = cpu.encode(texts, batch_size=64, convert_to_numpy=True,
                                                  normalize_embeddings=True, show_progress_bar=False)
            if cache_file:
                np.save(cache_file, self._embeddings)

    def _cross_encoder(self):
        if self._cross is None:
            from sentence_transformers import CrossEncoder

            device = os.getenv("TRACECAG_EMBED_DEVICE") or ("mps" if _mps() else "cpu")
            self._cross = CrossEncoder(RERANK_MODEL, device=device, max_length=384)
        return self._cross

    def search(self, query: str, k: int = 10, *, rerank: bool | None = None) -> list[tuple[Passage, float]]:
        """Top-k by RRF over the two arms, optionally cross-encoded.

        The returned score is the RRF score, or the cross-encoder logit when
        reranking is on -- in neither case a similarity, and not comparable
        across the two settings.
        """
        depth = max(k * 5, 50)
        ranks: dict[str, float] = {}

        bm_scores = self._bm25.get_scores(_tokenize(query))
        order = sorted(range(len(bm_scores)), key=lambda i: bm_scores[i], reverse=True)[:depth]
        for rank, idx in enumerate(order):
            ranks[self.passages[idx].item_id] = ranks.get(self.passages[idx].item_id, 0.0) + 1.0 / (RRF_K + rank + 1)

        if self._dense is not None and self._embeddings is not None:
            import numpy as np

            q = self._dense.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
            sims = self._embeddings @ q
            for rank, idx in enumerate(np.argsort(-sims)[:depth]):
                pid = self.passages[int(idx)].item_id
                ranks[pid] = ranks.get(pid, 0.0) + 1.0 / (RRF_K + rank + 1)

        fused = sorted(ranks.items(), key=lambda kv: kv[1], reverse=True)
        # Per call, so one built index can serve a rerank-on and a rerank-off
        # arm in the same run -- the comparison is then paired on the question
        # and on the reader, not spread across two runs.
        use_rerank = self._rerank if rerank is None else rerank
        if not use_rerank:
            return [(self._by_id[pid], score) for pid, score in fused[:k]]

        shortlist = [pid for pid, _ in fused[: max(RERANK_DEPTH, k)]]
        pairs = [[query, f"{self._by_id[p].title}. {self._by_id[p].text[:1200]}"] for p in shortlist]
        scores = self._cross_encoder().predict(pairs, batch_size=64, show_progress_bar=False)
        best = sorted(zip(scores, shortlist), key=lambda kv: kv[0], reverse=True)[:k]
        return [(self._by_id[pid], float(score)) for score, pid in best]

    @property
    def dense_enabled(self) -> bool:
        return self._dense is not None and self._embeddings is not None

    @property
    def rerank_enabled(self) -> bool:
        return bool(self._rerank)


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    return default if raw is None else raw.strip().lower() not in {"0", "false", "no", ""}


def _mps() -> bool:
    try:
        import torch

        return bool(torch.backends.mps.is_available())
    except Exception:
        return False


_CACHE: dict[str, HybridRetriever] = {}


def get_retriever(dataset_path: str | Path, **kwargs) -> HybridRetriever:
    """One retriever per dataset per process: the index build is the expensive part."""
    key = str(Path(dataset_path).resolve())
    if key not in _CACHE:
        _CACHE[key] = HybridRetriever(build_corpus(dataset_path), **kwargs)
    return _CACHE[key]


if __name__ == "__main__":
    import sys

    # Running this file directly puts its own directory on sys.path, and that
    # directory holds a `datasets/` package which shadows HuggingFace
    # `datasets` -- which sentence_transformers imports. Dropping sys.path[0]
    # keeps the dense arm working when the self-check is run as a script.
    if sys.path and sys.path[0].endswith("tracecag_bench"):
        sys.path.pop(0)

    path = sys.argv[1] if len(sys.argv) > 1 else "datasets/benchmarks/musique/validation.jsonl"
    passages = build_corpus(path)
    print(f"corpus: {len(passages)} passages, version={corpus_version(passages)}")

    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()][:100]

    def measure(retriever) -> tuple[float, float, int]:
        hits = total = full = answerable = 0
        for row in rows:
            gold = {t.strip().lower() for t in (row.get("metadata") or {}).get("supporting_titles") or []}
            if not gold:
                continue
            answerable += 1
            got = {p.item_id for p, _ in retriever.search(row["text"], k=10)}
            hits += len(gold & got)
            total += len(gold)
            full += int(gold <= got)
        assert total > 0, "no gold titles parsed -- check metadata.supporting_titles"
        # candidate_pool had all-support@k == 1.0 by construction. If that is
        # still true the corpus poses no retrieval problem at all.
        assert full < answerable, "all-support@10 is 1.0 -- retrieval is still trivial"
        return hits / total, full / answerable, answerable

    plain = HybridRetriever(passages, cache_dir=".cache/bench_embed", rerank=False)
    print(f"dense arm: {'on' if plain.dense_enabled else 'OFF (bm25 only)'}")
    r_recall, r_full, answerable = measure(plain)
    print(f"questions with gold titles: {answerable}/{len(rows)}")
    print(f"fused      recall@10={r_recall:.3f}  all-support@10={r_full:.3f}")

    ranked = HybridRetriever(passages, cache_dir=".cache/bench_embed", rerank=True)
    c_recall, c_full, _ = measure(ranked)
    print(f"fused+ce   recall@10={c_recall:.3f}  all-support@10={c_full:.3f}")

    out = ranked.search(rows[0]["text"], k=3)
    assert len(out) == 3 and all(isinstance(p, Passage) for p, _ in out)
    assert len({p.item_id for p, _ in out}) == 3, "duplicate passages after rerank"
    # The rerank stage exists only to raise the ceiling on reader F1. Measured
    # at +0.085 all-support@5 over 200 questions; if it ever ranks BELOW the
    # fusion it is reordering noise and costs 600ms/question for nothing.
    assert c_full >= r_full, f"rerank hurt all-support@10: {c_full:.3f} < {r_full:.3f}"
    print("self-check ok")
