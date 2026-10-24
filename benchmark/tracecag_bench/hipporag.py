"""HippoRAG retrieval, implemented rather than approximated.

The mode previously called `hipporag_proxy` had none of HippoRAG's parts: it
ran two rounds of damped propagation over a lexical-similarity adjacency built
from the 20 passages a question was handed. Beating it said nothing about
HippoRAG, so no claim about HippoRAG could rest on it.

This follows Gutierrez et al., "HippoRAG: Neurobiologically Inspired Long-Term
Memory for Large Language Models" (NeurIPS 2024), with the passage nodes that
HippoRAG 2 adds to the propagation graph:

  offline   passage -> OpenIE triples -> phrase nodes + phrase-passage edges
            phrase ~ phrase synonymy edges above a cosine threshold
  online    query -> NER -> link entities to phrase nodes -> Personalized
            PageRank -> aggregate node mass onto passages -> rank

OpenIE batches several passages per request and rotates Groq keys on 429.
Local Ollama was tried first and abandoned: measured 113s for a 52-token
prompt, which is 197 hours for this corpus. The index is resumable, so a
build that dies partway is restarted, not repeated.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
import re
import time
from pathlib import Path
from pathlib import Path as pathlib_Path

import httpx

from .corpus import Passage, build_corpus, corpus_version

logger = logging.getLogger(__name__)

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = os.getenv("TRACECAG_OPENIE_MODEL", "qwen/qwen3.8-27b")

# Passages per OpenIE request. Requests, not tokens, are the scarce Groq
# resource: the limits measured are 8,000 tokens/minute (refilling in ~10s)
# against ~1,000 requests/day per key. One passage per call would spend 6,287
# of the day's ~7,500 requests on the index alone; batching five spends 1,258
# for the same token count.
OPENIE_BATCH = int(os.getenv("TRACECAG_OPENIE_BATCH", "5"))
SYNONYM_THRESHOLD = 0.82          # HippoRAG tunes this in [0.8, 0.9]
PPR_DAMPING = 0.5                 # paper's damping factor
PPR_MAX_ITER = 100

_OPENIE_PROMPT = """Extract factual triples from each passage.
Return ONLY a JSON object: {{"results": [{{"id": "<passage id>", "triples": [{{"subject": "...", "predicate": "...", "object": "..."}}]}}]}}
Use exact surface forms from the passage for subject and object. No pronouns.
Up to 10 triples per passage. Include every passage id given, even if empty.

{passages}

JSON:"""

_NER_PROMPT = """List the named entities in the question.
Return ONLY a JSON object: {{"entities": ["...", "..."]}}
Include people, places, organisations, works, and dates. Do not include the answer.

Question: {question}

JSON:"""


def _groq_keys() -> list[str]:
    keys: list[str] = []
    for name in ("GROQ_API_KEYS", "GROQ_KEYS", "GROQ_API_KEY"):
        raw = os.getenv(name, "")
        keys += [k.strip() for k in raw.split(",") if k.strip().startswith("gsk_")]
    if not keys:
        for env_file in (Path("../.env"), Path(".env"), Path("../../.env")):
            if not env_file.exists():
                continue
            for line in env_file.read_text().splitlines():
                m = re.match(r"^(GROQ_API_KEYS?|GROQ_KEYS)\s*=\s*(.+)$", line.strip())
                if m:
                    keys += [k.strip().strip("\"'") for k in m.group(2).split(",") if k.strip().startswith("gsk_")]
    out = list(dict.fromkeys(keys))
    if not out:
        raise RuntimeError("no Groq keys found for OpenIE")
    return out


def _chat(prompt: str, *, client: httpx.Client, keys: list[str], max_tokens: int = 1400) -> str:
    """One completion, rotating keys on 429.

    Rotation rather than sleeping: the per-minute token bucket is per key, so
    another key is usually ready immediately. Sleeping on the key that just
    429'd is what stalled a sequential 500-question run for 2h36m.
    """
    last = ""
    for attempt in range(len(keys) * 2):
        key = keys[attempt % len(keys)]
        resp = client.post(
            GROQ_URL,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={
                "model": GROQ_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "reasoning_effort": "none",
                "response_format": {"type": "json_object"},
            },
            timeout=120.0,
        )
        if resp.status_code == 200:
            return str(resp.json()["choices"][0]["message"]["content"] or "")
        last = f"{resp.status_code}: {resp.text[:160]}"
        if resp.status_code != 429:
            raise RuntimeError(last)
        time.sleep(1.0)
    raise RuntimeError(f"all keys rate-limited; last={last}")


def _parse_json_array(raw: str) -> list:
    """A JSON-mode reply may be an object or a bare array; accept either."""
    raw = raw.strip()
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\[.*\]", raw, re.S)
        if not m:
            return []
        try:
            value = json.loads(m.group(0))
        except json.JSONDecodeError:
            return []
    if isinstance(value, list):
        return value
    if isinstance(value, dict):
        for v in value.values():
            if isinstance(v, list):
                return v
    return []


def _norm_phrase(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", str(text).lower()).split())


# ── Offline index ─────────────────────────────────────────────────────────────

def build_triple_index(passages: list[Passage], out_path: str | Path, *, limit: int | None = None) -> Path:
    """OpenIE over the corpus, appended as jsonl so the build is resumable."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                try:
                    done.add(json.loads(line)["item_id"])
                except Exception:
                    continue
    todo = [p for p in passages if p.item_id not in done]
    if limit:
        todo = todo[:limit]
    keys = _groq_keys()
    batches = [todo[i:i + OPENIE_BATCH] for i in range(0, len(todo), OPENIE_BATCH)]
    logger.info("[hipporag] OpenIE: %d done, %d to go in %d requests across %d keys",
                len(done), len(todo), len(batches), len(keys))

    with httpx.Client() as client, out.open("a") as fh:
        for bi, batch in enumerate(batches, 1):
            # Short numeric ids inside the prompt: passage titles contain
            # punctuation the model would mangle, and a mangled id loses the
            # mapping back to the passage.
            blob = "\n\n".join(
                f'passage id="{i}" title="{p.title}"\n{p.text[:1500]}'
                for i, p in enumerate(batch)
            )
            by_index: dict[str, list[tuple[str, str, str]]] = {}
            error = ""
            try:
                raw = _chat(_OPENIE_PROMPT.format(passages=blob), client=client, keys=keys)
                parsed = json.loads(raw)
                for row in parsed.get("results") or []:
                    if not isinstance(row, dict):
                        continue
                    triples = [
                        (str(t.get("subject") or ""), str(t.get("predicate") or ""), str(t.get("object") or ""))
                        for t in row.get("triples") or [] if isinstance(t, dict)
                    ]
                    by_index[str(row.get("id"))] = [
                        (a, r, b) for a, r, b in triples if a.strip() and b.strip()
                    ]
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"

            for i, p in enumerate(batch):
                fh.write(json.dumps({"item_id": p.item_id,
                                     "triples": by_index.get(str(i), []),
                                     "error": error}, ensure_ascii=False) + "\n")
            fh.flush()
            if bi % 10 == 0 or bi == len(batches):
                covered = sum(1 for v in by_index.values() if v)
                print(f"HIPPO_OPENIE batch {bi}/{len(batches)} "
                      f"passages={len(done) + bi * OPENIE_BATCH} last_covered={covered}/{len(batch)}",
                      flush=True)
    return out


def load_triples(index_path: str | Path) -> dict[str, list[tuple[str, str, str]]]:
    out: dict[str, list[tuple[str, str, str]]] = {}
    for line in Path(index_path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        out[row["item_id"]] = [tuple(t) for t in row.get("triples") or []]
    return out


# ── Online retrieval ──────────────────────────────────────────────────────────

@dataclass
class _Graph:
    graph: object                      # networkx.Graph
    phrase_nodes: list[str]
    phrase_vectors: object             # np.ndarray, aligned with phrase_nodes
    passage_ids: set[str]


class HippoRAGRetriever:
    """Personalized PageRank over the phrase-passage graph."""

    def __init__(
        self,
        passages: list[Passage],
        index_path: str | Path,
        *,
        embedder=None,
        synonym_threshold: float = SYNONYM_THRESHOLD,
    ) -> None:
        import networkx as nx
        import numpy as np

        self.passages = passages
        self.version = corpus_version(passages)
        self._by_id = {p.item_id: p for p in passages}
        self._embedder = embedder or _default_embedder()

        triples = load_triples(index_path)
        covered = sum(1 for pid in triples if triples[pid])
        logger.info("[hipporag] triples for %d/%d passages", covered, len(passages))

        g = nx.Graph()
        for p in passages:
            g.add_node(("passage", p.item_id))
        phrase_set: set[str] = set()
        for pid, rows in triples.items():
            if pid not in self._by_id:
                continue
            for subj, _rel, obj in rows:
                for phrase in (_norm_phrase(subj), _norm_phrase(obj)):
                    if not phrase:
                        continue
                    phrase_set.add(phrase)
                    g.add_edge(("phrase", phrase), ("passage", pid), weight=1.0)
                s, o = _norm_phrase(subj), _norm_phrase(obj)
                if s and o and s != o:
                    # Relation edge: the bridge a multi-hop question has to cross.
                    w = g.get_edge_data(("phrase", s), ("phrase", o), {}).get("weight", 0.0)
                    g.add_edge(("phrase", s), ("phrase", o), weight=w + 1.0)

        self.phrase_nodes = sorted(phrase_set)
        self.phrase_vectors = (
            self._embedder.encode(self.phrase_nodes, batch_size=256, convert_to_numpy=True,
                                  normalize_embeddings=True, show_progress_bar=False)
            if self.phrase_nodes else np.zeros((0, 384), dtype="float32")
        )
        self._add_synonym_edges(g, synonym_threshold)
        self.graph = g
        self.passage_ids = {p.item_id for p in passages}
        logger.info("[hipporag] graph: %d nodes, %d edges, %d phrases",
                    g.number_of_nodes(), g.number_of_edges(), len(self.phrase_nodes))

    def _add_synonym_edges(self, g, threshold: float) -> None:
        """Synonymy edges let a query phrase reach a differently-worded node."""
        import numpy as np

        if len(self.phrase_nodes) < 2:
            return
        v = self.phrase_vectors
        added = 0
        step = 512
        for start in range(0, len(v), step):
            block = v[start:start + step] @ v.T                 # cosine, vectors are normalized
            for i, row in enumerate(block):
                gi = start + i
                row[gi] = -1.0
                for j in np.where(row >= threshold)[0]:
                    if int(j) > gi:
                        g.add_edge(("phrase", self.phrase_nodes[gi]),
                                   ("phrase", self.phrase_nodes[int(j)]),
                                   weight=float(row[int(j)]))
                        added += 1
        logger.info("[hipporag] %d synonym edges at threshold %.2f", added, threshold)

    def query_entities(self, question: str, *, client: httpx.Client | None = None) -> list[str]:
        own = client is None
        client = client or httpx.Client()
        try:
            raw = _chat(_NER_PROMPT.format(question=question), client=client,
                        keys=_groq_keys(), max_tokens=200)
            ents = [_norm_phrase(e) for e in _parse_json_array(raw) if isinstance(e, str)]
            return [e for e in ents if e]
        except Exception as exc:
            logger.warning("[hipporag] query NER failed (%s); falling back to capitalised spans", exc)
            return [_norm_phrase(m) for m in re.findall(r"\b[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)*", question)]
        finally:
            if own:
                client.close()

    def _seed_nodes(self, entities: list[str]) -> dict:
        """Link each query entity to its nearest phrase node (the paper's step)."""
        import numpy as np

        if not entities or not len(self.phrase_vectors):
            return {}
        qv = self._embedder.encode(entities, convert_to_numpy=True, normalize_embeddings=True,
                                   show_progress_bar=False)
        seeds: dict = {}
        for row in qv:
            sims = self.phrase_vectors @ row
            best = int(np.argmax(sims))
            node = ("phrase", self.phrase_nodes[best])
            if self.graph.has_node(node):
                seeds[node] = seeds.get(node, 0.0) + float(max(sims[best], 0.0))
        return seeds

    def search(self, query: str, k: int = 5, *, client: httpx.Client | None = None) -> list[tuple[Passage, float]]:
        import networkx as nx

        seeds = self._seed_nodes(self.query_entities(query, client=client))
        if not seeds:
            return []
        total = sum(seeds.values()) or 1.0
        personalization = {n: w / total for n, w in seeds.items()}
        ranks = nx.pagerank(self.graph, alpha=PPR_DAMPING, personalization=personalization,
                            max_iter=PPR_MAX_ITER, weight="weight")
        scored = [(pid, ranks.get(("passage", pid), 0.0)) for pid in self.passage_ids]
        scored.sort(key=lambda kv: kv[1], reverse=True)
        return [(self._by_id[pid], score) for pid, score in scored[:k] if score > 0.0]


def _default_embedder():
    from sentence_transformers import SentenceTransformer

    device = "cpu"
    try:
        import torch

        if torch.backends.mps.is_available():
            device = "mps"
    except Exception:
        pass
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)


if __name__ == "__main__":
    import sys

    import os

    # `model-development/datasets/` shadows HuggingFace `datasets`, which
    # sentence_transformers imports. Every relative import in this module has
    # already resolved by the time __main__ runs, so dropping the entries that
    # carry the shadowing directory is safe and keeps the dense encoder working.
    _shadow = {"", os.getcwd(), str(pathlib_Path(__file__).resolve().parent)}
    sys.path[:] = [entry for entry in sys.path if entry not in _shadow]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    data = "datasets/benchmarks/musique/validation.jsonl"
    index = Path(".cache/hipporag/triples.jsonl")
    passages = build_corpus(data)

    if "--build" in sys.argv:
        n = None
        if "--limit" in sys.argv:
            n = int(sys.argv[sys.argv.index("--limit") + 1])
        build_triple_index(passages, index, limit=n)
        print("HIPPO_BUILD_DONE", flush=True)
        raise SystemExit

    # Smoke: a tiny index is enough to prove the graph and PPR wire up.
    if not index.exists():
        build_triple_index(passages, index, limit=40)
    triples = load_triples(index)
    known = [p for p in passages if p.item_id in triples]
    r = HippoRAGRetriever(known, index)
    assert r.graph.number_of_nodes() > len(known), "no phrase nodes -> OpenIE produced nothing"

    q = "Who is the spouse of the Green performer?"
    ents = r.query_entities(q)
    print(f"query entities: {ents}")
    hits = r.search(q, k=3)
    for p, s in hits:
        print(f"  {s:.5f}  {p.title}")
    assert ents, "query NER returned nothing"
    assert hits, "PPR returned no passages"
    assert len({p.item_id for p, _ in hits}) == len(hits), "duplicate passages"
    print("self-check ok")
