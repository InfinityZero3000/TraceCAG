"""Embedding cache using all-MiniLM-L6-v2; never silently degrades to lexical."""
from typing import Dict

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def preflight_embedding_model():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "embedding_cache requires sentence-transformers and all-MiniLM-L6-v2; "
            "install the dependency/model before the scheduled run"
        ) from exc
    try:
        return SentenceTransformer(MODEL_NAME, local_files_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"embedding model {MODEL_NAME!r} is not available locally; pre-download it explicitly"
        ) from exc


def run_embedding_cache(req, cache: Dict, threshold: float = 0.80, model=None) -> Dict:
    model = model or preflight_embedding_model()
    keys = list(cache)
    if not keys:
        return _fallback("empty_cache")
    embeddings = model.encode([req.query, *keys], normalize_embeddings=True)
    scores = embeddings[1:] @ embeddings[0]
    index = int(scores.argmax())
    score = float(scores[index])
    if score < threshold:
        return _fallback("similarity_below_threshold")
    artifact = cache[keys[index]]["artifact"]
    return {"route": "L1_reuse", "accepted": True, "risk": 1.0-score,
            "latency_ms": 8.0, "latency_type": "simulated_route_cost",
            "pcc_reasons": [], "output": artifact.response_template}


def _fallback(reason):
    return {"route": "L2", "accepted": False, "risk": 1.0, "latency_ms": 2500.0,
            "latency_type": "simulated_route_cost", "pcc_reasons": [reason], "output": None}
