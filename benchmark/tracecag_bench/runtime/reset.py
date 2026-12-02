from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)


def _env_true(name: str) -> bool:
    value = os.getenv(name, "")
    return value.lower() in {"1", "true", "yes", "on"}


def reset_runtime_state(*, provider_state: bool = False) -> dict[str, int]:
    import api.services.trace_cag.cache_utils as cache
    import api.services.trace_cag.invalidation as invalidation
    import api.services.trace_cag.kg_utils as kg
    import api.services.trace_cag.provider_state as pstate
    import api.services.trace_cag.retrieval_ranker as ranker

    counts = {
        "response_cache": len(cache._MEM_RESPONSE_CACHE),
        "graph_buckets": len(cache._MEM_GRAPH_BUCKETS),
        "bucket_versions": len(cache._MEM_BUCKET_VERSIONS),
        "kg_query_cache": len(kg._KG_QUERY_CACHE),
        "dependency_tokens": len(invalidation._MEM_DEPENDENCY_TOKENS),
        "redis_keys": _flush_benchmark_redis(),
    }
    # Tokens are first-write-wins per key, so one left over from the previous
    # cluster pins `learner:anonymous:profile` to that cluster's profile hash and
    # every later cluster with another level is vetoed as snapshot_changed_before_serve.
    invalidation.clear_reverse_index()
    cache._MEM_RESPONSE_CACHE.clear()
    cache._MEM_GRAPH_BUCKETS.clear()
    cache._MEM_BUCKET_VERSIONS.clear()
    kg._KG_QUERY_CACHE.clear()
    ranker._RANKER_INSTANCE = None
    if provider_state:
        pstate._PROVIDER_NEXT_REQUEST_AT.clear()
        pstate._PROVIDER_LAST_WAIT_LOG_AT.clear()
        pstate._PROVIDER_DISABLED_UNTIL.clear()
    return counts


def _flush_benchmark_redis() -> int:
    """Flush the benchmark Redis DB so cache state cannot leak across
    runs/modes/clusters and contaminate cache-hit and safety metrics.

    Guarded: never touches DB 0 (production default)."""
    if _env_true("BENCHMARK_REDIS_DISABLED"):
        return 0

    db = int(os.getenv("REDIS_DB", "0") or 0)
    if db == 0:
        return 0
    try:
        import redis as redis_sync

        client = redis_sync.Redis(
            host=os.getenv("REDIS_HOST", "localhost"),
            port=int(os.getenv("REDIS_PORT", "6379") or 6379),
            password=os.getenv("REDIS_PASSWORD") or None,
            db=db,
            socket_connect_timeout=0.5,
            socket_timeout=0.5,
        )
        count = int(client.dbsize())
        client.flushdb()
        client.close()
        return count
    except Exception as exc:
        logger.warning("[reset_runtime_state] Redis flush skipped: %s", exc)
        return -1
