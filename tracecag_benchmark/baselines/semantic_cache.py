"""Backward-compatible import; this is lexical, not embedding semantic cache."""
from .lexical_overlap_cache import (  # noqa: F401
    THRESHOLD,
    run_lexical_overlap_cache as run_semantic_cache,
    token_overlap as _token_overlap,
)
