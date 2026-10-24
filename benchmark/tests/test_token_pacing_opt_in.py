"""Token pacing sleeps inside every Groq caller, so production must not get it unasked.

It was on by default (6,000 input tokens/min/key) from commit 7209c063, which put
a wait in the chat path for the sake of the benchmark. The benchmark now opts in.
"""
import os
import sys
from pathlib import Path

AI_SERVICE = Path(__file__).resolve().parents[3]
for path in (AI_SERVICE, AI_SERVICE / "model-development" / "benchmark"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from api.services.trace_cag import llm_client  # noqa: E402
from tracecag_bench.config import BenchmarkConfig  # noqa: E402


def test_pacing_is_off_unless_asked(monkeypatch):
    monkeypatch.delenv("TRACECAG_GROQ_TPM", raising=False)
    assert llm_client._provider_tpm("groq") == 0
    assert llm_client._token_window_wait("prod-key", "groq", 10**6) == 0.0


def test_the_benchmark_turns_it_on(monkeypatch):
    monkeypatch.setattr(os, "environ", dict(os.environ))  # apply_environment writes many keys
    os.environ.pop("TRACECAG_GROQ_TPM", None)
    BenchmarkConfig.from_env(
        provider="groq", model="m", seed=42, cache_repeats=1, generation_policy="auto",
        evidence_mode="corpus", require_primary_provider=False, allow_fallback=False, allow_degraded_kg=False,
    ).apply_environment()
    assert llm_client._provider_tpm("groq") == 6000
