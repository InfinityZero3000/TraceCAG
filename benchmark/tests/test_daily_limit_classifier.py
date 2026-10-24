"""A per-minute 429 must not switch the provider off for five minutes.

Measured 2026-10-15 on qwen/qwen3.8-27b: the per-minute (OTPM) 429 below ends with an upgrade link containing
"billing", the classifier took it for a daily limit, `_disable_provider` fired, and the fair run lost 74 of 200
answers on one arm to "Skipping disabled provider=groq" (138 such lines in the log).
"""
import sys
from pathlib import Path

AI_SERVICE = Path(__file__).resolve().parents[3]
if str(AI_SERVICE) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE))

from api.services.trace_cag.llm_client import _is_daily_limit  # noqa: E402

# Captured from the API (organisation id removed).
PER_MINUTE = (
    '{"error":{"message":"Rate limit reached for model `qwen/qwen3.8-27b` in organization `org_x` service tier '
    '`on_demand` on output tokens per minute (OTPM): Limit 1000, Used 958, Requested 320. Please try again in 16.68s. '
    'Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing",'
    '"type":"tokens","code":"rate_limit_exceeded"}}'
)
# Same wording with the limit swapped for the daily one the markers were written for (not captured verbatim).
PER_DAY = PER_MINUTE.replace("output tokens per minute (OTPM): Limit 1000, Used 958", "tokens per day (TPD): Limit 200000, Used 199800")


def test_a_per_minute_limit_is_retried_not_disabled():
    assert not _is_daily_limit(PER_MINUTE)


def test_a_daily_limit_still_disables_the_provider():
    assert _is_daily_limit(PER_DAY)
    assert _is_daily_limit('{"error":{"status":"RESOURCE_EXHAUSTED","message":"quota exceeded"}}')
    assert _is_daily_limit('{"error":{"message":"You exceeded your current quota, please check your plan and billing details."}}')
