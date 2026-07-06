# TRACE-CAG Benchmark Summary - 2026-07-04

## Source Artifacts

Summarized logs, deleted after this file was verified:

- `model-development/reports/benchmarks/logs/tracecag-mini-live-20260704-114523.log`
- `model-development/reports/benchmarks/logs/tracecag-drift-postredis-20260704-122858.log`
- `model-development/reports/benchmarks/logs/tracecag-drift-postredis-clean-20260704-123121.log`
- `model-development/reports/benchmarks/logs/tracecag-full-live-20260704-123430.log`

Retained machine-readable reports:

- `model-development/reports/benchmarks/public-qa-hotpotqa-qwen_qwen3-32b.json`
- `model-development/reports/benchmarks/public-qa-2wikimultihopqa-qwen_qwen3-32b.json`
- `model-development/reports/benchmarks/public-qa-musique-qwen_qwen3-32b.json`
- `model-development/reports/benchmarks/public-qa-query_clusters-qwen_qwen3-32b.json`
- `model-development/reports/benchmarks/drift-safety-test-qwen_qwen3-32b.json`

## Full Benchmark Result

Run: `tracecag-full-live-20260704-123430.log`

All protocols passed validation.

| Protocol | Dataset | Validation |
|---|---|---|
| public_qa | hotpotqa | PASS |
| public_qa | 2wikimultihopqa | PASS |
| public_qa | musique | PASS |
| public_qa | query_clusters | PASS |
| drift_safety | trace_driftbench | PASS |

Final full-run log counters:

| Counter | Value |
|---|---:|
| TraceCAG started | 623 |
| TraceCAG completed | 623 |
| HTTP 200 | 677 |
| HTTP 429 | 0 |
| HTTP 5xx | 0 |
| Redis reconnect/auth/timeout/flush-skip | 0 |
| L0 hits | 207 |
| L1 hits | 20 |
| Cache misses | 256 |
| Skip cache write | 27 |
| 1-candidate retrievals | 172 |
| 10-candidate retrievals | 160 |
| 20-candidate retrievals | 84 |
| `safe=False` cache decisions | 20 |
| `safe=True` cache decisions | 187 |
| LLM throttle waits | 2029 |

## Public QA Metrics

| Dataset | Mode | EM | F1 | R@5 | Hit | Warm Hit | Mean Latency ms | P50 ms | Cold ms | Warm ms | Route ms | Errors |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hotpotqa | cag_vanilla | 60.0% | 68.3% | 72.5% | 50.0% | 100.0% | 9267.6 | 4.0 | 18532.0 | 3.3 | 0.628 | 0 |
| hotpotqa | hipporag_proxy | 55.0% | 66.6% | 85.0% | 0.0% | 0.0% | 18985.3 | 20492.0 | 18987.0 | 18983.5 | 0.002 | 0 |
| hotpotqa | tracecag_rapid | 55.0% | 63.3% | 77.5% | 50.0% | 100.0% | 9484.1 | 4.0 | 18964.8 | 3.4 | 0.580 | 0 |
| 2wikimultihopqa | cag_vanilla | 55.0% | 57.5% | 81.2% | 50.0% | 100.0% | 8979.1 | 4.0 | 17954.9 | 3.4 | 0.538 | 0 |
| 2wikimultihopqa | hipporag_proxy | 65.0% | 67.5% | 95.0% | 0.0% | 0.0% | 17950.0 | 20470.0 | 17950.2 | 17950.0 | 0.001 | 0 |
| 2wikimultihopqa | tracecag_rapid | 55.0% | 57.5% | 90.0% | 50.0% | 100.0% | 8986.9 | 5.0 | 17970.3 | 3.6 | 0.534 | 0 |
| musique | cag_vanilla | 35.0% | 46.2% | 65.0% | 47.5% | 95.0% | 10784.2 | 20135.0 | 20541.2 | 1027.2 | 0.584 | 0 |
| musique | hipporag_proxy | 25.0% | 42.6% | 70.0% | 0.0% | 0.0% | 20539.5 | 20494.0 | 20516.6 | 20562.4 | 0.001 | 0 |
| musique | tracecag_rapid | 20.0% | 34.8% | 72.5% | 42.5% | 85.0% | 11790.4 | 20449.0 | 20509.4 | 3071.3 | 0.547 | 0 |
| query_clusters | cag_vanilla | 15.0% | 29.3% | 0.0% | 37.5% | 75.0% | 9994.1 | 10238.0 | 15876.3 | 4111.9 | 0.598 | 0 |
| query_clusters | hipporag_proxy | 15.0% | 29.3% | 0.0% | 0.0% | 0.0% | 15906.3 | 20466.0 | 15890.8 | 15921.9 | 0.001 | 0 |
| query_clusters | tracecag_rapid | 15.0% | 29.3% | 0.0% | 40.0% | 80.0% | 9497.8 | 10233.0 | 15907.0 | 3088.6 | 1.837 | 0 |

## Drift Safety

Report: `drift-safety-test-qwen_qwen3-32b.json`

| Metric | Value |
|---|---:|
| Safe reuse precision | 100.0% |
| Admissible recall | 100.0% |
| Unsafe acceptance rate | 0.0% |
| Patch recall | 100.0% |
| Route accuracy | 100.0% |
| Fallback rate | 50.8% |
| Uncertain count | 1 |
| Mean latency | 5245.9 ms |
| P50 latency | 10189.0 ms |
| P95 latency | 10239.0 ms |
| Routing overhead mean | 0.998 ms |
| Routing overhead p95 | 1.747 ms |
| Errors | 0 |

## Before/After Redis Check

Mini baseline before the Redis benchmark isolation fix had local Redis noise:

| Counter | Mini baseline |
|---|---:|
| Redis reconnect attempt | 1555 |
| Redis unavailable | 263 |
| Redis auth failures | 1341 |
| Redis localhost timeouts | 242 |
| Redis flush skipped | 32 |

After the fix, the clean drift slice and full benchmark had no Redis reconnect/auth/timeout/flush-skip events.

| Run | Redis reconnect/auth/timeout/flush-skip | HTTP 429 | HTTP 5xx |
|---|---:|---:|---:|
| postredis clean drift | 0 | 0 | 0 |
| full benchmark | 0 | 0 | 0 |

## Findings

1. Redis was the real infrastructure bottleneck in the baseline mini run. The full run confirms it is fixed: no Redis reconnect, auth failure, localhost timeout, or flush-skip remained.
2. The remaining runtime bottleneck is live LLM throughput. The full run logged 2029 throttle waits and cold paths were mostly 10-20 seconds.
3. `hipporag_proxy` is expectedly slow because it does not reuse cache. It was about 17.9-20.5 seconds mean latency on public QA datasets.
4. `query_clusters` is the weakest benchmark protocol. It had R@5 = 0.0 across all modes and many singleton retrieval pools; the full log had 172 `1 candidates` retrievals overall.
5. MuSiQue and query_clusters lose warm-cache coverage because low-quality answers are not cached. Full run logged 27 `Skip cache write` events.
6. Drift safety behaved correctly: unsafe acceptance was 0.0%, and logs showed `safe=False` candidates falling back to full generation instead of unsafe reuse.

## Next Minimal Fixes

1. Fix `query_clusters` evidence/candidate construction first. Ranking cannot help when the pool is only one candidate and R@5 is 0.0.
2. For runtime, reduce live LLM calls in benchmark runs or use a provider/model quota with higher throughput. Local retrieval/routing overhead is already sub-millisecond to low-millisecond.
3. For cache hit rate, inspect the low-quality answers that trigger `Skip cache write`; do not loosen the quality gate until the bad answers are understood.
