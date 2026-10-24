# TRACE-CAG Benchmark

This package evaluates the production `api.services.trace_cag.TraceCAGPipeline`.
It does not contain a second TRACE-CAG routing implementation.

Algorithms, current configuration, measurement rules and what has been tried and
dropped: **`model-development/docs/TRACE_CAG.md`**. This file only covers how to run.

## Standard Run

Start the local Redis service once:

```bash
MONGO_EXPRESS_PASSWORD=unused docker compose up -d redis
```

Ad-hoc commands read defaults from `model-development/.env`. Pin the model on
the command line when the run must match the daily protocol:

```bash
venv/bin/python model-development/benchmark/benchmark.py all \
  --provider groq --model qwen/qwen3.8-27b
```

CLI options still override `.env`, for example:

```bash
venv/bin/python model-development/benchmark/benchmark.py all --n 10
```

## Manual daily schedule

`daily_benchmark_manifest.json` is the source of truth for the seven-day
sequence. Public-QA days 1-4 run an `n=5` preflight before the full sample;
DriftBench days 5-6 run their manifest-defined scope directly. Only a passed
validation unlocks the next day:

```bash
venv/bin/python model-development/benchmark/run_daily_benchmark.py --day 1
venv/bin/python model-development/benchmark/run_daily_benchmark.py --day 1 --resume
venv/bin/python model-development/benchmark/run_daily_benchmark.py --day 2 \
  --report-json model-development/reports/benchmarks/daily/day-02/raw/2wiki.json
```

Use `--dry-run` to inspect the exact commands without calling the provider.
Each day writes raw reports, preflight/full logs, a summary, SHA-256 checksum,
and atomic status JSON under `model-development/reports/benchmarks/daily`.
Days 5–7 run the canonical DriftBench test split through the production
pipeline: full TRACE-CAG, supported controller baselines/ablations, then JSON
and LaTeX aggregation. Legacy lexical,
state-semantic, version-aware, graph-scope and SCAR-only methods are omitted
because production has no equivalent controller mode. Simulated routing costs
and threshold sweeps are not mixed with measured production results.

The migrated v2-240 dataset remains available for exploratory runs, but is not
part of the daily gate: its generated placeholder answers have
`reviewer_status=pending` and currently fail the production cache-write quality
gate.

## Public QA

Corpus retrieval on HippoRAG 2's exact MuSiQue questions and corpus — the
setting every reported number must use:

```bash
PYTHONPATH=$PWD venv/bin/python -m benchmark.tracecag_bench.cli public-qa \
  --dataset musique_hipporag --n 200 --seed 42 --cache-repeats 1 \
  --evidence-mode corpus --profile fair_compare
```

Run it from `model-development/` with `PYTHONPATH` pointing at `ai-service/`.

Kuzu-only retrieval:

```bash
venv/bin/python model-development/benchmark/benchmark.py public-qa \
  --dataset hotpotqa --n 20 --evidence-mode kg_only
```

## Drift Safety

```bash
venv/bin/python model-development/benchmark/benchmark.py drift-safety \
  --split test --mode tracecag
```

Five-cluster production smoke:

```bash
venv/bin/python model-development/benchmark/benchmark.py drift-safety \
  --mode tracecag_full --n-clusters 5 --report-json model-development/reports/benchmarks/drift-production-smoke.json
```

The calibration split is separate from test:

```bash
venv/bin/python model-development/benchmark/benchmark.py drift-safety --split calibration
```

## Model

The daily manifest pins Groq `qwen/qwen3.8-27b`; ad-hoc commands use
`GROQ_MODEL` from `model-development/.env` unless `--model` is supplied.
Reports record observed provider/model values and fail validation when a cold
request unexpectedly uses a fallback or bypass. Use
`--allow-degraded-provider` only for offline smoke tests.

## Evidence Protocols

- `corpus` (default): retrieve from the pooled corpus of every question's
  passages, keyed by (title, text). This is the only mode that tests retrieval.
- `candidate_pool`: rank each question's own 20 dataset-provided documents. They
  always include the gold passages (all-support@10 = 1.000), so this measures
  ranking, not retrieval — never report it as a QA result.
- `kg_only`: do not inject candidates; use the configured Kuzu KG and fail
  preflight by default when it is unavailable.

The two evidence modes are reported separately and must not be averaged together.
The CLI serializes benchmark processes with `/tmp/tracecag-benchmark.lock`
because KuzuDB must not be opened by concurrent benchmark writers.

## Historical Results

Existing reports are retained. Historical public-QA retrieval values computed by
the old monolithic runner are not directly comparable because they were inferred
from answer EM/F1 rather than ranked retrieval traces.

## Chạy test (quy ước dễ vấp)

```bash
# tracecag_benchmark PHẢI chạy từ ai-service/, không phải từ model-development/
cd ai-service && PYTHONPATH=$PWD venv/bin/python -m pytest model-development/tracecag_benchmark/tests/ -q

# tracecag_bench chạy tại chỗ
cd model-development/benchmark && ../../venv/bin/python -m pytest tests/ -q
```

`tracecag_benchmark/tracecag/scar_l1.py` import `api.services.trace_cag.l1_state_cache`
ở top-level, nên cây này không còn import độc lập được. Chạy sai thư mục sẽ ra
`ModuleNotFoundError: No module named 'api'`, không phải lỗi test.

## Hai tham số môi trường quyết định chất lượng

| Biến | Mặc định | Đo được tốt nhất |
|---|---|---|
| `TRACECAG_RAPID_GRAPH_WEIGHT` | 0.18 | **3.0** |
| `TRACECAG_EVIDENCE_BUDGET_BASE` | 9 | **5** |
| `TRACECAG_EVIDENCE_BUDGET_MAX` | 10 | **5** |

Pool ứng viên có 10–20 passage. **Budget ≥ pool size làm mọi ranker cho kết quả
y hệt nhau** — cửa sổ chính là cả pool nên không còn gì để chọn. Kiểm tra trước
mỗi lần chạy: `budget < pool_size * 0.6`. Chi tiết:
`docs/F1_CEILING_ANALYSIS_20261002.md`.

## Kiểm tra quota Groq cho đúng

Dùng payload **kích thước thật** (~1500 token), không phải `'hi'`. Một prompt
nhỏ vẫn lọt qua khi TPD gần cạn, nên phép kiểm bằng `'hi'` báo 7/7 khoẻ trong
khi run thật lỗi 84%.

## Đọc chỉ số `@k`

Luôn xem `retrieved_count` trước. Cửa sổ 6 passage thì `precision_at_10` chia
cho 6 — đó là P@cửa-sổ, không phải P@10.
