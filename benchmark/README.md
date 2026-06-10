# TRACE-CAG Benchmark

This package evaluates the production `api.services.trace_cag.TraceCAGPipeline`.
It does not contain a second TRACE-CAG routing implementation.

## Standard Run

Start the local Redis service once:

```bash
MONGO_EXPRESS_PASSWORD=unused docker compose up -d redis
```

The defaults in `model-development/.env` run 100 samples per public dataset
with Groq `qwen/qwen3-32b`, seed 42, cache repeats 2, and the DriftBench test
split:

```bash
venv/bin/python model-development/benchmark/benchmark.py all
```

CLI options still override `.env`, for example:

```bash
venv/bin/python model-development/benchmark/benchmark.py all --n 10
```

## Public QA

Controlled candidate-pool retrieval and generation:

```bash
venv/bin/python model-development/benchmark/benchmark.py public-qa \
  --dataset hotpotqa --n 20 --seed 42 \
  --profile public_cag_compare --cache-repeats 2
```

Kuzu-only retrieval:

```bash
venv/bin/python model-development/benchmark/benchmark.py public-qa \
  --dataset hotpotqa --n 20 --evidence-mode kg_only
```

## Drift Safety

```bash
venv/bin/python model-development/benchmark/benchmark.py drift-safety \
  --split test --mode tracecag_rapid
```

The calibration split is separate from test:

```bash
venv/bin/python model-development/benchmark/benchmark.py drift-safety --split calibration
```

## Model

The default live model is Groq `qwen/qwen3-32b`. Reports record observed
provider/model values and fail validation when a cold request unexpectedly uses
a fallback or bypass. Use `--allow-degraded-provider` only for offline smoke
tests.

## Evidence Protocols

- `candidate_pool`: rank dataset-provided documents and compute retrieval metrics
  from the production `retrieval_trace`.
- `kg_only`: do not inject candidates; use the configured Kuzu KG and fail
  preflight by default when it is unavailable.

The two evidence modes are reported separately and must not be averaged together.
The CLI serializes benchmark processes with `/tmp/tracecag-benchmark.lock`
because KuzuDB must not be opened by concurrent benchmark writers.

## Historical Results

Existing reports are retained. Historical public-QA retrieval values computed by
the old monolithic runner are not directly comparable because they were inferred
from answer EM/F1 rather than ranked retrieval traces.
