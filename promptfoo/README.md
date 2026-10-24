# TRACE-CAG evaluation with Promptfoo

This suite compares two normal TRACE-CAG integration paths on the same deterministic 20-question MuSiQue sample:

- `trace-cag-http` calls `POST /api/v1/integrations/trace-cag/v1/analyze`.
- `trace-cag-python` calls the portable LexiLingo TRACE-CAG service adapter in-process.

Both paths receive the same neutral B1 learner snapshot. Gold answers are available only to the Promptfoo assertions; they are never sent to TRACE-CAG. This is a functional smoke evaluation, not a replacement for the repository's scientific benchmark harness.

## Prerequisites

Use Promptfoo `0.124.1` and Python `3.13` with the AI-service dependencies installed. Start the AI service from the parent `ai-service` directory on port `8001`.

The AI service must have external TRACE-CAG integration enabled:

```dotenv
TRACE_CAG_EXTERNAL_ENABLED=true
TRACE_CAG_SERVICE_TOKEN_HASH=<sha256-of-the-raw-service-token>
```

Promptfoo receives the matching raw token only through the environment:

```bash
export TRACE_CAG_PROMPTFOO_BASE_URL=http://127.0.0.1:8001
export TRACE_CAG_PROMPTFOO_TOKEN='<raw-service-token>'
```

Never put the raw token or its hash in `promptfooconfig.yaml`.

## Generate and validate

Regenerate the exact nested sample (`musique_hipporag`, `n=20`, `seed=42`) and validate the configuration:

```bash
python3 promptfoo/scripts/export_musique.py
npx promptfoo@0.124.1 validate config -c promptfoo/promptfooconfig.yaml
```

## Quota-free preflight

The preflight authenticates against the integration route using an intentionally invalid request UUID. A configured service returns `422` before TRACE-CAG analysis starts, so this check consumes no model quota.

```bash
python3 promptfoo/scripts/preflight.py
```

Do not omit the `&&` gate in real-run commands. It prevents the direct provider from starting if the HTTP integration/token is unavailable.

## Real evaluation

First run only one MuSiQue question through both providers:

```bash
python3 promptfoo/scripts/preflight.py && \
  npx promptfoo@0.124.1 eval \
    -c promptfoo/promptfooconfig.yaml \
    --filter-first-n 1 \
    --no-cache \
    --no-share \
    -j 1
```

Then run all 20 questions (40 real provider calls):

```bash
python3 promptfoo/scripts/preflight.py && \
  npx promptfoo@0.124.1 eval \
    -c promptfoo/promptfooconfig.yaml \
    --no-cache \
    --no-share \
    -j 1
```

`--no-cache` forces actual provider calls. `-j 1` and provider-local `workers: 1` keep the run sequential so latency remains interpretable. Results are stored by Promptfoo and appear at [http://localhost:15500](http://localhost:15500).

## Metrics

- `F1`: repository SQuAD token F1, maximized over answer aliases.
- `EM`: repository exact match, maximized over answer aliases.
- `NonEmpty`: the only quality gate; fails empty output or provider errors.

F1 and EM are informational scores without arbitrary per-answer thresholds. Missing usage data is left missing rather than reported as zero.

## Local verification without quota

```bash
PROMPTFOO_DISABLE_TELEMETRY=1 PROMPTFOO_DISABLE_UPDATE=1 \
  python3 -m pytest promptfoo/unit_tests -q -o cache_dir=/tmp/lexilingo-promptfoo-pytest
```

The subprocess smoke test uses a local fake HTTP server and an injected fake direct service inside Promptfoo's persistent Python worker. It does not call TRACE-CAG, Redis, or a model provider.
