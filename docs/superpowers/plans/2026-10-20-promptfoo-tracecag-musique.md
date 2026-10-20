# Promptfoo TRACE-CAG MuSiQue Evaluation Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Promptfoo 0.124.1 evaluation that compares the TRACE-CAG HTTP integration and direct Python service on the same deterministic 20-question `musique_hipporag` sample.

**Architecture:** A single Python provider module exposes `call_http` and `call_python`, both consuming one canonical non-gold request mapping. A deterministic exporter materializes Promptfoo tests from the repository loader, while a separate assertion module delegates EM/F1 to the repository's scorer. Promptfoo runs sequentially with one Python worker and no cache for meaningful latency.

**Tech Stack:** Python 3.13, Promptfoo 0.124.1 custom Python providers/assertions, `urllib`, TRACE-CAG portable service adapter, pytest.

---

## Chunk 1: Implement and verify the evaluation

### Task 1: Canonical request mapping and provider adapters

**Files:**
- Create: `promptfoo/providers/trace_cag.py`
- Test: `promptfoo/unit_tests/test_providers.py`

- [ ] **Step 1: Write failing mapping tests**

Test that `build_identity()` only emits `[A-Za-z0-9_-]`, varies by evaluation/provider/sample, stays bounded, and does not collide for long or punctuation-colliding IDs. Test that `build_integration_body()` contains fixed `B1`, empty concepts/errors, and `expected_answer is None`. Assert that no gold-answer field is accepted by the mapping.

- [ ] **Step 2: Run the mapping tests and verify failure**

Run: `python3 -m pytest promptfoo/unit_tests/test_providers.py -q`

Expected: collection/import failure because `promptfoo/providers/trace_cag.py` does not exist.

- [ ] **Step 3: Implement canonical mapping and HTTP provider**

Implement:

```python
def build_identity(evaluation_id: str, provider: str, sample_id: str) -> str:
    raw = f"{evaluation_id}\0{provider}\0{sample_id}"
    digest = hashlib.sha256(raw.encode()).hexdigest()[:24]
    provider_part = re.sub(r"[^A-Za-z0-9_-]", "_", provider)[:12] or "provider"
    sample_part = re.sub(r"[^A-Za-z0-9_-]", "_", sample_id)[:24] or "sample"
    return f"pf_{provider_part}_{sample_part}_{digest}"

def build_integration_body(question: str, identity: str) -> dict:
    return {
        "subject": identity.ljust(32, "_"),
        "session_id": identity,
        "input_type": "tutor_message",
        "learner_snapshot": {
            "learning_goal": "Answer a public multi-hop question accurately.",
            "cefr_level": "B1",
            "concepts": [],
            "recent_errors": [],
        },
        "exercise_context": {
            "type": "free_response",
            "prompt": question,
            "expected_answer": None,
            "concept_codes": [],
        },
        "text": question,
    }
```

Derive the evaluation ID from `context["evaluationId"]`, falling back to `context["vars"]["__evalId"]`, and fail explicitly if neither is present. Do not materialize a run nonce in the deterministic test YAML.

`call_http(prompt, options, context)` must require `TRACE_CAG_PROMPTFOO_TOKEN`, default `TRACE_CAG_PROMPTFOO_BASE_URL` to `http://127.0.0.1:8001`, generate a fresh UUID `X-Request-ID`, send `X-LexiLingo-Service-Token`, enforce the configured timeout, parse a non-empty string `message`, and return either `{"output": answer, "metadata": ...}` or `{"error": actionable_message}`. Bound error bodies to 1,000 characters.

- [ ] **Step 4: Add HTTP tests with a fake opener**

Cover successful normalization, missing token, exact endpoint/header fields, a fresh request UUID per call, timeout propagation, malformed/empty JSON response, non-2xx response, and connection failure without making a network call.

- [ ] **Step 5: Implement the direct provider lifecycle**

Create one module-level daemon thread with a persistent asyncio event loop. Lazily create exactly one `create_lexilingo_service()` instance inside that loop. `call_python()` first builds the canonical HTTP body, then mirrors the integration route field-for-field when constructing `TraceCAGRequest`: `session_id=f"ext:{body['session_id']}"`, `user_id=f"ext:{body['subject']}"` using the padded subject, `input_type="text"`, `learner_profile=body["learner_snapshot"]`, and `kg_seed_concepts=body["exercise_context"]["concept_codes"]`. Schedule `service.analyze()` with `asyncio.run_coroutine_threadsafe`. Return `tutor_response`, metadata, and Promptfoo's camelCase `tokenUsage` contract when available; return explicit errors instead of fallback text.

- [ ] **Step 6: Test the direct provider with a fake async service**

Assert the `ext:` prefix appears exactly once, field-by-field parity with the HTTP body, both IDs are isolated across two evaluation IDs, B1 shape is preserved, errors surface, camelCase `tokenUsage` is emitted, and repeated calls reuse one event-loop thread/service.

- [ ] **Step 7: Run provider tests**

Run: `python3 -m pytest promptfoo/unit_tests/test_providers.py -q`

Expected: all tests pass without network, Redis, model, or provider quota.

### Task 2: Repository-aligned Promptfoo assertions

**Files:**
- Create: `promptfoo/assertions/quality.py`
- Test: `promptfoo/unit_tests/test_quality_assertions.py`

- [ ] **Step 1: Write failing assertion tests**

Test multiple accepted answers, punctuation normalization, partial F1, exact match, empty-output gate, and malformed `answers_json`.

- [ ] **Step 2: Run tests and verify failure**

Run: `python3 -m pytest promptfoo/unit_tests/test_quality_assertions.py -q`

Expected: import failure because the assertion module does not exist.

- [ ] **Step 3: Implement assertion functions using repository scorers**

Import only:

```python
from benchmark.tracecag_bench.metrics.text import exact_match, token_f1
```

Expose Promptfoo-compatible functions:

```python
def score_f1(output, context): ...  # {pass: True, score: f1, reason: ...}
def score_em(output, context): ...  # {pass: True, score: em, reason: ...}
def require_nonempty(output, context): ...  # only real pass/fail quality gate
```

Read accepted answers from `context["vars"]["answers_json"]`. EM/F1 must remain informational (`pass=True`) while returning finite named scores.

- [ ] **Step 4: Run assertion tests**

Run: `python3 -m pytest promptfoo/unit_tests/test_quality_assertions.py -q`

Expected: all tests pass.

### Task 3: Deterministic MuSiQue export

**Files:**
- Create: `promptfoo/scripts/export_musique.py`
- Create: `promptfoo/tests/musique_hipporag_smoke.yaml`
- Test: `promptfoo/unit_tests/test_export_musique.py`

- [ ] **Step 1: Write failing exporter tests**

Use fake samples to assert exactly 20 tests, stable ordering, JSON-encoded aliases, scorer assertions, and failure for fewer than 20 valid samples or for a sample with an empty question/answer. Mock the loader and assert the exact `musique_hipporag` path, dataset name, `n=20`, and `seed=42` arguments.

- [ ] **Step 2: Run the exporter tests and verify failure**

Run: `python3 -m pytest promptfoo/unit_tests/test_export_musique.py -q`

Expected: import failure because the exporter does not exist.

- [ ] **Step 3: Implement the exporter**

The production load must be exactly:

```python
spec = get_dataset("musique_hipporag")
samples = load_public_qa(
    spec.path,
    dataset="musique_hipporag",
    n=20,
    seed=42,
)
```

Serialize each Promptfoo case with `description`, `vars` (`sample_id`, `question`, `answers_json`), and three assertions configured as `type: python`, `value: file://assertions/quality.py:<function>`, and `metric: F1|EM|NonEmpty`.

- [ ] **Step 4: Run exporter tests**

Run: `python3 -m pytest promptfoo/unit_tests/test_export_musique.py -q`

Expected: all tests pass.

- [ ] **Step 5: Materialize and inspect the deterministic dataset**

Run: `python3 promptfoo/scripts/export_musique.py`

Expected: `promptfoo/tests/musique_hipporag_smoke.yaml` contains exactly 20 cases and no provider payload contains a gold answer.

### Task 4: Promptfoo configuration and operator documentation

**Files:**
- Create: `promptfoo/promptfooconfig.yaml`
- Create: `promptfoo/README.md`
- Modify: `.gitignore`

- [ ] **Step 1: Add a failing config-validation check**

Run: `npx promptfoo@0.124.1 validate config -c promptfoo/promptfooconfig.yaml`

Expected: failure because the configuration does not exist.

- [ ] **Step 2: Write Promptfoo configuration**

Configure one prompt `{{question}}`, two labeled providers using `file://providers/trace_cag.py:call_http` and `:call_python`, tests from the generated YAML file, and provider-local settings:

```yaml
config:
  workers: 1
  timeout: 120000
```

Also configure:

```yaml
evaluateOptions:
  maxConcurrency: 1
```

Use `pythonExecutable: python3` only if validation/runtime requires it. Do not put tokens in YAML.

- [ ] **Step 3: Document commands and environment variables**

Document:

```bash
export TRACE_CAG_PROMPTFOO_BASE_URL=http://127.0.0.1:8001
export TRACE_CAG_PROMPTFOO_TOKEN='<service token>'
python3 promptfoo/scripts/export_musique.py
python3 promptfoo/scripts/preflight.py && \
npx promptfoo@0.124.1 validate config -c promptfoo/promptfooconfig.yaml
python3 promptfoo/scripts/preflight.py && \
  npx promptfoo@0.124.1 eval -c promptfoo/promptfooconfig.yaml --no-cache --no-share -j 1
```

Explain that the HTTP service must be running and external integration enabled. The preflight must validate the token and HTTP service before Promptfoo starts so a missing/broken HTTP configuration cannot allow the direct provider to consume quota. Add only generated Promptfoo runtime output/cache paths to `.gitignore`; keep config and deterministic tests tracked.

- [ ] **Step 4: Validate the config**

Run: `npx promptfoo@0.124.1 validate config -c promptfoo/promptfooconfig.yaml`

Expected: valid configuration under Promptfoo 0.124.1.

### Task 5: Preflight, no-quota smoke evaluation, and final verification

**Files:**
- Create: `promptfoo/scripts/preflight.py`
- Test: `promptfoo/unit_tests/test_promptfoo_smoke.py`
- Create: `promptfoo/unit_tests/fixtures/fake_provider.py`

- [ ] **Step 1: Implement and test real-run preflight**

`preflight.py` must fail before invoking Promptfoo when the service token is missing, invalid, the service is unreachable, or the integration is disabled/misconfigured. It must not print the token or call `service.analyze()`. Send the canonical valid request body with an intentionally invalid `X-Request-ID`; authentication runs first, then the route must return authenticated `422` while stopping before pipeline analysis. Treat that exact status as success. Unit tests use a fake opener and prove neither HTTP nor direct analysis executes after preflight failure.

- [ ] **Step 2: Add one-sample subprocess-safe fake-provider smoke config in a temporary directory**

Start a local fake HTTP server. Point a temporary provider wrapper at the real `call_http` and `call_python` functions; inside Promptfoo's persistent worker process, inject a fake direct-service factory before delegating. Run Promptfoo with `--no-cache --no-write --no-share -j 1`, `PROMPTFOO_DISABLE_TELEMETRY=1`, and `PROMPTFOO_DISABLE_UPDATE=1`, emit results to a temporary JSON file, and assert exactly two provider results plus `F1`, `EM`, and `NonEmpty`. Parent-process monkeypatches are not sufficient because Promptfoo providers run in child workers.

- [ ] **Step 3: Run all no-quota tests**

Run: `python3 -m pytest promptfoo/unit_tests -q`

Expected: all tests pass.

- [ ] **Step 4: Re-run Promptfoo validation and inspect the generated data**

Run:

```bash
npx promptfoo@0.124.1 validate config -c promptfoo/promptfooconfig.yaml
python3 -c "import yaml; d=yaml.safe_load(open('promptfoo/tests/musique_hipporag_smoke.yaml')); assert len(d) == 20"
```

Expected: both commands exit zero.

- [ ] **Step 5: Document one-sample and full real runs but do not execute them automatically**

The one-sample real check uses `python3 promptfoo/scripts/preflight.py && npx ... --filter-first-n 1 --no-cache --no-share -j 1`. The full run uses the same `preflight.py && npx ...` gate with `--no-cache --no-share -j 1`. Tests must prove the runner never starts Promptfoo when preflight exits nonzero. The full run consumes model quota and requires the HTTP service/token, so leave both exact commands documented and verify the Promptfoo UI remains reachable at `http://localhost:15500`.

- [ ] **Step 6: Review the completed change**

Use `requesting-code-review` to inspect correctness, secret safety, cache isolation, scorer reuse, and whether both providers truly receive equivalent requests. Fix material findings and rerun verification.

- [ ] **Step 7: Commit the implementation**

Stage only `promptfoo/` and the focused `.gitignore` addition, then commit with:

```bash
git commit -m "test: add Promptfoo TRACE-CAG MuSiQue evaluation"
```
