# Promptfoo evaluation for TRACE-CAG on MuSiQue

**Date:** 2026-10-20
**Status:** Approved design, pending implementation plan

## Goal

Add a reproducible Promptfoo evaluation that sends the same 20 MuSiQue questions through two TRACE-CAG entry points:

1. the running HTTP service; and
2. the Python pipeline in the repository.

The evaluation must make the two paths comparable in one Promptfoo results table without committing credentials or spending provider quota during adapter tests.

## Scope

The first iteration is a functional smoke evaluation, not a final scientific benchmark. It uses exactly 20 samples selected with `load_public_qa(get_dataset("musique_hipporag").path, dataset="musique_hipporag", n=20, seed=42)`. This exact call matters because the repository contains multiple MuSiQue variants. The evaluation reports answer quality, failures, and latency. It does not introduce a new dataset, tune TRACE-CAG, run Promptfoo red-team generation, or claim a latency/cost pass threshold that the project has not defined.

## Architecture

The Promptfoo configuration has one prompt template, one test dataset, and two labeled providers:

- `trace-cag-http` calls the stable TRACE-CAG integration endpoint. It creates a unique request ID for each payload, reads the service URL and token from environment variables, and normalizes the API response to the tutor answer expected by Promptfoo.
- `trace-cag-python` imports the same portable TRACE-CAG service adapter used by that integration endpoint and invokes it in-process. It returns the same normalized answer shape as the HTTP provider.

This comparison deliberately exercises the normal integration/tutoring request mode on both paths. Neither path passes the internal public-QA-only fields `benchmark_task`, `benchmark_context`, or `benchmark_metadata`; doing so on only the direct path would compare different pipelines. Both providers receive one canonical non-gold request mapping derived from the same `question`, `sample_id`, fixed `B1` learner level, and run nonce. MuSiQue rows do not contain a learner/CEFR field, so `B1` matches the repository's public-QA fallback. Provider-specific transport metadata may differ, but pipeline inputs and scoring do not.

The implementation lives under `promptfoo/` so it does not interfere with the existing benchmark package. A small export script materializes the 20-sample test file from the canonical loader; generated selection is deterministic and reviewable.

## Data flow

1. The dataset exporter calls `load_public_qa(get_dataset("musique_hipporag").path, dataset="musique_hipporag", n=20, seed=42)`.
2. It writes only fields required for evaluation: sample ID, question, accepted answers, learner level, and minimal source metadata.
3. Promptfoo expands one test case per sample and sends it to both providers with concurrency set to one.
4. Each provider normalizes its result to a text answer and attaches diagnostic metadata when available.
5. Custom assertions compute the repository-aligned SQuAD exact match and token F1 against all accepted answers. A separate assertion identifies empty responses and provider errors.
6. Promptfoo stores the evaluation in its existing local database, making it visible at `http://localhost:15500`.

## HTTP contract and secrets

The HTTP path targets the service-to-service TRACE-CAG endpoint rather than the authenticated end-user endpoint. Configuration reads the base URL and service token from environment variables. Tokens, JWTs, API keys, and request payloads containing secrets are never written to committed files.

Every HTTP request uses a fresh UUID because the integration endpoint enforces idempotency with `X-Request-ID`. Both providers use the same canonical mapping: `input_type="tutor_message"` at the integration boundary and `input_type="text"` in `TraceCAGRequest`; run-scoped session and subject/user IDs; and a learner profile containing `cefr_level: "B1"`, a neutral learning goal, and empty concept/error lists. The direct provider passes the same learner-snapshot dictionary shape used by HTTP, including `cefr_level`; it does not substitute a separate `level` field. The exercise context is a neutral `free_response` shell with `expected_answer: null` and no concept codes. Gold answers remain assertion-only and never enter the provider payload, learner profile, exercise context, rendered prompt, or `TraceCAGRequest`.

Each evaluation invocation generates a run nonce. HTTP payload IDs combine that nonce, provider label, and sample ID using only `[A-Za-z0-9_-]`; they are deliberately unprefixed because the integration route adds `ext:` itself. The direct provider applies the same route mapping and adds `ext:` exactly once before creating `TraceCAGRequest`. Both `session_id` and `subject`/`user_id` are isolated this way, preventing cache collisions between providers, samples, earlier Promptfoo runs, and live application users. The HTTP provider extracts the normalized answer from the endpoint response.

## Python provider isolation

The direct provider imports TRACE-CAG through the portable service adapter instead of duplicating pipeline construction. Its synchronous Promptfoo entry point owns one persistent event loop and one service instance per Python worker; it does not create a new `asyncio.run` loop for every request because TRACE-CAG retains asynchronous Redis/lock state. Promptfoo is configured with one Python worker. Import failures, missing model dependencies, and runtime exceptions become explicit Promptfoo provider errors rather than fabricated answers.

## Scoring and reporting

The primary quality metrics are:

- SQuAD token F1, maximized over all accepted answers;
- exact match, maximized over all accepted answers; and
- non-empty successful response rate.

The custom assertions import `exact_match` and `token_f1` from `benchmark.tracecag_bench.metrics.text`; they do not reimplement repository scoring. EM and F1 are separate named scores. Their `pass` values remain informational and impose no arbitrary per-answer threshold; only transport/runtime errors and empty responses act as test gates.

Promptfoo's measured latency is reported per provider. Real runs set `maxConcurrency: 1`, `workers: 1`, and use `--no-cache` so latency reflects actual sequential provider calls rather than Promptfoo's result cache. No arbitrary latency or cost threshold is treated as a quality gate in this smoke evaluation. Provider/token metadata is retained when available, but absent usage data is reported as missing rather than zero.

## Error handling

- A stopped HTTP service produces a clear connection error with the target URL.
- Missing environment variables fail before evaluation with an actionable message.
- HTTP non-2xx responses retain status and a bounded response excerpt.
- Python import or pipeline failures are returned as provider errors.
- Dataset export fails if fewer than 20 valid samples are available or if a sample lacks a question or accepted answer.
- One provider failure does not cause the other provider's result to be silently substituted.

## Verification

Verification is staged to avoid quota waste:

1. unit tests exercise the exact dataset selection, canonical request mapping, response normalization, UUID/session/user isolation, persistent event-loop lifecycle, and imported EM/F1 scoring with fake responses;
2. Promptfoo configuration validation confirms that the installed Promptfoo version accepts the config;
3. a mocked one-sample evaluation proves both provider adapters and assertions work without an LLM call;
4. an optional real one-sample check verifies the running HTTP service and direct pipeline with `--no-cache`;
5. the full smoke run evaluates 20 samples sequentially with `--no-cache` and is inspected in the Promptfoo UI.

## Operational commands

The implementation provides documented commands to regenerate the deterministic dataset, validate the Promptfoo configuration, run the no-quota adapter checks, run one real sample, and run all 20 samples. Commands use the Promptfoo installation that is already serving the local UI.

## Non-goals

- Replacing the repository's existing TRACE-CAG benchmark harness.
- Producing final thesis numbers from a 20-sample smoke run.
- Adding a new judge model or consuming remote-generation quota for rubric grading.
- Running providers concurrently when reporting latency.
- Committing credentials or embedding a user JWT in Promptfoo configuration.
