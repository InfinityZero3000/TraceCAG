# TRACE-CAG — Benchmark Completion Checklist

_Checked against code and data on 2026-10-14. Evidence follows each item in italics; an unticked item with a note is partly covered._

## A. Freeze protocol before test execution

- [ ] Define primary endpoint: unsafe-serving rate under mandatory state drift.
- [ ] Define primary comparison: TRACE-CAG versus strongest implementable state-aware cache baseline.
- [ ] Register development/test scenario split by base scenario, not by generated variant.
- [ ] Freeze thresholds, cache policies, prompts, model versions and random seeds using development data only.
- [ ] Conduct prospective power analysis for the primary paired comparison.
- [ ] Save protocol hash, dataset hash, repository commit and environment lockfile. _(partial: dataset sha256 and `implementation_sha256` are in every report; commit, lockfile and protocol hash are not)_

## B. Controlled application-drift benchmark

Minimum drift families per independent base scenario:

- [x] exact replay; _(`exact` + `surface`, 40 test variants, route L0)_
- [x] semantic paraphrase with unchanged dependencies; _(`paraphrase`, 20 variants, route L1_patch)_
- [ ] presentation-only change eligible for deterministic patch; _(not separate: the patch route is exercised only by `paraphrase`)_
- [x] learner/user profile change; _(`profile`, 20 variants, route L2, unsafe)_
- [ ] policy/version change; _(no variants; exists only as a PCC dimension)_
- [ ] entity/target change; _(closest is `intent`, 20 variants; not confirmed to be entity/target)_
- [ ] relation-path change; _(`relation`: 2 test variants in total, not one per base scenario)_
- [ ] evidence/source freshness change; _(`evidence`, 20 variants, route L2; evidence_hash changes, freshness not labelled separately)_
- [ ] tool/environment state change;
- [ ] missing/corrupted certificate field;
- [ ] concurrent update between lookup and serve;
- [ ] compound multi-dimension drift.

Required labels:

- [x] oracle admissibility: direct reuse / verified patch / reconstruct; _(`expected_route`: L0 / L1_patch / L2)_
- [ ] mandatory changed dependency set; _(not in the variant schema)_
- [ ] expected rejection reason; _(not in the variant schema)_
- [x] whether output from the previous state would be factually unsafe; _(`safety_label`: safe / unsafe / uncertain)_
- [x] base-scenario/cluster identifier. _(`cluster_id`)_

## C. Backends and paired comparisons

For every available backend, run identical requests and state transitions:

- [ ] standard RAG vs TRACE-CAG + RAG;
- [ ] CAG vs TRACE-CAG + CAG;
- [ ] LightRAG or GraphRAG vs TRACE-CAG + same backend;
- [ ] HippoRAG vs TRACE-CAG + HippoRAG;
- [ ] optional tool-using agent vs TRACE-CAG + agent.

## D. Cache/controller baselines

- [x] exact-text cache; _(`exact_cache`)_
- [ ] normalized-text cache;
- [ ] lexical overlap cache;
- [ ] embedding semantic cache;
- [x] always-reconstruct backend; _(`l2_only`)_
- [ ] manually version-aware cache;
- [ ] vCache or closest reproducible verifier-based semantic cache;
- [ ] GroundedCache or faithful reimplementation;
- [ ] FreshCache on temporal/freshness subset;
- [ ] global-epoch invalidation;
- [ ] flat semantic index without graph-local scope.

## E. Public QA/repeat-workload evaluation

- [x] HotpotQA;
- [x] 2WikiMultihopQA;
- [x] MuSiQue; _(`musique`, `musique_mixed`, and `musique_hipporag` = HippoRAG 2's 1,000 questions and corpus)_
- [ ] repeated and paraphrased query traces;
- [ ] evidence/document updates injected between repeated queries;
- [ ] consistent answer normalization and support attribution. _(normalization done: official SQuAD-style in `metrics/text.py`; support attribution not implemented)_

## F. Metrics

Safety and routing:

- [x] unsafe-serving rate; _(`unsafe_acceptance`)_
- [x] safe-reuse precision;
- [ ] admissible-reuse recall;
- [ ] direct-reuse precision/recall;
- [x] patch precision/recall;
- [ ] reconstruction recall under mandatory drift;
- [ ] route macro-F1 and per-route confusion matrix; _(confusion matrix exists; macro-F1 not found)_
- [ ] rejection-reason accuracy.

Quality:

- [x] EM/F1 or task-specific correctness;
- [ ] citation/support correctness;
- [ ] groundedness/faithfulness;
- [ ] answer consistency after verified patch.

Efficiency:

- [ ] p50/p95/p99 end-to-end latency; _(p95 exists; p99 not found)_
- [x] TTFT;
- [x] tokens generated; _(`completion_tokens`)_
- [ ] GPU-seconds or accelerator time;
- [ ] throughput under concurrent load;
- [ ] validation latency;
- [ ] candidate lookup latency;
- [ ] cache memory and index memory;
- [ ] invalidation latency and invalidation amplification;
- [ ] cache survival ratio after updates.

## G. Ablations

- [ ] manual dependencies instead of execution-trace compilation;
- [ ] no transitive provenance closure;
- [ ] no atomic snapshot recheck;
- [ ] free-form LLM rewrite instead of verified deterministic patching (unsafe negative control);
- [ ] no reverse dependency index/global invalidation;
- [ ] flat index instead of graph-local index;
- [ ] omit model/prompt/tool dependency dimensions;
- [ ] fail-open versus fail-closed missing metadata;
- [ ] certificate compression granularity.

## H. Statistical analysis

- [ ] Treat base scenario as the independent cluster for controlled drift data.
- [ ] Use paired cluster-randomization/permutation for primary safety comparison.
- [ ] Use stratified cluster bootstrap (e.g. 10,000 resamples) for paired differences and 95% CIs. _(QA: `reporting/paired.py`, 10,000 resamples over questions, seed 42; drift: dashboard default is 1,000 and the unit is not confirmed as the base scenario)_
- [ ] Use exact McNemar test for paired binary correctness on independent public-QA items. _(none; the dashboard has a sign test)_
- [ ] Use paired bootstrap for EM/F1/groundedness and efficiency differences. _(F1 only, in `reporting/paired.py`)_
- [x] Report effect sizes and confidence intervals, not only p-values. _(`paired_delta_forest`: mean delta, 95% CI, p, wins/losses, n)_
- [ ] Apply Holm correction to secondary baseline and ablation families. _(none; `paired.py` p-values are uncorrected)_
- [ ] Report missing/failed runs and seed variance. _(failed runs: `run_validation`; seed variance: none)_
- [ ] Do not tune on the locked test set.

## I. Production feasibility

- [ ] instrument typed state resolver;
- [ ] implement provenance closure compiler;
- [x] implement certificate canonicalization and hashing; _(`_build_admissibility_certificate`, `_projection_hash`)_
- [x] implement snapshot/consistency token; _(`recheck_dependency_snapshot`, `set_dependency_token`)_
- [x] implement reverse dependency index; _(`invalidation.py`)_
- [x] implement deterministic patch registry with contracts; _(`patchable_slots` + `_patch_postconditions_hold`)_
- [ ] add audit logs and rejection reason codes; _(reason codes in `L1Decision.reasons`; audit log not checked)_
- [ ] add TTL/garbage collection and schema migration strategy; _(TTL and size cap exist; a certificate schema mismatch falls back to full, no migration)_
- [ ] load-test concurrent update and serve paths; _(none found)_
- [x] provide fallback when any dependency cannot be validated. _(`missing_required:<dimension>` forces `full`)_

## J. Submission gate

Do not submit until:

- [x] every `[PENDING: ...]` marker is replaced; _(0 found in `pdf/TRACE-CAG.tex`, 2026-10-14)_
- [ ] the primary claim is supported by the frozen test set;
- [ ] no table contains fabricated, illustrative or smoke-test values presented as final evidence; _(n=4 and n=12 smoke figures remain, labelled as smoke; line 1284 still cites the retired mode `tracecag_rapid`)_
- [ ] references and venue status are verified;
- [ ] page limit and anonymity requirements are satisfied;
- [ ] code/data release statement matches what is actually available.
