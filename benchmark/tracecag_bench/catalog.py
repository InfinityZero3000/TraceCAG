from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .config import DATASETS_DIR

AI_SERVICE_DATA = Path(__file__).resolve().parents[3] / "data"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    path: Path
    protocol: str
    rationale: str


@dataclass(frozen=True)
class ModeSpec:
    """One benchmark arm.

    Every field here is a variable a comparison can vary. The old
    `public_cag_compare` profile varied two or three at once -- `cag_vanilla`
    vs `hipporag_proxy` differed in ranker AND cache_policy -- so no delta
    could be attributed. Arms meant to be compared must differ in exactly one
    field; `fairness_report()` checks that and the CLI refuses a profile that
    fails it.
    """

    name: str
    label: str
    cache_policy: str
    retrieval_policy: str
    ranker: str
    proxy: bool = False
    enable_l0: bool = True
    enable_l1: bool = True
    require_certificate: bool = True
    enable_patch: bool = True
    enable_recheck: bool = True

    # How many passages reach the reader. `read_all` is CAG's defining claim:
    # read the whole shortlist holistically instead of a re-ranked top-k.
    shortlist: int = 50
    read_all: bool = False
    window: int = 5

    # The arm this one is a single-field change from. Without it a linear
    # chain forces spurious second variables: `hipporag` differs from
    # `tracecag` in ranker as well as retriever, but differs from `rag_topk`
    # in retriever alone. The comparison graph is a tree, not a list.
    compare_to: str = ""

    # Previously neither of these was a mode property: IRCoT augmentation and
    # the extractive-span override ran for every arm, gated only on
    # benchmark_task == "multihop_qa". That put a second published method
    # (IRCoT) and a post-hoc heuristic inside the "CAG baseline", which CAG
    # defines as retrieval-free. Both are off unless an arm declares them.
    enable_ircot: bool = False
    enable_extractive_override: bool = False

    # Retrieval source: "shared" uses the one hybrid retriever every arm
    # shares; "hipporag" uses PPR over the OpenIE triple graph; "decomposed"
    # retrieves once per sub-question.
    retriever: str = "shared"
    rerank: bool = True
    # Groq `reasoning_effort` for the reader. "none" is what every arm has run
    # with so far, inherited from a JSON-parsing constraint that does not apply
    # to a reader returning a short answer span.
    reasoning: str = "none"
    # Whether the reader may answer "unknown". Measured on 200 MuSiQue
    # questions: NO question has "unknown" as its gold answer, so under token-F1
    # abstaining scores exactly 0 while any guess scores >= 0 -- the option is
    # strictly dominated. 76 of 200 answers were "unknown", and the 124 that
    # were not scored F1 0.581.
    allow_abstain: bool = True
    # max_tokens for a reasoning reader. Also a reservation against Groq's
    # 1000 output-tokens-per-minute per key, so it cannot simply be large.
    # At 320, ~31% of reasoning calls (125 of 400) spent the whole budget on
    # thinking, returned empty content, and fell back to answering without it;
    # 41% (204 of 500) for the final configuration at n=500 (docs/TRACE_CAG.md 4.11).
    reasoning_budget: int = 320
    # IRCoT's second retrieval searches the whole corpus with the bridge entity
    # instead of re-ranking the first retrieval's own shortlist. Simulated:
    # fills the missing hop 57.4% of the time against 33.8% for the shortlist.
    ircot_corpus: bool = False
    # Groq reasoning_effort for IRCoT's bridge-entity call (the query of the
    # second retrieval). 59% of extracted entities did not match the missing
    # hop's title.
    ircot_reasoning: str = "none"
    # Reason -> re-retrieve hops before answering. 1 is the measured single bridge; more is the hypothesis that the
    # 67% of wrong answers whose answer string never reached the reader (81% at 4 hops) need further hops.
    ircot_rounds: int = 1
    # Passages each hop adds. Rank 2 was a true supporting passage 17% of the time, rank 1 37% (n=200, round 1).
    ircot_bridge_k: int = 2

    # Tutor arms (docs/TRACE_CAG.md 5.7.3). `task="qa"` is every arm above; the fields below mean nothing for it and
    # stay out of `comparable_fields`, so a QA arm's fairness report and checkpoint key are what they were before.
    task: str = "qa"
    kg_enabled: bool = True
    kg_expansion: bool = True
    learner_state_mode: str = "off"
    kg_mastery_traversal: bool = False
    learner: str = ""
    # Aligned-state arms (docs/TRACE_CAG.md 5.7.10), tutor only. `state_policy` picks the hand-set learner state ("" keeps the
    # hash-assigned `learner` above); `diag_bridge` is the arm's KG_DIAGNOSIS_BRIDGE; `repeat` numbers a deliberate re-run of an
    # otherwise identical arm (the noise floor) and changes nothing but the arm's identity. All three stay out of
    # `comparable_fields` until one is set, so every earlier tutor arm keeps its fairness report and checkpoint key.
    state_policy: str = ""
    diag_bridge: str = "off"
    repeat: int = 0

    # Diagnosis-bridge arms (docs/TRACE_CAG.md 5.7.8, task="diag"): which prompt asks the diagnosis and which mapper turns its
    # errors into root causes. Both stay out of `comparable_fields` for any other task.
    diagnosis_prompt: str = "v1"
    root_cause_mapper: str = "shipped"

    def controller_dict(self) -> dict[str, bool]:
        return {
            "enable_l0": self.enable_l0,
            "enable_l1": self.enable_l1,
            "require_certificate": self.require_certificate,
            "enable_patch": self.enable_patch,
            "enable_recheck": self.enable_recheck,
        }

    @property
    def top_k(self) -> int:
        """Passages the reader sees.

        Derived, not stored: `read_all` means "read the whole shortlist", so
        storing both made one conceptual variable look like two and no
        comparison against the CAG baseline could ever read as attributable.
        """
        return self.shortlist if self.read_all else self.window

    def comparable_fields(self) -> dict[str, object]:
        """The fields a fair comparison must hold constant, except the one varied.

        `ranker` is excluded when retrieval is not the shared retriever: an arm
        whose retrieval IS the method never reaches the shared re-ranker, so
        its `ranker` value is inert and counting it invents a difference.
        """
        fields: dict[str, object] = {
            "cache_policy": self.cache_policy,
            "retrieval_policy": self.retrieval_policy,
            "shortlist": self.shortlist,
            "read_all": self.read_all,
            "window": self.window,
            "enable_ircot": self.enable_ircot,
            "enable_extractive_override": self.enable_extractive_override,
            "retriever": self.retriever,
        }
        if self.retriever == "shared":
            # Both inert for an arm whose retrieval is the method under test.
            fields["rerank"] = self.rerank
            fields["ranker"] = self.ranker
        fields["reasoning"] = self.reasoning
        fields["allow_abstain"] = self.allow_abstain
        fields["reasoning_budget"] = self.reasoning_budget
        fields["ircot_corpus"] = self.ircot_corpus
        fields["ircot_reasoning"] = self.ircot_reasoning
        fields["ircot_rounds"] = self.ircot_rounds
        fields["ircot_bridge_k"] = self.ircot_bridge_k
        if self.task == "diag":
            fields.update(task=self.task, diagnosis_prompt=self.diagnosis_prompt, root_cause_mapper=self.root_cause_mapper)
        elif self.task != "qa":
            fields.update(
                task=self.task, kg_enabled=self.kg_enabled, kg_expansion=self.kg_expansion,
                learner_state_mode=self.learner_state_mode, kg_mastery_traversal=self.kg_mastery_traversal,
                learner=self.learner,
            )
            if self.state_policy or self.diag_bridge != "off" or self.repeat:
                fields.update(state_policy=self.state_policy, diag_bridge=self.diag_bridge, repeat=self.repeat)
        return fields


DATASETS = {
    "hotpotqa": DatasetSpec("hotpotqa", DATASETS_DIR / "hotpotqa" / "validation.jsonl", "public_qa", "Bridge and comparison multi-hop QA."),
    "2wikimultihopqa": DatasetSpec("2wikimultihopqa", DATASETS_DIR / "2wikimultihopqa" / "validation.jsonl", "public_qa", "Wikipedia entity-link chains."),
    # "two-to-four-hop" was the description, but the file is 500/500 2-hop: its
    # downloader took the first 500 answerable rows of a dev file ordered by hop
    # count. Kept as-is because every result up to 2026-10-13 was measured on it.
    "musique": DatasetSpec("musique", DATASETS_DIR / "musique" / "validation.jsonl", "public_qa", "MuSiQue, 2-hop ONLY (first 500 answerable)."),
    # Random 500 across all hop counts.
    "musique_mixed": DatasetSpec("musique_mixed", DATASETS_DIR / "musique_mixed" / "validation.jsonl", "public_qa", "MuSiQue, 2/3/4-hop random 500."),
    # THE comparable one: HippoRAG 2's exact 1,000 evaluation questions
    # (osunlp/HippoRAG_2, sha256 98ed4e21...), 518/316/166 2/3/4-hop. Its pooled
    # corpus is their published 11,655 passages exactly once passages are keyed
    # by (title, text). Same protocol as HippoRAG / HippoRAG 2: pooled candidate
    # passages, top-5 to the reader, MuSiQue token-F1 over answer + aliases.
    "musique_hipporag": DatasetSpec("musique_hipporag", DATASETS_DIR / "musique_hipporag" / "validation.jsonl", "public_qa", "MuSiQue, HippoRAG 2's exact 1,000 questions and corpus."),
    "query_clusters": DatasetSpec("query_clusters", DATASETS_DIR / "query_clusters" / "validation.jsonl", "public_qa", "Paraphrase clusters for L1 cache coverage."),
    "wi_locness_errors": DatasetSpec("wi_locness_errors", DATASETS_DIR / "wi_locness" / "splits" / "error.jsonl", "wi_locness", "W&I+LOCNESS train, 5.7.1 error sentences, rows already in registered sampling order."),
    "wi_locness_clean": DatasetSpec("wi_locness_clean", DATASETS_DIR / "wi_locness" / "splits" / "clean.jsonl", "wi_locness", "W&I+LOCNESS train, 5.7.1 clean (noop) sentences."),
    # Dev split of 5.7.8: the hold-out. Its own protocol name keeps the train-split `tutor` command from listing it.
    "wi_locness_dev_errors": DatasetSpec("wi_locness_dev_errors", DATASETS_DIR / "wi_locness" / "splits-dev" / "error.jsonl", "wi_locness_dev", "W&I+LOCNESS dev, 5.7.8 error sentences (hold-out), registered order."),
    "wi_locness_dev_clean": DatasetSpec("wi_locness_dev_clean", DATASETS_DIR / "wi_locness" / "splits-dev" / "clean.jsonl", "wi_locness_dev", "W&I+LOCNESS dev, 5.7.8 clean (noop) sentences (hold-out)."),
    # 5.7.12: questions with a gold answer in the KG (or Wiktionary, or none), run through the tutor arms. Rows come from datasets/kgqa.py.
    "kgqa_halluc": DatasetSpec("kgqa_halluc", AI_SERVICE_DATA / "eval" / "kg_grounded_qa.jsonl", "kgqa", "5.7.12: 400 knowledge questions, KG off vs on, graded by rule."),
    "kgqa_level": DatasetSpec("kgqa_level", AI_SERVICE_DATA / "eval" / "kg_grounded_qa.jsonl", "kgqa", "5.7.12: 200 questions asked as an A2 and as a C1 learner; CEFR profile of the reply."),
    "trace_driftbench": DatasetSpec("trace_driftbench", DATASETS_DIR / "trace_driftbench" / "test.jsonl", "drift_safety", "Clustered state-drift safety probes."),
}

# Every arm below reads with the SAME reader and the SAME prompt, retrieves
# from the SAME corpus through the SAME hybrid retriever (except `hipporag`,
# whose retrieval IS the method), and has cache and IRCoT off. The only thing
# that varies between two adjacent arms is named in the comment.
MODES = {
    # Baseline. CAG per Chan et al. (WWW'25): no per-query ranking, the whole
    # shortlist read holistically. The corpus (6,287 passages, ~670k tokens)
    # cannot be preloaded whole -- the paper names that limit itself -- so the
    # shortlist is the retrieved top-50, which is the hybrid the paper proposes
    # as future work.
    "cag_longcontext": ModeSpec(
        "cag_longcontext", "CAG (long context)", "off", "full", "flat",
        shortlist=50, read_all=True,
    ),
    # How a CAG-style reader scales with the context it is given. Groq's on_demand tier refuses any single request
    # above 7,000 input tokens (HTTP 413, measured 2026-10-19), so 50 passages (~3.8k tokens) is near the ceiling: the
    # regime where a corpus fits in context (the CAG paper's 21k-50k-token collections) cannot be run on this
    # provider, and this sweep is the part of it that can. Each step changes only `shortlist`.
    "cag_ctx10": ModeSpec(
        "cag_ctx10", "CAG (10 passages)", "off", "full", "flat",
        shortlist=10, read_all=True, compare_to="cag_ctx30",
    ),
    "cag_ctx30": ModeSpec(
        "cag_ctx30", "CAG (30 passages)", "off", "full", "flat",
        shortlist=30, read_all=True, compare_to="cag_longcontext",
    ),
    # vs cag_longcontext: read_all False -> top_k 5. Isolates "does ranking to
    # a small window beat reading the whole shortlist".
    "rag_topk": ModeSpec(
        "rag_topk", "RAG top-k", "off", "full", "flat",
        shortlist=50, read_all=False, window=5, compare_to="cag_longcontext",
    ),
    # vs rag_topk: ranker flat -> memory. This is the arm formerly mislabelled
    # `hipporag_proxy`; it contains no HippoRAG component and is named for what
    # it is.
    "memory_ranker": ModeSpec(
        "memory_ranker", "Memory ranker", "off", "full", "memory",
        shortlist=50, read_all=False, window=5, compare_to="rag_topk",
    ),
    # vs rag_topk: ranker flat -> graph.
    "tracecag": ModeSpec(
        "tracecag", "TRACE-CAG", "off", "full", "graph",
        shortlist=50, read_all=False, window=5, compare_to="rag_topk",
    ),
    # vs rag_topk: retriever shared -> hipporag. HippoRAG's retrieval is the
    # method, so it does not use the shared retriever.
    "hipporag": ModeSpec(
        "hipporag", "HippoRAG", "off", "full", "flat",
        shortlist=50, read_all=False, window=5, retriever="hipporag", compare_to="rag_topk",
    ),
    # vs tracecag: retriever shared -> decomposed.
    "tracecag_decomposed": ModeSpec(
        "tracecag_decomposed", "TRACE-CAG + decomposition", "off", "full", "graph",
        shortlist=50, read_all=False, window=5, retriever="decomposed", compare_to="tracecag",
    ),
    # Declared add-ons, no longer hidden inside every arm.
    "tracecag_ircot": ModeSpec(
        "tracecag_ircot", "TRACE-CAG + IRCoT", "off", "full", "graph",
        shortlist=50, read_all=False, window=5, enable_ircot=True, compare_to="tracecag",
    ),
    # IRCoT on the ranker that keeps the retriever's order. Measured at n=200,
    # IRCoT's value is mostly in rescuing failed retrieval: with it the reader
    # scored F1 0.228 on questions whose support chain never reached the window,
    # without it 0.094. So it belongs on top of the best coverage, not instead
    # of it, and this arm is the pair that measures that.
    "rag_topk_ircot": ModeSpec(
        "rag_topk_ircot", "RAG top-k + IRCoT", "off", "full", "flat",
        shortlist=50, read_all=False, window=5, enable_ircot=True, compare_to="rag_topk",
    ),
    "rag_topk_ircot_think_guess": ModeSpec(
        "rag_topk_ircot_think_guess", "RAG top-k + IRCoT + reasoning, no abstain",
        "off", "full", "flat", shortlist=50, read_all=False, window=5,
        enable_ircot=True, reasoning="low", allow_abstain=False,
        compare_to="rag_topk_ircot_think",
    ),
    # The fair baselines: the same reader policy as the final configuration (reasoning on, no abstaining). Measured at
    # n=500, `rag_topk` and `cag_longcontext` answered "unknown" to 58% and 70% of questions -- 200 of CAG's with the
    # answer string in its own context -- so their gap to the system was mostly the policy, not retrieval or reading.
    # vs rag_topk_ircot_think_guess: enable_ircot True -> False. The final configuration is two fields from this
    # (enable_ircot, ircot_corpus): exactly what TRACE-CAG adds on top of a standard top-5 reader.
    "rag_topk_think_guess": ModeSpec(
        "rag_topk_think_guess", "RAG top-k + reasoning, no abstain", "off", "full", "flat",
        shortlist=50, read_all=False, window=5, reasoning="low", allow_abstain=False,
        compare_to="rag_topk_ircot_think_guess",
    ),
    # vs rag_topk_think_guess: read_all False -> True, i.e. CAG-style reading of the whole 50-passage shortlist.
    "cag_longcontext_think_guess": ModeSpec(
        "cag_longcontext_think_guess", "CAG (long context) + reasoning, no abstain", "off", "full", "flat",
        shortlist=50, read_all=True, reasoning="low", allow_abstain=False, compare_to="rag_topk_think_guess",
    ),
    "rag_topk_ircot_think_guess_b640": ModeSpec(
        "rag_topk_ircot_think_guess_b640", "... + reasoning budget 640",
        "off", "full", "flat", shortlist=50, read_all=False, window=5,
        enable_ircot=True, reasoning="low", allow_abstain=False, reasoning_budget=640,
        compare_to="rag_topk_ircot_think_guess",
    ),
    "rag_topk_ircot_think_guess_cx": ModeSpec(
        "rag_topk_ircot_think_guess_cx", "... + IRCoT bridge over the corpus",
        "off", "full", "flat", shortlist=50, read_all=False, window=5,
        enable_ircot=True, reasoning="low", allow_abstain=False, ircot_corpus=True,
        compare_to="rag_topk_ircot_think_guess",
    ),
    # vs rag_topk_ircot_think_guess_cx: cache_policy off -> on. The cache arms above (`tracecag_cached`, the controller
    # ablation) run the older graph-ranker pipeline without IRCoT, so cost and speed from the cache and accuracy from the
    # final configuration were measured on two different systems. This is the final configuration with the cache on, so
    # all three axes can be read off one system; run it with --cache-repeats 2 (cold pass, then warm pass).
    "rag_topk_ircot_think_guess_cx_cached": ModeSpec(
        "rag_topk_ircot_think_guess_cx_cached", "... + answer cache (L0/L1, certified)",
        "on", "full", "flat", shortlist=50, read_all=False, window=5,
        enable_ircot=True, reasoning="low", allow_abstain=False, ircot_corpus=True,
        compare_to="rag_topk_ircot_think_guess_cx",
    ),
    # vs rag_topk_ircot_think_guess_cx: ircot_rounds 1 -> 2 (and 3 for the chain after it).
    "rag_topk_ircot_think_guess_cx_r2": ModeSpec(
        "rag_topk_ircot_think_guess_cx_r2", "... + 2 IRCoT rounds",
        "off", "full", "flat", shortlist=50, read_all=False, window=5,
        enable_ircot=True, reasoning="low", allow_abstain=False, ircot_corpus=True, ircot_rounds=2,
        compare_to="rag_topk_ircot_think_guess_cx",
    ),
    "rag_topk_ircot_think_guess_cx_r3": ModeSpec(
        "rag_topk_ircot_think_guess_cx_r3", "... + 3 IRCoT rounds",
        "off", "full", "flat", shortlist=50, read_all=False, window=5,
        enable_ircot=True, reasoning="low", allow_abstain=False, ircot_corpus=True, ircot_rounds=3,
        compare_to="rag_topk_ircot_think_guess_cx_r2",
    ),
    # vs ..._cx_r2: ircot_bridge_k 2 -> 1 (the rank-2 bridge passage was mostly noise).
    "rag_topk_ircot_think_guess_cx_r2_k1": ModeSpec(
        "rag_topk_ircot_think_guess_cx_r2_k1", "... + 2 IRCoT rounds, 1 passage per hop",
        "off", "full", "flat", shortlist=50, read_all=False, window=5,
        enable_ircot=True, reasoning="low", allow_abstain=False, ircot_corpus=True, ircot_rounds=2, ircot_bridge_k=1,
        compare_to="rag_topk_ircot_think_guess_cx_r2",
    ),
    # vs ..._cx_r2_k1: ircot_rounds 2 -> 3.
    "rag_topk_ircot_think_guess_cx_r3_k1": ModeSpec(
        "rag_topk_ircot_think_guess_cx_r3_k1", "... + 3 IRCoT rounds, 1 passage per hop",
        "off", "full", "flat", shortlist=50, read_all=False, window=5,
        enable_ircot=True, reasoning="low", allow_abstain=False, ircot_corpus=True, ircot_rounds=3, ircot_bridge_k=1,
        compare_to="rag_topk_ircot_think_guess_cx_r2_k1",
    ),
    "rag_topk_ircot_think_guess_cx_rb": ModeSpec(
        "rag_topk_ircot_think_guess_cx_rb", "... + reasoning on the bridge entity",
        "off", "full", "flat", shortlist=50, read_all=False, window=5,
        enable_ircot=True, reasoning="low", allow_abstain=False, ircot_corpus=True,
        ircot_reasoning="low", compare_to="rag_topk_ircot_think_guess_cx",
    ),
    # Reasoning. The window sweep ruled retrieval out as the binding constraint:
    # coverage rose 0.235 -> 0.440 while F1 FELL 0.294 -> 0.252 (p=0.0136), and
    # both reader conditionals fell with it. What is left is the reader, and it
    # has been answering multi-hop questions with thinking switched off.
    "rag_topk_ircot_think": ModeSpec(
        "rag_topk_ircot_think", "RAG top-k + IRCoT + reasoning", "off", "full", "flat",
        shortlist=50, read_all=False, window=5, enable_ircot=True,
        # "low", not "default": probed against Groq 2026-10-10, `default` behaves
        # exactly like `none` (5 completion tokens, empty reasoning field) while
        # low/medium/high all produce ~89 completion tokens and a 351-386 char
        # `message.reasoning`. All three cost the same, so take the cheapest.
        reasoning="low", compare_to="rag_topk_ircot",
    ),
    # Window sweep. The shortlist is 50 and holds the answer string for 0.520 of
    # questions and the whole support chain for 0.530, but a window of 5 shows
    # the reader 0.315 / 0.265 -- the pipeline retrieves the evidence and then
    # discards 90% of it. Both endpoints are measured and disagree: window 5
    # reads well but cannot see (F1 0.294, F1-given-chain 0.59-0.68), window 50
    # sees but reads badly (F1 0.200, F1-given-chain 0.332). Nobody has measured
    # between them, and `window` is already a declared field.
    "rag_topk_w10_ircot": ModeSpec(
        "rag_topk_w10_ircot", "RAG top-10 + IRCoT", "off", "full", "flat",
        shortlist=50, read_all=False, window=10, enable_ircot=True, compare_to="rag_topk_ircot",
    ),
    "rag_topk_w20_ircot": ModeSpec(
        "rag_topk_w20_ircot", "RAG top-20 + IRCoT", "off", "full", "flat",
        shortlist=50, read_all=False, window=20, enable_ircot=True, compare_to="rag_topk_ircot",
    ),
    # Retrieval ablation. Measured offline on 200 questions, the cross-encoder
    # stage lifts all-support@5 from 0.175 to 0.260 -- the ceiling on reader F1 --
    # so it is on everywhere and this arm is what pays for that claim inside a
    # single run instead of across two.
    "rag_topk_norerank": ModeSpec(
        "rag_topk_norerank", "RAG top-k, fusion only", "off", "full", "flat",
        shortlist=50, read_all=False, window=5, rerank=False, compare_to="rag_topk",
    ),
    # Cache arms. Quality is measured with cache off everywhere else, so these
    # exist to measure the cache, not to flatter the quality numbers.
    "tracecag_cached": ModeSpec(
        "tracecag_cached", "TRACE-CAG + cache", "on", "full", "graph",
        shortlist=50, read_all=False, window=5, compare_to="tracecag",
    ),
    "l2_only": ModeSpec("l2_only", "L2 only", "off", "full", "graph", enable_l0=False, enable_l1=False, enable_patch=False, enable_recheck=False),
    "exact_cache": ModeSpec("exact_cache", "Exact cache (L0)", "on", "full", "graph", enable_l1=False, enable_patch=False),
    "l0_l1_no_certificate": ModeSpec("l0_l1_no_certificate", "L0+L1 without certificate", "on", "full", "graph", require_certificate=False),
    "l0_l1_certificate": ModeSpec("l0_l1_certificate", "L0+L1 certificate", "on", "full", "graph", enable_patch=False),
}

def _tutor(name: str, label: str, parent: str = "", *, kg: bool = True, expansion: bool = True, mode: str = "off",
           traversal: bool = False, learner: str = "opp_a", state_policy: str = "", bridge: str = "off", repeat: int = 0) -> ModeSpec:
    return ModeSpec(
        name, label, "off", "full", "flat", task="tutor", kg_enabled=kg, kg_expansion=expansion, learner_state_mode=mode,
        kg_mastery_traversal=traversal, learner=learner, compare_to=parent,
        state_policy=state_policy, diag_bridge=bridge, repeat=repeat,
    )


# Tutor arms, a star rather than a chain: each differs in exactly one field from the parent named (5.7.3).
# `kg_enabled=False` cuts kg_expand_node whatever `kg_expansion` says, so the first pair isolates the whole graph layer.
MODES.update({
    "tutor_kg_off": _tutor("tutor_kg_off", "Tutor, KG off", kg=False),
    "tutor_kg_on": _tutor("tutor_kg_on", "Tutor, KG on", "tutor_kg_off"),
    "tutor_kg_dense": _tutor("tutor_kg_dense", "Tutor, KG without best-first expansion", "tutor_kg_on", expansion=False),
    "tutor_overlay": _tutor("tutor_overlay", "Tutor, KG + learner overlay", "tutor_kg_on", mode="read"),
    "tutor_traversal": _tutor("tutor_traversal", "Tutor, KG + mastery traversal", "tutor_overlay", mode="read", traversal=True),
    "tutor_traversal_b": _tutor("tutor_traversal_b", "Tutor, mastery traversal, learner B", "tutor_traversal", mode="read", traversal=True, learner="opp_b"),
})

def _pers(name: str, label: str, parent: str, policy: str, repeat: int = 0) -> ModeSpec:
    return _tutor(name, label, parent, mode="read", state_policy=policy, bridge="closed", repeat=repeat)


# Aligned-state arms (5.7.10), a star around `tutor_pers_weak`: strong changes the state of the sentence's root concept, placebo
# points the hint at another sentence's concept, the repeat re-asks the same arm.
MODES.update({
    "tutor_pers_weak": _pers("tutor_pers_weak", "Tutor, bridge on, learner weak on the error's concept", "", "weak_g"),
    "tutor_pers_strong": _pers("tutor_pers_strong", "Tutor, bridge on, learner strong on the error's concept", "tutor_pers_weak", "strong_g"),
    "tutor_pers_placebo": _pers("tutor_pers_placebo", "Tutor, bridge on, hint points at another sentence's concept", "tutor_pers_weak", "placebo_g"),
    "tutor_pers_weak_repeat": _pers("tutor_pers_weak_repeat", "Tutor, as weak, asked again (noise floor)", "tutor_pers_weak", "weak_g", repeat=1),
})


def _diag(name: str, label: str, parent: str, prompt: str, mapper: str) -> ModeSpec:
    return ModeSpec(
        name, label, "off", "full", "flat", task="diag", kg_enabled=False, kg_expansion=False, compare_to=parent,
        diagnosis_prompt=prompt, root_cause_mapper=mapper,
    )


# Diagnosis-bridge arms (5.7.8), a star as well; each differs from its parent in exactly one field.
MODES.update({
    "diag_v1_shipped": _diag("diag_v1_shipped", "Diagnosis v1, shipped map", "", "v1", "shipped"),
    "diag_v1_map": _diag("diag_v1_map", "Diagnosis v1, pinned label map", "diag_v1_shipped", "v1", "label_map"),
    "diag_closed_map": _diag("diag_closed_map", "Diagnosis closed labels, pinned label map", "diag_v1_map", "closed", "label_map"),
    "diag_v1_linker": _diag("diag_v1_linker", "Diagnosis v1, TF-IDF linker (exploratory)", "diag_v1_map", "v1", "linker"),
})

PROFILES = {
    # The headline comparison: CAG baseline against everything, one variable at
    # a time.
    "fair_compare": ("cag_longcontext", "rag_topk", "memory_ranker", "tracecag"),
    "fair_compare_full": ("cag_longcontext", "rag_topk", "memory_ranker", "tracecag", "hipporag", "tracecag_decomposed"),
    "cag_vs_decomposed": ("cag_longcontext", "tracecag_decomposed"),
    "cag_context_sweep": ("cag_ctx10", "cag_ctx30", "cag_longcontext"),
    "fair_reading": ("rag_topk_think_guess", "cag_longcontext_think_guess"),
    "addons": ("tracecag", "tracecag_ircot"),
    # Cheap on purpose: two 775-token arms, ~310k input tokens at n=200, against
    # a measured ceiling of 200k input tokens per day per organization.
    "rerank_ablation": ("rag_topk", "rag_topk_norerank"),
    "ircot_ablation": ("rag_topk", "rag_topk_ircot"),
    "window_sweep": ("rag_topk_ircot", "rag_topk_w10_ircot", "rag_topk_w20_ircot"),
    "reasoning_ablation": ("rag_topk_ircot", "rag_topk_ircot_think"),
    "budget_ablation": ("rag_topk_ircot_think_guess", "rag_topk_ircot_think_guess_b640"),
    "ircot_bridge_k_ablation": (
        "rag_topk_ircot_think_guess_cx", "rag_topk_ircot_think_guess_cx_r2",
        "rag_topk_ircot_think_guess_cx_r2_k1", "rag_topk_ircot_think_guess_cx_r3_k1",
    ),
    "ircot_rounds_ablation": (
        "rag_topk_ircot_think_guess_cx", "rag_topk_ircot_think_guess_cx_r2", "rag_topk_ircot_think_guess_cx_r3",
    ),
    "ircot_corpus_ablation": ("rag_topk_ircot_think_guess", "rag_topk_ircot_think_guess_cx"),
    "bridge_reasoning_ablation": ("rag_topk_ircot_think_guess_cx", "rag_topk_ircot_think_guess_cx_rb"),
    "cache_effect": ("tracecag", "tracecag_cached"),
    "final_system_cache": ("rag_topk_ircot_think_guess_cx", "rag_topk_ircot_think_guess_cx_cached"),
    "core": ("tracecag",),
    "kg_tutor": ("tutor_kg_off", "tutor_kg_on", "tutor_kg_dense", "tutor_overlay", "tutor_traversal", "tutor_traversal_b"),
    "diag_bridge": ("diag_v1_shipped", "diag_v1_map", "diag_closed_map", "diag_v1_linker"),
    "kg_tutor_onoff": ("tutor_kg_off", "tutor_kg_on"),
    "kg_tutor_dense": ("tutor_kg_dense",),
    "kg_tutor_learner": ("tutor_overlay", "tutor_traversal", "tutor_traversal_b"),
    "kg_tutor_personalization": ("tutor_pers_weak", "tutor_pers_strong", "tutor_pers_placebo", "tutor_pers_weak_repeat"),
    "controller_ablation": ("l2_only", "exact_cache", "l0_l1_no_certificate", "l0_l1_certificate", "tracecag_cached"),
}


def fairness_report(modes: list["ModeSpec"]) -> dict[str, object]:
    """What varies between each arm and the arm it claims to be one step from.

    A delta is attributable only when the two arms it compares differ in one
    field. The old profile varied two or three at once and reported nothing
    about it, so `cag_vanilla` vs `hipporag_proxy` (ranker AND cache_policy)
    read as a ranker result. This goes into every run's JSON so a reader can
    see what was held constant instead of trusting that it was.
    """
    by_name = {mode.name: mode for mode in modes}
    if len(modes) < 2:
        return {"comparisons": [], "all_attributable": True, "n_modes": len(modes)}

    keys = list(modes[0].comparable_fields().keys())

    def diff(a: "ModeSpec", b: "ModeSpec") -> dict[str, list[str]]:
        fa, fb = a.comparable_fields(), b.comparable_fields()
        shared = [k for k in keys if k in fa and k in fb]
        return {k: [str(fa[k]), str(fb[k])] for k in shared if str(fa[k]) != str(fb[k])}

    comparisons = []
    for mode in modes:
        parent = by_name.get(mode.compare_to)
        if parent is None or parent.name == mode.name:
            continue
        d = diff(parent, mode)
        comparisons.append({
            "from": parent.name, "to": mode.name,
            "varying": d, "n_varying": len(d), "attributable": len(d) == 1,
        })

    missing = [m.name for m in modes[1:] if m.compare_to and m.compare_to not in by_name]
    overall = {
        key: sorted({str(m.comparable_fields()[key]) for m in modes if key in m.comparable_fields()})
        for key in keys
        if len({str(m.comparable_fields()[key]) for m in modes if key in m.comparable_fields()}) > 1
    }
    return {
        "baseline": modes[0].name,
        "comparisons": comparisons,
        "all_attributable": all(c["attributable"] for c in comparisons) and not missing,
        "parents_not_in_run": missing,
        "overall_varying": overall,
        "n_modes": len(modes),
    }


def get_dataset(name: str) -> DatasetSpec:
    try:
        return DATASETS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown dataset: {name}") from exc


def get_modes(profile: str, requested: list[str] | None = None) -> list[ModeSpec]:
    names = requested or list(PROFILES.get(profile, ()))
    if not names:
        raise ValueError(f"Unknown or empty comparison profile: {profile}")
    try:
        return [MODES[name] for name in names]
    except KeyError as exc:
        raise ValueError(f"Unknown mode: {exc.args[0]}") from exc
