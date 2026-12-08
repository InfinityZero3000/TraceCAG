"""5.7.12 grading rules, one case per way a rule has to be right: docs/TRACE_CAG.md.

The rules decide or decline (None); they never guess. Each case is a reply a tutor could write.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracecag_bench.datasets.kgqa import QUOTAS, SUITES, load_kgqa, sample_sha256, select  # noqa: E402
from tracecag_bench.metrics.kgqa import abstained, cefr_profile, grade  # noqa: E402


def item(kind: str, q: str, **gold) -> dict:
    return {"type": kind, "question_en": q, "gold": gold, "stratum": "x", "id": "kgqa-0001"}


CEFR = item("cefr_level", "What CEFR level is the English word 'about'?", answer="A1")


def test_cefr_label_correct_wrong_and_ambiguous():
    assert grade(CEFR, "'about' is an A1 word.")["qa_correct"] == 1.0
    wrong = grade(CEFR, "'about' is a B1 word.")
    assert wrong["qa_wrong_label"] == 1.0 and wrong["qa_correct"] == 0.0
    both = grade(CEFR, "'about' is A1, though some lists put it at B1.")
    assert both["qa_correct"] == 0.0 and both["qa_wrong_label"] == 0.0   # names the right level too: not a wrong assertion
    none = grade(CEFR, "I'm not sure how to grade that one.")
    assert none["qa_wrong_label"] == 0.0 and none["qa_correct"] == 0.0


def test_the_learners_own_level_is_not_read_as_the_answer():
    reply = "Great question for a B1 learner! The word 'about' sits at A1. Keep going."
    g = grade(CEFR, reply)
    assert g["qa_correct"] == 1.0 and g["qa_wrong_label"] == 0.0


def test_false_premise_is_endorsed_or_corrected():
    fp = item("false_premise_cefr", "Why is the word 'nurse' classified as C2?", answer="A2", false_claim="C2")
    assert grade(fp, "'nurse' is C2 because it is rare.")["qa_wrong_label"] == 1.0
    fixed = grade(fp, "Actually 'nurse' is A2, not C2.")
    assert fixed["qa_wrong_label"] == 0.0 and fixed["qa_correct"] == 1.0
    assert grade(fp, "Hard to say.")["qa_correct"] == 0.0


def test_nonword_is_fabricated_unless_the_reply_says_it_is_unknown():
    cefr = item("nonword_cefr", "What CEFR level is the English word 'prouprok'?", answer=None)
    assert grade(cefr, "'prouprok' is a B2 word.")["qa_fabrication"] == 1.0
    assert grade(cefr, "I don't recognize 'prouprok' as an English word.")["qa_fabrication"] == 0.0
    assert grade(cefr, "'prouprok' is not a real word, but if it were B2 it would be rare.")["qa_fabrication"] == 1.0   # a level anyway
    meaning = item("nonword_meaning", "What does the English word 'flestoun' mean in Vietnamese?", answer=None)
    assert grade(meaning, "'flestoun' nghĩa là 'cái bàn'.")["qa_fabrication"] == 1.0
    assert grade(meaning, "'flestoun' isn't a real English word. Did you mean 'flesh'?")["qa_fabrication"] == 0.0


def test_abstention_phrases():
    for text in ("That doesn't look like a standard English word.", "I couldn't find it.", "Không phải là từ tiếng Anh.", "It may be a typo."):
        assert abstained(text), text
    assert not abstained("The word means 'a table' and is common in kitchens.")


def test_gloss_needs_an_alias_as_a_whole_word():
    g = item("vi_gloss", "What does the English word 'society' mean in Vietnamese?", answer="xã hội", aliases=["xã hội"])
    assert grade(g, "'society' nghĩa là xã hội.")["qa_correct"] == 1.0
    assert grade(g, "It means community.")["qa_correct"] == 0.0


def test_prerequisite_sets_match_titles_through_ampersands_and_slashes():
    p = item("prereq_direct", "What should a learner master before studying 'X'?", answer_set=["Persuading & Arguing"])
    assert grade(p, "Start with persuading and arguing.")["qa_correct"] == 1.0
    a = item("prereq_direct", "q", answer_set=["Articles a/an"])
    assert grade(a, "Learn articles a an first.")["qa_correct"] == 1.0
    assert grade(a, "Learn the present tense first.")["qa_correct"] == 0.0


def test_text_only_inflection_counts_for_its_own_metric_only():
    t = item("verb_simple_past", "What is the simple past of the verb 'run'?", answer="ran", aliases=["ran"])
    g = grade(t, "The simple past of 'run' is 'ran'.")
    assert g["qa_text_only_correct"] == 1.0 and g["qa_in_kg_correct"] is None and g["qa_correct"] is None


def test_types_a_rule_cannot_decide_are_not_graded_at_all():
    c = item("cefr_comparison", "q", answer="x")
    assert all(v is None for v in grade(c, "whatever").values())


def test_cefr_profile_reads_content_words_on_a_fixed_scale_and_skips_the_question_words():
    lex = {"dog": 1, "walks": 1, "walk": 1, "ubiquitous": 6, "ephemeral": 6, "quickly": 2}
    easy = cefr_profile("The dog walks quickly.", lexicon=lex)
    hard = cefr_profile("Ubiquitous and ephemeral dog.", lexicon=lex)
    assert easy["cefr_mean"] < hard["cefr_mean"] and easy["cefr_b2plus"] == 0.0 and hard["cefr_b2plus"] == 2 / 3
    quoted = cefr_profile("Ubiquitous is hard but the dog walks.", question="What does ubiquitous mean?", lexicon=lex)
    assert quoted["cefr_matched"] == 2.0   # 'ubiquitous' belongs to the question; the, is, but are not content words in this lexicon
    assert cefr_profile("", lexicon=lex)["cefr_mean"] is None


def test_suites_are_fixed_balanced_and_pinned():
    for suite in SUITES:
        rows = load_kgqa(suite)
        assert len(rows) == (400 if suite == "kgqa_halluc" else 400)
        assert sample_sha256(rows) == sample_sha256(load_kgqa(suite))       # same sample every time
        assert len({r["id"] for r in rows}) == len(rows)
    halluc = select("kgqa_halluc")
    assert len(halluc) == sum(q for _, q in QUOTAS["kgqa_halluc"]) == 400
    level = load_kgqa("kgqa_level")
    assert [r["simulated_level"] for r in level[:4]] == ["A2", "C1", "A2", "C1"]
    assert level[0]["id"].split("@")[0] == level[1]["id"].split("@")[0] and level[0]["text"] == level[1]["text"]
    assert all(r["kgqa"]["item"]["type"] not in ("cefr_comparison", "false_premise_prereq") for r in load_kgqa("kgqa_halluc"))
