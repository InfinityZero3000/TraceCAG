"""W&I+LOCNESS builder (docs/TRACE_CAG.md 5.7.1).

The excerpt below is verbatim from A.train.gold.bea19.m2 (licence clause 6: under 100 words);
the annotator-1 line, the unknown type and the `-NONE-` correction are constructed and marked.
"""
import sys
from pathlib import Path

import pytest

MODEL_DEV = Path(__file__).resolve().parents[2]
BENCH = MODEL_DEV / "benchmark"
if str(BENCH) not in sys.path:
    sys.path.insert(0, str(BENCH))

from tracecag_bench.datasets import wi_locness as wl  # noqa: E402

M2_DIR = MODEL_DEV / "datasets" / "benchmarks" / "wi_locness" / "wi+locness" / "m2"
CMAP = wl.load_concept_map()

EXCERPT = """S Despite of it is an industrial city , there are many shops and department stores .
A 0 1|||R:PREP|||Although|||REQUIRED|||-NONE-|||0
A 1 2|||U:PREP||||||REQUIRED|||-NONE-|||0

S It has a high density population because its small territory .
A 4 4|||M:PUNCT|||-|||REQUIRED|||-NONE-|||0
A 7 7|||M:PREP|||of|||REQUIRED|||-NONE-|||0

S I was watching most of the matches .
A 1 3|||R:VERB:TENSE|||watched|||REQUIRED|||-NONE-|||0
A 1 3|||R:VERB:TENSE|||was watching|||REQUIRED|||-NONE-|||1

S Everyone has his own plans .
A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0

S Perhaps you think it 's only a sport .
A -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0

S Nobody wo n't regret it .
A 1 3|||R:OTHER|||will|||REQUIRED|||-NONE-|||0

S But now not .
A 1 3|||R:WO|||not now|||REQUIRED|||-NONE-|||0
"""


@pytest.fixture
def parsed(tmp_path):
    path = tmp_path / "A.train.gold.bea19.m2"
    path.write_text(EXCERPT, encoding="utf-8")
    return wl.parse_m2(path, CMAP)


def test_parse_keeps_annotator_zero_only_and_reads_level_from_filename(parsed):
    assert [s.source_id for s in parsed][:3] == ["A.train.0", "A.train.1", "A.train.2"]
    assert all(s.level == "A" for s in parsed)
    watching = parsed[2]
    assert [(e.start, e.end, e.correction) for e in watching.edits] == [(1, 3, "watched")]
    assert parsed[3].noop and parsed[3].edits == ()
    assert parsed[0].edits[1].correction == "" and parsed[0].edits[1].type == "U:PREP"


def test_none_correction_is_a_deletion(tmp_path):
    path = tmp_path / "B.train.gold.bea19.m2"
    path.write_text("S a b c d e\nA 1 2|||U:DET|||-NONE-|||REQUIRED|||-NONE-|||0\n", encoding="utf-8")
    assert wl.parse_m2(path, CMAP)[0].edits[0].correction == ""


def test_unknown_type_fails_closed_and_names_the_type(tmp_path):
    path = tmp_path / "A.train.gold.bea19.m2"
    path.write_text("S a b c d e\nA 1 2|||R:INVENTED|||x|||REQUIRED|||-NONE-|||0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="R:INVENTED"):
        wl.parse_m2(path, CMAP)


def test_unknown_type_of_another_annotator_is_not_read(tmp_path):
    path = tmp_path / "A.train.gold.bea19.m2"
    path.write_text("S a b c d e\nA 1 2|||R:INVENTED|||x|||REQUIRED|||-NONE-|||1\n", encoding="utf-8")
    assert wl.parse_m2(path, CMAP)[0].edits == ()


@pytest.mark.parametrize(
    "tokens, expected",
    [
        ("Nobody wo n't regret it .", "Nobody won't regret it."),
        ("Perhaps you think it 's only a sport .", "Perhaps you think it's only a sport."),
        ("He said \" go home \" , then left ( quickly ) $ 5 !", 'He said "go home", then left (quickly) $5!'),
        ("It is 50 % off", "It is 50% off"),
    ],
)
def test_detokenise(tokens, expected):
    assert wl.detokenise(tokens.split(" ")) == expected


def test_rows_text_and_gold_for_multi_edit_sentence(parsed):
    row = wl.sentence_row(parsed[0], CMAP)
    assert row["text"] == "Despite of it is an industrial city, there are many shops and department stores."
    assert row["corrected_text"].startswith("Although it is an industrial city")
    assert [lab["type"] for lab in row["gold_labels"]] == ["R:PREP", "U:PREP"]
    assert row["gold_concepts"] == sorted(set(CMAP["map"]["R:PREP"]) | set(CMAP["map"]["U:PREP"]))
    assert all(e["usable"] for e in row["edits"])


def test_same_type_twice_is_one_label_and_excluded_edit_is_not_a_label(parsed):
    row = wl.sentence_row(parsed[1], CMAP)
    assert [e["status"] for e in row["edits"]] == ["excluded", "mapped"]
    assert [lab["type"] for lab in row["gold_labels"]] == ["M:PREP"]
    sentence = wl.M2Sentence("A.train.9", "A", 9, parsed[0].tokens, parsed[0].edits + (wl.M2Edit(5, 6, "R:PREP", "x"),), False)
    assert [lab["type"] for lab in wl.sentence_row(sentence, CMAP)["gold_labels"]] == ["R:PREP", "U:PREP"]


def test_windows_replacement_uses_context_on_both_sides(parsed):
    edit = wl.sentence_row(parsed[2], CMAP)["edits"][0]
    assert edit["c"] == ["watched"] and (edit["left"], edit["right"]) == ("i", "most")
    assert edit["windows"] == [["i", "watched"], ["watched", "most"]]


def test_windows_drop_missing_sides_deletions_and_windows_already_in_the_learner_sentence(parsed):
    row = wl.sentence_row(parsed[0], CMAP)
    replace, delete = row["edits"]
    assert replace["windows"] == [["although", "it"]]
    assert delete["c"] == [] and delete["windows"] == [["although", "it"]]
    unchanged = wl.M2Sentence("A.train.9", "A", 9, ("it", "is", "fine", "here", "today"), (wl.M2Edit(1, 2, "R:VERB:TENSE", "is"),), False)
    edit = wl.sentence_row(unchanged, CMAP)["edits"][0]
    assert edit["windows"] == [] and edit["usable"] is False


def test_clitic_is_merged_into_previous_token_before_normalising():
    assert [t for t, _ in wl.norm_tokens(["Nobody", "wo", "n't", "regret", "it", "."])] == ["nobody", "won't", "regret", "it"]
    assert wl.norm_tokens(["wo", "n't"])[0][1] == frozenset({0, 1})


def test_clean_sentence_has_empty_gold_and_goes_to_clean_pool(parsed):
    row = wl.sentence_row(parsed[3], CMAP)
    assert row["gold_labels"] == [] and row["gold_concepts"] == []
    pools, counts = wl.select_pools(parsed, CMAP)
    assert [r["id"] for r in pools["clean"]["A"]] == ["A.train.3", "A.train.4"]
    assert [r["id"] for r in pools["error"]["A"]] == ["A.train.0", "A.train.1", "A.train.2"]
    assert counts["length"] == 1 and counts["excluded_only"] == 1


def test_duplicates_after_normalisation_keep_the_smallest_id_and_unk_sentences_leave_every_pool():
    a = wl.M2Sentence("A.train.0", "A", 0, ("The", "dog", "is", "here", "now"), (wl.M2Edit(0, 1, "R:DET", "A"),), False)
    b = wl.M2Sentence("B.train.0", "B", 0, ("the", "dog", "is", "here", "now", "."), (wl.M2Edit(0, 1, "R:DET", "A"),), False)
    c = wl.M2Sentence("C.train.0", "C", 0, ("a", "cat", "is", "here", "now"), (wl.M2Edit(0, 1, "UNK", "a"), wl.M2Edit(1, 2, "R:NOUN:NUM", "cats")), False)
    pools, counts = wl.select_pools([c, b, a], CMAP)
    assert [r["id"] for r in pools["error"]["A"]] == ["A.train.0"]
    assert pools["error"]["B"] == [] and pools["error"]["C"] == []
    assert counts["duplicate"] == 1 and counts["unk"] == 1


def _levels(n_a, n_b, n_c):
    return {lvl: [{"id": f"{lvl}.train.{i}", "level": lvl} for i in range(n)] for lvl, n in zip("ABC", (n_a, n_b, n_c))}


def test_sampling_is_seeded_nested_and_balanced_by_level():
    big, ex_big, _ = wl.sample_pool(_levels(900, 900, 900), 1000)
    mid, _, _ = wl.sample_pool(_levels(900, 900, 900), 500)
    again, _, _ = wl.sample_pool(_levels(900, 900, 900), 1000)
    assert [r["id"] for r in big] == [r["id"] for r in again]
    assert [r["id"] for r in big[:500]] == [r["id"] for r in mid]
    assert [r["id"] for r in big[:200]] == [r["id"] for r in big[:500]][:200]
    assert [r["level"] for r in big[:6]] == list("ABCABC")
    counts = [sum(r["level"] == lvl for r in big[:200]) for lvl in "ABC"]
    assert max(counts) - min(counts) <= 1 and ex_big == []
    assert [r["rank"] for r in big[:3]] == [0, 1, 2]


def test_exhausted_level_is_reported_and_remaining_levels_keep_interleaving():
    rows, exhausted, available = wl.sample_pool(_levels(2, 5, 5), 12)
    assert [r["level"] for r in rows][:8] == list("ABCABCBC")
    assert exhausted[0] == {"level": "A", "after_rows": 4} and available["A"] == 2


@pytest.mark.skipif(not (M2_DIR / "A.train.gold.bea19.m2").exists(), reason="W&I+LOCNESS not downloaded")
def test_real_files_every_type_is_mapped_excluded_or_noop_and_build_is_consistent(tmp_path):
    mapped, excluded = set(CMAP["map"]), {e["type"] for e in CMAP["excluded"]}
    seen: set[str] = set()
    for lvl in wl.LEVELS:
        for s in wl.parse_m2(M2_DIR / f"{lvl}.train.gold.bea19.m2", CMAP):
            seen |= {e.type for e in s.edits}
    assert seen <= mapped | excluded
    assert len(mapped | excluded) == 55 and len(seen & mapped) + len(seen & excluded) == len(seen)

    summary = wl.build(M2_DIR, tmp_path)
    err = wl.load_wi_locness(tmp_path / "error.jsonl")
    clean = wl.load_wi_locness(tmp_path / "clean.jsonl")
    assert len(wl.load_wi_locness(tmp_path / "error.jsonl", 200)) == 200
    assert summary["pools"]["error"]["rows"] == len(err) and summary["pools"]["clean"]["rows"] == len(clean)
    assert all(r["gold_concepts"] and any(e.get("usable") for e in r["edits"]) for r in err)
    assert all(r["gold_concepts"] == [] and r["edits"] == [] for r in clean)
    assert {r["id"] for r in err}.isdisjoint({r["id"] for r in clean})
    assert [r["level"] for r in err[:6]] == list("ABCABC")
