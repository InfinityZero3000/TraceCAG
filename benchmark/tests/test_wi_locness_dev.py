"""W&I+LOCNESS dev split (docs/TRACE_CAG.md 5.7.8).

Blindness: no assertion here may echo a dev sentence, so failures compare counts, never texts.
Constructed lines only; the real-file tests read dev files only through the builder.
"""
import json
import shutil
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
TRAIN_MANIFEST = json.loads((wl.DATA_DIR / "wi_locness_dataset.json").read_text(encoding="utf-8"))
HAVE_DATA = all((M2_DIR / wl.m2_name(lvl, sp)).exists() for lvl in wl.LEVELS for sp in wl.SPLITS)
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="W&I+LOCNESS not downloaded")


def _sent(sid, tokens, etype="R:DET", level="A"):
    lvl, split, idx = sid.split(".")
    return wl.M2Sentence(sid, lvl, int(idx), tuple(tokens), (wl.M2Edit(0, 1, etype, "Some"),), False)


def test_parse_uses_split_in_ids(tmp_path):
    path = tmp_path / "B.dev.gold.bea19.m2"
    path.write_text("S a b c d e\nA 1 2|||R:DET|||x|||REQUIRED|||-NONE-|||0\n\nS f g h i j\nA -1 -1|||noop|||-NONE-|||REQUIRED|||-NONE-|||0\n", encoding="utf-8")
    assert [s.source_id for s in wl.parse_m2(path, CMAP, "dev")] == ["B.dev.0", "B.dev.1"]
    assert wl.parse_m2(path, CMAP)[0].source_id == "B.train.0"


def test_train_overlap_is_excluded_after_length_and_counted_separately():
    train = [_sent("A.train.0", ["The", "dog", "is", "here", "now"])]
    keys = wl.train_overlap_keys(train)
    dev = [
        _sent("A.dev.0", ["the", "dog", "is", "here", "now", "."]),
        _sent("A.dev.1", ["The", "dog", "is", "here", "now"]),
        _sent("B.dev.0", ["a", "cat", "is", "here", "now"], level="B"),
        _sent("B.dev.1", ["the", "dog"], level="B"),
    ]
    pools, counts = wl.select_pools(dev, CMAP, keys)
    assert [r["id"] for r in pools["error"]["B"]] == ["B.dev.0"] and pools["error"]["A"] == []
    assert counts["train_overlap"] == 2 and counts["length"] == 1 and counts["duplicate"] == 0
    assert counts["train_overlap_also_exact_text"] == 1


def test_train_counts_have_no_overlap_keys():
    _, counts = wl.select_pools([_sent("A.train.0", ["a", "b", "c", "d", "e"])], CMAP)
    assert "train_overlap" not in counts


def _levels(n_a, n_b, n_c):
    return {lvl: [{"id": f"{lvl}.dev.{i}", "level": lvl} for i in range(n)] for lvl, n in zip("ABC", (n_a, n_b, n_c))}


def test_all_pool_size_nests_records_exhaustion_and_never_pads():
    rows, exhausted, available = wl.sample_pool(_levels(5, 9, 3), None)
    assert len(rows) == 17 and available == {"A": 5, "B": 9, "C": 3}
    assert [e["level"] for e in exhausted] == ["C", "A", "B"] and exhausted[0]["after_rows"] == 9
    assert {lvl: sum(r["level"] == lvl for r in rows) for lvl in "ABC"} == available
    for n in (3, 8):
        prefix, _, _ = wl.sample_pool(_levels(5, 9, 3), n)
        assert [r["id"] for r in prefix] == [r["id"] for r in rows[:n]]


def test_frozen_file_check_fails_closed_for_dev_too(tmp_path):
    for name in wl.FROZEN_SHA256:
        shutil.copy(wl.DATA_DIR / name, tmp_path / name)
    with (tmp_path / "grammar_rule_classes.json").open("a", encoding="utf-8") as f:
        f.write(" ")
    with pytest.raises(RuntimeError, match="grammar_rule_classes.json changed"):
        wl.build(tmp_path, tmp_path / "out", data_dir=tmp_path, split="dev")
    assert not (tmp_path / "out").exists()


def test_unknown_split_is_refused(tmp_path):
    with pytest.raises(ValueError):
        wl.build(tmp_path, tmp_path, split="test")


@needs_data
def test_train_rebuild_is_byte_identical(tmp_path):
    summary = wl.build(M2_DIR, tmp_path)
    assert summary["pools"]["error"]["sha256"] == "a126306c19df6aff89dd58c90f30175a48a605b7d3d31e16d2db04398eec4aa8"
    assert summary["pools"]["clean"]["sha256"] == TRAIN_MANIFEST["splits"]["clean"]["sha256"]
    assert wl.sha256_file(tmp_path / "error.jsonl") == summary["pools"]["error"]["sha256"]
    assert summary["exclusions"] == TRAIN_MANIFEST["exclusions"]


@needs_data
def test_real_dev_build_ids_nesting_disjointness_and_exhaustion(tmp_path):
    summary = wl.build(M2_DIR, tmp_path / "dev", split="dev")
    train = wl.build(M2_DIR, tmp_path / "train")
    dev_rows = {p: wl.load_wi_locness(tmp_path / "dev" / f"{p}.jsonl") for p in ("error", "clean")}
    train_rows = {p: wl.load_wi_locness(tmp_path / "train" / f"{p}.jsonl") for p in ("error", "clean")}
    assert summary["exclusions"]["train_overlap"] >= 0 and "train_overlap" not in train["exclusions"]
    for pool, rows in dev_rows.items():
        info = summary["pools"][pool]
        assert info["rows"] == len(rows) == sum(info["available_per_level"].values())
        assert all(r["id"].split(".")[1] == "dev" and r["id"].split(".")[0] == r["level"] for r in rows)
        assert [r["rank"] for r in rows] == list(range(len(rows)))
        assert {e["level"] for e in info["exhausted_levels"]} == set(wl.LEVELS)
        for n in (200, 500, 1000):
            assert [r["id"] for r in rows[:n]] == [r["id"] for r in rows][:n]
    assert [r["level"] for r in dev_rows["error"][:6]] == list("ABCABC")
    shared_ids = len({r["id"] for v in dev_rows.values() for r in v} & {r["id"] for v in train_rows.values() for r in v})
    dev_keys = {tuple(t for t, _ in wl.norm_tokens(r["tokens"])) for v in dev_rows.values() for r in v}
    train_keys = {tuple(t for t, _ in wl.norm_tokens(r["tokens"])) for v in train_rows.values() for r in v}
    shared_sentences = len(dev_keys & train_keys)
    assert shared_ids == 0 and shared_sentences == 0
    assert all(r["gold_concepts"] and any(e.get("usable") for e in r["edits"]) for r in dev_rows["error"])
    assert all(r["gold_concepts"] == [] and r["edits"] == [] for r in dev_rows["clean"])
    assert set(summary["annotator0_edit_types"]) <= set(CMAP["map"]) | {e["type"] for e in CMAP["excluded"]}
    assert "ABCN" not in json.dumps(summary) and "N.dev" not in json.dumps(summary)
