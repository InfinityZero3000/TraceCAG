"""W&I+LOCNESS v2.1 train (5.7.1) and dev (5.7.8) sentences for the KG benchmark; protocol: docs/TRACE_CAG.md.

Pure Python. The ERRANT-to-concept map is read, never written: a type found in
neither `map` nor `excluded` raises, so a data surprise cannot be dropped silently.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

BUILDER_VERSION = "wi-locness-builder-1"
SEED = 42
LEVELS = ("A", "B", "C")
LEVEL_CEFR = {"A": "A2", "B": "B1", "C": "C1"}
MIN_TOKENS, MAX_TOKENS = 5, 60
POOL_SIZES = {"error": 3000, "clean": 1500}
DEV_POOL_SIZES = {"error": None, "clean": None}
SPLITS = ("train", "dev")

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
MAP_PATH = DATA_DIR / "errant_concept_map.json"
FROZEN_SHA256 = {
    "errant_concept_map.json": "953cf44327ab7514284cbbc4ef5498daa0c610e5f126603967c1c909937e4747",
    "grammar_rule_classes.json": "4a2e2328d6d1a038aface114f3a611f7586f52090be4d9511db48c585a1a84a4",
    "concept_mention_markers.json": "3762e228b15316de6ba476dec5890796c7f82ebb80d25e299e94e0c1552c08a4",
}

_CLITICS = frozenset({"n't", "'s", "'re", "'ve", "'ll", "'d", "'m"})
_NO_SPACE_BEFORE = frozenset({",", ".", ";", ":", "!", "?", ")", "]", "}", "%", "n't", "'s", "'re", "'ve", "'ll", "'d", "'m", "'"})
_NO_SPACE_AFTER = frozenset({"(", "[", "{", "$", "#"})
_TOKEN_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*")


@dataclass(frozen=True)
class M2Edit:
    start: int
    end: int
    type: str
    correction: str


@dataclass(frozen=True)
class M2Sentence:
    source_id: str
    level: str
    index: int
    tokens: tuple[str, ...]
    edits: tuple[M2Edit, ...]
    noop: bool


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_concept_map(path: Path = MAP_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_frozen_files(data_dir: Path = DATA_DIR) -> None:
    for name, want in FROZEN_SHA256.items():
        got = sha256_file(data_dir / name)
        if got != want:
            raise RuntimeError(f"{name} changed after the freeze: {got} != {want}")


def level_of(path: Path) -> str:
    return Path(path).name.split(".")[0]


def parse_m2(path: Path, concept_map: dict | None = None, split: str = "train") -> list[M2Sentence]:
    cmap = concept_map or load_concept_map()
    known = set(cmap["map"]) | {item["type"] for item in cmap["excluded"]} | {"noop"}
    level = level_of(path)
    sentences: list[M2Sentence] = []
    tokens: tuple[str, ...] | None = None
    edits: list[M2Edit] = []
    noop = False

    def flush() -> None:
        nonlocal tokens, edits, noop
        if tokens is not None:
            index = len(sentences)
            sentences.append(M2Sentence(f"{level}.{split}.{index}", level, index, tokens, tuple(edits), noop))
        tokens, edits, noop = None, [], False

    for line_no, raw in enumerate(Path(path).read_text(encoding="utf-8").split("\n"), 1):
        line = raw.rstrip("\r")
        if line.startswith("S "):
            flush()
            tokens = tuple(line[2:].split(" "))
        elif line.startswith("A "):
            if tokens is None:
                raise ValueError(f"{path}:{line_no}: edit before any sentence")
            fields = line[2:].split("|||")
            if len(fields) != 6:
                raise ValueError(f"{path}:{line_no}: expected 6 fields, got {len(fields)}")
            span, etype, correction, _required, _comment, annotator = fields
            if int(annotator) != 0:
                continue
            if etype not in known:
                raise ValueError(f"{path}:{line_no}: ERRANT type {etype!r} is in neither `map` nor `excluded`")
            if etype == "noop":
                noop = True
                continue
            start, end = (int(x) for x in span.split())
            edits.append(M2Edit(start, end, etype, "" if correction == "-NONE-" else correction))
        elif line.strip():
            raise ValueError(f"{path}:{line_no}: unrecognised line")
    flush()
    return sentences


def norm_tokens(tokens: list[str] | tuple[str, ...]) -> list[tuple[str, frozenset[int]]]:
    """Normalised tokens, each with the M2 token indices it came from (clitics merged into the previous token)."""
    groups: list[list[int]] = []
    for i, tok in enumerate(tokens):
        key = unicodedata.normalize("NFKC", tok).lower().replace("’", "'")
        if key in _CLITICS and groups:
            groups[-1].append(i)
        else:
            groups.append([i])
    out: list[tuple[str, frozenset[int]]] = []
    for group in groups:
        text = unicodedata.normalize("NFKC", "".join(tokens[i] for i in group)).lower().replace("’", "'")
        for match in _TOKEN_RE.findall(text):
            out.append((match, frozenset(group)))
    return out


def detokenise(tokens: list[str] | tuple[str, ...]) -> str:
    out: list[str] = []
    prev: str | None = None
    quote_open = prev_opened_quote = False
    for tok in tokens:
        opening = closing = False
        if tok == '"':
            opening, closing = not quote_open, quote_open
            quote_open = not quote_open
        glue = prev is None or closing or tok in _NO_SPACE_BEFORE or prev_opened_quote or prev in _NO_SPACE_AFTER
        out.append(tok if glue else " " + tok)
        prev, prev_opened_quote = tok, opening
    return "".join(out)


def apply_edits(tokens: tuple[str, ...], edits: tuple[M2Edit, ...]) -> tuple[list[str], list[tuple[int, int]]]:
    """Corrected tokens and each edit's span in corrected coordinates, in `edits` order sorted by (start, end)."""
    order = sorted(range(len(edits)), key=lambda i: (edits[i].start, edits[i].end, i))
    corrected: list[str] = []
    spans: dict[int, tuple[int, int]] = {}
    pos = 0
    for i in order:
        edit = edits[i]
        corrected.extend(tokens[pos:edit.start])
        first = len(corrected)
        corrected.extend(edit.correction.split())
        spans[i] = (first, len(corrected))
        pos = edit.end
    corrected.extend(tokens[pos:])
    return corrected, [spans[i] for i in range(len(edits))]


def _contains(seq: list[str], window: tuple[str, ...]) -> bool:
    n = len(window)
    return any(tuple(seq[i:i + n]) == window for i in range(len(seq) - n + 1))


def edit_windows(corrected_norm: list[tuple[str, frozenset[int]]], original_norm: list[str], span: tuple[int, int]) -> dict:
    cs, ce = span
    inside = [i for i, (_, src) in enumerate(corrected_norm) if any(cs <= s < ce for s in src)]
    if inside:
        first, last = inside[0], inside[-1]
        c = tuple(corrected_norm[i][0] for i in inside)
        left = first - 1 if first > 0 else None
        right = last + 1 if last + 1 < len(corrected_norm) else None
    else:
        c = ()
        before = [i for i, (_, src) in enumerate(corrected_norm) if min(src) < cs]
        left = before[-1] if before else None
        after = [i for i, (_, src) in enumerate(corrected_norm) if max(src) >= ce and (left is None or i > left)]
        right = after[0] if after else None
    lt = corrected_norm[left][0] if left is not None else None
    rt = corrected_norm[right][0] if right is not None else None
    if c:
        windows = ([(lt, *c)] if lt is not None else []) + ([(*c, rt)] if rt is not None else [])
    else:
        windows = [(lt, rt)] if lt is not None and rt is not None else []
    kept: list[tuple[str, ...]] = []
    for window in windows:
        if window not in kept and not _contains(original_norm, window):
            kept.append(window)
    return {"c": list(c), "left": lt, "right": rt, "windows": [list(w) for w in kept]}


def sentence_row(sentence: M2Sentence, cmap: dict) -> dict:
    mapping = cmap["map"]
    corrected, spans = apply_edits(sentence.tokens, sentence.edits)
    corrected_norm = norm_tokens(corrected)
    original_norm = [t for t, _ in norm_tokens(sentence.tokens)]
    edits = []
    labels: dict[str, list[str]] = {}
    for edit, span in zip(sentence.edits, spans):
        row = {"start": edit.start, "end": edit.end, "type": edit.type, "correction": edit.correction}
        if edit.type in mapping:
            row["status"] = "mapped"
            row["concepts"] = list(mapping[edit.type])
            row.update(edit_windows(corrected_norm, original_norm, span))
            row["usable"] = bool(row["windows"])
            labels.setdefault(edit.type, list(mapping[edit.type]))
        else:
            row["status"] = "excluded"
        edits.append(row)
    return {
        "id": sentence.source_id,
        "level": sentence.level,
        "simulated_level": LEVEL_CEFR[sentence.level],
        "text": detokenise(sentence.tokens),
        "tokens": list(sentence.tokens),
        "corrected_text": detokenise(corrected),
        "edits": edits,
        "gold_labels": [{"type": t, "accept": a} for t, a in labels.items()],
        "gold_concepts": sorted({c for a in labels.values() for c in a}),
    }


def interleave(by_level: dict[str, list]) -> tuple[list, list[dict]]:
    out: list = []
    exhausted: list[dict] = []
    pointer = {lvl: 0 for lvl in by_level}
    while any(pointer[lvl] < len(by_level[lvl]) for lvl in by_level):
        for lvl in LEVELS:
            if lvl in by_level and pointer[lvl] < len(by_level[lvl]):
                out.append(by_level[lvl][pointer[lvl]])
                pointer[lvl] += 1
                if pointer[lvl] == len(by_level[lvl]):
                    exhausted.append({"level": lvl, "after_rows": len(out)})
    return out, exhausted


def train_overlap_keys(train: list[M2Sentence]) -> tuple[frozenset, frozenset]:
    """Normalised-token keys and detokenised texts of every parsed train sentence (5.7.8 leakage check)."""
    return (frozenset(tuple(t for t, _ in norm_tokens(s.tokens)) for s in train),
            frozenset(detokenise(s.tokens) for s in train))


def select_pools(sentences: list[M2Sentence], cmap: dict, train_overlap: tuple[frozenset, frozenset] | None = None) -> tuple[dict, dict]:
    """Apply 5.7.1 exclusions and return ({pool: {level: [row]}}, counts); `train_overlap` adds the 5.7.8 dev exclusion after `length`."""
    counts = {"parsed": len(sentences), "length": 0, "duplicate": 0, "unk": 0, "excluded_only": 0, "no_edit_lines": 0}
    if train_overlap is not None:
        counts = {**counts, "train_overlap": 0, "train_overlap_also_exact_text": 0}
    ordered = sorted(sentences, key=lambda s: (LEVELS.index(s.level), s.index))
    seen: set[tuple[str, ...]] = set()
    pools: dict[str, dict[str, list[dict]]] = {"error": {l: [] for l in LEVELS}, "clean": {l: [] for l in LEVELS}}
    for s in ordered:
        if not MIN_TOKENS <= len(s.tokens) <= MAX_TOKENS:
            counts["length"] += 1
            continue
        key = tuple(t for t, _ in norm_tokens(s.tokens))
        if train_overlap is not None and key in train_overlap[0]:
            counts["train_overlap"] += 1
            counts["train_overlap_also_exact_text"] += detokenise(s.tokens) in train_overlap[1]
            continue
        if key in seen:
            counts["duplicate"] += 1
            continue
        seen.add(key)
        if any(e.type == "UNK" for e in s.edits):
            counts["unk"] += 1
            continue
        if s.noop and not s.edits:
            pools["clean"][s.level].append(sentence_row(s, cmap))
            continue
        if not s.edits:
            counts["no_edit_lines"] += 1
            continue
        row = sentence_row(s, cmap)
        if any(e["status"] == "mapped" and e["usable"] for e in row["edits"]):
            pools["error"][s.level].append(row)
        else:
            counts["excluded_only"] += 1
    return pools, counts


def sample_pool(levels: dict[str, list[dict]], size: int | None) -> tuple[list[dict], list[dict], dict[str, int]]:
    shuffled = {}
    for lvl, rows in levels.items():
        rows = sorted(rows, key=lambda r: int(r["id"].rsplit(".", 1)[1]))
        random.Random(SEED).shuffle(rows)
        shuffled[lvl] = rows
    merged, exhausted = interleave(shuffled)
    picked = merged[:size]
    for rank, row in enumerate(picked):
        row["rank"] = rank
    return picked, [e for e in exhausted if size is None or e["after_rows"] <= size], {l: len(r) for l, r in levels.items()}


def m2_name(level: str, split: str) -> str:
    return f"{level}.{split}.gold.bea19.m2"


def build(m2_dir: Path, out_dir: Path, data_dir: Path = DATA_DIR, split: str = "train", sizes: dict | None = None) -> dict:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    verify_frozen_files(data_dir)
    cmap = load_concept_map(data_dir / "errant_concept_map.json")
    parsed = {lvl: parse_m2(Path(m2_dir) / m2_name(lvl, split), cmap, split) for lvl in LEVELS}
    sentences = [s for lvl in LEVELS for s in parsed[lvl]]
    overlap = None
    if split == "dev":
        train = [s for lvl in LEVELS for s in parse_m2(Path(m2_dir) / m2_name(lvl, "train"), cmap)]
        overlap = train_overlap_keys(train)
    pools, counts = select_pools(sentences, cmap, overlap)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"exclusions": counts, "pools": {}}
    for pool, size in (sizes or (POOL_SIZES if split == "train" else DEV_POOL_SIZES)).items():
        rows, exhausted, available = sample_pool(pools[pool], size)
        path = out_dir / f"{pool}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        by_level = {l: sum(r["level"] == l for r in rows) for l in LEVELS}
        summary["pools"][pool] = {
            "file": path.name, "sha256": sha256_file(path), "rows": len(rows),
            "available_per_level": available, "rows_per_level": by_level, "exhausted_levels": exhausted,
        }
    if split == "dev":
        summary["parsed_sentences_per_level"] = {l: len(parsed[l]) for l in LEVELS}
        summary["noop_sentences"] = sum(s.noop for s in sentences)
        summary["annotator0_edit_types"] = dict(sorted(Counter(e.type for s in sentences for e in s.edits).items()))
        err = [json.loads(line) for line in (out_dir / "error.jsonl").read_text(encoding="utf-8").splitlines()] if "error" in summary["pools"] else []
        mapped = [e for r in err for e in r["edits"] if e["status"] == "mapped"]
        summary["error_split_edit_counts"] = {
            "edits": sum(len(r["edits"]) for r in err), "mapped": len(mapped), "mapped_unusable": sum(not e["usable"] for e in mapped),
            "by_type": dict(sorted(Counter(e["type"] for e in mapped).items())),
        }
    return summary


def write_dev_manifest(m2_dir: Path, out_dir: Path, manifest_path: Path, data_dir: Path = DATA_DIR) -> dict:
    """Build the dev split and record counts and hashes only, never sentence text."""
    summary = build(m2_dir, out_dir, data_dir, split="dev")
    source = {name: sha256_file(Path(m2_dir) / name) for lvl in LEVELS for name in (m2_name(lvl, "dev"), m2_name(lvl, "train"))}
    manifest = {
        "schema": 1, "builder_version": BUILDER_VERSION, "seed": SEED, "protocol": "docs/TRACE_CAG.md 5.7.8",
        "source": {"m2_files": source, "annotator": 0, "unused": "N (LOCNESS), ABCN.dev, N.dev"},
        "frozen_files": FROZEN_SHA256,
        "pool_sizes": {k: "all" for k in DEV_POOL_SIZES},
        "filter_order": ["length", "train_overlap (normalised token key equals a parsed train sentence)", "duplicate (within dev)", "UNK", "excluded_only"],
        **{k: v for k, v in summary.items() if k != "pools"},
        "splits": summary["pools"],
    }
    Path(manifest_path).write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def load_wi_locness(path: Path, n: int | None = None) -> list[dict]:
    """Rows in file order: the registered sampling is already the prefix order, so no shuffle here."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:n] if n is not None else rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=SPLITS, default="train")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[3] / "datasets" / "benchmarks" / "wi_locness"
    if args.split == "dev":
        result = write_dev_manifest(root / "wi+locness" / "m2", root / "splits-dev", DATA_DIR / "wi_locness_dev_dataset.json")
    else:
        result = build(root / "wi+locness" / "m2", root / "splits")
    print(json.dumps(result, indent=2))
