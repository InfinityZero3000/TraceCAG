"""Tier-1 knowledge-graph benchmark, 0 tokens; protocol: docs/TRACE_CAG.md 5.7.1, 5.7.2, 5.7.4, 5.7.5 (train) and 5.7.8 (dev).

    python -m benchmark.kg_offline --out reports/kg_offline_first
    python -m benchmark.kg_offline --out reports/kg_offline_dev --diagnosis-store <jsonl> --bridge-mode map|closed

Runs the shipped seed finder and best-first expansion on a COPY of the pinned snapshot, scores them against the
W&I+LOCNESS gold concepts, and writes `<out>/kg_offline/<date>.json` plus one row per date in `history.jsonl`.
Nothing is written unless every fatal check passes: a sha mismatch or a failed integrity check exits non-zero.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import gc
import hashlib
import json
import math
import os
import platform
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence
from unittest import mock

HERE = Path(__file__).resolve().parent
MODEL_DEV = HERE.parent
AI_SERVICE = MODEL_DEV.parent
for _p in (str(MODEL_DEV), str(AI_SERVICE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from benchmark.tracecag_bench.datasets import wi_locness as wl
    from benchmark.tracecag_bench.metrics.safety import wilson_interval
    from benchmark.tracecag_bench.reporting.paired import _bootstrap
    from benchmark.tracecag_bench.runtime import fake_learner_state as fls
except ImportError:  # inside pytest `benchmark` can resolve to benchmark/benchmark.py
    from tracecag_bench.datasets import wi_locness as wl
    from tracecag_bench.metrics.safety import wilson_interval
    from tracecag_bench.reporting.paired import _bootstrap
    from tracecag_bench.runtime import fake_learner_state as fls

SCHEMA_VERSION = 2
DATA_DIR = HERE / "data"
KS = (1, 3, 5, 10)
GATE_FLOOR = 0.05
GOLD_RANK_MIN_SENTENCES = 30
ABSENT_RANK = 11
FILTERED, STALE = "filtered", "stale"
SNAPSHOT_FILES = {FILTERED: "kg-filtered-20261106.db", STALE: "kg-stale-20261106.db"}
PROTOCOL_SIZES = {"n_error": 3000, "n_clean": 1500, "n_personal": 1000, "n_gate": 500, "n_latency": 200}
DEV_SIZES = {"dev_n_error": 1000, "dev_n_clean": 500, "dev_n_personal": 500, "dev_n_gate": 500}
LABEL_MAP_NAME = "diagnosis_label_map.json"
LABEL_MAP_SHA256 = "034ba554ef52117ea89083e4dd4c9b06af20fb9f31a2be8f911c5e8f71807324"
DEV_PROTOCOL_REF = "docs/TRACE_CAG.md 5.7.8"
RCX_MAX_SEEDS, RCX_MAX_HOPS, RCX_MAX_NODES = 2, 1, 5
SOURCE_NAMES = ("semantic", "keyword", "regex")
VOLATILE_KEYS = ("generated_at", "runtime_seconds", "latency", "contended", "timings", "warm_seconds")


class IntegrityError(RuntimeError):
    pass


@dataclass(frozen=True)
class Arm:
    seed_sources: tuple[str, ...] = SOURCE_NAMES
    expansion: bool = True
    cefr_weight: bool = True
    graph: str = FILTERED


ARMS: dict[str, Arm] = {
    "t1_full": Arm(),
    "t1_regex": Arm(seed_sources=("regex",)),
    "t1_tfidf": Arm(seed_sources=("semantic",)),
    "t1_keyword": Arm(seed_sources=("keyword",)),
    "t1_no_expansion": Arm(expansion=False),
    "t1_no_cefr": Arm(cefr_weight=False),
    "t1_stale_graph": Arm(graph=STALE),
}


def differing_fields(arm: str, arms: dict[str, Any] | None = None, base: str = "t1_full") -> list[str]:
    arms = arms or ARMS
    return [f.name for f in fields(type(arms[arm])) if getattr(arms[base], f.name) != getattr(arms[arm], f.name)]


@dataclass(frozen=True)
class DevArm(Arm):
    root_causes: str = "none"  # none | rules (_rule_based_diagnosis, bridge on) | bridge (replayed diagnosis, gate-selected branch)
    rc_expansion: bool = False  # the second pass of KG_ROOT_CAUSE_EXPANSION


DEV_ARMS: dict[str, DevArm] = {"d1_" + name[3:]: DevArm(**asdict(arm)) for name, arm in ARMS.items()}
DEV_ARMS["d1_rc_rules"] = DevArm(root_causes="rules")
DEV_ARMS["d1_rc_bridge"] = DevArm(root_causes="bridge")
DEV_ARMS["d1_rc_bridge_rcx"] = DevArm(root_causes="bridge", rc_expansion=True)
DEV_COMPARE_TO = {name: ("d1_rc_bridge" if name == "d1_rc_bridge_rcx" else "d1_full") for name in DEV_ARMS if name != "d1_full"}
RC_ARMS = ("d1_rc_rules", "d1_rc_bridge", "d1_rc_bridge_rcx")


@dataclass
class Config:
    out: Path
    date: str
    snapshots_dir: Path = MODEL_DEV / "benchmark" / "snapshots"
    snapshots_json: Path = DATA_DIR / "kg_snapshots.json"
    data_dir: Path = DATA_DIR
    splits_dir: Path = MODEL_DEV / "datasets" / "benchmarks" / "wi_locness" / "splits"
    splits_manifest: Path = DATA_DIR / "wi_locness_dataset.json"
    kg_data_root: Path | None = None
    runtime_db: Path | None = None
    campaign_state: Path | None = None
    frozen_sha256: dict[str, str] | None = None
    n_error: int = PROTOCOL_SIZES["n_error"]
    n_clean: int = PROTOCOL_SIZES["n_clean"]
    n_personal: int = PROTOCOL_SIZES["n_personal"]
    n_gate: int = PROTOCOL_SIZES["n_gate"]
    n_latency: int = PROTOCOL_SIZES["n_latency"]
    dev_splits_dir: Path = MODEL_DEV / "datasets" / "benchmarks" / "wi_locness" / "splits-dev"
    dev_splits_manifest: Path = DATA_DIR / "wi_locness_dev_dataset.json"
    dev_n_error: int = DEV_SIZES["dev_n_error"]
    dev_n_clean: int = DEV_SIZES["dev_n_clean"]
    dev_n_personal: int = DEV_SIZES["dev_n_personal"]
    dev_n_gate: int = DEV_SIZES["dev_n_gate"]
    diagnosis_store: Path | None = None
    bridge_mode: str | None = None
    label_map_sha256: str = LABEL_MAP_SHA256
    allow_invalid: bool = False
    log: bool = True


def log(cfg: Config, message: str) -> None:
    if cfg.log:
        print(f"[{datetime.now(timezone.utc):%H:%M:%S}] {message}", file=sys.stderr, flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wilson(k: int, n: int) -> dict[str, Any]:
    lo, hi = wilson_interval(k, n)
    return {"k": k, "n": n, "rate": k / n if n else None, "wilson95": [lo, hi] if n else None}


def min_count_to_pass(n: int, floor: float = GATE_FLOOR) -> int | None:
    for k in range(n + 1):
        if wilson_interval(k, n)[0] >= floor:
            return k
    return None


def percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def paired(a: Sequence[float | None], b: Sequence[float | None]) -> dict[str, Any]:
    diffs = [x - y for x, y in zip(a, b) if x is not None and y is not None]
    if not diffs:
        return {"n": 0, "delta": None, "ci95": None, "p": None}
    if not any(diffs):
        return {"n": len(diffs), "delta": 0.0, "ci95": [0.0, 0.0], "p": 1.0}
    delta, lo, hi, p = _bootstrap(diffs)
    return {"n": len(diffs), "delta": delta, "ci95": [lo, hi], "p": p}


def mean_ci(values: Sequence[float]) -> dict[str, Any]:
    out = paired(list(values), [0.0] * len(values))
    return {"n": out["n"], "mean": out["delta"], "ci95": out["ci95"]}


# ---------------------------------------------------------------------------------------------- isolation


class LLMCallAttempted(BaseException):
    """BaseException on purpose: the nodes under test catch `Exception` and would swallow it."""


class NetworkAttempted(BaseException):
    pass


@dataclass
class Counters:
    llm_calls: int = 0
    network_attempts: int = 0


_ENV = {
    "TRACECAG_KG_STRICT_SNAPSHOT": "true",
    "TRACECAG_KG_SKIP_SYNC": "true",
    "BENCHMARK_REDIS_DISABLED": "true",
    "GROQ_API_KEY": "",
    "GROQ_API_KEYS": "",
    "GROQ_KEYS": "",
    "GEMINI_API_KEY": "",
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "TRACECAG_RETRIEVE_BUDGET_VECTOR_MS": "5000",
    "TRACECAG_USE_LEARNED_RANKER": "false",
    "TRACECAG_ENABLE_JIT_MINIGRAPH": "false",
}


@contextmanager
def isolated(kuzu_copy: Path) -> Iterator[Counters]:
    """Env, settings, provider stub and a socket guard. Env is set before `api` is imported, then restored."""
    counters = Counters()
    saved_env = {k: os.environ.get(k) for k in (*_ENV, "KUZU_DB_PATH")}
    os.environ.update(_ENV)
    os.environ["KUZU_DB_PATH"] = str(kuzu_copy)
    from api.core.config import settings
    from api.services.trace_cag import llm_client

    # hasattr: GEMINI_API_KEY is being removed from Settings; a missing field must not fail the run.
    saved_settings = {k: getattr(settings, k) for k in ("KUZU_DB_PATH", "GEMINI_API_KEY", "LEARNER_STATE_MODE", "KG_ENABLED",
                                                         "KG_EXPANSION_ENABLED", "KG_MASTERY_TRAVERSAL") if hasattr(settings, k)}
    settings.KUZU_DB_PATH = str(kuzu_copy)
    if "GEMINI_API_KEY" in saved_settings:
        settings.GEMINI_API_KEY = ""

    async def refuse(*_a: Any, **_k: Any) -> Any:
        counters.llm_calls += 1
        raise LLMCallAttempted("provider call during kg_offline")

    def refuse_connect(self: Any, *_a: Any, **_k: Any) -> Any:
        counters.network_attempts += 1
        raise NetworkAttempted("network connect during kg_offline")

    original = llm_client._throttled_post_json
    patched: list[tuple[Any, str]] = []
    for module in list(sys.modules.values()):
        if module is not None and getattr(module, "_throttled_post_json", None) is original:
            module._throttled_post_json = refuse
            patched.append((module, "_throttled_post_json"))
    try:
        with mock.patch.object(socket.socket, "connect", refuse_connect), mock.patch.object(socket.socket, "connect_ex", refuse_connect):
            yield counters
    finally:
        for module, name in patched:
            setattr(module, name, original)
        for key, value in saved_settings.items():
            setattr(settings, key, value)
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def stat_key(path: Path) -> tuple[int, int, str]:
    st = path.stat()
    return st.st_size, st.st_mtime_ns, sha256_file(path)


# ---------------------------------------------------------------------------------------------- data


def load_frozen(cfg: Config) -> dict[str, str]:
    want = cfg.frozen_sha256 or wl.FROZEN_SHA256
    got = {}
    for name, sha in want.items():
        got[name] = sha256_file(cfg.data_dir / name)
        if got[name] != sha:
            raise IntegrityError(f"{name} changed after the freeze: {got[name]} != {sha}")
    return got


def load_label_map_sha(cfg: Config) -> str:
    got = sha256_file(cfg.data_dir / LABEL_MAP_NAME)
    if got != cfg.label_map_sha256:
        raise IntegrityError(f"{LABEL_MAP_NAME} changed after the freeze: {got} != {cfg.label_map_sha256}")
    return got


def load_splits(cfg: Config, dev: bool = False) -> tuple[list[dict], list[dict], dict[str, str]]:
    manifest_path, splits_dir = (cfg.dev_splits_manifest, cfg.dev_splits_dir) if dev else (cfg.splits_manifest, cfg.splits_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))["splits"]
    shas: dict[str, str] = {}
    rows: dict[str, list[dict]] = {}
    for pool in ("error", "clean"):
        path = splits_dir / manifest[pool]["file"]
        shas[path.name] = sha256_file(path)
        if shas[path.name] != manifest[pool]["sha256"]:
            raise IntegrityError(f"{path.name} sha256 {shas[path.name]} != pinned {manifest[pool]['sha256']}")
        rows[pool] = wl.load_wi_locness(path)
        if len(rows[pool]) != manifest[pool]["rows"]:
            raise IntegrityError(f"{path.name}: {len(rows[pool])} rows != pinned {manifest[pool]['rows']}")
    want_error, want_clean = (cfg.dev_n_error, cfg.dev_n_clean) if dev else (cfg.n_error, cfg.n_clean)
    n_error, n_clean = min(want_error, len(rows["error"])), min(want_clean, len(rows["clean"]))
    return rows["error"][:n_error], rows["clean"][:n_clean], shas


def gold_union(row: dict) -> frozenset[str]:
    return frozenset(c for lab in row["gold_labels"] for c in lab["accept"])


# ---------------------------------------------------------------------------------------------- retrieval harness


class _MemoResult:
    def __init__(self, rows: list[list[Any]]) -> None:
        self._rows, self._i = rows, 0

    def has_next(self) -> bool:
        return self._i < len(self._rows)

    def get_next(self) -> list[Any]:
        self._i += 1
        return list(self._rows[self._i - 1])


_NEIGHBOUR_QUERY = "MATCH (a:Concept)-[e:Edge]->(b:Concept)"


@contextmanager
def adjacency_memo(*kgs: Any) -> Iterator[None]:
    """Memoise the neighbour query only. The rows are the ones Kuzu returned; reused across arms and learners."""
    for kg in kgs:
        cache: dict[tuple[str, str], list[list[Any]]] = {}
        real = kg._execute

        async def wrapped(stmt: str, params: dict | None = None, _real: Any = real, _cache: dict = cache) -> Any:
            if not stmt.startswith(_NEIGHBOUR_QUERY) or not params or set(params) != {"cid"}:
                return await _real(stmt, params)
            key = (stmt, params["cid"])
            if key not in _cache:
                result, rows = await _real(stmt, params), []
                while result.has_next():
                    rows.append(result.get_next())
                _cache[key] = rows
            return _MemoResult(_cache[key])

        kg._execute = wrapped
    try:
        yield
    finally:
        for kg in kgs:
            kg.__dict__.pop("_execute", None)


class Searcher:
    """Seed finder + expansion for one KG instance; results memoised by their inputs, which are the whole input."""

    def __init__(self, kg: Any) -> None:
        from api.services.trace_cag.nodes_v2 import collect_seed_concepts

        self.kg, self._collect = kg, collect_seed_concepts
        self._seeds: dict[tuple, list[str]] = {}
        self._expanded: dict[tuple, list[str]] = {}

    def seeds(self, text: str, level: str, sources: tuple[str, ...]) -> list[str]:
        key = (text, level, sources)
        if key not in self._seeds:
            self._seeds[key] = self._collect(self.kg, text, level, sources)
        return self._seeds[key]

    async def expanded(self, seeds: list[str], level: str, cefr_weight: bool) -> list[str]:
        key = (tuple(seeds), level, cefr_weight)
        if key not in self._expanded:
            hits = await self.kg.expand_best_first(seeds, level, 2, 10, cefr_weight=cefr_weight) if seeds else None
            self._expanded[key] = [n.id for n in hits.expanded_nodes] if hits else []
        return self._expanded[key]

    async def ranked(self, text: str, level: str, arm: Arm) -> tuple[list[str], list[str]]:
        seeds = self.seeds(text, level, arm.seed_sources)
        extra = await self.expanded(seeds, level, arm.cefr_weight) if arm.expansion else []
        return seeds, list(dict.fromkeys(seeds + extra))


def label_recall(ranked: Sequence[str], labels: Sequence[dict], k: int | None, extra: dict[str, list[str]] | None = None) -> float:
    top = set(ranked if k is None else ranked[:k])
    return sum(bool(top & (set(lab["accept"]) | set((extra or {}).get(lab["type"], ())))) for lab in labels) / len(labels)


def score_error_row(ranked: Sequence[str], row: dict, ns: frozenset[str], prefixes: tuple[str, ...], extra: dict[str, list[str]]) -> dict[str, Any]:
    labels, gold = row["gold_labels"], gold_union(row)
    out: dict[str, Any] = {f"recall@{k}": label_recall(ranked, labels, k) for k in KS}
    out["recall@all"] = label_recall(ranked, labels, None)
    out["mrr@10"] = next((1.0 / (i + 1) for i, cid in enumerate(ranked[:10]) if cid in gold), 0.0)
    for k in KS:
        top = ranked[:k]
        kept = [cid for cid in top if cid in ns and cid.startswith(prefixes)]
        out[f"diag_precision@{k}"] = (sum(cid in gold for cid in kept) / len(kept)) if kept else None
        out[f"namespace_share@{k}"] = (len(kept) / len(top)) if top else None
        out[f"in_denominator@{k}"] = 1.0 if kept else 0.0
    for k in (*KS, None):
        out[f"sens_recall@{'all' if k is None else k}"] = label_recall(ranked, labels, k, extra)
    return out


def aggregate(scores: Sequence[dict[str, Any]]) -> dict[str, Any]:
    keys = scores[0].keys() if scores else []
    return {k: mean([s[k] for s in scores if s[k] is not None]) for k in keys}


# ---------------------------------------------------------------------------------------------- integrity


def load_rules(cfg: Config) -> list[dict]:
    from api.services.trace_cag.nodes_v2 import GRAMMAR_SEED_PATTERNS

    rules = json.loads((cfg.data_dir / "grammar_rule_classes.json").read_text(encoding="utf-8"))["rules"]
    if [(r["pattern"], r["target"]) for r in rules] != list(GRAMMAR_SEED_PATTERNS.items()):
        raise IntegrityError("grammar_rule_classes.json does not list GRAMMAR_SEED_PATTERNS exactly, in order")
    return rules


def diagnosis_targets(nodes_v2_file: str) -> dict[str, Any]:
    """Root-cause ids the diagnosis can emit: the legacy `concept_map` literal (module-level `_LEGACY_CONCEPT_MAP`, or the old in-function one) and the rule list, read from source."""
    tree = ast.parse(Path(nodes_v2_file).read_text(encoding="utf-8"))
    out: dict[str, Any] = {"concept_map": {}, "rule_based": {}}
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "_LEGACY_CONCEPT_MAP" and isinstance(node.value, ast.Dict):
            out["concept_map"] = {k.value: v.value for k, v in zip(node.value.keys, node.value.values)}
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(fn):
            if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                continue
            name = node.targets[0].id
            if fn.name == "diagnose_node" and name == "concept_map" and isinstance(node.value, ast.Dict):
                out["concept_map"] = {k.value: v.value for k, v in zip(node.value.keys, node.value.values)}
            if fn.name == "_rule_based_diagnosis" and name == "rules" and isinstance(node.value, ast.List):
                out["rule_based"] = {f"concept:grammar.{e.elts[1].value}": e.elts[0].value for e in node.value.elts}
    return out


def _norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()


def read_db(kg: Any) -> dict[str, Any]:
    conn = kg._conn

    def rows(q: str) -> list[list[Any]]:
        res, out = conn.execute(q), []
        while res.has_next():
            out.append(res.get_next())
        return out

    concepts = {r[0]: {"title": r[1] or "", "keywords": r[2] or "", "level": r[3] or "B1"} for r in rows("MATCH (c:Concept) RETURN c.id, c.title, c.keywords, c.level")}
    edges = rows("MATCH (a:Concept)-[e:Edge]->(b:Concept) RETURN a.id, e.relation, b.id")
    return {
        "concepts": concepts,
        "edges": edges,
        "mastery_rows": int(rows("MATCH ()-[m:Mastery]->() RETURN count(m)")[0][0]),
        "user_nodes": int(rows("MATCH (u:User) RETURN count(u)")[0][0]),
    }


def load_json_sources(cfg: Config, pinned: dict[str, str], roots: list[Path]) -> dict[str, Any]:
    """Replay the merge the snapshot was built with (seed first, then the sync order) over the pinned source files."""
    from api.services.kg_data_loader import drop_noisy_edges, file_md5, load_json_object
    from api.services.kg_service_v3 import _RUNTIME_KG_SOURCE_FILES

    def path_of(root: Path, name: str) -> Path:
        return root / (name if name == "knowledge_extended.json" else f"kg/{name}")

    def mismatches(root: Path) -> tuple[list[str], list[str]]:
        missing, wrong = [], []
        for name, md5 in pinned.items():
            p = path_of(root, name)
            if not p.is_file():
                missing.append(name)
            elif file_md5(str(p)) != md5:
                wrong.append(name)
        return missing, wrong

    candidates = [r for r in roots if r.is_dir()]
    if not candidates or not pinned:
        return {"available": False, "reason": "no source directory" if not candidates else "snapshot pins no source md5s"}
    root = next((r for r in candidates if not any(mismatches(r))), candidates[0])
    missing, wrong = mismatches(root)
    order = ["seed_graph.json", "knowledge_extended.json", *_RUNTIME_KG_SOURCE_FILES]
    concepts: dict[str, dict[str, Any]] = {}
    edges: dict[tuple[str, str, str], str] = {}
    per_file: dict[str, dict[str, int]] = {}
    for name in order:
        path = path_of(root, name)
        if name not in pinned or not path.is_file():
            continue
        first_pass = name not in per_file
        stat = per_file.setdefault(name, dict.fromkeys(("concepts_declared", "concepts_new", "concepts_without_level", "edges_declared",
                                                        "edges_noisy_dropped", "edges_dangling", "edges_new", "edges_duplicate"), 0))
        raw = load_json_object(str(path))
        payload = drop_noisy_edges(str(path), raw)
        for c in payload.get("concepts") or []:
            if not isinstance(c, dict) or not str(c.get("id") or "").strip():
                continue
            cid, level_given = str(c["id"]).strip(), str(c.get("level") or "").strip()
            if first_pass:
                stat["concepts_declared"] += 1
                stat["concepts_without_level"] += not level_given
                stat["concepts_new"] += cid not in concepts
            concepts[cid] = {"title": str(c.get("title") or cid).strip(), "keywords": str(c.get("keywords") or "").strip(),
                             "level": level_given or "B1", "defaulted": not level_given, "origin": name}
        if first_pass:
            stat["edges_noisy_dropped"] = len([e for e in raw.get("edges") or [] if isinstance(e, dict)]) - len([e for e in payload.get("edges") or [] if isinstance(e, dict)])
        for e in payload.get("edges") or []:
            if not isinstance(e, dict):
                continue
            a, b, rel = str(e.get("from") or "").strip(), str(e.get("to") or "").strip(), str(e.get("relation") or "related_to").strip() or "related_to"
            if not a or not b:
                continue
            if first_pass:
                stat["edges_declared"] += 1
            if a not in concepts or b not in concepts:
                stat["edges_dangling"] += first_pass
                continue
            if (a, rel, b) in edges:
                stat["edges_duplicate"] += first_pass
            else:
                edges[(a, rel, b)] = name
                stat["edges_new"] += first_pass
    return {"available": True, "root_name": root.name, "missing": missing, "md5_mismatch": wrong, "verified": not missing and not wrong,
            "concepts": concepts, "edges": edges, "per_file": per_file}


def sample(items: Sequence[Any], n: int = 10) -> list[Any]:
    return sorted(items)[:n]


def integrity_report(cfg: Config, kgs: dict[str, Any], dbs: dict[str, dict], pins: dict[str, Any], rules: list[dict], cmap: dict,
                     json_src: dict[str, Any], targets: dict[str, Any]) -> dict[str, Any]:
    db = dbs[FILTERED]
    concepts, edges = db["concepts"], db["edges"]
    ids = set(concepts)
    ns = list(cmap["diagnostic_namespace"])
    out_deg: dict[str, int] = {}
    in_deg: dict[str, int] = {}
    per_rel: dict[str, int] = {}
    for a, rel, b in edges:
        out_deg[a] = out_deg.get(a, 0) + 1
        in_deg[b] = in_deg.get(b, 0) + 1
        per_rel[rel] = per_rel.get(rel, 0) + 1
    levels: dict[str, int] = {}
    for c in concepts.values():
        levels[c["level"]] = levels.get(c["level"], 0) + 1
    by_title: dict[str, list[str]] = {}
    for cid, c in concepts.items():
        by_title.setdefault(_norm_title(c["title"]), []).append(cid)
    dup_groups = {t: sorted(v) for t, v in by_title.items() if t and len(v) > 1}
    ns_set = set(ns)
    ns_dups = {t: v for t, v in dup_groups.items() if sum(i in ns_set for i in v) > 1}
    all_map_ids = {cid for accept in cmap["map"].values() for cid in accept}
    sens_ids = {cid for k, accept in cmap["sensitivity_extra"].items() if not k.startswith("_") for cid in accept}
    rule_missing = [r["id"] for r in rules if r["target"] not in ids]
    vocab_ids = [i for i in ids if i.startswith("concept:vocab.word.")]
    snap = {}
    for key in (FILTERED, STALE):
        pin = pins[key]
        snap[key] = {"name": pin["file"], "sha256": pin["sha256"], "concepts": len(dbs[key]["concepts"]), "edges": len(dbs[key]["edges"]),
                     "pinned_concepts": pin["concepts"], "pinned_edges": pin["edges"]}
    report: dict[str, Any] = {
        "snapshots": snap,
        "nodes": len(concepts),
        "edges": len(edges),
        "edges_per_relation": dict(sorted(per_rel.items(), key=lambda kv: (-kv[1], kv[0]))),
        "level_distribution": dict(sorted(levels.items())),
        "namespace_nodes": len(ns),
        "namespace_nodes_missing_from_graph": sample([i for i in ns if i not in ids]),
        "namespace_without_out_edges": {"count": sum(out_deg.get(i, 0) == 0 for i in ns if i in ids), "of": len(ns), "ids": sample([i for i in ns if i in ids and out_deg.get(i, 0) == 0], 100)},
        "concepts_without_out_edges": {"count": sum(out_deg.get(i, 0) == 0 for i in ids), "rate": sum(out_deg.get(i, 0) == 0 for i in ids) / len(ids) if ids else None},
        "concepts_isolated": {"count": sum(out_deg.get(i, 0) == 0 and in_deg.get(i, 0) == 0 for i in ids), "rate": sum(out_deg.get(i, 0) == 0 and in_deg.get(i, 0) == 0 for i in ids) / len(ids) if ids else None},
        "duplicate_titles": {"groups": len(dup_groups), "ids_in_groups": sum(len(v) for v in dup_groups.values()), "namespace_groups": ns_dups, "sample": dict(list(sorted(dup_groups.items()))[:10])},
        "mastery_rows": db["mastery_rows"],
        "user_nodes": db["user_nodes"],
        "missing_targets": {
            "regex_rule_targets": {"missing": rule_missing, "of": len(rules)},
            "diagnosis_concept_map_targets": {"missing": sample([v for v in targets["concept_map"].values() if v not in ids]), "of": len(targets["concept_map"])},
            "diagnosis_rule_based_root_causes": {"missing": sample([v for v in targets["rule_based"] if v not in ids]), "of": len(targets["rule_based"])},
            "errant_map_accept_ids": {"missing": sample(all_map_ids - ids, 100), "of": len(all_map_ids)},
            "errant_sensitivity_ids": {"missing": sample(sens_ids - ids, 100), "of": len(sens_ids)},
        },
        "vocab_namespace": {
            "kg_vocab_word_ids": len(vocab_ids),
            "kg_ids_with_backend_prefix_vocab_colon": sum(i.startswith("vocab:") for i in ids),
            "exact_overlap_with_backend_vocab_ids": 0 if not any(i.startswith("vocab:") for i in ids) else None,
            "note": "backend ids are vocab:<slug>, KG ids are concept:vocab.word.<slug>; exact overlap is 0 whenever no KG id starts with 'vocab:'",
        },
    }
    if not json_src.get("available"):
        report["json_vs_snapshot"] = None
        report["json_vs_snapshot_reason"] = json_src.get("reason")
    else:
        jc, je = json_src["concepts"], json_src["edges"]
        db_edges = {(a, r, b) for a, r, b in edges}
        report["json_vs_snapshot"] = {
            "source_root": json_src["root_name"], "sources_verified": json_src["verified"],
            "missing_files": json_src["missing"], "md5_mismatch": json_src["md5_mismatch"],
            "concepts": {"json": len(jc), "db": len(ids), "only_in_json": len(set(jc) - ids), "only_in_db": len(ids - set(jc)),
                         "only_in_json_sample": sample(set(jc) - ids), "only_in_db_sample": sample(ids - set(jc)),
                         "field_mismatch": sum(1 for i in ids & set(jc) if (concepts[i]["title"], concepts[i]["level"]) != (jc[i]["title"], jc[i]["level"]))},
            "edges": {"json": len(je), "db": len(db_edges), "only_in_json": len(set(je) - db_edges), "only_in_db": len(db_edges - set(je))},
            "per_origin_file": json_src["per_file"],
        }
    return report


def level_default_report(json_src: dict[str, Any], db: dict[str, Any]) -> dict[str, Any]:
    if not json_src.get("available"):
        return {"value": None, "reason": json_src.get("reason")}
    defaulted = {cid for cid, c in json_src["concepts"].items() if c["defaulted"] and cid in db["concepts"]}
    by_file: dict[str, int] = {}
    for cid in defaulted:
        by_file[json_src["concepts"][cid]["origin"]] = by_file.get(json_src["concepts"][cid]["origin"], 0) + 1
    b1 = sum(c["level"] == "B1" for c in db["concepts"].values())
    in_b1 = sum(db["concepts"][cid]["level"] == "B1" for cid in defaulted)
    return {"defaulted_to_b1": len(defaulted), "of_concepts": len(db["concepts"]), "share_of_concepts": len(defaulted) / len(db["concepts"]),
            "b1_total": b1, "defaulted_in_b1": in_b1, "share_of_b1": in_b1 / b1 if b1 else None,
            "by_last_writer_file": dict(sorted(by_file.items())), "sources_verified": json_src["verified"]}


def seed_origin_report(per_sentence_seeds: Sequence[list[str]], json_src: dict[str, Any], ns: frozenset[str]) -> dict[str, Any]:
    if not json_src.get("available"):
        return {"value": None, "reason": json_src.get("reason")}
    origin = {cid: c["origin"] for cid, c in json_src["concepts"].items()}
    pooled: dict[str, int] = {}
    per_sent: dict[str, list[float]] = {}
    total = 0
    for seeds in per_sentence_seeds:
        if not seeds:
            continue
        counts: dict[str, int] = {}
        for cid in seeds:
            label = origin.get(cid, "unknown")
            counts[label] = counts.get(label, 0) + 1
            if cid in ns:
                counts["diagnostic_namespace(hand_curated_allowlist)"] = counts.get("diagnostic_namespace(hand_curated_allowlist)", 0) + 1
        total += len(seeds)
        for label, n in counts.items():
            pooled[label] = pooled.get(label, 0) + n
            per_sent.setdefault(label, []).append(n / len(seeds))
    n_sent = sum(bool(s) for s in per_sentence_seeds)
    return {"sentences_with_seeds": n_sent, "sentences": len(per_sentence_seeds), "seeds_total": total,
            "seeds_per_sentence_mean": total / len(per_sentence_seeds) if per_sentence_seeds else None,
            "pooled_share": {k: v / total for k, v in sorted(pooled.items())},
            "mean_share_per_sentence": {k: sum(v) / n_sent for k, v in sorted(per_sent.items())},
            "note": "origin = last file whose entry persisted in the snapshot; the namespace row overlaps the file rows"}


def runtime_db_drift(cfg: Config, pins: dict[str, Any], dbs: dict[str, dict]) -> dict[str, Any]:
    if cfg.runtime_db is None:
        return {"value": None, "reason": "no --runtime-db given"}
    src = cfg.runtime_db
    if not src.is_file():
        return {"value": None, "reason": f"not a file: {src.name}"}
    import kuzu

    with tempfile.TemporaryDirectory(prefix="kg_offline_rt_") as tmp:
        before = (src.stat().st_size, src.stat().st_mtime_ns)
        wal = Path(f"{src}.wal")
        wal_before = (wal.stat().st_size, wal.stat().st_mtime_ns) if wal.exists() else None
        copy = Path(tmp) / "rt.db"
        try:
            shutil.copyfile(src, copy)
            if wal.exists():
                shutil.copyfile(wal, Path(f"{copy}.wal"))
        except OSError as exc:
            return {"value": None, "reason": f"copy failed: {exc}"}
        after = (src.stat().st_size, src.stat().st_mtime_ns)
        if before != after or (wal_before != ((wal.stat().st_size, wal.stat().st_mtime_ns) if wal.exists() else None)):
            return {"value": None, "reason": "runtime db changed while being copied"}
        try:
            db = kuzu.Database(str(copy))
            conn = kuzu.Connection(db)

            def one(q: str) -> list[list[Any]]:
                res, out = conn.execute(q), []
                while res.has_next():
                    out.append(res.get_next())
                return out

            ids = {r[0] for r in one("MATCH (c:Concept) RETURN c.id")}
            n_edges = int(one("MATCH ()-[e:Edge]->() RETURN count(e)")[0][0])
        except Exception as exc:
            return {"value": None, "reason": f"copy could not be read: {type(exc).__name__}"}
        stale_ids = set(dbs[STALE]["concepts"])
        return {"value": {"wal_present": wal_before is not None, "concepts": len(ids), "edges": n_edges,
                          "concepts_not_in_stale_snapshot": len(ids - stale_ids), "stale_snapshot_concepts_missing_in_runtime": len(stale_ids - ids),
                          "edge_delta_vs_stale_snapshot": n_edges - len(dbs[STALE]["edges"])},
                "reason": None}


# ---------------------------------------------------------------------------------------------- tier 1


@dataclass
class ExtraArm:
    """A dev arm whose list is built from its `compare_to` arm's list, not from seed sources alone (5.7.8 root-cause arms)."""
    arm: DevArm
    compare_to: str
    rank: Any = None  # async (row, seeds, base_ranked) -> list[str]
    unavailable: dict[str, Any] | None = None


def _dedupe(*lists: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(x for lst in lists for x in lst))


async def tier1(cfg: Config, searchers: dict[str, Searcher], err_rows: list[dict], clean_rows: list[dict], cmap: dict, rules: list[dict],
                json_src: dict[str, Any], arms: dict[str, Any] | None = None, base: str = "t1_full",
                extras: dict[str, ExtraArm] | None = None) -> dict[str, Any]:
    arms = arms or ARMS
    no_expansion = base[:3] + "no_expansion"
    ns = frozenset(cmap["diagnostic_namespace"])
    prefixes = tuple(cmap["precision_prefixes"])
    extra = {k: v for k, v in cmap["sensitivity_extra"].items() if not k.startswith("_")}
    arm_scores: dict[str, list[dict]] = {}
    clean_diag: dict[str, list[bool]] = {}
    seeds_full: list[list[str]] = []
    mean_seeds: dict[str, float] = {}
    for name, arm in arms.items():
        s = searchers[arm.graph]
        scores, seed_counts = [], []
        for row in err_rows:
            seeds, ranked = await s.ranked(row["text"], row["simulated_level"], arm)
            scores.append(score_error_row(ranked, row, ns, prefixes, extra))
            seed_counts.append(len(seeds))
            if name == base:
                seeds_full.append(seeds)
        arm_scores[name], mean_seeds[name] = scores, mean(seed_counts)
        flags = []
        for row in clean_rows:
            seeds = s.seeds(row["text"], row["simulated_level"], arm.seed_sources)
            top = seeds[:5]
            if len(top) < 5 and arm.expansion:
                top = (await s.ranked(row["text"], row["simulated_level"], arm))[1][:5]
            flags.append(any(c.startswith("concept:error.") for c in top))
        clean_diag[name] = flags
        log(cfg, f"tier1 arm {name} done")
    metrics = {name: aggregate(scores) for name, scores in arm_scores.items()}
    for name in arms:
        metrics[name]["mean_seeds"] = mean_seeds[name]
    base_scores = arm_scores[base]
    deltas = {}
    for name in arms:
        if name == base:
            continue
        deltas[name] = {m: paired([s[m] for s in arm_scores[name]], [s[m] for s in base_scores]) for m in ("recall@5", "recall@all", "mrr@10")}
        deltas[name]["differs_from_" + base + "_in"] = differing_fields(name, arms, base)
    gain = paired([s["recall@all"] for s in base_scores], [s["recall@all"] for s in arm_scores[no_expansion]])
    by_level = {name: {lvl: mean([s["recall@5"] for s, r in zip(scores, err_rows) if r["level"] == lvl]) for lvl in wl.LEVELS} for name, scores in arm_scores.items()}
    type_hits: dict[str, list[list[float]]] = {}
    full_s = searchers[arms[base].graph]
    for row in err_rows:
        _, ranked = await full_s.ranked(row["text"], row["simulated_level"], arms[base])
        for lab in row["gold_labels"]:
            hit5 = float(bool(set(ranked[:5]) & set(lab["accept"])))
            hit_all = float(bool(set(ranked) & set(lab["accept"])))
            type_hits.setdefault(lab["type"], []).append([hit5, hit_all])
    by_type = {t: {"sentences": len(v), "recall@5": mean([x[0] for x in v]), "recall@all": mean([x[1] for x in v])} for t, v in sorted(type_hits.items())}
    clean = {name: {"clean_false_diag@5": wilson(sum(flags), len(flags))} for name, flags in clean_diag.items()}
    arm_out = {name: {"fields": asdict(arm), "metrics": metrics[name], "recall_by_level@5": by_level[name], **clean[name]} for name, arm in arms.items()}
    for name, ex in (extras or {}).items():
        if ex.unavailable is not None:
            arm_out[name] = {"fields": asdict(ex.arm), "metrics": None, "recall_by_level@5": None, "clean_false_diag@5": None, **ex.unavailable}
            deltas[name] = {"compare_to": ex.compare_to, "differs_from_compare_to_in": differing_fields(name, {**arms, **{n: e.arm for n, e in extras.items()}}, ex.compare_to), **ex.unavailable}
            continue
        scores = []
        for row in err_rows:
            seeds, ranked = await searchers[ex.arm.graph].ranked(row["text"], row["simulated_level"], arms[base])
            scores.append(score_error_row(await ex.rank(row, seeds, ranked), row, ns, prefixes, extra))
        arm_scores[name] = scores
        m = aggregate(scores)
        m["mean_seeds"] = mean_seeds[base]
        arm_out[name] = {"fields": asdict(ex.arm), "metrics": m,
                         "recall_by_level@5": {lvl: mean([s["recall@5"] for s, r in zip(scores, err_rows) if r["level"] == lvl]) for lvl in wl.LEVELS},
                         "clean_false_diag@5": {"value": None, "reason": "clean root causes need a clean-sentence diagnosis; that is clean_rc_rate of kg-diag-bridge-dev"}}
        against = arm_scores.get(ex.compare_to)
        deltas[name] = {"compare_to": ex.compare_to,
                        "differs_from_compare_to_in": differing_fields(name, {**arms, **{n: e.arm for n, e in extras.items()}}, ex.compare_to),
                        **({m_: paired([s[m_] for s in scores], [s[m_] for s in against]) for m_ in ("recall@5", "recall@all", "mrr@10")} if against
                           else {"status": "unavailable", "reason": f"compare_to arm {ex.compare_to} has no scores"})}
        log(cfg, f"tier1 arm {name} done")
    firing = rule_table(rules, err_rows, clean_rows, cmap)
    clean_false_rule = wilson(sum(any(r["fired_on_clean_sentence"][i] for r in firing["_raw"] if r["class"] == "error_rule") for i in range(len(clean_rows))), len(clean_rows))
    for r in firing["_raw"]:
        r.pop("fired_on_clean_sentence")
    return {
        "n_error": len(err_rows), "n_clean": len(clean_rows),
        "arms": arm_out,
        "paired_vs_" + base: deltas,
        "expansion_gain": {"definition": f"recall@all({base}) - recall@all({no_expansion})", **gain},
        "clean_false_rule": clean_false_rule,
        "rules": firing["_raw"], "rule_summary": firing["summary"],
        "by_error_type_" + base: by_type,
        "seed_origin_" + base: seed_origin_report(seeds_full, json_src, ns),
        "definitions": {
            "label_unit": "each distinct mapped ERRANT type in a sentence; a unit is hit when any accepted id is in the list",
            "ranked_list": "seeds (collect_seed_concepts order) then kg_expanded_nodes, de-duplicated; ids outside the namespace keep their slot",
            "diag_precision@k": "top-k filtered to ids in diagnostic_namespace that start with a precision prefix; sentences left with none are excluded from the mean",
            "namespace_share@k": "size of that filtered set over k, averaged over sentences with a non-empty top-k; in_denominator@k is the share of sentences kept",
            "clean_false_diag@5": "clean sentences with a concept:error.* id in the top 5; expansion is skipped when five seeds already fill the top 5, which cannot change it",
            "sens_recall": "labelled sensitivity only: accept sets extended with sensitivity_extra; never used for a decision",
        },
    }


# ---------------------------------------------------------------------------------------------- dev: bridge (5.7.8)


def rule_root_causes(text: str, bridge: str) -> list[str]:
    """Root causes of the product's rule-based diagnosis; `bridge` != "off" applies the corrected ids and de-duplicates in order."""
    from api.services.trace_cag.nodes_v2 import _rule_based_diagnosis

    return list(_rule_based_diagnosis(text, bridge)[1])


def rc_ranked(root_causes: Sequence[str], base_ranked: Sequence[str], pass_two: Sequence[str] = ()) -> list[str]:
    """Root causes first (they enter the evidence at depth 0), then pass-two nodes, then the base list; one slot per id, before any top-k."""
    return _dedupe(root_causes, pass_two, base_ranked)


def rcx_capability() -> dict[str, Any]:
    from api.core.config import settings

    missing = [] if hasattr(settings, "KG_ROOT_CAUSE_EXPANSION") else ["api.core.config.Settings.KG_ROOT_CAUSE_EXPANSION (and the second pass behind it)"]
    return {"implemented": not missing, "missing": missing}


async def rcx_nodes(kg: Any, root_causes: Sequence[str], level: str, graph_ids: frozenset[str], taken: Sequence[str]) -> list[str]:
    """Second pass: at most 2 root causes that are in the graph seed a 1-hop, 5-node best-first expansion; new nodes only (not a seed, root cause or `taken`)."""
    seeds = [c for c in root_causes if c in graph_ids][:RCX_MAX_SEEDS]
    if not seeds:
        return []
    hits = await kg.expand_best_first(seeds, level, RCX_MAX_HOPS, RCX_MAX_NODES)
    skip = set(seeds) | set(root_causes) | set(taken)
    return [n.id for n in hits.expanded_nodes if n.id not in skip]


def load_replay(cfg: Config, rows: Sequence[dict]) -> dict[str, Any]:
    """Root causes of the stored (replay-only) diagnoses of `rows`. Never calls a provider; a missing entry makes the part unavailable, not an error."""
    mode = cfg.bridge_mode
    out: dict[str, Any] = {"available": 0, "reason": None, "bridge_mode": mode, "prompt": None if mode is None else ("closed" if mode == "closed" else "v1"),
                           "store": None if cfg.diagnosis_store is None else Path(cfg.diagnosis_store).name, "rows": len(rows), "found": 0, "missing": None,
                           "legacy_skipped": None, "root_causes": None}
    reasons = []
    if cfg.diagnosis_store is None:
        reasons.append("no --diagnosis-store given")
    if mode is None:
        reasons.append("no --bridge-mode: kg-bridge-gate has not selected a branch")
    if reasons:
        out["reason"] = "; ".join(reasons)
        return out
    try:
        from benchmark.tracecag_bench.runtime import tutor
    except ImportError:
        from tracecag_bench.runtime import tutor
    from api.services.trace_cag.nodes_v2 import root_causes_for

    try:
        store = tutor.DiagnosisStore(cfg.diagnosis_store, replay_only=True)
    except tutor.DiagnosisIntegrityError as exc:
        out["reason"] = str(exc)
        return out
    out["legacy_skipped"], out["store_sha256"] = store.legacy_skipped, sha256_file(Path(cfg.diagnosis_store))
    found: dict[str, list[str]] = {}
    for row in rows:
        sha = tutor.diagnosis_prompt_sha256(row["text"], row["simulated_level"], mode == "closed")
        try:
            entry = store.lookup(row["id"], row["text"], sha)
        except tutor.DiagnosisIntegrityError:
            continue
        except RuntimeError as exc:
            raise IntegrityError(f"diagnosis store: {exc}") from exc
        found[row["id"]] = root_causes_for((entry["result"] or {}).get("diagnosis_errors") or [], mode)
    out["found"], out["missing"] = len(found), len(rows) - len(found)
    if out["missing"]:
        out["reason"] = f"{out['missing']} of {len(rows)} dev sentences have no stored diagnosis for the {out['prompt']} prompt"
        return out
    out["available"], out["root_causes"] = 1, found
    return out


def label_map_checks(cfg: Config, graph_ids: set[str]) -> dict[str, Any]:
    """The pinned file against the product's copy (as load_rules does for the regex rules), and the file's ids against the graph."""
    from api.services.trace_cag import nodes_v2

    data = json.loads((cfg.data_dir / LABEL_MAP_NAME).read_text(encoding="utf-8"))
    labels = {k: v["concept"] for k, v in data["labels"].items()}
    aliases = {k: v for k, v in data["aliases"].items() if not k.startswith("_")}
    fixes = {k: v for k, v in data["rule_id_fixes"].items() if not k.startswith("_")}
    cp = data["closed_prompt"]
    closed = nodes_v2.build_diagnosis_prompt("x", "B1", True)
    problems = []
    if labels != dict(nodes_v2.DIAGNOSIS_LABELS) or list(labels) != list(nodes_v2.DIAGNOSIS_LABELS):
        problems.append("labels")
    if aliases != dict(nodes_v2.DIAGNOSIS_LABEL_ALIASES):
        problems.append("aliases")
    if fixes != dict(nodes_v2.DIAGNOSIS_RULE_ID_FIXES):
        problems.append("rule_id_fixes")
    if cp["type_line"] not in closed or cp["types_line"] + "\n" not in closed or cp["replaces"] in closed:
        problems.append("closed_prompt")
    targets = {c for c in labels.values() if c}
    return {"matches_product_copy": not problems, "mismatched": problems, "labels": len(labels), "labels_with_concept": sum(bool(c) for c in labels.values()),
            "concepts_missing_from_graph": sample(targets - graph_ids), "rule_id_fix_targets_missing_from_graph": sample({v for v in fixes.values()} - graph_ids)}


def bridge_targets(targets: dict[str, Any], graph_ids: set[str]) -> dict[str, Any]:
    """5.7.8 reviewer note GB1(a): `diagnosis_targets` reads the unfixed rule ids; with the bridge on they are corrected."""
    from api.services.trace_cag.nodes_v2 import DIAGNOSIS_RULE_ID_FIXES

    fixed = list(dict.fromkeys(DIAGNOSIS_RULE_ID_FIXES.get(c, c) for c in targets["rule_based"]))
    return {"rule_based_unfixed": {"ids": sorted(targets["rule_based"]), "missing": sample([c for c in targets["rule_based"] if c not in graph_ids])},
            "rule_based_with_bridge": {"ids": sorted(fixed), "missing": sample([c for c in fixed if c not in graph_ids])}}


async def tier1_dev(cfg: Config, searchers: dict[str, Searcher], err_rows: list[dict], clean_rows: list[dict], cmap: dict, rules: list[dict],
                    json_src: dict[str, Any], replay: dict[str, Any], graph_ids: frozenset[str]) -> dict[str, Any]:
    kg = searchers[FILTERED].kg
    rule_rc = {r["id"]: rule_root_causes(r["text"], "map") for r in err_rows}
    bridge_rc = (replay.get("root_causes") or {}) if replay["available"] else {}

    async def rank_rules(row: dict, _seeds: list[str], ranked: list[str]) -> list[str]:
        return rc_ranked(rule_rc[row["id"]], ranked)

    async def rank_bridge(row: dict, _seeds: list[str], ranked: list[str]) -> list[str]:
        return rc_ranked(bridge_rc[row["id"]], ranked)

    async def rank_rcx(row: dict, _seeds: list[str], ranked: list[str]) -> list[str]:
        rc = bridge_rc[row["id"]]
        return rc_ranked(rc, ranked, await rcx_nodes(kg, rc, row["simulated_level"], graph_ids, ranked))

    cap = rcx_capability()
    no_replay = {"status": "unavailable", "reason": f"needs the replayed diagnosis: {replay['reason']}"}
    rcx_missing = None
    if not cap["implemented"]:
        rcx_missing = {"status": "not_implemented", "missing": cap["missing"],
                       "reason": "KG_ROOT_CAUSE_EXPANSION is written only if kg-bridge-gate passes (B8); the offline ranking (rcx_nodes, rc_ranked) is implemented here but cannot be checked against a product pass that does not exist",
                       **({"also_unavailable": no_replay["reason"]} if not replay["available"] else {})}
    extras = {
        "d1_rc_rules": ExtraArm(DEV_ARMS["d1_rc_rules"], "d1_full", rank_rules),
        "d1_rc_bridge": ExtraArm(DEV_ARMS["d1_rc_bridge"], "d1_full", rank_bridge, None if replay["available"] else no_replay),
        "d1_rc_bridge_rcx": ExtraArm(DEV_ARMS["d1_rc_bridge_rcx"], "d1_rc_bridge", rank_rcx, rcx_missing or (None if replay["available"] else no_replay)),
    }
    copies = {n: a for n, a in DEV_ARMS.items() if n not in extras}
    out = await tier1(cfg, searchers, err_rows, clean_rows, cmap, rules, json_src, arms=copies, base="d1_full", extras=extras)
    for name, entry in out["paired_vs_d1_full"].items():
        entry.setdefault("compare_to", DEV_COMPARE_TO[name])
    out["protocol_ref"] = DEV_PROTOCOL_REF
    out["root_cause_convention"] = ("R of an rc arm = root causes (de-duplicated, in order), then pass-two nodes (rcx only), then R of d1_full, one slot per id before any top-k: "
                                    "root causes lead because they enter the evidence at depth 0. d1_rc_rules uses _rule_based_diagnosis with the bridge on (corrected ids).")
    out["rc_arm_root_causes"] = {
        "d1_rc_rules": {"sentences_with_root_cause": sum(bool(v) for v in rule_rc.values()), "of": len(rule_rc),
                        "ids_not_in_graph": sample({c for v in rule_rc.values() for c in v if c not in graph_ids})},
        "d1_rc_bridge": ({"sentences_with_root_cause": sum(bool(v) for v in bridge_rc.values()), "of": len(bridge_rc),
                          "ids_not_in_graph": sample({c for v in bridge_rc.values() for c in v if c not in graph_ids})} if replay["available"] else
                         {"value": None, "reason": replay["reason"]}),
    }
    return out


def rule_table(rules: list[dict], err_rows: list[dict], clean_rows: list[dict], cmap: dict) -> dict[str, Any]:
    accepted_anywhere = {cid for accept in cmap["map"].values() for cid in accept}
    out = []
    for r in rules:
        pat = re.compile(r["pattern"], re.IGNORECASE)
        on_err = [bool(pat.search(row["text"].lower())) for row in err_rows]
        on_clean = [bool(pat.search(row["text"].lower())) for row in clean_rows]
        hit_err = [i for i, f in enumerate(on_err) if f]
        in_gold = sum(r["target"] in gold_union(err_rows[i]) for i in hit_err)
        measurable = r["target"] in accepted_anywhere
        out.append({
            "id": r["id"], "class": r["class"], "target": r["target"], "pattern": r["pattern"],
            "fired_error": len(hit_err), "per_1000_error": 1000 * len(hit_err) / len(err_rows) if err_rows else None,
            "fired_clean": sum(on_clean), "per_1000_clean": 1000 * sum(on_clean) / len(clean_rows) if clean_rows else None,
            "target_in_gold_when_fired": (in_gold / len(hit_err) if hit_err else None) if measurable else "n/a",
            "target_in_any_accept_set": measurable,
            "fired_on_clean_sentence": on_clean,
        })
    summary = {c: {"rules": sum(x["class"] == c for x in out), "fired_error": sum(x["fired_error"] for x in out if x["class"] == c),
                   "fired_clean": sum(x["fired_clean"] for x in out if x["class"] == c)} for c in ("error_rule", "presence_rule")}
    unmeasurable = [x for x in out if x["class"] == "error_rule" and not x["target_in_any_accept_set"]]
    summary["error_rule_targets_in_no_accept_set"] = {"rules": len(unmeasurable), "distinct_targets": len({x["target"] for x in unmeasurable})}
    return {"_raw": out, "summary": summary}


async def latency(cfg: Config, kg: Any, err_rows: list[dict]) -> dict[str, Any]:
    from api.services.trace_cag.nodes_v2 import collect_seed_concepts

    rows = err_rows[: cfg.n_latency]
    for row in rows[:5]:
        await kg.expand_best_first(collect_seed_concepts(kg, row["text"], row["simulated_level"]), row["simulated_level"], 2, 10)
    seed_ms, exp_ms = [], []
    for row in rows:
        t0 = time.perf_counter()
        seeds = collect_seed_concepts(kg, row["text"], row["simulated_level"])
        t1 = time.perf_counter()
        await kg.expand_best_first(seeds, row["simulated_level"], 2, 10)
        t2 = time.perf_counter()
        seed_ms.append((t1 - t0) * 1000)
        exp_ms.append((t2 - t1) * 1000)
    total = [a + b for a, b in zip(seed_ms, exp_ms)]
    pair = lambda v: {"p50": percentile(v, 0.5), "p95": percentile(v, 0.95), "mean": mean(v)}  # noqa: E731
    return {"n": len(rows), "sequential": True, "warmup_sentences": min(5, len(rows)), "seed_ms": pair(seed_ms), "expansion_ms": pair(exp_ms), "total_ms": pair(total),
            "host": {"platform": platform.platform(), "cpus": os.cpu_count(), "python": platform.python_version()}}


def contended(cfg: Config) -> dict[str, Any]:
    if cfg.campaign_state is None:
        return {"value": None, "reason": "no --campaign-state given"}
    try:
        state = json.loads(Path(cfg.campaign_state).read_text(encoding="utf-8"))
        running = sorted(uid for uid, u in (state.get("units") or {}).items() if u.get("status") == "running")
        return {"value": bool(running), "running_units": running, "reason": None}
    except (OSError, ValueError) as exc:
        return {"value": None, "reason": f"state.json not readable: {type(exc).__name__}"}


# ---------------------------------------------------------------------------------------------- tier 1: personalisation


def jaccard(a: Sequence[str], b: Sequence[str]) -> float:
    sa, sb = set(a), set(b)
    return 1.0 if not sa and not sb else len(sa & sb) / len(sa | sb)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Pipeline:
    """The real kg_diagnose_node + retrieve_node + build_generation_prompt, L2 stubbed, learner state faked."""

    def __init__(self, kg: Any, bridge: str = "off") -> None:
        from api.clients import learner_state_client
        from api.core.config import settings
        from api.models.v3_schemas import V3PipelineContext  # noqa: F401
        from api.services import document_intelligence
        from api.services import kg_service_v3 as kg_module
        from api.services.trace_cag import generate, nodes_v2, retrieve

        self.kg, self.settings, self.bridge = kg, settings, bridge
        self.kg_module, self.nodes_v2, self.retrieve, self.generate = kg_module, nodes_v2, retrieve, generate
        self.client = fls.FakeLearnerStateClient()
        self.l2 = mock.create_autospec(document_intelligence.DocumentIntelligenceService, instance=True)
        self.l2.query_l2.return_value = []
        self._lsc = learner_state_client
        self.embedder: dict[str, Any] = {}

    @contextmanager
    def installed(self) -> Iterator[None]:
        s, saved = self.settings, {}
        for k, v in {"LEARNER_STATE_MODE": "read", "KG_ENABLED": True, "KG_EXPANSION_ENABLED": True, "KG_MASTERY_TRAVERSAL": False,
                     "KG_DIAGNOSIS_BRIDGE": self.bridge}.items():
            saved[k] = getattr(s, k)
            setattr(s, k, v)
        saved_inst, saved_retrieval = self.kg_module._kg_instance, self.retrieve._retrieval_v3_instance
        self.kg_module._kg_instance = self.kg
        self.retrieve._retrieval_v3_instance = None
        self.retrieve._KG_QUERY_CACHE.clear()
        instant = datetime(2026, 1, 1, tzinfo=timezone.utc)

        class FrozenClock(datetime):
            @classmethod
            def now(cls, tz: Any = None) -> datetime:
                return instant if tz is None else instant.astimezone(tz)

        self.client.now = instant
        with mock.patch.object(self._lsc, "get_learner_state_client", lambda: self.client), \
                mock.patch.object(self.retrieve, "get_doc_intel_service", lambda: self.l2), \
                mock.patch.object(self.retrieve, "datetime", FrozenClock):
            try:
                yield
            finally:
                self.kg_module._kg_instance = saved_inst
                self.retrieve._retrieval_v3_instance = saved_retrieval
                self.retrieve._KG_QUERY_CACHE.clear()
                for k, v in saved.items():
                    setattr(s, k, v)

    async def warm(self) -> None:
        inst = await self.retrieve._get_retrieval_v3()
        embedder = getattr(inst, "embedder", None)
        self.embedder = {"fallback_mode": getattr(embedder, "_fallback_mode", None), "fallback_reason": getattr(embedder, "_fallback_reason", None),
                         "model": getattr(embedder, "_model_name", None)}
        memo: dict[tuple, Any] = {}
        real = inst.retrieve

        async def cached(query: str, seeds: list[str], ctx: Any) -> Any:
            key = (query, tuple(seeds), ctx.user_id)
            if key not in memo:
                memo[key] = await real(query, seeds, ctx)
            return memo[key]

        inst.retrieve = cached

    async def turn(self, row: dict, learner: str, density: float, traversal: bool, gold: Sequence[str] = ()) -> dict[str, Any]:
        from api.services.trace_cag.state import create_initial_state

        self.settings.KG_MASTERY_TRAVERSAL = traversal
        self.client.learner, self.client.density, self.client.gold = learner, density, frozenset(gold)
        state = create_initial_state(row["text"], "kg-offline", user_id=learner, learner_profile={"level": row["simulated_level"]}, diagnosis_policy="rules")
        merged = await self.nodes_v2.kg_diagnose_node(state)
        state = {**state, **merged}
        state.update(await self.retrieve.retrieve_node(state))
        system_prompt, _ = self.generate.build_generation_prompt(state)
        return {
            "seeds": list(state.get("kg_seed_concepts") or []),
            "expanded": [n["id"] for n in state.get("kg_expanded_nodes") or []],
            "personalised": (state.get("graph_update") or {}).get("personalised"),
            "n_states": (state.get("graph_update") or {}).get("n_states"),
            "trace": [t["item_id"] for t in state.get("retrieval_trace") or []],
            "prompt_sha": _sha(system_prompt),
            "hint": "persistent track record of struggling" in system_prompt,
        }

    async def expansion_only(self, row: dict, learner: str, gold: Sequence[str]) -> dict[str, Any]:
        from api.services.trace_cag.state import create_initial_state

        self.settings.KG_MASTERY_TRAVERSAL = True
        self.client.learner, self.client.density, self.client.gold = learner, 1.0, frozenset(gold)
        state = create_initial_state(row["text"], "kg-offline", user_id=learner, learner_profile={"level": row["simulated_level"]}, diagnosis_policy="rules")
        res = await self.nodes_v2.kg_expand_node(state)
        return {"seeds": res["kg_seed_concepts"], "expanded": [n["id"] for n in res["kg_expanded_nodes"]]}


def _weak(learner: str, ids: Sequence[str], density: float) -> list[bool]:
    return [rec["mastery_probability"] == fls.WEAK for rec in fls.fake_states(learner, ids, density=density).values()]


def build_gate(diff_count: int, n: int, repeat_diff_count: int) -> dict[str, Any]:
    """5.7.5: Wilson lower bound of prompt_diff_rate >= 5%; void unless tutor_overlay run twice gives identical prompts."""
    w = wilson(diff_count, n)
    valid = repeat_diff_count == 0 and n > 0
    passed = bool(valid and w["wilson95"] is not None and w["wilson95"][0] >= GATE_FLOOR)
    decision = ("harness invalid: overlay is not reproducible, gate not usable" if not valid else
                "tutor_overlay/tutor_traversal learner unit may run" if passed else "no prompt effect: drop kg-tutor-learner-n500, tutor_overlay unmeasured")
    return {
        "name": "kg-traversal-gate", "n": n, "learner": "opp_a", "density": 1.0, "diagnosis_policy": "rules", "floor": GATE_FLOOR,
        "prompt_diff_count": diff_count, "prompt_diff_rate": w["rate"], "wilson95": w["wilson95"], "min_count_to_pass_at_n": min_count_to_pass(n),
        "harness_check": {"overlay_run_twice_prompt_diff_count": repeat_diff_count, "n": n, "valid": valid},
        "valid": valid, "passed": passed, "decision": decision,
    }


async def personalisation(cfg: Config, kg: Any, rows: list[dict], n_personal: int | None = None, n_gate: int | None = None, bridge: str = "off") -> dict[str, Any]:
    rows = rows[: cfg.n_personal if n_personal is None else n_personal]
    pipe = Pipeline(kg, bridge)
    learners, densities = ("opp_a", "opp_b"), (1.0, 0.1)
    runs: dict[tuple, list[dict]] = {}
    oracle_runs: list[dict] = []
    gate_rows = rows[: cfg.n_gate if n_gate is None else n_gate]
    overlay_repeat: list[str] = []
    t0 = time.perf_counter()
    with adjacency_memo(kg), pipe.installed():
        await pipe.warm()
        warm_s = time.perf_counter() - t0
        for i, row in enumerate(rows):
            for learner in learners:
                for density in densities:
                    for flag in (False, True):
                        runs.setdefault((learner, density, flag), []).append(await pipe.turn(row, learner, density, flag))
            oracle_runs.append(await pipe.expansion_only(row, "oracle", gold_union(row)))
            if i < len(gate_rows):
                overlay_repeat.append(await pipe.turn(row, "opp_a", 1.0, False))
            if cfg.log and (i + 1) % 100 == 0:
                log(cfg, f"personalisation {i + 1}/{len(rows)}")
    ns_gold = [gold_union(r) for r in rows]
    n = len(rows)

    def diff_rate(learner: str, density: float, key: str, limit: int | None = None) -> dict[str, Any]:
        a, b = runs[(learner, density, False)][:limit], runs[(learner, density, True)][:limit]
        return wilson(sum(x[key] != y[key] for x, y in zip(a, b)), len(a))

    per_density: dict[str, Any] = {}
    for density in densities:
        d: dict[str, Any] = {"expansion_jaccard": {}, "weak_share": {}, "prompt_diff_rate": {}, "evidence_ids_diff_rate": {}, "expanded_ids_diff_rate": {},
                             "hint_rate": {}, "traversal_active_rate": {}}
        for flag in (False, True):
            js = [jaccard(a["expanded"], b["expanded"]) for a, b in zip(runs[("opp_a", density, flag)], runs[("opp_b", density, flag)])]
            empty = sum(not a["expanded"] and not b["expanded"] for a, b in zip(runs[("opp_a", density, flag)], runs[("opp_b", density, flag)]))
            d["expansion_jaccard"]["flag_on" if flag else "flag_off"] = {"mean": mean(js), "min": min(js), "both_empty_rate": empty / n, "n": n}
        for learner in learners:
            shares = {}
            for flag in (False, True):
                vals = []
                for run in runs[(learner, density, flag)]:
                    w = _weak(learner, run["expanded"], density)
                    vals.append(sum(w) / len(w) if w else None)
                shares[flag] = vals
            dropped = sum(a is None or b is None for a, b in zip(shares[True], shares[False]))
            d["weak_share"][learner] = {"flag_on_mean": mean([v for v in shares[True] if v is not None]), "flag_off_mean": mean([v for v in shares[False] if v is not None]),
                                        "delta_on_minus_off": paired(shares[True], shares[False]), "sentences_dropped_no_denominator": dropped}
            d["prompt_diff_rate"][learner] = diff_rate(learner, density, "prompt_sha")
            d["evidence_ids_diff_rate"][learner] = diff_rate(learner, density, "trace")
            d["expanded_ids_diff_rate"][learner] = diff_rate(learner, density, "expanded")
            d["hint_rate"][learner] = {"overlay": wilson(sum(r["hint"] for r in runs[(learner, density, False)]), n),
                                       "traversal": wilson(sum(r["hint"] for r in runs[(learner, density, True)]), n)}
            d["traversal_active_rate"][learner] = wilson(sum(bool(r["personalised"]) for r in runs[(learner, density, True)]), n)
            d.setdefault("recall_all", {})[learner] = {
                "flag_on_mean": mean([label_recall(list(dict.fromkeys(r["seeds"] + r["expanded"])), rows[i]["gold_labels"], None) for i, r in enumerate(runs[(learner, density, True)])]),
                "flag_off_mean": mean([label_recall(list(dict.fromkeys(r["seeds"] + r["expanded"])), rows[i]["gold_labels"], None) for i, r in enumerate(runs[(learner, density, False)])]),
            }
        per_density[f"d={density}"] = d
    gr: dict[str, Any] = {}
    for flag in (True, False):
        per_sentence = []
        for i, row in enumerate(rows):
            a_run, b_run = runs[("opp_a", 1.0, flag)][i], runs[("opp_b", 1.0, flag)][i]
            deltas = []
            for g in sorted(ns_gold[i] - set(a_run["seeds"])):
                if g not in a_run["expanded"] and g not in b_run["expanded"]:
                    continue
                weak_is_a = fls.mastery_of("opp_a", g) == fls.WEAK
                weak_run, strong_run = (a_run, b_run) if weak_is_a else (b_run, a_run)
                rank = lambda run: run["expanded"].index(g) + 1 if g in run["expanded"] else ABSENT_RANK  # noqa: E731
                deltas.append(rank(strong_run) - rank(weak_run))
            if deltas:
                per_sentence.append(sum(deltas) / len(deltas))
        key = "flag_on" if flag else "flag_off_sanity"
        gr[key] = ({"sentences": len(per_sentence), **mean_ci(per_sentence)} if len(per_sentence) >= GOLD_RANK_MIN_SENTENCES
                   else {"sentences": len(per_sentence), "mean": None, "ci95": None, "reason": f"not estimable: fewer than {GOLD_RANK_MIN_SENTENCES} sentences"})
    oracle_on = [label_recall(list(dict.fromkeys(r["seeds"] + r["expanded"])), rows[i]["gold_labels"], None) for i, r in enumerate(oracle_runs)]
    base_off = [label_recall(list(dict.fromkeys(r["seeds"] + r["expanded"])), rows[i]["gold_labels"], None) for i, r in enumerate(runs[("opp_a", 1.0, False)])]
    gate_diff = sum(a["prompt_sha"] != b["prompt_sha"] for a, b in zip(runs[("opp_a", 1.0, False)][: len(gate_rows)], runs[("opp_a", 1.0, True)][: len(gate_rows)]))
    repeat_pairs = list(zip(range(len(gate_rows)), runs[("opp_a", 1.0, False)][: len(gate_rows)], overlay_repeat))
    repeat_bad = [{"row": rows[i]["id"], "first": {k: a[k] for k in ("seeds", "expanded", "trace", "prompt_sha")},
                   "repeat": {k: b[k] for k in ("seeds", "expanded", "trace", "prompt_sha")}} for i, a, b in repeat_pairs if a["prompt_sha"] != b["prompt_sha"]]
    repeat_diff = len(repeat_bad)
    gate = build_gate(gate_diff, len(gate_rows), repeat_diff)
    gate["harness_check"]["differing_rows"] = repeat_bad
    return {
        "n": n, "learners": list(learners), "densities": list(densities), "hyperparameters": {"beta": 0.5, "prior": 0.5, "stability_days": fls.STABILITY_DAYS},
        "per_density": per_density, "gold_rank_weak_vs_strong@d=1.0": gr,
        "oracle_upper_bound": {"label": "uses gold labels; tier 1 only, not product behaviour", "recall_all_on": mean(oracle_on), "recall_all_off": mean(base_off),
                               "delta_on_minus_off": paired(oracle_on, base_off)},
        "gate": gate,
        "pipeline": {"embedder": pipe.embedder, "l2": "stubbed to []", "clock": "retrieve.datetime frozen and records stamped at that instant, so forgetting is exactly 0", "prompt_builder": "generate.build_generation_prompt",
                     "evidence_budget": "production default (_compute_evidence_budget, no declared budget)", "warm_seconds": warm_s,
                     "memoised": ["neighbour query rows", "RetrievalServiceV3.retrieve per (query, seeds, user)"]},
    }


async def fidelity(kg: Any, rows: list[dict], n: int = 50) -> dict[str, Any]:
    """t1_full via the harness == the product's kg_expand_node, and the memoised neighbour query == Kuzu, on the first rows."""
    from api.core.config import settings
    from api.services import kg_service_v3 as kg_module
    from api.services.trace_cag.nodes_v2 import kg_expand_node
    from api.services.trace_cag.state import create_initial_state

    rows = rows[:n]
    saved = (kg_module._kg_instance, settings.KG_MASTERY_TRAVERSAL, settings.KG_ENABLED, settings.KG_EXPANSION_ENABLED)
    kg_module._kg_instance, settings.KG_MASTERY_TRAVERSAL, settings.KG_ENABLED, settings.KG_EXPANSION_ENABLED = kg, False, True, True
    product_equal = memo_equal = 0
    try:
        direct = Searcher(kg)
        real = [await direct.ranked(r["text"], r["simulated_level"], ARMS["t1_full"]) for r in rows]
        for row, (seeds, ranked) in zip(rows, real):
            state = create_initial_state(row["text"], "kg-fidelity", learner_profile={"level": row["simulated_level"]})
            product = await kg_expand_node(state)
            product_equal += product["kg_seed_concepts"] == seeds and list(dict.fromkeys(seeds + [x["id"] for x in product["kg_expanded_nodes"]])) == ranked
        with adjacency_memo(kg):
            memoised = Searcher(kg)
            for r, got in zip(rows, real):
                memo_equal += await memoised.ranked(r["text"], r["simulated_level"], ARMS["t1_full"]) == got
    finally:
        kg_module._kg_instance, settings.KG_MASTERY_TRAVERSAL, settings.KG_ENABLED, settings.KG_EXPANSION_ENABLED = saved
    return {"n": len(rows), "harness_equals_kg_expand_node": product_equal, "memo_equals_direct": memo_equal, "ok": product_equal == len(rows) and memo_equal == len(rows)}


# ---------------------------------------------------------------------------------------------- orchestration


def code_version() -> dict[str, Any]:
    files = [HERE / "kg_offline.py", HERE / "tracecag_bench" / "runtime" / "fake_learner_state.py", HERE / "tracecag_bench" / "datasets" / "wi_locness.py"]
    files += [AI_SERVICE / "api" / "services" / n for n in ("kg_service_v3.py", "kg_data_loader.py", "learner_overlay.py", "retrieval_service_v3.py")]
    files += [AI_SERVICE / "api" / "services" / "trace_cag" / n for n in ("nodes_v2.py", "retrieve.py", "generate.py")]
    digest = hashlib.sha256()
    for f in files:
        digest.update(f.name.encode() + b"\0" + (f.read_bytes() if f.is_file() else b"") + b"\0")
    head = None
    try:
        head = subprocess.run(["git", "-C", str(MODEL_DEV), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return {"sha256_of_sources": digest.hexdigest(), "files": [f.name for f in files], "model_development_git_head": head}


def load_pins(cfg: Config) -> dict[str, Any]:
    pinned = json.loads(cfg.snapshots_json.read_text(encoding="utf-8"))["snapshots"]
    return {key: pinned[name] for key, name in SNAPSHOT_FILES.items()}


def _dev_history(report: dict[str, Any]) -> dict[str, Any]:
    """Two sub-keys for the daily row; absent when the report has no dev section (an old row then reads as "not run" through `.get`)."""
    out: dict[str, Any] = {}
    d, b = report.get("tier1_dev"), report.get("bridge_dev")
    if d:
        arms = d["arms"]
        full = arms["d1_full"]["metrics"]
        g = d["gate"]
        out["tier1_dev"] = {
            "n_error": d["n_error"], "n_clean": d["n_clean"],
            "recall@5": {a: (v["metrics"] or {}).get("recall@5") for a, v in arms.items()},
            "status": {a: v["status"] for a, v in arms.items() if v.get("status")},
            "recall@all_d1_full": full["recall@all"], "mrr@10_d1_full": full["mrr@10"], "clean_false_rule": d["clean_false_rule"]["rate"],
            "gate": {"passed": g["passed"], "valid": g["valid"], "prompt_diff_rate": g["prompt_diff_rate"], "wilson_lower": (g["wilson95"] or [None])[0], "n": g["n"]},
        }
    if b:
        out["bridge_dev"] = {"replay_available": b["replay"]["available"], "replay_reason": b["replay"]["reason"], "bridge_mode": b["replay"]["bridge_mode"],
                             "rcx": b["rcx_capability"]["implemented"], "hint_rate_bridge_on": b["personalisation_bridge_on"]["hint_rate"]}
    return out


def history_row(report: dict[str, Any]) -> dict[str, Any]:
    t1, p = report["tier1"], report["personalisation"]
    full = t1["arms"]["t1_full"]["metrics"]
    row = {
        "date": report["date"], "snapshot_sha256": report["snapshot"]["filtered"]["sha256"], "code_sha256": report["code"]["sha256_of_sources"],
        "n_error": t1["n_error"], "n_clean": t1["n_clean"], "llm_calls": report["llm_calls"],
        "recall@5": {a: v["metrics"]["recall@5"] for a, v in t1["arms"].items()},
        "recall@all_t1_full": full["recall@all"], "mrr@10_t1_full": full["mrr@10"],
        "clean_false_rule": t1["clean_false_rule"]["rate"], "expansion_gain": t1["expansion_gain"]["delta"],
        "latency_total_ms_p50": report["latency"]["total_ms"]["p50"], "latency_total_ms_p95": report["latency"]["total_ms"]["p95"],
        "contended": report["contended"]["value"],
        "gate": {"passed": p["gate"]["passed"], "valid": p["gate"]["valid"], "prompt_diff_rate": p["gate"]["prompt_diff_rate"], "wilson_lower": (p["gate"]["wilson95"] or [None])[0]},
        "integrity_ok": report["integrity_checks"]["ok"],
    }
    if report.get("schema_version") is not None:
        row["schema_version"] = report["schema_version"]
    return {**row, **_dev_history(report)}


def write_outputs(cfg: Config, report: dict[str, Any], valid: bool) -> Path:
    root = cfg.out / "kg_offline"
    root.mkdir(parents=True, exist_ok=True)
    name = f"{cfg.date}.json" if valid else f"{cfg.date}.invalid.json"
    target = root / name
    tmp = root / f".{name}.tmp"
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    if valid:
        hist = root / "history.jsonl"
        kept = [json.loads(line) for line in hist.read_text(encoding="utf-8").splitlines() if line.strip()] if hist.exists() else []
        row = history_row(report)
        kept = [row if r.get("date") == cfg.date else r for r in kept] if any(r.get("date") == cfg.date for r in kept) else kept + [row]
        tmp = root / ".history.jsonl.tmp"
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
        os.replace(tmp, hist)
    return target


def strip_volatile(report: Any) -> Any:
    if isinstance(report, dict):
        return {k: strip_volatile(v) for k, v in report.items() if k not in VOLATILE_KEYS}
    if isinstance(report, list):
        return [strip_volatile(v) for v in report]
    return report


def _hint_and_diff(pers: dict[str, Any]) -> dict[str, Any]:
    return {d: {"hint_rate": v["hint_rate"], "prompt_diff_rate": v["prompt_diff_rate"]} for d, v in pers["per_density"].items()}


async def dev_sections(cfg: Config, kgs: dict[str, Any], searchers: dict[str, Searcher], cmap: dict, rules: list[dict], json_src: dict[str, Any],
                       targets: dict[str, Any], dbs: dict[str, dict], train_rows: Sequence[dict], label_sha: str) -> dict[str, Any]:
    err, clean, shas = load_splits(cfg, dev=True)
    manifest = json.loads(Path(cfg.dev_splits_manifest).read_text(encoding="utf-8"))
    graph_ids = frozenset(dbs[FILTERED]["concepts"])
    replay = load_replay(cfg, err)
    log(cfg, f"dev rows: {len(err)} error, {len(clean)} clean; replay available={replay['available']}")
    with adjacency_memo(*kgs.values()):
        tier = await tier1_dev(cfg, searchers, err, clean, cmap, rules, json_src, replay, graph_ids)
    n_pers, n_gate = min(cfg.dev_n_personal, len(err)), min(cfg.dev_n_gate, len(err))
    pers = await personalisation(cfg, kgs[FILTERED], err, n_pers, n_gate, "off")
    pers["diagnosis_bridge"] = "off"
    log(cfg, "dev personalisation (bridge off) done")
    pers_on = await personalisation(cfg, kgs[FILTERED], err, n_pers, n_gate, "map")
    log(cfg, "dev personalisation (bridge on) done")
    tier["personalisation"], tier["gate"] = pers, pers["gate"]
    clipped = {k: getattr(cfg, k) > v for k, v in (("dev_n_error", len(err)), ("dev_n_clean", len(clean)), ("dev_n_personal", n_pers), ("dev_n_gate", n_gate))}
    sizes = {k: getattr(cfg, k) for k in DEV_SIZES}
    cap = rcx_capability()
    train_ids = {r["id"] for r in train_rows}
    train_texts = {r["text"] for r in train_rows}
    meta = {
        "protocol_ref": DEV_PROTOCOL_REF, "sizes": {**sizes, "conformant": sizes == DEV_SIZES, "protocol_sizes": DEV_SIZES},
        "effective": {"n_error": len(err), "n_clean": len(clean), "n_personal": n_pers, "n_gate": n_gate},
        "clipped_to_available": clipped, "available_rows": {p: manifest["splits"][p]["rows"] for p in ("error", "clean")},
        "split_files_sha256": shas, "manifest_sha256": sha256_file(Path(cfg.dev_splits_manifest)),
        "shared_with_train": {"ids": len({r["id"] for r in (*err, *clean)} & train_ids), "texts": len({r["text"] for r in (*err, *clean)} & train_texts)},
    }
    bridge = {
        "protocol_ref": DEV_PROTOCOL_REF,
        "replay": {k: v for k, v in replay.items() if k != "root_causes"},
        "label_map": {"sha256": label_sha, **label_map_checks(cfg, set(graph_ids))},
        "targets": bridge_targets(targets, set(graph_ids)),
        "rcx_capability": cap,
        "personalisation_bridge_on": {
            "diagnosis_bridge": "map", "diagnosis_policy": "rules",
            "note": "the rules path of the product ignores the prompt, so map and closed give the same rule root causes; the replayed model diagnosis is not in this run",
            "n": pers_on["n"], "hint_rate": _hint_and_diff(pers_on), "hint_rate_bridge_off": _hint_and_diff(pers), "gate": pers_on["gate"],
        },
        "kg_rcx_gate": {"name": "kg-rcx-gate", "status": "not_run", "reason": "needs the replayed diagnosis in Pipeline and the product second pass; both arrive after kg-bridge-gate (B9)"},
    }
    tier["split"] = meta
    return {"tier1_dev": tier, "bridge_dev": bridge}


async def run_async(cfg: Config, work: Path, counters: Counters, pins: dict[str, Any], copies: dict[str, Path]) -> dict[str, Any]:
    from api.core.config import settings
    from api.services.kg_service_v3 import KnowledgeGraphServiceV3

    started = time.perf_counter()
    frozen = load_frozen(cfg)
    label_sha = load_label_map_sha(cfg)
    cmap = wl.load_concept_map(cfg.data_dir / "errant_concept_map.json")
    err_rows, clean_rows, split_shas = load_splits(cfg)
    rules = load_rules(cfg)
    log(cfg, f"rows: {len(err_rows)} error, {len(clean_rows)} clean; opening snapshot copies")
    kgs: dict[str, Any] = {}
    for key in (FILTERED, STALE):
        settings.KUZU_DB_PATH = str(copies[key])
        os.environ["KUZU_DB_PATH"] = str(copies[key])
        kgs[key] = KnowledgeGraphServiceV3()
    try:
        dbs = {key: read_db(kg) for key, kg in kgs.items()}
        from api.services.trace_cag import nodes_v2

        targets = diagnosis_targets(nodes_v2.__file__)
        pinned_md5 = pins[FILTERED].get("source_files_md5") or {}
        snap_parents = Path(cfg.snapshots_dir).resolve().parents
        roots = [r for r in (cfg.kg_data_root, snap_parents[2] / "data" if len(snap_parents) > 2 else None, AI_SERVICE / "data") if r]
        json_src = load_json_sources(cfg, pinned_md5, roots)
        integrity = integrity_report(cfg, kgs, dbs, pins, rules, cmap, json_src, targets)
        log(cfg, "integrity done")
        searchers = {key: Searcher(kg) for key, kg in kgs.items()}
        timings: dict[str, float] = {}
        t = time.perf_counter()
        lat = await latency(cfg, kgs[FILTERED], err_rows)
        timings["latency"] = time.perf_counter() - t
        log(cfg, "latency done")
        t = time.perf_counter()
        fid = await fidelity(kgs[FILTERED], err_rows)
        with adjacency_memo(*kgs.values()):
            tier = await tier1(cfg, searchers, err_rows, clean_rows, cmap, rules, json_src)
        timings["tier1"] = time.perf_counter() - t
        t = time.perf_counter()
        pers = await personalisation(cfg, kgs[FILTERED], err_rows)
        timings["personalisation"] = time.perf_counter() - t
        t = time.perf_counter()
        dev = await dev_sections(cfg, kgs, searchers, cmap, rules, json_src, targets, dbs, err_rows, label_sha)
        timings["dev"] = time.perf_counter() - t
        drift = runtime_db_drift(cfg, pins, dbs)
        levels = level_default_report(json_src, dbs[FILTERED])
        protocol = {k: getattr(cfg, k) for k in PROTOCOL_SIZES}
        checks = integrity_checks(integrity, pins, dbs, counters, fid, pers, rules, tier, dev)
        return {
            "schema_version": SCHEMA_VERSION, "protocol_ref": "docs/TRACE_CAG.md 5.7", "date": cfg.date,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "runtime_seconds": time.perf_counter() - started, "timings": timings,
            "code": code_version(),
            "protocol": {**protocol, "conformant": protocol == PROTOCOL_SIZES, "protocol_sizes": PROTOCOL_SIZES},
            "snapshot": {key: {"name": pins[key]["file"], "sha256": pins[key]["sha256"]} for key in (FILTERED, STALE)},
            "frozen_files_sha256": {**frozen, LABEL_MAP_NAME: label_sha}, "split_files_sha256": split_shas,
            "dev_split_files_sha256": dev["tier1_dev"]["split"]["split_files_sha256"], "dev_manifest_sha256": dev["tier1_dev"]["split"]["manifest_sha256"],
            "llm_calls": counters.llm_calls, "network_attempts": counters.network_attempts,
            "contended": contended(cfg),
            "environment": {**{k: os.environ.get(k) for k in ("PYTHONHASHSEED", "TRACECAG_RETRIEVE_BUDGET_VECTOR_MS", "TRACECAG_USE_LEARNED_RANKER", "TRACECAG_ENABLE_JIT_MINIGRAPH",
                                                              "BENCHMARK_REDIS_DISABLED", "TRACECAG_KG_STRICT_SNAPSHOT", "TRACECAG_KG_SKIP_SYNC")},
                            "V3_ENABLE_GRAPH_ANALYTICS": os.environ.get("V3_ENABLE_GRAPH_ANALYTICS", "true"),
                            "V3_FORCE_HASH_EMBEDDINGS": os.environ.get("V3_FORCE_HASH_EMBEDDINGS", "false"),
                            "note": "the two V3_* values are the effective ones: unset means the code default (analytics on, real embedder)"},
            "integrity": integrity,
            "level_defaulted_to_b1": levels,
            "runtime_db_drift": drift,
            "fidelity": fid,
            "tier1": tier,
            "latency": lat,
            "personalisation": pers,
            "gate": pers["gate"],
            "tier1_dev": dev["tier1_dev"],
            "bridge_dev": dev["bridge_dev"],
            "valid": checks["ok"],
            "integrity_checks": checks,
            "deviations_from_preregistration": [],
        }
    finally:
        close_kgs(kgs)


def integrity_checks(integrity: dict, pins: dict, dbs: dict, counters: Counters, fid: dict, pers: dict, rules: list[dict], tier: dict,
                     dev: dict[str, Any] | None = None) -> dict[str, Any]:
    items = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        items.append({"name": name, "ok": bool(ok), "detail": detail})

    for key in (FILTERED, STALE):
        add(f"{key}_concept_count_matches_pin", len(dbs[key]["concepts"]) == pins[key]["concepts"], f"{len(dbs[key]['concepts'])} vs {pins[key]['concepts']}")
        add(f"{key}_edge_count_matches_pin", len(dbs[key]["edges"]) == pins[key]["edges"], f"{len(dbs[key]['edges'])} vs {pins[key]['edges']}")
    add("rules_match_GRAMMAR_SEED_PATTERNS", len(rules) == 42, f"{len(rules)} rules")
    add("llm_calls_zero", counters.llm_calls == 0, str(counters.llm_calls))
    add("network_attempts_zero", counters.network_attempts == 0, str(counters.network_attempts))
    add("harness_equals_product_expansion", fid["ok"], json.dumps({k: fid[k] for k in ("n", "harness_equals_kg_expand_node", "memo_equals_direct")}))
    add("gate_harness_valid", pers["gate"]["valid"], json.dumps(pers["gate"]["harness_check"]))
    off = [d["expansion_jaccard"]["flag_off"]["min"] for d in pers["per_density"].values()]
    add("flag_off_jaccard_is_exactly_one", all(v == 1.0 for v in off), str(off))
    if dev:
        d, b = dev["tier1_dev"], dev["bridge_dev"]
        add("dev_gate_harness_valid", d["gate"]["valid"], json.dumps(d["gate"]["harness_check"]))
        add("dev_bridge_on_gate_harness_valid", b["personalisation_bridge_on"]["gate"]["valid"], json.dumps(b["personalisation_bridge_on"]["gate"]["harness_check"]))
        dev_off = [v["expansion_jaccard"]["flag_off"]["min"] for v in d["personalisation"]["per_density"].values()]
        add("dev_flag_off_jaccard_is_exactly_one", all(v == 1.0 for v in dev_off), str(dev_off))
        add("dev_disjoint_from_train", d["split"]["shared_with_train"] == {"ids": 0, "texts": 0}, json.dumps(d["split"]["shared_with_train"]))
        lm = b["label_map"]
        add("label_map_matches_product_copy", lm["matches_product_copy"], json.dumps(lm["mismatched"]))
        one_field = {n: e.get("differs_from_d1_full_in", e.get("differs_from_compare_to_in")) for n, e in d["paired_vs_d1_full"].items()}
        add("dev_arms_differ_in_exactly_one_field", all(isinstance(v, list) and len(v) == 1 for v in one_field.values()), json.dumps(one_field))
    return {"ok": all(i["ok"] for i in items), "items": items}


def close_kgs(kgs: dict[str, Any]) -> None:
    for kg in kgs.values():
        kg._conn = None
        try:
            kg._db.close()
        except Exception:
            pass
        kg._db = None
    gc.collect()


def run(cfg: Config) -> Path:
    # Tier 1 is registered against the seed finder as it was before the 2026-11-11 KG context fixes (docs/TRACE_CAG.md 5.7.13).
    os.environ.setdefault("KG_CONTEXT_V2", "false")
    pins = load_pins(cfg)
    stats_before: dict[str, tuple[int, int, str]] = {}
    for key, pin in pins.items():
        pinned_file = Path(cfg.snapshots_dir) / pin["file"]
        stats_before[key] = stat_key(pinned_file)
        if stats_before[key][2] != pin["sha256"]:
            raise IntegrityError(f"{pin['file']} sha256 {stats_before[key][2]} != pinned {pin['sha256']}")
        if stats_before[key][0] != pin["size_bytes"]:
            raise IntegrityError(f"{pin['file']} size {stats_before[key][0]} != pinned {pin['size_bytes']}")
    with tempfile.TemporaryDirectory(prefix="kg_offline_") as tmp:
        work = Path(tmp)
        copies = {}
        for key, pin in pins.items():
            copies[key] = work / pin["file"]
            shutil.copyfile(Path(cfg.snapshots_dir) / pin["file"], copies[key])
            if sha256_file(copies[key]) != pin["sha256"]:
                raise IntegrityError(f"copy of {pin['file']} does not match the pin")
        with isolated(copies[FILTERED]) as counters:
            report = asyncio.run(run_async(cfg, work, counters, pins, copies))
    for key, pin in pins.items():
        if stat_key(Path(cfg.snapshots_dir) / pin["file"]) != stats_before[key]:
            raise IntegrityError(f"pinned snapshot {pin['file']} changed during the run")
    report["integrity_checks"]["items"].append({"name": "pinned_snapshots_untouched", "ok": True, "detail": "size, mtime_ns and sha256 equal before and after; only temp copies were opened"})
    ok = report["integrity_checks"]["ok"]
    report["valid"] = ok
    if not ok and not cfg.allow_invalid:
        bad = [i for i in report["integrity_checks"]["items"] if not i["ok"]]
        raise IntegrityError("integrity checks failed, nothing written: " + json.dumps(bad))
    path = write_outputs(cfg, report, ok)
    if not ok:
        raise IntegrityError(f"integrity checks failed; invalid report kept at {path}")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--date", default=datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    ap.add_argument("--snapshots-dir", type=Path)
    ap.add_argument("--splits-dir", type=Path)
    ap.add_argument("--kg-data-root", type=Path, help="directory holding kg/*.json and knowledge_extended.json")
    ap.add_argument("--runtime-db", type=Path, help="live runtime Kuzu file; copied byte-for-byte, never opened in place")
    ap.add_argument("--campaign-state", type=Path, help="read-only; sets contended when a unit is running")
    ap.add_argument("--allow-invalid", action="store_true", help="debugging: keep a report that failed checks, as <date>.invalid.json")
    ap.add_argument("--dev-splits-dir", type=Path)
    ap.add_argument("--diagnosis-store", type=Path, help="shared DiagnosisStore JSONL, opened replay-only; without it the replayed-diagnosis parts are reported unavailable")
    ap.add_argument("--bridge-mode", choices=("map", "closed"), help="the branch kg-bridge-gate selected; without it the replayed-diagnosis parts are reported unavailable")
    for name in (*PROTOCOL_SIZES, *DEV_SIZES):
        ap.add_argument("--" + name.replace("_", "-"), type=int, default=({**PROTOCOL_SIZES, **DEV_SIZES})[name])
    a = ap.parse_args(argv)
    cfg = Config(out=a.out, date=a.date, kg_data_root=a.kg_data_root, runtime_db=a.runtime_db, campaign_state=a.campaign_state, allow_invalid=a.allow_invalid,
                 diagnosis_store=a.diagnosis_store, bridge_mode=a.bridge_mode, **{k: getattr(a, k) for k in (*PROTOCOL_SIZES, *DEV_SIZES)})
    if a.dev_splits_dir:
        cfg.dev_splits_dir = a.dev_splits_dir
    if a.snapshots_dir:
        cfg.snapshots_dir = a.snapshots_dir
    if a.splits_dir:
        cfg.splits_dir = a.splits_dir
    try:
        path = run(cfg)
    except IntegrityError as exc:
        print(f"kg_offline: {exc}", file=sys.stderr)
        return 2
    print(path)
    return 0


def _pin_hash_seed() -> None:
    """The shipped keyword seed finder breaks score ties by set order, which follows PYTHONHASHSEED (41 of 3,000 sentences reorder, 7 change members)."""
    if os.environ.get("PYTHONHASHSEED") != "0" and sys.orig_argv:
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])


if __name__ == "__main__":
    _pin_hash_seed()
    sys.exit(main())
