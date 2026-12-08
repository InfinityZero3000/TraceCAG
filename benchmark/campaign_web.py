"""Web UI and JSON API for the benchmark campaign (benchmark/campaign.py). Local only: it binds 127.0.0.1."""
from __future__ import annotations

import asyncio
import contextlib
import json
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse

HERE = Path(__file__).resolve().parent

CX, CAG = "rag_topk_ircot_think_guess_cx", "cag_longcontext"
FAIR_CAG, FAIR_RAG = "cag_longcontext_think_guess", "rag_topk_think_guess"
# What each results tab merges, in priority order (the first report wins when two carry the same arm and question),
# and which comparisons to show: baselines -> our final configuration. The fair arms (same reader policy as the system)
# come first; `rag_topk` and `cag_longcontext` may answer "unknown" and stay only as reference. `fair-rag-n500` re-runs
# the system next to the fair RAG arm, so once it exists the system's rows come from that run and `final-n500`'s become a
# reproducibility check.
RESULT_SETS: dict[str, dict[str, Any]] = {
    "main": {"title": "Final comparison (n=500; baselines on the same questions)",
             "reports": ["gold-final-rerun", "fair-rag-n500", "final-n500", "fair-cag-n500", "hippo-reader-n500", "cag-50-n500", "rag-ours-n500",
                         "rag-contriever-n500", "rag-none-n500"],
             "pairs": [("hipporag_forced", CX), (FAIR_CAG, CX), ("ours_forced", CX), (FAIR_RAG, CX), (FAIR_RAG, FAIR_CAG, "read_all"),
                       ("hipporag", CX), ("ours", CX), (CAG, CX), ("rag_topk", CX)]},
    "ladder": {"title": "What each block adds (n=200)", "reports": ["ladder-n200"], "pairs": []},
    "sweep": {"title": "CAG: how much context (the questions every arm answered: the first 200 of the n=500 run)", "common": True,
              "reports": ["cag-ctx10-n200", "cag-ctx30-n200", "cag-50-n500"], "pairs": [("cag_ctx10", "cag_ctx30", "shortlist"), ("cag_ctx30", CAG, "shortlist")]},
    "cache": {"title": "Final configuration with the answer cache (n=200, cold then warm)", "reports": ["final-system-cache-n200"], "pairs": []},
    # controller-clusters had no set, so it finished with no figures and no results tab
    "controller": {"title": "Reuse controller on paraphrase clusters (n=32, cold then warm)", "reports": ["controller-clusters"], "pairs": []},
    "latency": {"title": "Cost and latency, one question at a time (n=30)",
                "reports": ["gold-latency-system-rerun", "gold-latency-baselines-rerun", "latency-system-n30", "latency-baselines-n30"], "pairs": []},
    "drift": {"title": "Cache safety on drift probes (test split)", "kind": "drift",
              "reports": ["drift-tracecag_cached", "drift-l2_only", "drift-exact_cache", "drift-l0_l1_no_certificate", "drift-l0_l1_certificate"], "pairs": []},
    # Exploratory, never headline: the error -> concept bridge on the W&I+LOCNESS dev split (docs/TRACE_CAG.md 5.7.8).
    "kg": {"title": "KG bridge: diagnosis on the W&I+LOCNESS dev split (exploratory)", "kind": "kg", "reports": ["kg-diag-bridge-probe30", "kg-diag-bridge-dev"], "pairs": []},
    # The tutor arms are one unit each; the reports are merged here and compared along the catalog's `compare_to` (5.7.3). The clean-sentence unit is left out:
    # its rows have no gold edits, so its arms would mix two kinds of sentence under one name.
    "tutor": {"title": "KG tutor on the W&I+LOCNESS dev split: does the graph help the reply? (exploratory)", "kind": "tutor",
              "reports": ["kg-tutor-off-n500", "kg-tutor-dense-n500", "kg-tutor-on-n500", "kg-tutor-overlay-n500", "kg-tutor-traversal-n500", "kg-tutor-traversal-b-n100"], "pairs": []},
    # 5.7.10 probe (n=30): kept apart from "tutor" because its arms hold the sentence and change only the learner's state.
    "pers": {"title": "KG tutor, aligned learner state, dev S1: does the reply follow the state? (probe n=30; follow-up n=221, confirmation tier)", "kind": "tutor", "reports": ["kg-pers-probe30", "kg-pers-n221"], "pairs": []},
}


def _load_three_axis():
    try:
        from benchmark.tracecag_bench.reporting import three_axis
    except ImportError:  # imported by path (tests)
        from tracecag_bench.reporting import three_axis
    return three_axis


_RESULTS_CACHE: dict[str, tuple[tuple, dict]] = {}
_READINESS_CACHE: tuple[tuple, dict] | None = None


def _report_path(camp, name: str) -> Path:
    base = camp.dir / "reports" / f"{name}.json"
    corrected = camp.dir / "reports" / f"{name}-v3.json"
    return corrected if corrected.exists() else base


def research_payload(camp) -> dict:
    global _READINESS_CACHE
    report_dir = camp.dir / "reports"
    key = (camp.state.path.stat().st_mtime if camp.state.path.exists() else 0,
           tuple(sorted((p.name, p.stat().st_mtime) for p in report_dir.glob("*.json"))))
    if _READINESS_CACHE and _READINESS_CACHE[0] == key:
        return _READINESS_CACHE[1]
    try:
        from benchmark.research_readiness import readiness_payload
    except ImportError:
        from research_readiness import readiness_payload
    payload = readiness_payload(camp)
    _READINESS_CACHE = (key, payload)
    return payload


def results_payload(camp, tab: str) -> dict:
    """Cached on the reports' modification times: the bootstrap behind it takes seconds on a 500-question report."""
    spec = RESULT_SETS.get(tab)
    if not spec:
        raise HTTPException(404, "unknown results tab")
    key = tuple((n, p.name, p.stat().st_mtime) for n in spec["reports"] if (p := _report_path(camp, n)).exists())
    hit = _RESULTS_CACHE.get(tab)
    if hit and hit[0] == key:
        return hit[1]
    out = _results_payload(camp, tab)
    _RESULTS_CACHE[tab] = (key, out)
    return out


def _results_payload(camp, tab: str) -> dict:
    spec = RESULT_SETS.get(tab)
    if not spec:
        raise HTTPException(404, "unknown results tab")
    if spec.get("kind") in ("drift", "kg", "tutor"):
        have = [n for n in spec["reports"] if _report_path(camp, n).exists()]
        return {"title": spec["title"], "empty": not have, "figures_only": True, "reports": have, "arms": {}, "paired": [], "notes": [], "offline": {}}
    ta = _load_three_axis()
    reports = []
    for name in spec["reports"]:
        path = _report_path(camp, name)
        if path.exists():
            reports.append((name, json.loads(path.read_text())))
    if not reports:
        return {"title": spec["title"], "empty": True, "arms": [], "paired": [], "notes": [], "offline": {}}
    rows, conc, fairness = ta.merge_reports([r for _, r in reports], common=bool(spec.get("common")))
    present = {r["mode"] for r in rows}
    comparisons = [{"from": p[0], "to": p[1], "varying": {p[2]: ["", ""]} if len(p) > 2 else {}, "attributable": len(p) > 2}
                   for p in spec["pairs"] if p[0] in present and p[1] in present]
    if comparisons:
        fairness = {"baseline": None, "comparisons": comparisons}
    offline: dict = {}
    for _, r in reports:
        offline.update((r.get("three_axis") or {}).get("offline") or {})
    table = ta.three_axis_table(rows, fairness, conc, offline=offline)
    return {"title": spec["title"], "empty": False, "reports": [n for n, _ in reports], **table}


def create_app(camp) -> FastAPI:
    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        task = asyncio.create_task(camp.run_forever())
        yield
        camp.stop = True
        task.cancel()
        if camp._proc:   # the unit runs in its own process group, so Ctrl+C does not reach it: stop it with the daemon
            import importlib
            importlib.import_module(type(camp).__module__).kill_unit_process(camp._proc.pid)

    app = FastAPI(title="TRACE-CAG benchmark campaign", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return (HERE / "campaign_ui.html").read_text()

    @app.get("/api/state")
    async def state() -> dict:
        snap = camp.snapshot()
        ready = await asyncio.to_thread(research_payload, camp)
        snap["research_readiness"] = {"counts": ready["counts"], "gold_ready": ready["gold_ready"]}
        return snap

    @app.get("/api/research-readiness")
    async def research_readiness() -> dict:
        return await asyncio.to_thread(research_payload, camp)

    @app.get("/api/log/{unit_id}", response_class=PlainTextResponse)
    async def log(unit_id: str, tail: int = 120) -> str:
        if unit_id not in camp.by_id and unit_id != "proxy":
            raise HTTPException(404, "unknown unit")
        path = camp.dir / "logs" / f"{unit_id}.log"
        if not path.exists():
            return "(no log yet)"
        lines = path.read_bytes().decode("utf-8", "replace").rstrip("\n").split("\n")
        # progress bars rewrite one line with carriage returns: show the last state of each, not the whole animation
        return "\n".join(line.split("\r")[-1] for line in lines[-tail:])

    @app.get("/api/figures/{tab}")
    async def figures(tab: str) -> list[dict]:
        if tab not in RESULT_SETS and tab != "quota":
            raise HTTPException(404, "unknown results tab")
        files = sorted(camp.stats_dir.glob(f"{tab}__*.png")) if camp.stats_dir.exists() else []
        if camp.simulate and tab == "quota":
            sim = camp.dir / "figures" / "quota"
            files = [sim / f"{p.name}" for p in sorted(sim.glob("*.png"))] if sim.exists() else []
            return [{"file": f"quota__{f.name}", "figure": f.stem, "mtime": int(f.stat().st_mtime)} for f in files]
        return [{"file": f.name, "figure": f.stem.split("__", 1)[1], "mtime": int(f.stat().st_mtime)} for f in files]

    @app.get("/figures/{filename}")
    async def figure_file(filename: str):
        if not re.fullmatch(r"[A-Za-z0-9_.\-]+\.png", filename):
            raise HTTPException(404, "not a figure")
        path = camp.stats_dir / filename
        if not path.is_file() and camp.simulate and filename.startswith("quota__"):
            path = camp.dir / "figures" / "quota" / (filename.split("__", 1)[1])
        if not path.is_file():
            raise HTTPException(404, "no such figure")
        return FileResponse(path, media_type="image/png")

    @app.get("/api/results/{tab}")
    async def results(tab: str) -> dict:
        return await asyncio.to_thread(results_payload, camp, tab)   # off the event loop: the UI and the API stay responsive

    @app.post("/api/control")
    async def control(body: dict) -> dict:
        outcome = camp.control(str(body.get("action", "")), body.get("unit"))
        if outcome != "ok":
            raise HTTPException(400, outcome)
        return {"ok": True}

    return app


def serve(camp, port: int) -> None:
    import uvicorn

    print(f"Campaign UI: http://127.0.0.1:{port}   (Ctrl+C stops the daemon; state is kept in {camp.state.path})", flush=True)
    uvicorn.run(create_app(camp), host="127.0.0.1", port=port, log_level="warning")
