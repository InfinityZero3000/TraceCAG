"""Multi-day benchmark campaign: sessions sized to the day's quota, started after every reset, with a web UI.

Groq's limit that binds this benchmark is tokens per day per organization (200k). With 19 keys in 19 organizations
the day holds about 3.8M tokens, and a step that runs past that dies half way and wastes what it spent. So the work
is cut into *units* (each small enough to finish inside one day, most of them resumable), and each day's *session*
runs only the units whose estimated cost still fits in what is left of that day's budget, with a reserve:

    budget = (organizations alive at session start) x 200k x usable_fraction            (default 0.85)
    a unit starts only if  used_so_far + estimate x unit_margin <= budget

Estimates are re-measured as units finish (the HippoRAG index is costed per passage, so the first index unit
corrects all the later ones). A unit that fails validation is retried in the next session, not the same day, so a
bad day does not spend the quota twice. After 00:05 UTC the next session opens by itself.

    python -m benchmark.campaign plan                      # the schedule the manifest produces today
    python -m benchmark.campaign start --port 8780         # daemon + web UI, leave it running
    python -m benchmark.campaign start --simulate --speed 3600   # a day in 24 s, no quota: to see the UI

State lives in reports/campaign/state.json and survives a restart; killing the process loses at most the unit that
was running, and that unit is run again (units are idempotent or resumable).
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import gzip
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
AI_SERVICE = ROOT.parent
DEFAULT_MANIFEST = HERE / "campaign_manifest.json"
STATE_DIR = ROOT / "reports" / "campaign"

DONE, FAILED, PENDING, RUNNING, SKIPPED, BLOCKED = "done", "failed", "pending", "running", "skipped", "blocked"
HIPPO_CONTAINER = "tracecag-hippo"     # the manifest's docker units run under this name, so a leftover one can be removed
DAILY_LIMIT_PATTERN = re.compile(r"tokens per day|TPD\)|Limit 200000, Used", re.I)
STATE_VERSION = 2
RECURRING_BLANKED_ENV = ("GROQ_API_KEY", "GROQ_API_KEYS", "GROQ_KEYS", "GEMINI_API_KEY")   # zero-token jobs get no provider key


# ── time ──────────────────────────────────────────────────────────────────────

class Clock:
    """Wall clock in UTC. With `start` and `speed` it is a virtual clock (simulation only); otherwise it is the real
    clock on every call, so a laptop that slept catches up instead of drifting."""

    def __init__(self, speed: float = 1.0, start: datetime | None = None) -> None:
        self.real = start is None and speed == 1.0
        self.speed, self._real0, self._virt0 = speed, time.monotonic(), start or datetime.now(timezone.utc)

    def now(self) -> datetime:
        if self.real:
            return datetime.now(timezone.utc)
        return self._virt0 + timedelta(seconds=(time.monotonic() - self._real0) * self.speed)

    async def sleep(self, virtual_seconds: float) -> None:
        await asyncio.sleep(max(0.01, virtual_seconds / self.speed))


# ── manifest and planning (pure) ──────────────────────────────────────────────

def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict:
    data = json.loads(Path(path).read_text())
    ids = [u["id"] for u in data["units"]]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate unit ids")
    for u in data["units"]:
        missing = [n for n in u.get("needs", []) if n not in ids]
        if missing:
            raise ValueError(f"{u['id']} needs unknown units {missing}")
        if "not_before_date" in u:
            date.fromisoformat(u["not_before_date"])
    rids = [r["id"] for r in data.get("config", {}).get("recurring", [])]
    if len(rids) != len(set(rids)) or set(rids) & set(ids):
        raise ValueError("recurring ids must be unique and differ from unit ids")
    for r in data.get("config", {}).get("recurring", []):
        cmd = r.get("cmd")
        if not (isinstance(cmd, list) and cmd and all(isinstance(a, str) for a in cmd)):
            raise ValueError(f"recurring {r['id']}: cmd must be a non-empty list of strings")
        [a.format(py="", root="", ai="", out="") for a in cmd]
        dtime(*map(int, r.get("start_utc", "00:00").split(":")))
        if "retry_after_min" in r and not (isinstance(r["retry_after_min"], (int, float)) and r["retry_after_min"] > 0):
            raise ValueError(f"recurring {r['id']}: retry_after_min must be a positive number")
        if "network_host" in r and not (isinstance(r["network_host"], str) and r["network_host"]):
            raise ValueError(f"recurring {r['id']}: network_host must be a host name")
    return data


RECURRING_TRIES_PER_DAY = 3   # a job that keeps failing for a real reason must not loop all day


def network_up(host: str) -> bool:
    try:
        socket.getaddrinfo(host, 443)
        return True
    except OSError:
        return False


def estimate(unit: dict, calibration: dict[str, float]) -> float:
    """Tokens a unit is expected to cost; per-item calibration from finished units replaces the manifest's guess."""
    key = unit.get("calib_key")
    if key and key in calibration and unit.get("items"):
        return calibration[key] * unit["items"]
    return float(unit.get("est_tokens", 0))


def capacity(orgs_alive: int, cfg: dict) -> int:
    return int(orgs_alive * cfg["org_daily_tokens"] * cfg["usable_fraction"])


def carried_budget(orgs: int, cfg: dict, prev_used: float, prev_orgs: int, hours_since_prev_end: float) -> tuple[int, float]:
    """Today's budget if Groq's daily limit refills gradually instead of resetting at 00:00 UTC (its docs do not say).

    Under a refill, what yesterday spent comes back over 24 hours after it was spent, so a day whose spending ended late
    starts the next session partly empty. Assume the worst: per organization, available = 1 - yesterday's share +
    hours since it ended / 24, and keep the same reserve (1 - usable_fraction) out of that. Sessions that end within a
    few hours of 00:05 (the normal case) lose nothing; under a hard midnight reset this only costs a late day some budget.
    """
    share = prev_used / max(1.0, prev_orgs * cfg["org_daily_tokens"])
    available = min(1.0, 1.0 - share + max(0.0, hours_since_prev_end) / 24.0)
    frac = max(0.0, min(cfg["usable_fraction"], available - (1.0 - cfg["usable_fraction"])))
    return int(orgs * cfg["org_daily_tokens"] * frac), round(available, 3)


def ready(unit: dict, status: dict[str, str]) -> bool:
    return status.get(unit["id"]) == PENDING and all(status.get(n) in (DONE, SKIPPED) for n in unit.get("needs", []))


def pick_next(units: list[dict], status: dict[str, str], remaining: float, cfg: dict, calibration: dict[str, float],
              include_optional: bool = True, not_before: dict[str, str] | None = None, today: str | None = None) -> dict | None:
    """The next unit to start: one whose estimate (with margin) still fits in what is left of the day.

    Four passes. *Critical* units (the HippoRAG index and retrieval, the longest chain and the one with a gate that can
    fail) go first, in manifest order. Then the other required units, largest first, because filling a day's leftover
    with the biggest thing that fits wastes the least. Then optional units, the same way. Then units marked `last`
    (required, but added after the plan was set, so they must not push anything already scheduled), in manifest order.
    """
    def eligible(u: dict) -> bool:
        if not ready(u, status):
            return False
        if not_before and today and not_before.get(u["id"], "") > today:
            return False
        if today and u.get("not_before_date", "") > today:   # a manifest date (UTC, ISO), unlike the state's retry dates
            return False
        return estimate(u, calibration) * cfg["unit_margin"] <= remaining

    early = [u for u in units if not u.get("last")]
    passes = [[u for u in early if u.get("critical") and not u.get("optional") and eligible(u)],
              sorted((u for u in early if not u.get("critical") and not u.get("optional") and eligible(u)), key=lambda u: -estimate(u, calibration))]
    if include_optional:
        passes.append(sorted((u for u in early if u.get("optional") and eligible(u)), key=lambda u: -estimate(u, calibration)))
    # Only once nothing earlier is still waiting for a day: `last` means after everything, not "whatever fits today".
    if not any(status.get(u["id"]) == PENDING for u in early if include_optional or not u.get("optional")):
        passes.append([u for u in units if u.get("last") and eligible(u)])
    for group in passes:
        if group:
            return group[0]
    return None


def plan_days(units: list[dict], status: dict[str, str], cfg: dict, orgs: int, days: int, calibration: dict[str, float] | None = None,
              start: date | None = None, used_today: float = 0.0, include_optional: bool = True) -> list[dict]:
    """The schedule the same rule would produce if every estimate held (the UI shows it; the daemon re-decides live)."""
    calibration, status, out = calibration or {}, dict(status), []
    day = start or datetime.now(timezone.utc).date()
    for d in range(days):
        cap, used, todays = capacity(orgs, cfg), used_today if d == 0 else 0.0, []
        while True:
            u = pick_next(units, status, cap - used, cfg, calibration, include_optional, today=(day + timedelta(days=d)).isoformat())
            if u is None:
                break
            cost = estimate(u, calibration)
            used += cost
            todays.append({"id": u["id"], "est": cost})
            status[u["id"]] = DONE
        out.append({"date": (day + timedelta(days=d)).isoformat(), "budget": cap, "planned": round(used), "units": todays})
        if all(status[x["id"]] in (DONE, SKIPPED, FAILED, BLOCKED) for x in units if include_optional or not x.get("optional")):
            break
    return out


def overflow(units: list[dict], status: dict[str, str], schedule: list[dict]) -> list[str]:
    """Units no day of the schedule reached: what falls off a campaign that is too long for the days available."""
    planned = {x["id"] for day in schedule for x in day["units"]}
    return [u["id"] for u in units if status.get(u["id"]) == PENDING and u["id"] not in planned]


# ── state ─────────────────────────────────────────────────────────────────────

class State:
    """JSON on disk, atomically replaced; every mutation goes through `update`."""

    def __init__(self, path: Path, manifest: dict, recover_running: bool = True) -> None:
        self.path, self._lock = path, threading.RLock()
        self.data: dict[str, Any] = {"version": STATE_VERSION, "paused": False, "units": {}, "sessions": {}, "attempts": [],
                                    "calibration": {}, "gate": None, "orgs": {}, "events": [], "not_before": {}, "recurring": {}}
        loaded = None
        for candidate in (path, path.with_suffix(".prev.json")):   # a damaged state file falls back to the copy before it
            with contextlib.suppress(FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
                loaded = json.loads(candidate.read_text())
                break
        if loaded is None and path.exists():
            raise RuntimeError(f"{path} and its .prev.json are unreadable; restore one from reports/campaign/archive/daily/")
        self.data.update(loaded or {})
        migrated = self._migrate()
        for rec in self.data.setdefault("recurring", {}).values():
            if recover_running and rec.get("last_status") == RUNNING:   # the daemon died under it: FAILED (retried the same date only with retry_after_min)
                kill_group(rec.get("pid"))
                rec.update(last_status=FAILED, pid=None, finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        for u in manifest["units"]:
            self.data["units"].setdefault(u["id"], {"status": PENDING, "attempts": 0})
            rec = self.data["units"][u["id"]]
            if recover_running and rec["status"] == RUNNING:   # the daemon died while this was running: stop what is left of it, run it again
                if rec.get("pid"):
                    kill_unit_process(rec["pid"])
                rec["status"] = PENDING
        if migrated:
            # Keep the exact v1 file beside the state before the first v2 save.
            # Normal .prev.json rotation is not enough: it is overwritten on
            # every later state mutation.
            backup = path.with_name("state.v1.backup.json")
            if path.exists() and not backup.exists():
                backup.write_bytes(path.read_bytes())
            self.save()

    def _migrate(self) -> bool:
        """Upgrade legacy unit/session state without inventing token usage.

        v1 kept only the latest record for a unit.  Therefore an old retry
        cannot be reconstructed exactly.  It is represented as a zero-charge
        legacy attempt and the session's authoritative `used` remainder stays
        unattributed, instead of duplicating the latest unit token count.
        """
        version = int(self.data.get("version") or 1)
        self.data.setdefault("attempts", [])
        for sess in self.data.get("sessions", {}).values():
            sess.setdefault("attempt_ids", [])
        if version >= STATE_VERSION:
            self.data["version"] = STATE_VERSION
            return False
        attempts: list[dict] = []
        occurrence: dict[tuple[str, str], int] = {}
        for day, sess in sorted(self.data.get("sessions", {}).items()):
            for uid in sess.get("units", []):
                key = (day, uid)
                occurrence[key] = occurrence.get(key, 0) + 1
                rec = self.data.get("units", {}).get(uid, {})
                is_latest = rec.get("session") == day and occurrence[key] == (sess.get("units") or []).count(uid)
                measured = rec.get("tokens") if is_latest else None
                aid = f"legacy:{day}:{uid}:{occurrence[key]}"
                attempts.append({
                    "attempt_id": aid, "unit_id": uid, "session": day,
                    "started": rec.get("started") if is_latest else None,
                    "finished": rec.get("finished") if is_latest else None,
                    "status": rec.get("status") if is_latest else "legacy_unknown",
                    "exit": rec.get("exit") if is_latest else None,
                    "measured_tokens": measured,
                    "charged_tokens": int(measured or 0),
                    "note": rec.get("note", "") if is_latest else "migrated from v1; exact retry charge unavailable",
                    "legacy": True,
                })
                sess["attempt_ids"].append(aid)
        self.data["attempts"] = attempts
        self.data["version"] = STATE_VERSION
        return True

    def save(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=1, ensure_ascii=False))
            if self.path.exists():
                os.replace(self.path, self.path.with_suffix(".prev.json"))
            tmp.replace(self.path)

    def update(self, fn: Callable[[dict], None]) -> None:
        with self._lock:
            fn(self.data)
            self.save()

    def event(self, level: str, text: str, now: datetime) -> None:
        def add(d: dict) -> None:
            d["events"] = (d["events"] + [{"t": now.isoformat(timespec="seconds"), "level": level, "text": text}])[-300:]
        self.update(add)

    def statuses(self) -> dict[str, str]:
        return {k: v["status"] for k, v in self.data["units"].items()}


# ── preservation ──────────────────────────────────────────────────────────────

MIRROR_DIR = ROOT / "writing_outputs" / "20261005_f1_literature_survey" / "data" / "campaign"
# What a day of HippoRAG work cost in tokens and cannot be recomputed locally: OpenIE output, the LLM reply cache, the
# retrieval. Embeddings and the graph are rebuilt from these without a single API call, so they are left out.
SNAPSHOT_GLOBS = ["reports/campaign/state.json", "reports/campaign/proxy_ledger.jsonl", "reports/hipporag/index/index_meta.json",
                  "reports/hipporag/index/openie_results_*.json", "reports/hipporag/index/llm_cache/*.sqlite", "reports/hipporag/retrieval.json",
                  "reports/campaign/checkpoints/*.jsonl"]


def gzip_copy(src: Path, dst: Path) -> str:
    """Compress src to dst atomically; returns the sha256 of the uncompressed bytes."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp, digest = dst.with_name(dst.name + ".tmp"), hashlib.sha256()
    with src.open("rb") as fi, gzip.open(tmp, "wb") as fo:
        for chunk in iter(lambda: fi.read(1 << 20), b""):
            digest.update(chunk)
            fo.write(chunk)
    tmp.replace(dst)
    return digest.hexdigest()


def gunzip_to(src: Path, dst: Path, sha256: str | None = None) -> None:
    """Restore an archived copy atomically, refusing one whose checksum does not match."""
    data = gzip.decompress(src.read_bytes())
    if sha256 and hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"{src} does not match its recorded checksum")
    tmp = dst.with_name(dst.name + ".restore")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_bytes(data)
    tmp.replace(dst)


def readable_report(path: Path) -> bool:
    with contextlib.suppress(Exception):
        return bool(json.loads(path.read_text()).get("observations"))
    return False


# ── quota ─────────────────────────────────────────────────────────────────────

def fingerprint(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:8]


def probe_keys(keys: list[str], post: Callable[..., Any], model: str) -> list[dict]:
    """Which keys can spend tokens today, and which organization each belongs to. Costs ~20 tokens per key.

    The organization comes from a request larger than the per-minute input limit: Groq refuses it with HTTP 413 and names
    the organization in the message, and a refused request is not billed. Keys are never logged, only fingerprints.
    """
    url = "https://api.groq.com/openai/v1/chat/completions"
    out = []
    for key in keys:
        head = {"Authorization": f"Bearer {key}"}
        row: dict[str, Any] = {"fp": fingerprint(key), "org": None, "alive": False, "reason": ""}
        try:
            big = post(url, headers=head, json={"model": model, "messages": [{"role": "user", "content": "word " * 9000}], "max_tokens": 1}, timeout=30)
            m = re.search(r"organization `(org_[A-Za-z0-9]+)`", getattr(big, "text", "") or "")
            row["org"] = m.group(1) if m else None
            r = post(url, headers=head, json={"model": model, "messages": [{"role": "user", "content": "ok"}], "max_tokens": 1, "reasoning_effort": "none"}, timeout=30)
            body = getattr(r, "text", "") or ""
            if r.status_code == 200:
                row["alive"] = True
            elif r.status_code == 429 and not DAILY_LIMIT_PATTERN.search(body):
                row["alive"], row["reason"] = True, "busy this minute"       # a per-minute 429 is not an empty day
            else:
                row["reason"] = ("daily limit reached" if r.status_code == 429 else f"HTTP {r.status_code}")
        except Exception as exc:  # network: unknown, not alive
            row["reason"] = type(exc).__name__
        out.append(row)
    return out


def alive_orgs(probe: list[dict]) -> int:
    """Distinct organizations among the live keys; two keys of one organization share its 200k."""
    return len({p["org"] or p["fp"] for p in probe if p["alive"]})


# ── measuring what a unit spent ───────────────────────────────────────────────

def _is_our_unit(pid: int) -> bool:
    """A pid saved before a reboot may now belong to something else: only kill it if it still runs one of our commands."""
    with contextlib.suppress(Exception):
        cmd = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True, timeout=10).stdout
        return "benchmark." in cmd or "docker" in cmd
    return False


def kill_group(pid: int | None) -> None:
    if pid and _is_our_unit(pid):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(pid, signal.SIGKILL)


def kill_unit_process(pid: int | None) -> None:
    """Stop a unit's whole process group, and its container: `docker run` does not stop the container when the CLI is
    killed, so a unit run again after a restart would otherwise index next to the old one, both spending quota."""
    kill_group(pid)
    with contextlib.suppress(Exception):
        subprocess.run(["docker", "rm", "-f", HIPPO_CONTAINER], capture_output=True, timeout=60)


def tokens_in_report(path: Path) -> int | None:
    if not path.exists():
        return None
    rep = json.loads(path.read_text())
    total = 0
    for o in rep.get("observations") or []:
        if o.get("reused"):                       # copied from an earlier report: not spent by this unit
            continue
        u = o.get("llm_usage") or (o.get("retrieval_meta") or {}).get("llm_usage")
        if not u:
            total += int(o.get("total_tokens") or 0)
            continue
        roles = u.get("by_role") or {}
        if roles and str(o.get("mode", "")).endswith("_forced"):
            # A forced row carries its base call too (merge_usage): only the extra "force" turn is new. Counting the
            # whole row counted every base call twice (latency-baselines: 418k recorded for 254k spent).
            total += int((roles.get("force") or {}).get("total_tokens") or 0)
        elif roles:
            # HippoRAG retrieval usage rides along on the reader's row but was spent, and counted, by the retrieve units.
            # A replayed tutor diagnosis is a copy of a call another arm already paid for.
            total += sum(int(v.get("total_tokens") or 0) for r, v in roles.items() if not r.startswith(("hipporag_", "replayed_")))
        else:
            total += int(u["total_tokens"])
    return total


def tokens_in_ledger(path: Path, since: float) -> int:
    if not path.exists():
        return 0
    total = 0
    for line in path.read_text().splitlines():
        if line.strip():
            e = json.loads(line)
            if e.get("ts", 0) >= since:
                total += int(e.get("total_tokens") or 0)
    return total


def tokens_in_checkpoint(path: Path) -> int:
    """Best-effort live spend from completed checkpoint rows; never final accounting."""
    if not path.exists():
        return 0
    total = 0
    with contextlib.suppress(OSError, UnicodeDecodeError):
        for line in path.read_text().splitlines():
            with contextlib.suppress(json.JSONDecodeError, TypeError, ValueError):
                row = json.loads(line)
                usage = row.get("llm_usage") or (row.get("retrieval_meta") or {}).get("llm_usage") or {}
                total += int(usage.get("total_tokens") or row.get("total_tokens") or 0)
    return total


def validate_report(path: Path, max_error_rate: float = 0.05, *, provenance_required: bool = False) -> tuple[bool, str]:
    if not path.exists():
        return False, "no report written"
    rep = json.loads(path.read_text())
    rows = rep.get("observations") or []
    if not rows:
        return False, "report has no observations"
    bad = {}
    by: dict[str, list[int]] = {}
    for o in rows:
        if not o.get("is_warm"):
            by.setdefault(o["mode"], []).append(1 if o.get("error") else 0)
    for mode, errs in by.items():
        if sum(errs) / len(errs) > max_error_rate:
            bad[mode] = f"{sum(errs)}/{len(errs)}"
    if bad:
        return False, f"too many unanswered: {bad}"
    validation = rep.get("run_validation")
    if not isinstance(validation, dict):
        return False, "run_validation is missing"
    if validation.get("passed") is not True:
        return False, "run validation FAILED"
    if provenance_required:
        missing = []
        dataset = rep.get("dataset") or {}
        config = rep.get("configuration") or {}
        provenance = rep.get("provenance") or {}
        fairness = rep.get("fairness")
        for key, value in {
            "schema_version>=3": int(rep.get("schema_version") or 0) >= 3,
            "dataset.name": dataset.get("name"), "dataset.sha256": dataset.get("sha256"),
            "configuration.provider": config.get("provider"), "configuration.model": config.get("model"),
            "configuration.seed": "seed" in config, "fairness": isinstance(fairness, dict),
            "provenance.sample_ids_sha256": provenance.get("sample_ids_sha256"),
            "provenance.prompt_sha256": provenance.get("prompt_sha256"),
            "provenance.configuration_sha256": provenance.get("configuration_sha256"),
            "provenance.implementation_sha256": provenance.get("implementation_sha256"),
            "provenance.reader_policy": provenance.get("reader_policy"),
            "concurrency": bool(rep.get("sample_concurrency") or rep.get("concurrency")),
        }.items():
            if not value:
                missing.append(key)
        if missing:
            return False, "missing research provenance: " + ", ".join(missing)
    return True, "ok"


def parse_kg_gate(log: str) -> dict:
    """The `KG_BRIDGE_GATE {json}` line that benchmark/kg_bridge_gate.py prints; anything else fails the gate."""
    lines = [ln for ln in log.splitlines() if ln.startswith("KG_BRIDGE_GATE ")]
    try:
        verdict = json.loads(lines[-1].split(" ", 1)[1])
        return {"passed": verdict["passed"] is True, "selected": verdict.get("selected"), "reason": str(verdict.get("reason") or "")}
    except (IndexError, ValueError, KeyError):
        return {"passed": False, "selected": None, "reason": "no readable KG_BRIDGE_GATE line in the gate log"}


def parse_gate(log: str, cfg: dict) -> dict:
    """HippoRAG fidelity gate from `published_baseline --retrieval-only` output (recall@5, passage level)."""
    # Both on "this sample" (the n=500 questions HippoRAG retrieved for): Contriever's "all" figure is over 1,000
    # questions, so comparing it with HippoRAG's would set two different question sets against each other.
    found = {m.group(1): (float(m.group(4)), int(m.group(3))) for m in re.finditer(
        r"retrieval (\w+)\s+passage recall@5: ([\d.]+) on all (\d+) questions, ([\d.]+) on this sample", log)}
    if "hipporag" not in found or "contriever" not in found:
        return {"passed": False, "reason": "recall lines missing", "found": found}
    hippo, dense = found["hipporag"][0], found["contriever"][0]
    n = found["hipporag"][1]
    ok = n >= cfg["gate_min_queries"] and hippo >= dense + cfg["gate_min_gain"] and hippo >= cfg["gate_min_recall"]
    return {"passed": ok, "hipporag": hippo, "contriever": dense, "gain": round(hippo - dense, 1), "n": n,
            "needs": f"n>={cfg['gate_min_queries']}, gain>={cfg['gate_min_gain']}, recall>={cfg['gate_min_recall']}",
            "published": {"hipporag_v1_contriever_recall5": 52.1, "hipporag_v1_gain_over_contriever": 5.5, "hipporag2_gain_over_dense": 5.0}}


# ── the campaign ──────────────────────────────────────────────────────────────

class Campaign:
    def __init__(self, manifest: dict, state: State, clock: Clock, *, simulate: bool = False, already_used_today: int = 0,
                 probe: Callable[[], list[dict]] | None = None, runner: Callable[..., Any] | None = None, state_dir: Path = STATE_DIR,
                 stats_dir: Path | None = None) -> None:
        self.m, self.state, self.clock, self.simulate = manifest, state, clock, simulate
        self.cfg, self.units = manifest["config"], manifest["units"]
        self.by_id = {u["id"]: u for u in self.units}
        self.already_used_today = already_used_today
        self._probe, self._runner, self.dir = probe, runner, state_dir
        self.stats_dir = stats_dir or ROOT / "docs" / "figures" / "stats"
        self.mirror_dir = MIRROR_DIR
        self.stop = False
        self.current: str | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self.recurring = {r["id"]: r for r in self.cfg.get("recurring", [])}
        self._recurring_tasks: dict[str, asyncio.Task] = {}
        self._net_waiting: set[str] = set()

    # -- helpers
    def _today(self) -> str:
        return self.clock.now().date().isoformat()

    def _session(self) -> dict | None:
        return self.state.data["sessions"].get(self._today())

    def _seconds_to_next_session(self) -> float:
        now = self.clock.now()
        hh, mm = map(int, self.cfg["session_start_utc"].split(":"))
        nxt = datetime.combine(now.date() + timedelta(days=1), dtime(hh, mm), tzinfo=timezone.utc)
        return max(1.0, (nxt - now).total_seconds())

    def _past_latest_start(self) -> bool:
        hh, mm = map(int, self.cfg["latest_unit_start_utc"].split(":"))
        return self.clock.now().time() >= dtime(hh, mm)

    # -- quota probe and session opening
    def open_session(self) -> dict:
        today, now = self._today(), self.clock.now()
        probe = self._probe() if self._probe else ([{"fp": f"sim{i}", "org": f"org_sim{i}", "alive": True, "reason": ""} for i in range(19)] if self.simulate else self._real_probe())
        if probe and all(not p["alive"] and p["reason"] and not p["reason"].startswith(("HTTP", "daily")) for p in probe):
            # Every key failed before Groq answered: no network (a Mac just woke up, Wi-Fi not back yet). Opening the
            # session now would give it a zero budget and lose the day; wait and probe again instead.
            self.state.event("warn", f"quota probe: no key reachable ({probe[0]['reason']}); retrying in 2 minutes", now)
            return None
        orgs = alive_orgs(probe)
        used0 = self.already_used_today if not self.state.data["sessions"] else 0
        budget = capacity(orgs, self.cfg)   # the whole day; what manual runs already spent is counted in `used`, once
        prev = self._previous_session(today)
        carry = None
        if prev:
            end = self._session_end(prev)
            reduced, available = carried_budget(orgs, self.cfg, prev["used"], prev.get("orgs_alive") or orgs, (now - end).total_seconds() / 3600)
            if reduced < budget:
                carry = {"available_fraction": available, "previous_end": end.isoformat(timespec="seconds"), "full_budget": budget}
                budget = reduced
        sess = {"date": today, "started": now.isoformat(timespec="seconds"), "orgs_alive": orgs, "keys": len(probe), "budget": budget,
                "used": used0, "status": "running", "units": [], "attempt_ids": [], "carry_over": carry,
                "probe": [{k: p[k] for k in ("fp", "org", "alive", "reason")} for p in probe]}
        self.state.update(lambda d: d["sessions"].__setitem__(today, sess))
        self.state.event("info", f"Session {today}: {orgs} of {len(probe)} keys can spend tokens, budget {budget:,} tokens"
                         + (f" (reduced: yesterday's spending ended {carry['previous_end']}, so at most {carry['available_fraction']:.0%} of each organization's day may have refilled)" if carry else ""), now)
        return sess

    def _previous_session(self, today: str) -> dict | None:
        earlier = [k for k in self.state.data["sessions"] if k < today]
        return self.state.data["sessions"][max(earlier)] if earlier else None

    def _session_end(self, sess: dict) -> datetime:
        """When a session last spent tokens: its last unit's finish (a unit may run past midnight), else its start."""
        ids = set(sess.get("attempt_ids") or [])
        times = [a.get("finished") for a in self.state.data.get("attempts", []) if a.get("attempt_id") in ids]
        if not any(times):
            times += [self.state.data["units"][u].get("finished") for u in sess.get("units", [])]
        times.append(sess["started"])
        return max(datetime.fromisoformat(t) for t in times if t)

    def _real_probe(self) -> list[dict]:
        import httpx

        from benchmark.tracecag_bench.config import BenchmarkConfig, load_env_file

        load_env_file()
        BenchmarkConfig.from_env(provider="groq", model=os.getenv("GROQ_MODEL", ""), seed=42, cache_repeats=1, generation_policy="auto",
                                 evidence_mode="corpus", require_primary_provider=False, allow_fallback=False, allow_degraded_kg=False).apply_environment()
        from api.core.groq_key_pool import parse_groq_keys

        keys = parse_groq_keys(os.getenv("GROQ_API_KEYS", "") or os.getenv("GROQ_API_KEY", ""))
        return probe_keys(keys, httpx.post, os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"))

    # -- running one unit
    def _fmt(self, parts: list[str]) -> list[str]:
        sub = {"py": sys.executable, "root": str(ROOT), "ai": str(AI_SERVICE), "out": str(self.dir)}
        return [p.format(**sub) for p in parts]

    async def run_unit(self, u: dict, sess: dict) -> None:
        uid, started = u["id"], self.clock.now()
        est = estimate(u, self.state.data["calibration"])
        seq = 1 + sum(a.get("unit_id") == uid for a in self.state.data.get("attempts", []))
        attempt_id = f"{sess['date']}:{uid}:{seq}"
        self.current = uid
        def begin(d: dict) -> None:
            rec = d["units"][uid]
            for key in ("finished", "exit", "tokens", "pid"):
                rec.pop(key, None)
            rec.update(status=RUNNING, started=started.isoformat(timespec="seconds"), session=sess["date"], est=round(est),
                       attempts=rec["attempts"] + 1, note="", attempt_id=attempt_id)
            d.setdefault("attempts", []).append({
                "attempt_id": attempt_id, "unit_id": uid, "session": sess["date"],
                "started": started.isoformat(timespec="seconds"), "started_epoch": time.time(),
                "finished": None, "status": RUNNING, "exit": None,
                "measured_tokens": None, "charged_tokens": 0, "note": "",
            })
            d["sessions"][sess["date"]].setdefault("attempt_ids", []).append(attempt_id)
        self.state.update(begin)
        self.state.event("info", f"start {uid} (est {est:,.0f} tokens)", started)
        t0 = time.time()
        log = self.dir / "logs" / f"{uid}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        if self.simulate:
            rc, measured, note = await self._simulate(u, est)
        else:
            rc, measured, note = await self._execute(u, log, t0)
        finished = self.clock.now()
        ok = rc == 0 and note == "ok"
        daily = (not ok) and log.exists() and bool(DAILY_LIMIT_PATTERN.search(log.read_text()[-6000:]))
        if not ok and not daily:
            daily = await asyncio.to_thread(self._quota_spent, sess)
        spent = measured if measured is not None else int(est * (1.0 if ok else 0.5))
        kept = self.checkpointed(uid)
        if daily:
            # The day's quota ran out under the unit, which is no fault of the unit: it waits for tomorrow without
            # spending one of its retries, and resumes from its checkpoint instead of from the first question.
            note = f"paused at the daily quota ceiling; {kept} answers checkpointed, resumes next session"

        def done(d: dict) -> None:
            rec = d["units"][uid]
            if daily:
                rec["attempts"] -= 1
            rec.update(finished=finished.isoformat(timespec="seconds"), exit=rc, tokens=measured, note=note, status=DONE if ok else (FAILED if rec["attempts"] > u.get("retries", 1) else PENDING))
            attempt = next(a for a in reversed(d["attempts"]) if a["attempt_id"] == attempt_id)
            attempt.update(finished=finished.isoformat(timespec="seconds"), exit=rc,
                           status=DONE if ok else ("daily_quota" if daily else FAILED),
                           measured_tokens=measured, charged_tokens=spent, note=note)
            d["sessions"][sess["date"]]["used"] += spent
            d["sessions"][sess["date"]]["units"].append(uid)
            if not ok and rec["status"] == PENDING:
                d["not_before"][uid] = (finished.date() + timedelta(days=1)).isoformat()   # retry tomorrow, not into a day that just failed
            if ok and measured and u.get("calib_key") and u.get("items") and rec["attempts"] == 1:
                d["calibration"][u["calib_key"]] = measured / u["items"]
            if daily:
                d["sessions"][sess["date"]]["status"] = "exhausted"
        self.state.update(done)
        self.state.event("ok" if ok else ("warn" if daily else "error"), f"{uid}: {'done' if ok else 'paused' if daily else 'FAILED'} ({note}); tokens {spent:,}", finished)
        self.current = None
        if ok:
            with contextlib.suppress(Exception):
                self.archive_report(uid)
            self.checkpoint_path(uid).unlink(missing_ok=True)   # the report holds every answer now; a re-run starts fresh
        elif u.get("report") and self.state.data["units"][uid].get("archive"):
            # A re-run of a unit that already had a good result failed: its report may now be the failed one. Put the
            # latest good copy back and keep the unit done, rather than lose a result that was paid for.
            entry = self.restore_report(uid)
            if entry:
                self.state.update(lambda d: d["units"][uid].update(status=DONE, note=f"re-run failed ({note}); kept the result archived {entry['t']}"))
                self.state.event("warn", f"{uid}: re-run failed; restored the good result archived {entry['t']}", self.clock.now())
        if ok and u.get("gate"):
            await self._after_gate(u, log)
        if ok:
            await self.publish_figures(u.get("report"))
        await self.publish_quota_figures()      # after failures too: a failed unit still spent quota
        if ok and u.get("stop_campaign"):
            self.state.update(lambda d: d.__setitem__("paused", True))
            self.state.event("ok", f"{uid}: final package complete; campaign auto-paused", self.clock.now())

    def checkpoint_path(self, uid: str) -> Path:
        return self.dir / "checkpoints" / f"{uid}.jsonl"

    def checkpointed(self, uid: str) -> int:
        p = self.checkpoint_path(uid)
        return sum(1 for _ in p.open()) if p.exists() else 0

    def _quota_spent(self, sess: dict) -> bool:
        """After a failure the log did not explain: did the organizations run out? Re-probing costs ~20 tokens a key and
        tells a dead day (most organizations now refuse with a daily 429) from a broken unit. Half is the line: a day
        that lost half its organizations cannot carry a long unit to the end, whichever way the failure began."""
        probe = self._probe or (None if self.simulate else self._real_probe)
        if probe is None:
            return False
        try:
            rows = probe()
        except Exception:
            return False
        dead = sum(1 for p in rows if not p["alive"] and p["reason"] == "daily limit reached")
        return bool(rows) and dead * 2 >= len(rows) and alive_orgs(rows) * 2 <= max(1, sess.get("orgs_alive") or len(rows))

    # -- preservation: every good result is kept, and the latest good one is what the campaign uses
    def archive_report(self, uid: str) -> dict | None:
        """Keep a compressed, checksummed copy of a finished unit's report (never overwritten), and the latest good copy in
        the tracked writing_outputs folder, so a later re-run, a deleted reports/ folder or a broken disk does not lose it."""
        u = self.by_id[uid]
        report = self.dir / u["report"] if u.get("report") else None
        if self.simulate or not report or not readable_report(report):
            return None
        rec = self.state.data["units"][uid]
        stamp = (rec.get("finished") or self.clock.now().isoformat(timespec="seconds")).replace(":", "").replace("+0000", "Z")
        dst = self.dir / "archive" / "reports" / uid / f"{stamp}.json.gz"
        sha = gzip_copy(report, dst)
        entry = {"path": str(dst.relative_to(self.dir)), "sha256": sha, "t": stamp}
        with contextlib.suppress(Exception):
            gzip_copy(report, self.mirror_dir / f"{report.stem}.json.gz")
            entry["mirror"] = str(self.mirror_dir / f"{report.stem}.json.gz")
        self.state.update(lambda d: d["units"][uid].setdefault("archive", []).append(entry))
        return entry

    def restore_report(self, uid: str) -> dict | None:
        """Put the latest archived good report of a unit back in place. Returns the archive entry used, or None."""
        u, rec = self.by_id[uid], self.state.data["units"][uid]
        for entry in reversed(rec.get("archive") or []):
            with contextlib.suppress(Exception):
                gunzip_to(self.dir / entry["path"], self.dir / u["report"], entry["sha256"])
                return entry
        return None

    def verify_reports(self) -> None:
        """At start-up: every finished unit must have a readable report. A missing or damaged one is restored from its
        archive; a good one that was never archived (units finished before archiving existed) is archived now."""
        for u in self.units:
            rec = self.state.data["units"][u["id"]]
            if rec["status"] != DONE or not u.get("report") or self.simulate:
                continue
            path = self.dir / u["report"]
            if not readable_report(path):
                entry = self.restore_report(u["id"])
                self.state.event("warn" if entry else "error", f"{u['id']}: report missing or damaged; "
                                 + (f"restored the copy archived {entry['t']}" if entry else "no archived copy to restore"), self.clock.now())
            elif not rec.get("archive"):
                self.archive_report(u["id"])

    def daily_snapshot(self, day: str) -> Path | None:
        """One compressed snapshot per session: campaign state, token ledger and the token-costly HippoRAG files. Paths are
        relative to model-development/, so `tar -xzf <snapshot> -C model-development` puts everything back in place."""
        if self.simulate:
            return None
        files = sorted({p for pattern in SNAPSHOT_GLOBS for p in ROOT.glob(pattern) if p.is_file()})
        dst = self.dir / "archive" / "daily" / f"{day}.tar.gz"
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        with tarfile.open(tmp, "w:gz") as tar:
            for f in files:
                tar.add(f, arcname=str(f.relative_to(ROOT)))
        tmp.replace(dst)
        return dst

    async def publish_figures(self, report: str | None, only: str | None = None) -> int:
        """Redraw the statistical figures of every result set this unit's report belongs to. Never fails a unit."""
        if self.simulate or not (report or only):
            return 0
        stem = Path(report).stem if report else ""
        total = 0
        try:
            cf, RESULT_SETS = self._sibling("campaign_figures"), self._sibling("campaign_web").RESULT_SETS
        except ImportError as exc:
            self.state.event("error", f"figures not drawn: {exc}", self.clock.now())
            return 0
        for name, spec in RESULT_SETS.items():
            if (only and name != only) or (not only and stem not in spec["reports"]):
                continue
            try:
                files = await asyncio.to_thread(cf.build_set, self.dir, name, spec, self.stats_dir)
                total += len(files)
                self.state.event("ok", f"figures '{name}': {len(files)} written to {self.stats_dir.relative_to(ROOT) if self.stats_dir.is_relative_to(ROOT) else self.stats_dir}", self.clock.now())
            except Exception as exc:   # a plotting problem must not cost a unit that spent a day of quota
                self.state.event("error", f"figures '{name}' failed: {type(exc).__name__}: {exc}", self.clock.now())
        return total

    async def _after_gate(self, u: dict, log: Path) -> None:
        if u.get("gate") == "kg_bridge":
            return await self._after_kg_gate(u, log)
        verdict = {"passed": True, "reason": "simulated"} if self.simulate else parse_gate(log.read_text(), self.cfg)
        self.state.update(lambda d: d.__setitem__("gate", verdict))
        self.state.event("ok" if verdict["passed"] else "error", f"HippoRAG fidelity gate {'PASSED' if verdict['passed'] else 'FAILED'}: {json.dumps({k: v for k, v in verdict.items() if k != 'published'})}", self.clock.now())
        if not verdict["passed"]:
            def block(d: dict) -> None:
                for x in self.units:
                    if x.get("requires_gate") is True and d["units"][x["id"]]["status"] == PENDING:
                        d["units"][x["id"]]["status"], d["units"][x["id"]]["note"] = BLOCKED, "HippoRAG fidelity gate failed"
            self.state.update(block)

    async def _after_kg_gate(self, u: dict, log: Path) -> None:
        """`kg-bridge-gate` (5.7.8): same shape as the HippoRAG gate, its own verdict slot and its own `requires_gate` value."""
        verdict = {"passed": True, "selected": "simulated", "reason": "simulated"} if self.simulate else parse_kg_gate(log.read_text())
        self.state.update(lambda d: d.__setitem__("kg_gate", verdict))
        self.state.event("ok" if verdict["passed"] else "error", f"KG bridge gate {'PASSED' if verdict['passed'] else 'FAILED'}: {verdict['reason']}", self.clock.now())
        if not verdict["passed"]:
            note = f"KG bridge gate failed: {verdict['reason']}"[:300]

            def block(d: dict) -> None:
                for x in self.units:
                    if x.get("requires_gate") == "kg_bridge" and d["units"][x["id"]]["status"] == PENDING:
                        d["units"][x["id"]]["status"], d["units"][x["id"]]["note"] = BLOCKED, note
            self.state.update(block)

    async def _simulate(self, u: dict, est: float) -> tuple[int, int | None, str]:
        base = float(u.get("est_tokens", 0))      # not the calibrated estimate: that would feed on its own output
        await self.clock.sleep(max(1, base / 40_000) * 60)
        return 0, int(base * 0.93), "ok"

    async def _execute(self, u: dict, log: Path, t0: float) -> tuple[int, int | None, str]:
        env = {**os.environ, "PYTHONPATH": f"{AI_SERVICE}:{ROOT}", "TRACECAG_CHECKPOINT": str(self.checkpoint_path(u["id"])),
               **{k: str(v) for k, v in (u.get("env") or {}).items()}}
        if u.get("needs_proxy"):
            await self._ensure_proxy()
        if u["cmd"][0] == "docker":
            await self._ensure_docker()
            kill_unit_process(None)                 # a container left by an earlier daemon
        proxy_before = self._proxy_total() if u.get("measure") == "proxy" else None
        if proxy_before is not None:
            aid = self.state.data["units"][u["id"]].get("attempt_id")
            self.state.update(lambda d: next(a for a in reversed(d["attempts"]) if a["attempt_id"] == aid).update(meter_start_tokens=proxy_before))
        cmd = self._fmt(u["cmd"])
        timeout = float(u.get("timeout_h", 8)) * 3600
        with log.open("w") as fh:
            fh.write("$ " + " ".join(cmd) + "\n")
            fh.flush()
            # Its own process group, so the whole tree (and its container) can be stopped together.
            self._proc = await asyncio.create_subprocess_exec(*cmd, cwd=str(ROOT), env=env, stdout=fh, stderr=asyncio.subprocess.STDOUT,
                                                              start_new_session=True)
            pid = self._proc.pid
            self.state.update(lambda d: d["units"][u["id"]].__setitem__("pid", pid))
            try:
                rc = await asyncio.wait_for(self._proc.wait(), timeout)
            except asyncio.TimeoutError:
                kill_unit_process(pid)
                rc = -9
            self._proc = None
            self.state.update(lambda d: d["units"][u["id"]].pop("pid", None))
        report = self.dir / u["report"] if u.get("report") else None
        measured = None
        if u.get("measure") == "report" and report:
            measured = tokens_in_report(report)
        elif u.get("measure") == "proxy":
            # From the proxy that actually forwarded the calls (whichever ledger file it writes), not from a file guess.
            after = self._proxy_total()
            measured = after - proxy_before if after is not None and proxy_before is not None else tokens_in_ledger(self.dir / "proxy_ledger.jsonl", t0)
        if rc != 0:
            return rc, measured, f"exit {rc}"
        if u.get("validate") == "report" and report:
            ok, note = validate_report(report, provenance_required=bool(u.get("provenance_required")))
            return (0 if ok else 1), measured, note
        return 0, measured, "ok"

    async def _ensure_docker(self) -> None:
        """Docker Desktop is part of the HippoRAG path; start it if it is not running rather than failing a unit."""
        def up() -> bool:
            with contextlib.suppress(Exception):
                return subprocess.run(["docker", "info"], capture_output=True, timeout=30).returncode == 0
            return False

        if up():
            return
        self.state.event("warn", "Docker is not running; starting Docker Desktop", self.clock.now())
        if sys.platform == "darwin":
            subprocess.run(["open", "-a", "Docker"], capture_output=True)
        for _ in range(18):
            await asyncio.sleep(10)
            if up():
                return
        raise RuntimeError("Docker did not start")

    def _proxy_total(self) -> int | None:
        import httpx

        with contextlib.suppress(Exception):
            return int(httpx.get(f"http://127.0.0.1:{int(self.cfg.get('proxy_port', 8765))}/ledger/summary", timeout=10).json()["total_tokens"])
        return None

    async def _ensure_proxy(self) -> None:
        import httpx

        port = int(self.cfg.get("proxy_port", 8765))
        with contextlib.suppress(Exception):
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                return
        env = {**os.environ, "PYTHONPATH": f"{AI_SERVICE}:{ROOT}"}
        log = (self.dir / "logs" / "proxy.log").open("a")
        subprocess.Popen([sys.executable, "-m", "benchmark.hipporag_groq_proxy", "--port", str(port), "--ledger", str(self.dir / "proxy_ledger.jsonl")],
                         cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(40):
            await asyncio.sleep(1)
            with contextlib.suppress(Exception):
                if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                    return
        raise RuntimeError("Groq proxy did not start")

    # -- the daemon
    async def _snapshot(self, day: str) -> None:
        try:
            dst = await asyncio.to_thread(self.daily_snapshot, day)
            if dst:
                self.state.update(lambda d: d["sessions"][day].__setitem__("snapshot", str(dst.relative_to(self.dir))))
                self.state.event("ok", f"snapshot of {day} saved: {dst.relative_to(ROOT)} ({dst.stat().st_size / 1e6:.1f} MB)", self.clock.now())
        except Exception as exc:   # a backup problem is reported, never allowed to stop the campaign
            self.state.event("error", f"snapshot of {day} failed: {type(exc).__name__}: {exc}", self.clock.now())

    async def _watch_sleep(self) -> None:
        """Log when the Mac slept. macOS's monotonic clock stops during sleep while the wall clock does not, so the gap
        between them grows by exactly the time asleep. Waiting itself is safe (every wait re-reads the wall clock and is
        at most 5 minutes), but requests in flight fail during sleep, so a unit that ran across one is named."""
        offset = time.time() - time.monotonic()
        while not self.stop:
            await asyncio.sleep(30)
            now_offset = time.time() - time.monotonic()
            gap, offset = now_offset - offset, now_offset
            if gap > 90:
                self.state.event("warn", f"the Mac slept about {gap / 60:.0f} min" + (f" while {self.current} was running (its unanswered questions are re-asked at the end of the arm)" if self.current else ""), self.clock.now())

    async def run_forever(self) -> None:
        self.state.event("info", "campaign daemon started" + (" (SIMULATION: no quota is spent)" if self.simulate else ""), self.clock.now())
        if not self.simulate:
            asyncio.get_running_loop().create_task(self._watch_sleep())
            try:
                await asyncio.to_thread(self.verify_reports)
            except Exception as exc:
                self.state.event("error", f"report check failed: {type(exc).__name__}: {exc}", self.clock.now())
        while not self.stop:
            try:
                await self._tick()
            except Exception as exc:  # the daemon must outlive a bad tick
                self.state.event("error", f"daemon tick failed: {type(exc).__name__}: {exc}", self.clock.now())
                await self.clock.sleep(60)

    def _retry_due(self, job: dict, rec: dict, now: datetime) -> bool:
        """A job with `retry_after_min` that failed today runs again that long after, up to RECURRING_TRIES_PER_DAY runs a date."""
        wait = job.get("retry_after_min")
        if not wait or rec.get("last_status") != FAILED or rec.get("tries", 1) >= RECURRING_TRIES_PER_DAY or not rec.get("finished_at"):
            return False
        return now >= datetime.fromisoformat(rec["finished_at"]) + timedelta(minutes=float(wait))

    def _start_due_recurring(self) -> None:
        """Once per UTC date, outside the quota: a recurring job never touches `used`, units or attempts."""
        now, today = self.clock.now(), self._today()
        for rid, job in self.recurring.items():
            rec = self.state.data["recurring"].get(rid, {})
            task = self._recurring_tasks.get(rid)
            hh, mm = map(int, job.get("start_utc", self.cfg["session_start_utc"]).split(":"))
            if (task and not task.done()) or now.time() < dtime(hh, mm):
                continue
            same_day = rec.get("last_date") == today
            if same_day and not self._retry_due(job, rec, now):
                continue
            host = job.get("network_host")
            if host and not self.simulate and not network_up(host):   # a Mac just woke up: wait for DNS instead of failing the date
                if rid not in self._net_waiting:
                    self._net_waiting.add(rid)
                    self.state.event("warn", f"recurring {rid}: {host} does not resolve, waiting for the network", now)
                continue
            self._net_waiting.discard(rid)
            tries = rec.get("tries", 1) + 1 if same_day else 1
            stamp = {"last_date": today, "last_status": RUNNING, "pid": None, "started_at": now.isoformat(timespec="seconds"), "finished_at": None, "rc": None,
                     "tries": tries}
            if self.simulate:
                stamp.update(last_status=DONE, finished_at=stamp["started_at"], rc=0)
            self.state.update(lambda d: d["recurring"].__setitem__(rid, stamp))
            self.state.event("info", f"recurring {rid}: " + ("simulated, not executed" if self.simulate else "started"), now)
            if not self.simulate:
                self._recurring_tasks[rid] = asyncio.get_running_loop().create_task(self._run_recurring(job))

    async def _run_recurring(self, job: dict) -> None:
        rid, pid, rc = job["id"], None, None
        env = {**os.environ, "PYTHONPATH": f"{AI_SERVICE}:{ROOT}", **{k: str(v) for k, v in (job.get("env") or {}).items()},
               **dict.fromkeys(RECURRING_BLANKED_ENV, "")}
        log = self.dir / "logs" / f"{rid}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        proc = None
        try:
            with log.open("w") as fh:
                proc = await asyncio.create_subprocess_exec(*self._fmt(job["cmd"]), cwd=str(ROOT), env=env, stdout=fh, stderr=asyncio.subprocess.STDOUT,
                                                            start_new_session=True)
                pid = proc.pid
                self.state.update(lambda d: d["recurring"][rid].__setitem__("pid", pid))
                try:
                    rc = await asyncio.wait_for(proc.wait(), float(job.get("timeout_h", 1)) * 3600)
                except asyncio.TimeoutError:
                    rc = -9
        except OSError:
            rc = None
        finally:
            if proc and proc.returncode is None:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(pid, signal.SIGKILL)
        ok, now = rc == 0, self.clock.now()
        self.state.update(lambda d: d["recurring"][rid].update(last_status=DONE if ok else FAILED, pid=None, rc=rc, finished_at=now.isoformat(timespec="seconds")))
        rec = self.state.data["recurring"][rid]
        retry = job.get("retry_after_min") and rec.get("tries", 1) < RECURRING_TRIES_PER_DAY
        nxt = f"retry in {job['retry_after_min']} min (run {rec.get('tries', 1)}/{RECURRING_TRIES_PER_DAY} today)" if retry else "next try on the next UTC date"
        self.state.event("ok" if ok else "warn", f"recurring {rid}: {'done' if ok else f'FAILED (exit {rc}); {nxt}'}", now)

    async def _tick(self) -> None:
        self._start_due_recurring()
        d = self.state.data
        pending = [u for u in self.units if d["units"][u["id"]]["status"] == PENDING]
        if d["paused"] or not pending:
            await self.clock.sleep(15)
            return
        now = self.clock.now()
        hh, mm = map(int, self.cfg["session_start_utc"].split(":"))
        sess = self._session()
        if sess is None:
            if now.time() < dtime(hh, mm):          # just after midnight UTC: wait for the quota to be fully reset
                await self.clock.sleep(min(60, (datetime.combine(now.date(), dtime(hh, mm), tzinfo=timezone.utc) - now).total_seconds()))
                return
            sess = self.open_session()
            if sess is None:
                await self.clock.sleep(120)
                return
        if sess["status"] != "running":
            await self.clock.sleep(min(300, self._seconds_to_next_session()))
            return
        remaining = sess["budget"] - sess["used"]
        nxt = None if self._past_latest_start() else pick_next(self.units, self.state.statuses(), remaining, self.cfg, d["calibration"],
                                                              not_before=d["not_before"], today=self._today())
        if nxt is None:
            why = "late in the day" if self._past_latest_start() else f"no ready unit fits the {remaining:,.0f} tokens left"
            self.state.update(lambda x: x["sessions"][sess["date"]].update(status="stopped", ended=now.isoformat(timespec="seconds"), why=why))
            self.state.event("info", f"Session {sess['date']} closed: {why}. Next session after 00:05 UTC.", now)
            await self._snapshot(sess["date"])
            return
        condition = nxt.get("run_if_report_invalid")
        if condition:
            path = self.dir / str(condition["report"])
            path = path.with_name(path.stem + "-v3.json") if path.with_name(path.stem + "-v3.json").exists() else path
            valid, reason = validate_report(path, provenance_required=bool(condition.get("provenance_required", True)))
            if valid:
                self.state.update(lambda d: d["units"][nxt["id"]].update(status=SKIPPED, note=f"conditional rerun not needed: {path.name} is valid"))
                self.state.event("ok", f"{nxt['id']}: skipped; existing report passed strict validation", now)
                return
            self.state.event("warn", f"{nxt['id']}: conditional rerun required ({reason})", now)
        await self.run_unit(nxt, sess)

    # -- control
    def control(self, action: str, unit: str | None = None) -> str:
        now = self.clock.now()
        if action == "pause":
            self.state.update(lambda d: d.__setitem__("paused", True))
        elif action == "resume":
            self.state.update(lambda d: d.__setitem__("paused", False))
        elif action in ("retry", "skip") and unit in self.by_id:
            def f(d: dict) -> None:
                rec = d["units"][unit]
                rec["status"] = PENDING if action == "retry" else SKIPPED
                if action == "retry":
                    rec["attempts"] = 0
                    d["not_before"].pop(unit, None)
                    today = self._today()
                    sess = d["sessions"].get(today)
                    # A startup/configuration failure before the first measured token should not throw away a full
                    # day's quota. Reopen only that same zero-spend session; paid failures still wait until tomorrow.
                    if sess and sess.get("status") == "stopped" and not sess.get("used") and rec.get("session") == today:
                        sess["status"] = "running"
                        for key in ("ended", "why", "snapshot"):
                            sess.pop(key, None)
            self.state.update(f)
            if action == "skip" and self.current == unit and self._proc:
                kill_unit_process(self._proc.pid)
        else:
            return "unknown action"
        self.state.event("info", f"control: {action} {unit or ''}".strip(), now)
        return "ok"

    def quota_history(self, schedule: list[dict] | None = None) -> list[dict]:
        """Tokens per day split by group: what each closed or running session spent, then what the plan expects for the days ahead.

        Spent tokens come from the units' own measurements (the proxy ledger or the reports' usage ledgers), not from the
        planner, so this is true whatever the estimates said. Whatever a session spent that no unit accounts for (manual runs
        counted in `already_used_today`, or a failed unit's guess) is shown as its own slice rather than hidden.
        """
        d = self.state.data
        out: list[dict] = []
        for day, sess in sorted(d["sessions"].items()):
            by: dict[str, float] = {}
            attempt_ids = set(sess.get("attempt_ids") or [])
            attempts = [a for a in d.get("attempts", []) if a.get("attempt_id") in attempt_ids]
            if attempts:
                for attempt in attempts:
                    uid = attempt.get("unit_id")
                    grp = self.by_id.get(uid, {}).get("group", "other")
                    by[grp] = by.get(grp, 0.0) + float(attempt.get("charged_tokens") or 0)
            else:  # read compatibility for an unmigrated in-memory fixture
                for uid in sess.get("units", []):
                    rec, grp = d["units"][uid], self.by_id[uid].get("group", "other")
                    by[grp] = by.get(grp, 0.0) + float(rec.get("tokens") or 0)
            rest = sess["used"] - sum(by.values())
            if rest > 1:
                by["unattributed"] = rest
            out.append({"date": day, "budget": sess["budget"], "used": sess["used"], "orgs": sess.get("orgs_alive"), "status": sess["status"], "planned": False, "by_group": by})
        seen = {x["date"] for x in out}
        for day in schedule or []:
            if day["date"] in seen:
                continue
            by = {}
            for x in day["units"]:
                grp = self.by_id[x["id"]].get("group", "other")
                by[grp] = by.get(grp, 0.0) + float(x["est"])
            out.append({"date": day["date"], "budget": day["budget"], "used": day["planned"], "orgs": None, "status": "planned", "planned": True, "by_group": by})
        return out

    @staticmethod
    def _sibling(name: str):
        """A module next to this one, under whichever name this process imports it (`benchmark.<name>` or plain `<name>`)."""
        import importlib

        try:
            return importlib.import_module(f"benchmark.{name}")
        except ImportError:
            return importlib.import_module(name)

    async def publish_quota_figures(self, force: bool = False) -> int:
        """Quota charts from the campaign's own state; in a simulation they stay in the simulation folder.

        A real unit takes hours, so every unit redraws them. A simulation finishes units in milliseconds, so there the
        drawing is limited to once every 15 real seconds instead of dominating the run.
        """
        last = getattr(self, "_last_quota_fig", None)
        if self.simulate and not force and (last is None or time.monotonic() - last < 15):
            self._last_quota_fig = last if last is not None else time.monotonic()
            return 0
        self._last_quota_fig = time.monotonic()
        try:
            cf = self._sibling("campaign_figures")
        except ImportError:
            return 0
        snap = self.snapshot()
        units = [{"id": u["id"], "est": self.state.data["units"][u["id"]].get("est"), "tokens": u.get("tokens"), "status": u["status"]} for u in snap["units"]]
        try:
            files = await asyncio.to_thread(cf.quota_figures, snap["history"], units, self.dir / "figures" / "quota", self.cfg)
            if not self.simulate:
                cf.publish("quota", files, self.stats_dir)
            return len(files)
        except Exception as exc:
            self.state.event("error", f"quota figures failed: {type(exc).__name__}: {exc}", self.clock.now())
            return 0

    def snapshot(self) -> dict:
        d, now = self.state.data, self.clock.now()
        sess = d["sessions"].get(self._today())
        provisional_tokens, provisional_source = 0, None
        if self.current:
            rec = d["units"].get(self.current, {})
            attempt = next((a for a in reversed(d.get("attempts", [])) if a.get("attempt_id") == rec.get("attempt_id")), None)
            unit = self.by_id.get(self.current, {})
            if attempt and unit.get("measure") == "proxy":
                live = self._proxy_total()
                base = attempt.get("meter_start_tokens")
                if live is not None and base is not None:
                    provisional_tokens, provisional_source = max(0, live - base), "proxy"
                elif attempt.get("started_epoch"):
                    provisional_tokens = tokens_in_ledger(self.dir / "proxy_ledger.jsonl", float(attempt["started_epoch"]))
                    provisional_source = "proxy_ledger"
            elif attempt:
                provisional_tokens = tokens_in_checkpoint(self.checkpoint_path(self.current))
                provisional_source = "checkpoint" if provisional_tokens else None
        orgs = (sess or {}).get("orgs_alive") or 19
        horizon = int(self.cfg["max_days"]) + 6
        status = self.state.statuses()
        running_est = 0.0
        if self.current:
            # Plan as if the running unit has finished and spent its estimate; otherwise today's plan counts it twice
            # (once as running, again as budget still free) and the schedule never ends because it is never "done".
            status[self.current] = DONE
            running_est = estimate(self.by_id[self.current], d["calibration"])
        if sess and sess["status"] != "running":
            # today is over: show what ran, and plan from tomorrow with a full day's budget
            plan = plan_days(self.units, status, self.cfg, orgs, horizon, d["calibration"], now.date() + timedelta(days=1))
        else:
            plan = plan_days(self.units, status, self.cfg, orgs, horizon, d["calibration"], now.date(), used_today=(sess or {}).get("used", 0) + running_est)
        sched = plan
        if sess:
            attempt_ids = set(sess.get("attempt_ids") or [])
            session_attempts = [a for a in d.get("attempts", []) if a.get("attempt_id") in attempt_ids]
            ran = ([{"id": a["unit_id"], "attempt_id": a["attempt_id"], "est": a.get("charged_tokens") or 0} for a in session_attempts]
                   if session_attempts else [{"id": x, "est": d["units"][x].get("tokens") or d["units"][x].get("est") or 0} for x in sess["units"]])
            if self.current and self.current not in sess["units"]:
                ran.append({"id": self.current, "est": d["units"][self.current].get("est") or 0})
            todays = {"date": sess["date"], "budget": sess["budget"], "planned": sess["used"], "units": ran}
            if sess["status"] == "running":      # the rest of today's plan follows what already ran
                first = plan[0]
                todays = {**todays, "planned": round(sess["used"] + running_est + sum(x["est"] for x in first["units"])), "units": ran + first["units"]}
                sched = [todays] + plan[1:]
            else:
                sched = [todays] + plan
        units = []
        for u in self.units:
            rec = d["units"][u["id"]]
            units.append({"id": u["id"], "title": u.get("title", u["id"]), "group": u.get("group", ""), "optional": bool(u.get("optional")), "needs": u.get("needs", []),
                          "est": round(estimate(u, d["calibration"])), **{k: rec.get(k) for k in ("status", "attempts", "tokens", "started", "finished", "note", "session")}})
        total_est = sum(x["est"] for x in units if x["status"] in (PENDING, RUNNING))
        return {"history": self.quota_history(sched), "now": now.isoformat(timespec="seconds"), "paused": d["paused"], "simulate": self.simulate, "current": self.current,
                "provisional_tokens": provisional_tokens, "provisional_source": provisional_source,
                "provisional_used": (sess.get("used", 0) if sess else 0) + provisional_tokens,
                "next_session_in": round(self._seconds_to_next_session()), "session": sess, "units": units, "schedule": sched,
                "overflow": overflow(self.units, self.state.statuses(), sched), "calibration": d["calibration"], "gate": d["gate"], "kg_gate": d.get("kg_gate"),
                "events": d["events"][-80:], "remaining_tokens": total_est, "config": self.cfg, "recurring": d["recurring"]}


def build(manifest_path: Path, simulate: bool, speed: float, already_used: int, recover_running: bool = True) -> Campaign:
    manifest = load_manifest(manifest_path)
    state_dir = STATE_DIR / ("sim" if simulate else "")
    state = State(state_dir / "state.json", manifest, recover_running=recover_running)
    start = datetime.now(timezone.utc).replace(hour=0, minute=10, second=0, microsecond=0) if simulate else None
    return Campaign(manifest, state, Clock(speed, start), simulate=simulate, already_used_today=already_used, state_dir=state_dir)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("command", choices=["plan", "start", "status", "figures", "backup", "restore"])
    ap.add_argument("unit", nargs="?", help="for `restore`: the unit whose latest archived report to put back")
    ap.add_argument("--set", dest="only", help="for `figures`: one result set (main, ladder, sweep, cache, latency, drift); default all")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--simulate", action="store_true", help="no processes and no quota: units 'finish' in virtual time")
    ap.add_argument("--speed", type=float, default=1.0, help="virtual-time speed-up, simulation only")
    ap.add_argument("--already-used-today", type=int, default=0, help="tokens spent today by anything else (manual runs); subtracted from the first session")
    ap.add_argument("--orgs", type=int, default=19, help="for `plan`: organizations assumed alive")
    args = ap.parse_args(argv)
    daemon_lock = None
    if args.command == "start":
        # Lock and check the listening port *before* State is constructed. State recovery deliberately kills a saved
        # RUNNING process, so a second daemon must never reach it while the first daemon is still healthy.
        import fcntl

        STATE_DIR.mkdir(parents=True, exist_ok=True)
        daemon_lock = (STATE_DIR / f"daemon-{args.port}.lock").open("a+")
        try:
            fcntl.flock(daemon_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Campaign daemon already running (lock for port {args.port} is held).", file=sys.stderr)
            return 73
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.5)
            if probe.connect_ex(("127.0.0.1", args.port)) == 0:
                print(f"Campaign daemon already running on http://127.0.0.1:{args.port}; not touching campaign state.", file=sys.stderr)
                return 73
    camp = build(args.manifest, args.simulate, args.speed if args.simulate else 1.0, args.already_used_today,
                 recover_running=args.command == "start")
    if args.command == "backup":
        camp.verify_reports()
        dst = camp.daily_snapshot(datetime.now(timezone.utc).date().isoformat())
        print(f"reports archived; snapshot: {dst}")
        return 0
    if args.command == "restore":
        entry = camp.restore_report(args.unit) if args.unit in camp.by_id else None
        print(f"restored {args.unit} from {entry['path']}" if entry else f"no archived report for {args.unit!r}")
        return 0 if entry else 1
    if args.command == "figures":
        from benchmark.campaign_web import RESULT_SETS

        for name in ([args.only] if args.only else RESULT_SETS):
            n = asyncio.run(camp.publish_figures(None, only=name))
            print(f"{name}: {n} figures -> {camp.stats_dir}")
        return 0
    if args.command in ("plan", "status"):
        snap = camp.snapshot()
        sched = plan_days(camp.units, camp.state.statuses(), camp.cfg, args.orgs, 40, camp.state.data["calibration"], datetime.now(timezone.utc).date())
        for day in sched:
            print(f"{day['date']}  {day['planned']:>10,} / {day['budget']:,}  " + ", ".join(x["id"] for x in day["units"]))
        print(f"\n{len(sched)} days; {sum(d['planned'] for d in sched):,} tokens; unreached units: {overflow(camp.units, camp.state.statuses(), sched) or 'none'}")
        return 0
    from benchmark.campaign_web import serve

    serve(camp, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
