"""Derive every hop of every question once, logging enough to replay a hop cache.

Hop 1 is independent of the cache, so one derivation per distinct question is all
the data a cache replay needs. Hop 2 depends on hop 1's answer, so the replay
re-runs hop 2 only for the questions where the cache would have changed it.
"""
from __future__ import annotations
import asyncio, hashlib, itertools, json, os, re, sys, time
from pathlib import Path

import httpx

ROOT = Path("/Users/nguyenhuuthang/Documents/RepoGitHub/LexiLingo/ai-service")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "model-development/benchmark"))
from api.services.trace_cag.benchmark.ranking import (  # noqa: E402
    _rank_benchmark_candidates, _select_diverse_multihop_evidence)

MODEL = os.getenv("HOP_MODEL", "openai/gpt-oss-20b")
CORPUS_VERSION = "musique-validation-v1"
BUDGET = 5
N = int(os.getenv("HOP_N", "300"))
OUT = Path(__file__).parent / f"hop_log_{int(time.time())}_{N}.jsonl"
LATEST = Path(__file__).parent / "hop_log.jsonl"


def keys() -> list[str]:
    env = {}
    for p in (ROOT / "model-development/.env", ROOT / ".env"):
        if p.exists():
            for line in p.read_text().splitlines():
                m = re.match(r"^([A-Z0-9_]+)=(.*)$", line.strip())
                if m:
                    env.setdefault(m.group(1), m.group(2).strip().strip('"').strip("'"))
    raw = env.get("GROQ_API_KEYS") or env.get("GROQ_KEYS") or env.get("GROQ_API_KEY") or ""
    return [k.strip() for k in re.split(r"[,\s]+", raw) if k.strip()]


KEYS = itertools.cycle(keys())
SEM = asyncio.Semaphore(4)


async def chat(client: httpx.AsyncClient, prompt: str, max_tokens: int = 320) -> str:
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0.0}
    # qwen needs reasoning off or it writes think-prose into content; gpt-oss is a
    # reasoning model that emits NOTHING in content until its reasoning budget is
    # spent, so it needs effort low AND headroom, not effort none.
    body["reasoning_effort"] = "none" if MODEL.startswith("qwen") else "low"
    for attempt in range(6):
        async with SEM:
            key = next(KEYS)
            try:
                r = await client.post("https://api.groq.com/openai/v1/chat/completions",
                                      headers={"Authorization": f"Bearer {key}"}, json=body)
            except Exception:
                await asyncio.sleep(2 + 3 * attempt)
                continue
        if r.status_code == 200:
            return r.json()["choices"][0]["message"]["content"].strip()
        if r.status_code == 429:
            await asyncio.sleep(3 + 4 * attempt)
            continue
        await asyncio.sleep(1 + attempt)
    raise RuntimeError(f"chat failed after retries: last status {r.status_code if 'r' in dir() else 'n/a'}")


def squash(v: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", "", str(v).lower()).split())


def signature(entity: str, relation: str, corpus_version: str) -> str:
    """Eq. (1): H( nu(beta), rho, kappa ).

    The first implementation hashed the normalised sub-question string instead.
    It scored zero hits in 300 questions: the decomposer paraphrases the same
    fact freely ("during which era was DRDO founded" against "in what era was
    DRDO founded"), and exact string equality caught 32 of 215 shared-hop pairs.
    The entity and the relation are what is invariant; the wording is not."""
    return hashlib.sha256(
        f"{squash(entity)}||{squash(relation)}||{corpus_version}".encode()).hexdigest()[:16]


def retrieve(question: str, docs: list[dict], budget: int = BUDGET) -> list[dict]:
    ranked = _rank_benchmark_candidates(question, [dict(d) for d in docs], "graph",
                                        "tracecag_rapid", "")
    return _select_diverse_multihop_evidence(items=ranked, question=question, budget=budget)[:budget]


def context_of(passages: list[dict]) -> str:
    return "\n\n".join(f"[{p.get('title')}] {p.get('text')}" for p in passages)


DECOMPOSE = """Break this 2-hop question into two single-hop sub-questions.
The second must refer to the first's answer as #1.
For each, also name the ENTITY it asks about and the RELATION it asks for.
Use the entity's most common full name. Use a short lowercase relation such as
founder, manufacturer, spouse, headquarters_location, inception_year, performer.

Question: {q}

Reply with exactly two lines, nothing else:
1: <sub-question> | ENTITY: <entity> | REL: <relation>
2: <sub-question containing #1> | ENTITY: #1 | REL: <relation>"""

# Both arms use this prompt. An earlier version forced "unknown" whenever the
# passages lacked the answer; that suppressed the reader's parametric floor
# (measured at EM 0.40 on this set) and handed the decomposed pipeline a 0.10
# baseline to beat. Letting the reader fall back on its own knowledge is what
# the production reader does, and it is the only fair comparison.
READ = """Use the passages if they answer the question. If they do not, answer from your own knowledge.
Reply with the answer span only - no sentence, no explanation.

{ctx}

Question: {q}
Answer:"""

# The single-shot baseline is told the question is multi-hop and warned off the
# intermediate entity. Without that warning it answered the hop-1 entity outright
# ("Bombardier Aerospace" where the gold was "Bombardier Inc."), which would have
# made the decomposed arm look good for the wrong reason.
SINGLE = """This question needs two reasoning steps: find an intermediate entity, then
answer about THAT entity. Do not stop at the intermediate entity.
Use the passages if they answer it; otherwise answer from your own knowledge.
Reply with the final answer span only - no sentence, no explanation.

{ctx}

Question: {q}
Answer:"""


def parse_hop_line(body: str) -> dict | None:
    parts = [p.strip() for p in body.split("|")]
    if len(parts) < 3:
        return None
    subq = parts[0]
    ent = rel = ""
    for p in parts[1:]:
        m = re.match(r"(?i)^ENTITY\s*:\s*(.+)$", p)
        if m:
            ent = m.group(1).strip()
        m = re.match(r"(?i)^REL\s*:\s*(.+)$", p)
        if m:
            rel = m.group(1).strip()
    return {"subq": subq, "entity": ent, "relation": rel} if subq and ent and rel else None


def parse_decomposition(text: str):
    one = two = None
    for l in (x.strip() for x in text.splitlines() if x.strip()):
        m = re.match(r"^1\s*[:.)]\s*(.+)$", l)
        if m and one is None:
            one = parse_hop_line(m.group(1))
        m = re.match(r"^2\s*[:.)]\s*(.+)$", l)
        if m and two is None:
            two = parse_hop_line(m.group(1))
    if not (one and two):
        return None
    # The placeholder may land in the sub-question or in the ENTITY field
    # depending on the model; either is a well-formed dependent hop. Rejecting
    # the ENTITY form alone cost 2 of 8 decompositions on gpt-oss.
    if "#1" not in two["subq"] and "#1" in two["entity"]:
        two["subq"] = two["subq"].rstrip("?").strip() + " for #1?"
    if "#1" not in two["subq"]:
        return None
    return one, two


async def one_question(client, row, idx) -> dict:
    md = row["metadata"]
    qid, question = str(md["source_id"]), row["text"]
    docs = [{"item_id": str(d.get("title")), "title": str(d.get("title")),
             "text": str(d.get("text") or "")} for d in (md.get("context_docs") or []) if d.get("title")]
    gold = str((row.get("output") or {}).get("answer") or "")
    # A per-question pool hash made every signature unique and the cache could
    # never hit. The version identifies the CORPUS, which is shared by the split.
    source_version = CORPUS_VERSION

    rec = {"i": idx, "qid": qid, "question": question, "gold": gold,
           "source_version": source_version, "decomposed": False}

    raw = await chat(client, DECOMPOSE.format(q=question), max_tokens=320)
    parsed = parse_decomposition(raw)
    if not parsed:
        rec["decompose_raw"] = raw[:200]
        return rec
    d1, d2 = parsed
    sq1, sq2_tpl = d1["subq"], d2["subq"]
    rec.update(decomposed=True, sq1=sq1, sq2_template=sq2_tpl, d1=d1, d2=d2)

    p1 = retrieve(sq1, docs)
    a1 = await chat(client, READ.format(ctx=context_of(p1), q=sq1), max_tokens=200)
    rec["hop1"] = {"subq": sq1, "entity": d1["entity"], "relation": d1["relation"],
                   "sig": signature(d1["entity"], d1["relation"], source_version), "answer": a1,
                   "evidence_titles": [p["title"] for p in p1],
                   "verified": bool(a1) and squash(a1) in squash(context_of(p1))}

    # Single-shot on the whole question: both the fallback for a broken chain and
    # the baseline the decomposed pipeline has to beat. Derived for every question
    # so the comparison is paired rather than conditional on the chain holding.
    p0 = retrieve(question, docs)
    rec["single_shot"] = await chat(client, SINGLE.format(ctx=context_of(p0), q=question), max_tokens=200)

    if not rec["hop1"]["verified"]:
        # The chain is broken at hop 1, so hop 2 would read "... of unknown".
        # This is exactly the state a cached verified hop1 would rescue.
        rec["chain_broken"] = True
        rec["final"] = rec["single_shot"]
        return rec

    rec["chain_broken"] = False
    a2, hop2 = await resolve_hop2(client, sq2_tpl, d2["relation"], a1, docs, source_version)
    rec["hop2"] = hop2
    rec["final"] = a2 if (a2 and squash(a2) != "unknown") else rec["single_shot"]
    return rec


async def resolve_hop2(client, sq2_tpl: str, rel2: str, a1: str, docs: list[dict], source_version: str):
    sq2 = sq2_tpl.replace("#1", a1)
    p2 = retrieve(sq2, docs)
    a2 = await chat(client, READ.format(ctx=context_of(p2), q=sq2), max_tokens=200)
    # hop 2's entity IS hop 1's answer, so the signature closes over the chain.
    return a2, {"subq": sq2, "entity": a1, "relation": rel2,
                "sig": signature(a1, rel2, source_version), "answer": a2,
                "evidence_titles": [p["title"] for p in p2],
                "verified": bool(a2) and squash(a2) in squash(context_of(p2))}


async def main():
    rows = [json.loads(l) for l in
            open(ROOT / "model-development/datasets/benchmarks/musique/validation.jsonl") if l.strip()][:N]
    t0 = time.time()
    done = 0
    failures: list[str] = []
    with OUT.open("w") as fh, open(OUT.with_suffix(".progress"), "w") as pf:
        async with httpx.AsyncClient(timeout=90) as client:
            for chunk_start in range(0, len(rows), 10):
                chunk = rows[chunk_start:chunk_start + 10]
                recs = await asyncio.gather(
                    *[one_question(client, r, chunk_start + j) for j, r in enumerate(chunk)],
                    return_exceptions=True)
                clean = []
                for r, rec in zip(chunk, recs):
                    if isinstance(rec, Exception):
                        failures.append(str(r["metadata"]["source_id"]))
                        rec = {"qid": str(r["metadata"]["source_id"]), "error": str(rec)[:200],
                               "decomposed": False}
                    clean.append(rec)
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                done += len(clean)

                # Yesterday a 429 storm produced 84% empty answers that scored as
                # real results. Stop instead of logging garbage.
                if done >= 40 and len(failures) / done > 0.15:
                    print(f"ABORT: {len(failures)}/{done} questions failed - quota or API trouble",
                          flush=True)
                    break
                msg = f"{done}/{len(rows)} elapsed={time.time()-t0:.0f}s"
                pf.write(msg + "\n"); pf.flush()
                print(msg, flush=True)
    print(f"failures: {len(failures)}/{done}")
    if LATEST.exists() or LATEST.is_symlink():
        LATEST.unlink()
    LATEST.symlink_to(OUT.name)
    print(f"log: {OUT.name}")
    print("HOPRUN_DONE")

# Guarded. Unguarded, `import run_hops` from the re-run helper re-executed the
# whole experiment and overwrote a finished 500-question log with a fresh,
# quota-limited one. The results had already been computed, but the raw data for
# that run is gone.
if __name__ == "__main__":
    asyncio.run(main())
