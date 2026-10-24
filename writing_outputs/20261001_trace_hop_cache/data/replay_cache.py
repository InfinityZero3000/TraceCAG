"""Replay the verified-hop cache over the logged derivations.

Hop 1 carries no dependency, so its cache behaviour replays exactly from the log.
Hop 2 reads the hop-1 answer, so wherever the cache would have handed hop 2 a
different input than the logged run did, the replay cannot reuse the logged hop-2
answer and must re-derive it. Those questions are listed for a second pass; every
other question is exact.
"""
from __future__ import annotations
import json, re, statistics, sys
from pathlib import Path

ROOT = Path("/Users/nguyenhuuthang/Documents/RepoGitHub/LexiLingo/ai-service")
sys.path.insert(0, str(ROOT / "model-development/benchmark"))
from tracecag_bench.metrics.text import exact_match, token_f1  # noqa: E402

HERE = Path(__file__).parent
squash = lambda v: " ".join(re.sub(r"[^\w\s]", "", str(v).lower()).split())


def load(path="hop_log.jsonl"):
    return [json.loads(l) for l in (HERE / path).open() if l.strip()]


def replay(recs, use_cache: bool):
    """Return (per-question final answers, stats). Processes in arrival order."""
    store: dict[str, dict] = {}          # sig -> verified hop
    finals, stats = {}, {"hop_calls": 0, "hop1_hits": 0, "hop2_hits": 0,
                         "rescued": 0, "needs_rerun": []}
    for r in recs:
        qid = r["qid"]
        if not r.get("decomposed"):
            finals[qid] = r.get("single_shot") or ""
            continue
        h1 = r["hop1"]
        hit1 = store.get(h1["sig"]) if use_cache else None
        if hit1:
            a1, h1_verified = hit1["answer"], True
            stats["hop1_hits"] += 1
            if not h1["verified"]:
                stats["rescued"] += 1       # chain that broke in the logged run
        else:
            stats["hop_calls"] += 1
            a1, h1_verified = h1["answer"], h1["verified"]
            if use_cache and h1_verified:
                store[h1["sig"]] = h1

        if not h1_verified:
            finals[qid] = r.get("single_shot") or ""
            continue

        logged2 = r.get("hop2")
        same_input = logged2 is not None and squash(a1) == squash(r["hop1"]["answer"])
        if use_cache:
            # does the cache already hold this hop-2 fact?
            sig2 = logged2["sig"] if same_input else None
            hit2 = store.get(sig2) if sig2 else None
            if hit2:
                stats["hop2_hits"] += 1
                finals[qid] = hit2["answer"]
                continue
        if not same_input:
            stats["needs_rerun"].append(qid)   # cache changed hop-2's input
            finals[qid] = None
            continue
        stats["hop_calls"] += 1
        if use_cache and logged2["verified"]:
            store[logged2["sig"]] = logged2
        a2 = logged2["answer"]
        finals[qid] = a2 if (a2 and squash(a2) != "unknown") else (r.get("single_shot") or "")
    return finals, stats


def score(recs, finals, key="EM"):
    gold = {r["qid"]: r["gold"] for r in recs}
    vals = [(exact_match if key == "EM" else token_f1)(finals[q] or "", (gold[q],))
            for q in finals if finals[q] is not None]
    return statistics.mean(vals) if vals else 0.0, len(vals)


def main():
    recs = load()
    print(f"questions logged: {len(recs)}  decomposed: {sum(1 for r in recs if r.get('decomposed'))}")
    base_f, base_s = replay(recs, use_cache=False)
    cach_f, cach_s = replay(recs, use_cache=True)

    print("\n--- hop work ---")
    print(f"  no cache : {base_s['hop_calls']} hop derivations")
    print(f"  cached   : {cach_s['hop_calls']} hop derivations  "
          f"({1 - cach_s['hop_calls']/max(base_s['hop_calls'],1):.1%} fewer)")
    print(f"  hits: hop1={cach_s['hop1_hits']} hop2={cach_s['hop2_hits']}  "
          f"| broken chains rescued by a cached verified hop1: {cach_s['rescued']}")
    print(f"  questions whose hop2 input changed (need re-run): {len(cach_s['needs_rerun'])}")

    print("\n--- answer quality (questions exact in replay) ---")
    common = {q for q in cach_f if cach_f[q] is not None}
    for label, finals in (("single-shot", {r['qid']: r.get('single_shot') or '' for r in recs}),
                          ("decomposed, no cache", base_f),
                          ("decomposed + hop cache", cach_f)):
        sub = {q: finals[q] for q in common if finals.get(q) is not None}
        em, n = score(recs, sub, "EM"); f1, _ = score(recs, sub, "F1")
        print(f"  {label:24s} n={n:3d}  EM={em:.4f}  F1={f1:.4f}")

    (HERE / "rerun_qids.json").write_text(json.dumps(cach_s["needs_rerun"]))
    print(f"\nwrote {len(cach_s['needs_rerun'])} qids needing a second pass")




def diagnostics():
    """Signature-level view, independent of MuSiQue's component ids.

    The component ids turned out to be a poor gold standard: MuSiQue gives two
    different ids to the same underlying single-hop fact (199216 and 133241 both
    ask who manufactures Agni-V), so sharing measured that way is an undercount.
    What the cache actually keys on is the signature, so count that directly.
    """
    recs = load()
    sigs = {}
    repeats = shared_verified = 0
    for r in recs:
        for k in ("hop1", "hop2"):
            h = r.get(k)
            if not h:
                continue
            s = h["sig"]
            if s in sigs:
                repeats += 1
                if sigs[s]["verified"]:
                    shared_verified += 1
            else:
                sigs[s] = h
    total = sum(1 for r in recs for k in ("hop1", "hop2") if r.get(k))
    print(f"\n--- signature view (n={len(recs)} questions) ---")
    print(f"  hop derivations            : {total}")
    print(f"  distinct signatures        : {len(sigs)}")
    print(f"  repeat occurrences         : {repeats} ({repeats/max(total,1):.1%})")
    print(f"  repeats whose first was verified (servable): {shared_verified}")
    v = sum(1 for r in recs if r.get("hop1", {}).get("verified"))
    d = sum(1 for r in recs if r.get("decomposed"))
    print(f"  hop1 verified              : {v}/{d} = {v/max(d,1):.1%}")
    br = sum(1 for r in recs if r.get("chain_broken"))
    print(f"  chains broken at hop1      : {br}")


def bridges():
    """Where sharing actually lives: hop 2's entity is hop 1's answer."""
    from collections import Counter
    recs = load()
    br = Counter()
    for r in recs:
        h2 = r.get("hop2")
        if h2 and h2.get("entity"):
            br[squash(h2["entity"])] += 1
    multi = {e: n for e, n in br.items() if n > 1}
    total = sum(br.values())
    print(f"\n--- bridge entities (hop-2 subjects) ---")
    print(f"  hop-2 derivations      : {total}")
    print(f"  distinct bridges       : {len(br)}")
    print(f"  bridges seen >1 time   : {len(multi)}")
    print(f"  repeat occurrences     : {sum(n-1 for n in multi.values())} "
          f"({sum(n-1 for n in multi.values())/max(total,1):.1%} of hop-2 work)")
    for e, n in Counter(multi).most_common(8):
        print(f"      {e!r} x{n}")


if __name__ == "__main__":
    main()
    diagnostics()
    bridges()
