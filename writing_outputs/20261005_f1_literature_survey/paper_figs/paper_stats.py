"""Every number of pdf/TRACE-CAG.tex §7, from the gold reports; writes paper_numbers.json.

Run from model-development: PYTHONPATH=..:. ../venv/bin/python writing_outputs/20261005_f1_literature_survey/paper_figs/paper_stats.py
"""
import json, math, random, statistics, sys
from benchmark.tracecag_bench.metrics.text import token_f1, exact_match
from benchmark.tracecag_bench.reporting.paired import keyed, _bootstrap, RESAMPLES, SEED

R = "reports/campaign/reports/"
SYS = "rag_topk_ircot_think_guess_cx"
ARMS = {  # label: (file, mode)
    "closed_recipe": ("rag-none-n500-v3", "none"),
    "closed_forced": ("rag-none-n500-v3", "none_forced"),
    "contriever_recipe": ("rag-contriever-n500-v3", "contriever"),
    "contriever_forced": ("rag-contriever-n500-v3", "contriever_forced"),
    "ours_recipe": ("rag-ours-n500-v3", "ours"),
    "ours_forced": ("rag-ours-n500-v3", "ours_forced"),
    "hippo_recipe": ("hippo-reader-n500", "hipporag"),
    "hippo_forced": ("hippo-reader-n500", "hipporag_forced"),
    "rag_same": ("fair-rag-n500", "rag_topk_think_guess"),
    "cag_same": ("fair-cag-n500", "cag_longcontext_think_guess"),
    "rag_ref": ("final-n500-v3", "rag_topk"),
    "cag_ref": ("cag-50-n500-v3", "cag_longcontext"),
    "system": ("final-n500-v3", SYS),
    "system_fairrag": ("fair-rag-n500", SYS),
}
_cache = {}


def load(f):
    if f not in _cache:
        _cache[f] = json.load(open(R + f + ".json"))
    return _cache[f]


def tokens(o):
    u = o.get("llm_usage") or (o.get("retrieval_meta") or {}).get("llm_usage") or {}
    return u.get("total_tokens"), u.get("http_ms")


def per_q(label):
    f, mode = ARMS[label]
    out = {}
    for key, o in keyed(load(f)["observations"]):
        if o.get("mode") != mode or o.get("is_warm"):
            continue
        if o.get("error"):
            out[key] = dict(f1=0.0, em=0.0, tok=None, ms=None, hop=key.split("hop")[0], err=True)
            continue
        g = tuple(str(x) for x in (o.get("gold_answers") or ()))
        a = str(o.get("answer") or "")
        t, ms = tokens(o)
        out[key] = dict(f1=token_f1(a, g), em=exact_match(a, g), tok=t, ms=ms, hop=key.split("hop")[0], err=False)
    return out


def ci(vals):  # unpaired percentile bootstrap of the mean
    rng = random.Random(SEED); n = len(vals)
    d = sorted(sum(rng.choices(vals, k=n)) / n for _ in range(RESAMPLES))
    return sum(vals) / n, d[int(.025 * RESAMPLES)], d[int(.975 * RESAMPLES) - 1]


def lower5(diffs):
    rng = random.Random(SEED); n = len(diffs)
    d = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(RESAMPLES))
    return d[int(.05 * RESAMPLES)]


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0] * len(ps); run = 0
    for r, i in enumerate(order):
        run = max(run, min(1, (len(ps) - r) * ps[i])); adj[i] = run
    return adj


Q = {k: per_q(k) for k in ARMS}
print("== arms (n answered, F1 [CI], EM [CI], F1 by hop, tokens mean [CI], provider ms p50)")
for k, q in Q.items():
    v = list(q.values())
    f = ci([x["f1"] for x in v]); e = ci([x["em"] for x in v])
    hops = {h: statistics.mean(x["f1"] for x in v if x["hop"] == h) for h in "234"}
    toks = [x["tok"] for x in v if x["tok"] is not None]
    t = ci(toks) if toks else (None,) * 3
    ms = sorted(x["ms"] for x in v if x["ms"] is not None)
    p50 = ms[len(ms) // 2] if ms else None
    print(f"{k:18s} n={len(v):3d} F1 {f[0]:.3f} [{f[1]:.3f},{f[2]:.3f}] EM {e[0]:.3f} [{e[1]:.3f},{e[2]:.3f}] "
          f"hop {hops['2']:.3f}/{hops['3']:.3f}/{hops['4']:.3f} tok {t[0] and round(t[0])} [{t[1] and round(t[1])},{t[2] and round(t[2])}] "
          f"F1/1kTok {f[0]/(t[0]/1000) if t[0] else 0:.3f} tok/EM {t[0]/e[0] if e[0] and t[0] else 0:.0f}")


def compare(base, sysk="system"):
    a, b = Q[sysk], Q[base]
    ids = sorted(i for i in set(a) & set(b) if not a[i]["err"] and not b[i]["err"])
    df = [a[i]["f1"] - b[i]["f1"] for i in ids]
    de = [a[i]["em"] - b[i]["em"] for i in ids]
    mf, lf, hf, pf = _bootstrap(df)
    me, le, he, pe = _bootstrap(de)
    bb = sum(a[i]["em"] > b[i]["em"] for i in ids); cc = sum(a[i]["em"] < b[i]["em"] for i in ids)
    dz = mf / statistics.stdev(df)
    tk = [(a[i]["tok"], b[i]["tok"]) for i in ids if a[i]["tok"] and b[i]["tok"]]
    ratio = sum(x for x, _ in tk) / sum(y for _, y in tk) if tk else None
    dt = _bootstrap([x - y for x, y in tk]) if tk else None
    hop = {}
    for h in "234":
        hd = [a[i]["f1"] - b[i]["f1"] for i in ids if a[i]["hop"] == h]
        hop[h] = (_bootstrap(hd), len(hd))
    return dict(base=base, n=len(ids), dF1=(mf, lf, hf), pF1=pf, dEM=(me, le, he), pEMboot=pe,
                mcn=(bb, cc, mcnemar(bb, cc)), dz=dz, sd=statistics.stdev(df),
                wl=(sum(x > 0 for x in df), sum(x < 0 for x in df)), ratio=ratio, dtok=dt, hop=hop, low5=lower5(df))


fam = ["rag_same", "cag_same", "hippo_forced", "ours_forced", "contriever_forced", "closed_forced"]
rows = [compare("rag_same", "system_fairrag"), compare("cag_same", "system_fairrag")] + [compare(b) for b in fam[2:]]
for r, a in zip(rows, holm([r["pF1"] for r in rows])):
    r["holmF1"] = a
for r, a in zip(rows, holm([r["mcn"][2] for r in rows])):
    r["holmEM"] = a
extra = [compare("hippo_recipe"), compare("ours_recipe"), compare("rag_ref"), compare("cag_ref")]
print("\n== paired (system − base)")
for r in rows + extra:
    h = r["hop"]
    print(f"{r['base']:16s} n={r['n']} dF1 {r['dF1'][0]:+.3f} [{r['dF1'][1]:+.3f},{r['dF1'][2]:+.3f}] p={r['pF1']:.4f} holm={r.get('holmF1', float('nan')):.4f} "
          f"w/l {r['wl']} dz={r['dz']:.2f} sd={r['sd']:.3f} low5%={r['low5']:+.3f} | dEM {r['dEM'][0]:+.3f} [{r['dEM'][1]:+.3f},{r['dEM'][2]:+.3f}] "
          f"McNemar b/c={r['mcn'][0]}/{r['mcn'][1]} p={r['mcn'][2]:.4g} holm={r.get('holmEM', float('nan')):.4g} | tok ratio {r['ratio'] and round(r['ratio'],2)} "
          f"dtok {r['dtok'] and (round(r['dtok'][0]), round(r['dtok'][1]), round(r['dtok'][2]))}")
    print("     hop " + "  ".join(f"{k}: {v[0][0]:+.3f} [{v[0][1]:+.3f},{v[0][2]:+.3f}] p={v[0][3]:.3f} n={v[1]}" for k, v in h.items()))


# replication on the disjoint half, and the single numbers file the paper figures read
import gzip
_cache["half2"] = json.load(gzip.open("writing_outputs/20261005_f1_literature_survey/data/fair-rag-n500-half2.json.gz"))
ARMS["rag_same_h2"] = ("half2", "rag_topk_think_guess"); ARMS["system_h2"] = ("half2", SYS)
Q["rag_same_h2"], Q["system_h2"] = per_q("rag_same_h2"), per_q("system_h2")
rep = compare("rag_same_h2", "system_h2")
print("replication", rep["n"], rep["dF1"], rep["pF1"], rep["wl"], rep["dEM"], rep["mcn"], rep["ratio"])


def arm_json(k):
    v = list(Q[k].values()); f = ci([x["f1"] for x in v]); e = ci([x["em"] for x in v])
    toks = [x["tok"] for x in v if x["tok"] is not None]
    return dict(f1=f[0], f1_lo=f[1], f1_hi=f[2], em=e[0], em_lo=e[1], em_hi=e[2], tokens=sum(toks) / len(toks))


def pair_json(r):
    return dict(n=r["n"], f1=dict(delta=r["dF1"][0], lo=r["dF1"][1], hi=r["dF1"][2], p=r["pF1"], holm=r.get("holmF1")),
                em=dict(delta=r["dEM"][0], lo=r["dEM"][1], hi=r["dEM"][2], mcnemar_p=r["mcn"][2], b=r["mcn"][0], c=r["mcn"][1], holm=r.get("holmEM")),
                wins=r["wl"][0], losses=r["wl"][1], dz=r["dz"], one_sided_lb95=r["low5"], token_ratio=r["ratio"],
                dtok=dict(delta=r["dtok"][0], lo=r["dtok"][1], hi=r["dtok"][2]),
                by_hop={h: dict(delta=v[0][0], lo=v[0][1], hi=v[0][2], p=v[0][3], n=v[1]) for h, v in r["hop"].items()})


def ladder_json():  # Table 7: one field per step, n=200
    t = load("ladder-n200-v3")["three_axis"]
    steps = ["rag_topk", "rag_topk_ircot", "rag_topk_ircot_think", "rag_topk_ircot_think_guess", SYS]
    d = {p["to"]: p["f1"] for p in t["paired"]}
    return [dict(mode=m, f1=t["arms"][m]["f1"]["mean"], f1_lo=t["arms"][m]["f1"]["ci_low"], f1_hi=t["arms"][m]["f1"]["ci_high"],
                 em=t["arms"][m]["em"], tokens=t["arms"][m]["tokens_per_question"]["mean"],
                 delta=d.get(m, {}).get("mean_delta"), delta_lo=d.get(m, {}).get("ci_low"), delta_hi=d.get(m, {}).get("ci_high")) for m in steps]


def drift_json():  # Table 10 and the per-drift-type decisions behind it (v2 reports, every key carries the user scope)
    out = {}
    for v in ["l2_only", "exact_cache", "l0_l1_no_certificate", "l0_l1_certificate", "tracecag_cached"]:
        r = load(f"drift-{v}-v2")
        by = {}
        for o in r["observations"]:
            c = by.setdefault(o["drift_type"], dict(label=o["safety_label"], reuse=0, patch=0, full=0, error=0))
            c["error" if o.get("error") else o.get("cache_decision", "full")] += 1
        out[v] = dict(summary={k: r["summary"][k] for k in ("unsafe_acceptance_rate", "admissible_recall", "route_accuracy", "safe_reuse_precision")}, by_type=by)
    return out


def cache_json():  # repeated questions: cold pass then warm pass; a question with a provider error counts 0 tokens (as in the paper)
    obs = [o for o in load("final-system-cache-n200-v3")["observations"] if o["mode"].endswith("_cached")]
    res = {}
    for name, warm in (("cold", False), ("warm", True)):
        s = [o for o in obs if bool(o.get("is_warm")) == warm]
        res[name] = dict(n=len(s), tokens=sum((tokens(o)[0] or 0) for o in s if not o.get("error")) / len(s),
                         p50_ms=statistics.median(o["latency_ms"] for o in s), hits=sum(bool(o.get("cache_hit")) for o in s))
    return res


out = dict(source="paper_figs/paper_stats.py over reports/campaign/reports (gold bundle 73c08e57) + data/fair-rag-n500-half2.json.gz",
           arms={k: arm_json(k) for k in ARMS if not k.endswith("_h2")},
           paired={r["base"]: pair_json(r) for r in rows}, paired_secondary={r["base"]: pair_json(r) for r in extra},
           replication=pair_json(rep), ladder=ladder_json(), drift=drift_json(), cache=cache_json())
assert round(out["cache"]["cold"]["tokens"]) == 1976 and out["cache"]["warm"]["hits"] == 197, out["cache"]  # §7.5 text
assert out["drift"]["l0_l1_no_certificate"]["summary"]["unsafe_acceptance_rate"] * 62 == 56  # Table 10
json.dump(out, open("writing_outputs/20261005_f1_literature_survey/paper_figs/paper_numbers.json", "w"), indent=1)
