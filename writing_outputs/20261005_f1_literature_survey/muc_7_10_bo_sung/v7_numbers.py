"""Mọi con số khóa luận v7 sẽ trích, kèm nguồn. 0 token: chỉ đọc báo cáo đã lưu, không gọi mô hình.

Chạy từ model-development/: PYTHONPATH=<ai-service> ../venv/bin/python writing_outputs/.../muc_7_10_bo_sung/v7_numbers.py
Quy ước: ghép cặp theo thứ tự quan sát của vế "hệ thống" (khớp phép bootstrap của khóa luận: +3,8 [-0,9; +8,4] p=0,117);
token mỗi câu lấy từ sổ usage (llm_usage), không dùng total_tokens của quan sát; bỏ dòng lỗi và dòng ấm.
"""
import json, math, statistics as st, sys
from collections import Counter
from pathlib import Path

ROOT = Path("/Users/nguyenhuuthang/Documents/RepoGitHub/LexiLingo/ai-service/model-development")
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))
from benchmark.tracecag_bench.metrics.safety import wilson_interval
from benchmark.tracecag_bench.metrics.text import exact_match, token_f1
from benchmark.tracecag_bench.metrics.tutor import tutor_tokens
from benchmark.tracecag_bench.reporting import three_axis as ta
from benchmark.tracecag_bench.reporting.paired import _bootstrap, keyed

HERE = Path(__file__).resolve().parent
R = ROOT / "reports/campaign/reports"
B = ROOT / "reports/benchmarks"
M = ROOT / "reports/manual"
SYS = "rag_topk_ircot_think_guess_cx"
OUT = {"_note": "sinh bởi v7_numbers.py; p bootstrap sàn 1e-4 (10.000 lần lấy mẫu); Holm dùng p đã sàn", "sources": {}}
_cache = {}


def rep(path):
    p = Path(path) if str(path).startswith("/") else R / path
    if p not in _cache:
        _cache[p] = json.load(open(p))
    return _cache[p]


def rel(path):
    p = Path(path) if str(path).startswith("/") else R / path
    return str(p.relative_to(ROOT))


def rows_of(path, mode=None):
    return [o for o in rep(path)["observations"] if mode is None or o["mode"] == mode]


def pq(path, mode):
    """key -> {f1, em, tok, calls, http}, theo thứ tự quan sát; bỏ lỗi và dòng ấm."""
    out = {}
    for k, o in keyed(rows_of(path, mode)):
        if o.get("error") or o.get("is_warm"):
            continue
        g = tuple(str(x) for x in (o.get("gold_answers") or ()))
        a = str(o.get("answer") or "")
        u = ta._usage(o) or {}
        out.setdefault(k, dict(f1=token_f1(a, g), em=float(exact_match(a, g)), tok=u.get("total_tokens"), calls=u.get("calls"), http=u.get("http_ms")))
    return out


def stat(d):
    m, lo, hi, p = _bootstrap(d)
    return {"delta": m, "lo": lo, "hi": hi, "p": p, "p_floor": max(p, 1e-4)}


def mcnemar(b, c):
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def pair(A, Bm, order="sorted"):
    """A - B. Thứ tự khóa chỉ đổi nhiễu Monte Carlo của bootstrap (±0,1 điểm ở chữ số cuối): "sorted" (mặc định) hoặc "report" (thứ tự quan sát của vế A)."""
    ks = sorted(set(A) & set(Bm)) if order == "sorted" else [k for k in A if k in Bm]
    f = [A[k]["f1"] - Bm[k]["f1"] for k in ks]
    e = [A[k]["em"] - Bm[k]["em"] for k in ks]
    t = [A[k]["tok"] - Bm[k]["tok"] for k in ks if A[k]["tok"] is not None and Bm[k]["tok"] is not None]
    b = sum(A[k]["em"] == 1 and Bm[k]["em"] == 0 for k in ks)
    c = sum(A[k]["em"] == 0 and Bm[k]["em"] == 1 for k in ks)
    ta_ = sum(A[k]["tok"] for k in ks if A[k]["tok"] is not None) / max(1, len(t))
    tb_ = sum(Bm[k]["tok"] for k in ks if Bm[k]["tok"] is not None) / max(1, len(t))
    return {"order": order, "n": len(ks), "f1": stat(f), "f1_wins": sum(x > 0 for x in f), "f1_losses": sum(x < 0 for x in f),
            "em": stat(e), "em_only_a": b, "em_only_b": c, "mcnemar_p": mcnemar(b, c),
            "tokens": stat(t) if t else None, "tokens_ratio": ta_ / tb_ if tb_ else None}


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [None] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def arm(path, mode, index_tokens=0, extra_conc=None):
    d = rep(path)
    rows = rows_of(path, mode)
    sc = d.get("sample_concurrency") or d.get("concurrency")
    a = ta.arm_summary(rows, concurrency=extra_conc if extra_conc is not None else (sc.get(mode) if isinstance(sc, dict) else sc))
    tk = a["tokens_per_question"]["mean"]
    return {"source": rel(path), "mode": mode, "n": a["n"], "errors": a["errors"], "f1": a["f1"]["mean"], "f1_lo": a["f1"]["ci_low"], "f1_hi": a["f1"]["ci_high"],
            "em": a["em"], "tokens": tk, "calls": a["calls_per_question"], "cost_source": a["cost_source"], "index_tokens": index_tokens,
            "tokens_per_correct": tk / a["em"] if a["em"] else None,
            "provider_p50": (a.get("provider_ms") or {}).get("p50"), "provider_p95": (a.get("provider_ms") or {}).get("p95"),
            "wall_p50": (a.get("wall_ms") or {}).get("p50"), "wall_p95": (a.get("wall_ms") or {}).get("p95"), "concurrency": a.get("concurrency")}


# ---------------------------------------------------------------- A. n = 500
HIPPO_IDX = rep("hippo-reader-n500.json")["three_axis"]["offline"]["hipporag"]["total_tokens"]
ARMS = {  # id: (tệp, mode, chính sách đọc)
    "trace_cag": ("final-n500-v3.json", SYS, "he_thong"),
    "rag_top5": ("final-n500-v3.json", "rag_topk", "goc"),
    "long_context_50": ("cag-50-n500-v3.json", "cag_longcontext", "goc"),
    "hipporag": ("hippo-reader-n500.json", "hipporag", "goc"),
    "hipporag_forced": ("hippo-reader-n500.json", "hipporag_forced", "ep_chot"),
    "recipe_own": ("rag-ours-n500-v3.json", "ours", "goc"),
    "recipe_own_forced": ("rag-ours-n500-v3.json", "ours_forced", "ep_chot"),
    "contriever": ("rag-contriever-n500-v3.json", "contriever", "goc"),
    "contriever_forced": ("rag-contriever-n500-v3.json", "contriever_forced", "ep_chot"),
    "none": ("rag-none-n500-v3.json", "none", "goc"),
    "none_forced": ("rag-none-n500-v3.json", "none_forced", "ep_chot"),
    "rag_top5_same_policy": ("fair-rag-n500.json", "rag_topk_think_guess", "cung_chinh_sach"),
    "long_context_same_policy": ("fair-cag-n500.json", "cag_longcontext_think_guess", "cung_chinh_sach"),
    "trace_cag_fair_run": ("fair-rag-n500.json", SYS, "he_thong"),
}
OUT["arms_n500"] = {}
for k, (f, m, pol) in ARMS.items():
    OUT["arms_n500"][k] = {**arm(f, m, HIPPO_IDX if k.startswith("hipporag") else 0), "policy": pol}
h = OUT["arms_n500"]["hipporag_forced"]
h["tokens_per_correct_index_amortised_1000"] = (h["tokens"] + HIPPO_IDX / 1000) / h["em"]
h["index_per_question_1000"] = HIPPO_IDX / 1000
OUT["hipporag_index"] = {"total_tokens": HIPPO_IDX, "detail": rep("hippo-reader-n500.json")["three_axis"]["offline"]["hipporag"], "source": rel("hippo-reader-n500.json")}

# ---------------------------------------------------------------- B. ghép cặp
sysA, sysF = pq("final-n500-v3.json", SYS), pq("fair-rag-n500.json", SYS)
arm_pq = {k: pq(f, m) for k, (f, m, _) in ARMS.items()}
# system dùng: final (n500) cho đối chứng ở các run khác; fair-rag cho hai nhánh cùng chính sách
CMP = {"hipporag_forced": sysA, "recipe_own_forced": sysA, "long_context_same_policy": sysF, "rag_top5_same_policy": sysF,
       "hipporag": sysA, "rag_top5": sysA, "long_context_50": sysA, "recipe_own": sysA, "contriever": sysA, "contriever_forced": sysA, "none": sysA, "none_forced": sysA}
FAMILY = ["hipporag_forced", "long_context_same_policy", "rag_top5_same_policy", "recipe_own_forced"]
ORDER = {"hipporag_forced": "report"}  # số +3,8 [-0,9; +8,4] p=0,117 của Mục 7.4 / TRACE_CAG.md §4.13 tính theo thứ tự quan sát; các phép còn lại theo thứ tự đã sắp (extra_stats)
OUT["paired"] = {k: {**pair(sysv, arm_pq[k], ORDER.get(k, "sorted")), "alt_order_f1": pair(sysv, arm_pq[k], "report" if ORDER.get(k, "sorted") == "sorted" else "sorted")["f1"], "system": "final-n500-v3" if sysv is sysA else "fair-rag-n500", "baseline": ARMS[k][0] + ":" + ARMS[k][1]} for k, sysv in CMP.items()}
OUT["holm_family"] = {"members": FAMILY}
hf, he = holm([OUT["paired"][k]["f1"]["p_floor"] for k in FAMILY]), holm([OUT["paired"][k]["mcnemar_p"] for k in FAMILY])
for k, a, b in zip(FAMILY, hf, he):
    P = OUT["paired"][k]
    P["f1"]["p_holm"], P["em_holm_mcnemar"] = a, b
    lo = P["f1"]["lo"]
    P["noninferior_posthoc"] = {"lower_bound_points": 100 * lo, "delta1": lo > -0.01, "delta2": lo > -0.02, "note": "hậu kiểm, KTC 95% hai phía"}
# nhận biết ghép cặp trên n500 gốc cho HippoRAG (chỉ để so với số của khóa luận)
OUT["paired"]["hipporag"]["noninferior_posthoc"] = None

# ---- Nhân rộng: nửa còn lại 500 và gộp 1.000
h2 = str(B / "fair-rag-n500-half2.json")
s2, r2 = pq(h2, SYS), pq(h2, "rag_topk_think_guess")
allS = {**{("a", k): v for k, v in sysF.items()}, **{("b", k): v for k, v in s2.items()}}
allR = {**{("a", k): v for k, v in arm_pq["rag_top5_same_policy"].items()}, **{("b", k): v for k, v in r2.items()}}
OUT["replication"] = {"source": [rel(h2), "fair-rag-n500.json"], "other_half_500": pair(s2, r2), "pooled_1000": pair(allS, allR),
                      "other_half_arms": {"system_f1": st.mean(v["f1"] for v in s2.values()), "rag_same_f1": st.mean(v["f1"] for v in r2.values())}}
for blk in (OUT["replication"]["other_half_500"], OUT["replication"]["pooled_1000"]):
    lo = blk["f1"]["lo"]
    blk["noninferior_posthoc"] = None

# ---------------------------------------------------------------- C. bậc thang n = 200
LAD = ["rag_topk", "rag_topk_ircot", "rag_topk_ircot_think", "rag_topk_ircot_think_guess", SYS]
lp = {m: pq("ladder-n200-v3.json", m) for m in LAD}
steps = {f"{LAD[i]}->{LAD[i + 1]}": pair(lp[LAD[i + 1]], lp[LAD[i]]) for i in range(4)}
for (k, v), a in zip(steps.items(), holm([v["f1"]["p_floor"] for v in steps.values()])):
    v["f1"]["p_holm"] = a
OUT["ladder"] = {"source": rel("ladder-n200-v3.json"), "arms": {m: arm("ladder-n200-v3.json", m) for m in LAD}, "steps": steps, "total": pair(lp[SYS], lp[LAD[0]])}

# ---------------------------------------------------------------- D. độ trễ n = 30
LAT = [("latency-system-n30.json", ["rag_topk", SYS]), ("latency-baselines-n30.json", ["ours", "ours_forced", "contriever", "contriever_forced", "none", "none_forced"]),
       (str(B / "fair-cag-n30-seq.json"), ["cag_longcontext_think_guess"]), (str(B / "hippo-n30-seq.json"), ["hipporag", "hipporag_forced"])]
lat_pq, lat_arms = {}, {}
for f, ms in LAT:
    for m in ms:
        lat_pq[m] = pq(f, m)
        lat_arms[m] = {**arm(f, m, extra_conc=1), "source": rel(f), "run_concurrency": rep(f).get("sample_concurrency") or rep(f).get("concurrency")}
def dprov(m, base):
    X, Y = lat_pq[m], lat_pq[base]
    ks = [k for k in X if k in Y and X[k]["http"] is not None and Y[k]["http"] is not None]
    return {"n": len(ks), **stat([X[k]["http"] - Y[k]["http"] for k in ks])}
OUT["latency_n30"] = {"arms": lat_arms, "delta_provider_ms_vs_rag_top5": {m: dprov(m, "rag_topk") for m in lat_arms if m != "rag_topk"},
                      "delta_provider_ms_vs_hipporag_forced": {m: dprov(m, "hipporag_forced") for m in lat_arms if m != "hipporag_forced"}}

# ---------------------------------------------------------------- E. bộ đệm lặp
CM = "rag_topk_ircot_think_guess_cx_cached"
cold, warm = {}, {}
for k, o in keyed(rows_of("final-system-cache-n200-v3.json", CM)):
    (warm if o.get("is_warm") else cold)[k] = o
tok = lambda X: [ta.question_cost(o)["tokens"] for o in X.values() if not o.get("error")]
same = [k for k in warm if k in cold and not warm[k].get("error") and not cold[k].get("error") and str(warm[k]["answer"]).strip() == str(cold[k]["answer"]).strip()]
OUT["cache_repeat"] = {"source": rel("final-system-cache-n200-v3.json"), "n": len(cold), "cold_errors": sum(1 for o in cold.values() if o.get("error")),
                       "cold_tokens_all200": sum(tok(cold)) / len(cold), "cold_tokens_answered": st.mean(tok(cold)), "warm_tokens_all200": sum(tok(warm)) / len(warm),
                       "cold_p50_ms": st.median(o["latency_ms"] for o in cold.values() if not o.get("error")), "cold_p50_ms_all200": st.median(o["latency_ms"] for o in cold.values()),
                       "warm_p50_ms": st.median(o["latency_ms"] for o in warm.values() if not o.get("error")),
                       "warm_hits": sum(bool(o.get("cache_hit")) for o in warm.values()), "identical_answers": len(same),
                       "answered_pairs": sum(1 for k in warm if k in cold and not warm[k].get("error") and not cold[k].get("error")),
                       "breakeven_h_vs_rag_top5": None, "breakeven_h_vs_rag_top5_same_policy": None}
c0, w0 = OUT["cache_repeat"]["cold_tokens_all200"], OUT["cache_repeat"]["warm_tokens_all200"]
OUT["cache_repeat"]["breakeven_h_vs_rag_top5"] = (c0 - OUT["arms_n500"]["rag_top5"]["tokens"]) / (c0 - w0)
OUT["cache_repeat"]["breakeven_h_vs_rag_top5_same_policy"] = (c0 - OUT["arms_n500"]["rag_top5_same_policy"]["tokens"]) / (c0 - w0)

# ---------------------------------------------------------------- F. trôi trạng thái (cũ và -v2)
DV = ["l2_only", "exact_cache", "l0_l1_no_certificate", "l0_l1_certificate", "tracecag_cached"]
def drift_block(suffix):
    out, missing = {}, []
    for v in DV:
        p = R / f"drift-{v}{suffix}.json"
        if not p.exists():
            missing.append(p.name)
            continue
        d = rep(p)
        obs = d["observations"]
        uns, safe = [o for o in obs if o["safety_label"] == "unsafe"], [o for o in obs if o["safety_label"] == "safe"]
        srv = lambda g: sum(o["cache_decision"] in ("reuse", "patch") for o in g)
        out[v] = {"source": rel(p), "unsafe_total": len(uns), "unsafe_accepted": srv(uns), "unsafe_ci": wilson_interval(srv(uns), len(uns)),
                  "safe_total": len(safe), "safe_served": srv(safe), "safe_ci": wilson_interval(srv(safe), len(safe)),
                  "patches": sum(o["cache_decision"] == "patch" for o in obs), "safe_patched": sum(o["cache_decision"] == "patch" for o in safe),
                  "route_accuracy": d["summary"]["route_accuracy"], "errors": d["summary"]["errors"], "validation_passed": (d.get("run_validation") or {}).get("passed")}
    return out if not missing else {**out, "status": "pending", "missing": missing}
OUT["drift"] = {"old": drift_block(""), "v2": drift_block("-v2")}
if not OUT["drift"]["v2"].get("status"):
    OUT["drift"]["v2"]["status"] = "ready"

def cluster_block(name):
    p = R / name
    if not p.exists():
        return {"status": "pending", "missing": [name]}
    cc = rep(p)["observations"]
    fresh = {k: o for k, o in keyed([o for o in cc if o["mode"] == "l2_only"])}
    out = {"status": "ready", "source": rel(p)}
    for m in DV:
        g = [(k, o) for k, o in keyed([o for o in cc if o["mode"] == m])]
        cold_ = [(k, o) for k, o in g if not o.get("is_warm")]
        served = [(k, o) for k, o in g if o.get("cache_hit")]
        t = [ta.question_cost(o)["tokens"] for k, o in cold_ if not o.get("error")]
        out[m] = {"n_cold": len(cold_), "served_from_cache": len(served), "layers": dict(Counter(o.get("cache_layer") for k, o in served)),
                  "served_same_as_fresh": sum(1 for k, o in served if k in fresh and str(o.get("answer")).strip() == str(fresh[k].get("answer")).strip()),
                  "tokens_cold": st.mean([x for x in t if x is not None]) if t else None}
    return out
OUT["controller_clusters"] = {"old": cluster_block("controller-clusters-v3.json"), "v2": cluster_block("controller-clusters-v2.json")}

# ---------------------------------------------------------------- G. tính lại offline (0 token)
ro = json.load(open(M / "reuse-offline.json"))
OUT["reuse_offline"] = {"source": rel(M / "reuse-offline.json"), "sensitivity_default": ro["sensitivity"]["default"], "sensitivity_pcc_off_default": ro["sensitivity"]["pcc_off_default"],
                        "sensitivity_replay": {k: ro["sensitivity"][k] for k in ("replay_matches_observed", "n", "weight_sets", "tau_pairs", "unsafe_risk_min")},
                        "semantic_cache": {k: v for k, v in ro["semantic_cache"].items() if k != "similarity_by_drift"}, "semantic_similarity_by_drift": ro["semantic_cache"]["similarity_by_drift"],
                        "zipf_breakeven_h": ro["zipf"]["breakeven_h"]}
OUT["reuse_offline_epoch"] = {"source": rel(M / "reuse-offline-epoch.json"), **json.load(open(M / "reuse-offline-epoch.json"))}
v2off = sorted(M.glob("reuse-offline*v2*.json"))
OUT["reuse_offline_v2"] = {"status": "ready", "files": [rel(p) for p in v2off], "data": [json.load(open(p)) for p in v2off]} if v2off else {"status": "pending"}

# ---------------------------------------------------------------- H. đồ thị tri thức
bd = rep("kg-diag-bridge-dev.json")
OUT["kg_diag_bridge"] = {"source": rel("kg-diag-bridge-dev.json"), "variants": {
    m: {"n": s["n"], "errors": s["errors"], "rc_recall": s["rc_recall"], "rc_nonempty_rate": s["rc_nonempty_rate"], "clean_false_alarm": s["clean_rc_rate"],
        "diag_correction_hit": s["diag_correction_hit"], "error_found_rate": s["error_found_rate"]} for m, s in bd["summaries"].items()}}

TU = ["off", "on", "dense", "overlay", "traversal"]
def tut(n):
    out = {}
    for k, o in keyed(rep(f"kg-tutor-{n}-n500.json")["observations"]):
        if not o.get("error") and not o.get("is_warm"):
            out[k] = (o.get("retrieval_meta") or {}).get("tutor_scores") or {}
    return out
tp = {n: tut(n) for n in TU}
def tmean(X, m):
    v = [x[m] for x in X.values() if x.get(m) is not None]
    return ta._mean_ci(v) | {"n": len(v)}
chain = {}
for a, b in [("off", "on"), ("on", "dense"), ("on", "overlay"), ("overlay", "traversal")]:
    chain[f"{a}->{b}"] = {m: {"n": len([k for k in tp[b] if k in tp[a] and tp[a][k].get(m) is not None and tp[b][k].get(m) is not None]),
                               **stat([tp[b][k][m] - tp[a][k][m] for k in tp[b] if k in tp[a] and tp[a][k].get(m) is not None and tp[b][k].get(m) is not None])} for m in ("correction_hit", "concept_mention")}
    ka = list(rep(f"kg-tutor-{b}-n500.json")["three_axis"]["arms"].values())[0]["tokens_per_question"]["mean"]
    kb = list(rep(f"kg-tutor-{a}-n500.json")["three_axis"]["arms"].values())[0]["tokens_per_question"]["mean"]
    chain[f"{a}->{b}"]["tokens_ratio"] = ka / kb
OUT["kg_tutor"] = {"source": [rel(f"kg-tutor-{n}-n500.json") for n in TU],
                   "arms": {n: {"correction_hit": tmean(tp[n], "correction_hit"), "concept_mention": tmean(tp[n], "concept_mention"),
                                "tokens": list(rep(f"kg-tutor-{n}-n500.json")["three_axis"]["arms"].values())[0]["tokens_per_question"]["mean"]} for n in TU}, "adjacent": chain}
OUT["kg_tutor"]["tokens_ratio_traversal_vs_off"] = OUT["kg_tutor"]["arms"]["traversal"]["tokens"] / OUT["kg_tutor"]["arms"]["off"]["tokens"]

pers = rep("kg-pers-n221.json")
pc = pers["pers_checks"]
byM = {}
for k, o in keyed(pers["observations"]):
    if not o.get("error"):
        byM.setdefault(o["mode"], {})[k] = o
W, S_, PL = byM["tutor_pers_weak"], byM["tutor_pers_strong"], byM["tutor_pers_placebo"]
ch = lambda o: (o.get("retrieval_meta") or {}).get("tutor_scores", {}).get("correction_hit")
ln = lambda o: len(tutor_tokens(o.get("answer") or ""))
ks = [k for k in W if k in S_]
dlen = stat([ln(W[k]) - ln(S_[k]) for k in ks])
small = [k for k in ks if abs(ln(W[k]) - ln(S_[k])) <= 10 and ch(W[k]) is not None and ch(S_[k]) is not None]
OUT["kg_pers"] = {"source": rel("kg-pers-n221.json"),
                  "arms": {m: {"n": len(X), "correction_hit": ta._mean_ci([ch(o) for o in X.values() if ch(o) is not None])} for m, X in (("weak", W), ("strong", S_), ("placebo", PL))},
                  "primary_correction_hit": next(r for r in pc["primary"] if r["metric"] == "correction_hit"), "primary_concept_mention": next(r for r in pc["primary"] if r["metric"] == "concept_mention"),
                  "primary_unseen_correction_hit": next(r for r in pc["primary_unseen"]["rows"] if r["metric"] == "correction_hit"), "unseen_excluded": len(pc["primary_unseen"]["excluded"]),
                  "placebo_minus_weak": [r for r in pc["deltas"] if r["comparison"].startswith("tutor_pers_placebo") and r["metric"] == "correction_hit"][0],
                  "hint_rate": {m: {"rate": v["rate"], "n": v["n"]} for m, v in pc["hint_rate"].items() if v}, "discordant": pc["discordant"], "donor_mention": pc["donor_mention"],
                  "length_words_weak_minus_strong": {"n": len(ks), **dlen},
                  "length_matched_abs_le_10": {"pairs": len(small), **stat([ch(W[k]) - ch(S_[k]) for k in small])}}

# ---------------------------------------------------------------- anchors
def r(x, nd=1, s=100):
    return round(s * x, nd)
a = OUT["arms_n500"]
P = OUT["paired"]
chk = [
    ("F1 TRACE-CAG 52,2", r(a["trace_cag"]["f1"]), 52.2),
    ("F1 HippoRAG ép chốt 48,4", r(a["hipporag_forced"]["f1"]), 48.4),
    ("ΔF1 vs HippoRAG ép chốt", (r(P["hipporag_forced"]["f1"]["delta"]), r(P["hipporag_forced"]["f1"]["lo"]), r(P["hipporag_forced"]["f1"]["hi"]), round(P["hipporag_forced"]["f1"]["p"], 3)), (3.8, -0.9, 8.4, 0.117)),
    ("ΔF1 vs top-5 cùng chính sách", (r(P["rag_top5_same_policy"]["f1"]["delta"]), r(P["rag_top5_same_policy"]["f1"]["lo"]), r(P["rag_top5_same_policy"]["f1"]["hi"])), (13.3, 9.9, 16.8)),
    ("ΔF1 vs ngữ cảnh dài cùng chính sách", (r(P["long_context_same_policy"]["f1"]["delta"]), r(P["long_context_same_policy"]["f1"]["lo"]), r(P["long_context_same_policy"]["f1"]["hi"])), (2.9, -1.0, 6.8)),
    ("ΔF1 vs công thức riêng ép chốt", (r(P["recipe_own_forced"]["f1"]["delta"]), r(P["recipe_own_forced"]["f1"]["lo"]), r(P["recipe_own_forced"]["f1"]["hi"])), (6.6, 2.2, 10.8)),
    ("token TRACE-CAG", round(a["trace_cag"]["tokens"]), 2006), ("token HippoRAG ép chốt", round(a["hipporag_forced"]["tokens"]), 6135),
    ("token top-5 cùng chính sách", round(a["rag_top5_same_policy"]["tokens"]), 1217), ("token ngữ cảnh dài cùng chính sách", round(a["long_context_same_policy"]["tokens"]), 6118),
    ("Δtoken vs top-5 cùng chính sách", (round(P["rag_top5_same_policy"]["tokens"]["delta"]), round(P["rag_top5_same_policy"]["tokens"]["lo"]), round(P["rag_top5_same_policy"]["tokens"]["hi"])), (793, 753, 834)),
    ("bộ đệm lạnh/ấm", (round(OUT["cache_repeat"]["cold_tokens_all200"]), round(OUT["cache_repeat"]["warm_tokens_all200"])), (1976, 39)),
    ("bộ đệm giống 197/197", (OUT["cache_repeat"]["identical_answers"], OUT["cache_repeat"]["answered_pairs"]), (197, 197)),
    ("trôi cũ: không chứng chỉ không an toàn", OUT["drift"]["old"]["l0_l1_no_certificate"]["unsafe_accepted"], 56),
    ("trôi cũ: có chứng chỉ không an toàn", OUT["drift"]["old"]["l0_l1_certificate"]["unsafe_accepted"], 0),
    ("trôi cũ: đầy đủ an toàn được phục vụ", OUT["drift"]["old"]["tracecag_cached"]["safe_served"], 60),
    ("trôi cũ: có chứng chỉ an toàn được phục vụ", OUT["drift"]["old"]["l0_l1_certificate"]["safe_served"], 40),
]
OUT["anchors"] = [{"name": n, "got": g, "expected": e, "ok": g == e} for n, g, e in chk]
bad = [x for x in OUT["anchors"] if not x["ok"]]
(HERE / "v7_numbers.json").write_text(json.dumps(OUT, ensure_ascii=False, indent=1, default=str))
for x in OUT["anchors"]:
    print("OK  " if x["ok"] else "FAIL", x["name"], x["got"], "" if x["ok"] else f"(mong đợi {x['expected']})")
assert not bad, f"{len(bad)} mốc không tái tạo"
print("v7_numbers.json ghi xong")
