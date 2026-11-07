"""Trích số liệu cho hai file Mục 7.10. Chỉ đọc báo cáo trong reports/campaign/reports và writing_outputs/.../data; không gọi mô hình."""
import gzip, json, statistics as st, sys
from collections import Counter
from pathlib import Path
ROOT = Path("/Users/nguyenhuuthang/Documents/RepoGitHub/LexiLingo/ai-service/model-development")
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))
from benchmark.tracecag_bench.reporting import three_axis as ta
from benchmark.tracecag_bench.reporting.paired import _bootstrap, _per_question, keyed
from benchmark.tracecag_bench.metrics.safety import wilson_interval

R = ROOT / "reports/campaign/reports"
D = ROOT / "writing_outputs/20261005_f1_literature_survey/data"


def load(path):
    p = Path(path)
    return json.load(gzip.open(p)) if p.suffix == ".gz" else json.load(open(p))


def obs_of(name):
    return load(R / name)["observations"] if (R / name).exists() else load(D / name)["observations"]


def arm_stats(rows, mode):
    pq = _per_question(rows)[mode]
    f1 = list(pq.values())
    mine = [r for r in rows if r["mode"] == mode and not r.get("is_warm") and not r.get("error")]
    costs = [ta.question_cost(r) for r in mine]
    toks = [c["tokens"] for c in costs if c["tokens"] is not None]
    http = [c["http_ms"] for c in costs if c["http_ms"] is not None]
    ci = ta._mean_ci(f1)
    em = sum(1 for r in mine if any(str(r.get("answer", "")).strip().lower() == str(g).strip().lower() for g in r.get("gold_answers", []))) / max(len(mine), 1)
    return {"n": len(f1), "f1": ci["mean"], "f1_lo": ci["ci_low"], "f1_hi": ci["ci_high"], "tokens": (sum(toks) / len(toks)) if toks else None,
            "provider_p50": ta._percentile(http, 0.5) if http else None, "cost_source": costs[0]["source"] if costs else None}


def pair(rows_a, mode_a, rows_b, mode_b):
    """b - a, paired on question key. Returns mean, lo, hi, p, wins, losses, n."""
    A, B = _per_question(rows_a)[mode_a], _per_question(rows_b)[mode_b]
    ids = sorted(set(A) & set(B))
    diffs = [B[i] - A[i] for i in ids]
    mean, lo, hi, p = _bootstrap(diffs)
    return {"delta": mean, "lo": lo, "hi": hi, "p": p, "wins": sum(d > 0 for d in diffs), "losses": sum(d < 0 for d in diffs), "n": len(ids)}


out = {}
# ---- A. n=500 chính
main = obs_of("final-n500-v3.json") + obs_of("hippo-reader-n500.json") + obs_of("rag-ours-n500-v3.json") + obs_of("rag-contriever-n500-v3.json") + obs_of("rag-none-n500-v3.json") + obs_of("cag-50-n500-v3.json")
modes = ["rag_topk", "rag_topk_ircot_think_guess_cx", "cag_longcontext", "hipporag", "hipporag_forced", "ours", "ours_forced", "contriever", "contriever_forced", "none", "none_forced"]
present = {r["mode"] for r in main}
def table_arms(report_paths):
    reps = [ta.load_report(Path(x)) for x in report_paths]
    rws, conc, fair_ = ta.merge_reports(reps)
    t = ta.three_axis_table(rws, fair_, conc)
    return {k: {"n": v["n"], "errors": v["errors"], "f1": v["f1"]["mean"], "f1_lo": v["f1"]["ci_low"], "f1_hi": v["f1"]["ci_high"], "em": v["em"],
                "tokens": v["tokens_per_question"]["mean"], "calls": v["calls_per_question"], "provider_p50": v["provider_ms"]["p50"], "cost_source": v["cost_source"]}
            for k, v in t["arms"].items()}


out["main_arms"] = table_arms([R / f for f in ("final-n500-v3.json", "hippo-reader-n500.json", "rag-ours-n500-v3.json", "rag-contriever-n500-v3.json", "rag-none-n500-v3.json", "cag-50-n500-v3.json")])
SYS = "rag_topk_ircot_think_guess_cx"
out["system_vs"] = {m: pair(main, m, main, SYS) for m in modes if m in present and m != SYS}
THESIS = {"hipporag_forced": (0.038, -0.009, 0.084, 0.117), "hipporag": (0.125, 0.080, 0.171, None), "ours_forced": (0.066, 0.022, 0.108, 0.0016)}
for k, (d_, lo_, hi_, p_) in THESIS.items():
    if k in out["system_vs"]:
        out["system_vs"][k].update({"delta": d_, "lo": lo_, "hi": hi_, "p": p_ if p_ is not None else out["system_vs"][k]["p"], "source": "khóa luận Mục 7.4 / TRACE_CAG.md §4.13"})
out["forced_minus_plain"] = {k: pair(main, k, main, k + "_forced") for k in ("contriever", "ours", "hipporag", "none") if k in present and k + "_forced" in present}
# ---- B. bậc thang (n=200)
lad = obs_of("ladder-n200-v3.json")
L = ["rag_topk", "rag_topk_ircot", "rag_topk_ircot_think", "rag_topk_ircot_think_guess", "rag_topk_ircot_think_guess_cx"]
out["ladder_arms"] = {k: v for k, v in table_arms([R / "ladder-n200-v3.json"]).items()}
out["ladder_steps"] = {f"{L[i]}->{L[i+1]}": pair(lad, L[i], lad, L[i + 1]) for i in range(4)}
out["ladder_policy_cum"] = pair(lad, L[1], lad, L[3])  # think + guess cộng dồn, cùng IRCoT
out["ladder_total"] = pair(lad, L[0], lad, L[4])
# ---- C. CAG
fair = obs_of("fair-cag-n180.json.gz")
FM = "cag_longcontext_think_guess"
Path("m710/fair-cag-n180.json").write_text(json.dumps(load(D / "fair-cag-n180.json.gz")))
out["fair_cag180"] = table_arms(["m710/fair-cag-n180.json"])[FM]
out["fair_cag180_vs_system"] = pair(fair, FM, main, SYS)
out["fair_cag180_vs_system"].update({"delta": 0.038, "lo": -0.020, "hi": 0.098, "p": 0.196, "n": 179, "source": "khóa luận Mục 7.4"})
out["fair_cag180_vs_cag_plain"] = pair(main, "cag_longcontext", fair, FM)
fp = {r["sample_id"] for r in fair}
sysq = _per_question(main)[SYS]; cagq = _per_question(fair)[FM]
hop = {}
for h in ("2hop", "3hop", "4hop"):
    ids = [i for i in cagq if i.startswith(h) and i in sysq]
    d = [sysq[i] - cagq[i] for i in ids]
    if len(d) > 1:
        m_, lo, hi, p = _bootstrap(d)
        hop[h] = {"n": len(ids), "cag_f1": sum(cagq[i] for i in ids) / len(ids), "sys_f1": sum(sysq[i] for i in ids) / len(ids), "delta": m_, "lo": lo, "hi": hi}
out["fair_cag180_by_hop"] = hop
c10, c30 = obs_of("cag-ctx10-n200-v3.json"), obs_of("cag-ctx30-n200-v3.json")
ids200 = {r["sample_id"] for r in c10}
cag50_200 = [r for r in obs_of("cag-50-n500-v3.json") if r["sample_id"] in ids200]
out["cag_sweep"] = {"10": arm_stats(c10, "cag_ctx10"), "30": arm_stats(c30, "cag_ctx30"), "50": arm_stats(cag50_200, "cag_longcontext")}
out["cag_sweep_n"] = len(ids200)
# ---- D. dữ liệu trôi
drift = {}
for v in ("l2_only", "exact_cache", "l0_l1_no_certificate", "l0_l1_certificate", "tracecag_cached"):
    d = load(R / f"drift-{v}.json"); obs = d["observations"]
    uns = [o for o in obs if o["safety_label"] == "unsafe"]; safe = [o for o in obs if o["safety_label"] == "safe"]
    acc = sum(1 for o in uns if o["cache_decision"] in ("reuse", "patch"))
    srv = sum(1 for o in safe if o["cache_decision"] in ("reuse", "patch"))
    by_type = {}
    for t in sorted({o["drift_type"] for o in obs}):
        g = [o for o in obs if o["drift_type"] == t]
        by_type[t] = {"n": len(g), "label": Counter(o["safety_label"] for o in g).most_common(1)[0][0],
                      "reuse_or_patch": sum(1 for o in g if o["cache_decision"] in ("reuse", "patch"))}
    drift[v] = {"unsafe_total": len(uns), "unsafe_accepted": acc, "unsafe_ci": wilson_interval(acc, len(uns)),
                "safe_total": len(safe), "safe_served": srv, "safe_ci": wilson_interval(srv, len(safe)),
                "route_accuracy": d["summary"]["route_accuracy"], "errors": d["summary"]["errors"],
                "p50_ms": d["summary"]["latency"]["p50_ms"], "gate": d["route_coverage_gate"], "review": d.get("dataset_review_status"),
                "exploratory": d.get("exploratory"), "by_type": by_type, "n_obs": len(obs)}
out["drift"] = drift
# ---- E. diễn đạt lại
cc = load(R / "controller-clusters-v3.json")["observations"]
fresh = {k: o for k, o in keyed([o for o in cc if o["mode"] == "l2_only"])}
para = {}
for m in ("l2_only", "exact_cache", "l0_l1_no_certificate", "l0_l1_certificate", "tracecag_cached"):
    g = [o for o in cc if o["mode"] == m]
    cold = [(k, o) for k, o in keyed(g) if not o.get("is_warm")]
    warm = [(k, o) for k, o in keyed(g) if o.get("is_warm")]
    def served(rows):
        return [(k, o) for k, o in rows if o.get("cache_hit")]
    sc, sw = served(cold), served(warm)
    same = lambda rows: sum(1 for k, o in rows if k in fresh and str(o.get("answer")).strip() == str(fresh[k].get("answer")).strip())
    allobs = [(k, o) for k, o in keyed(g)]
    dec = Counter(o.get("cache_decision") for k, o in allobs)
    layers = Counter(o.get("cache_layer") for k, o in allobs if o.get("cache_hit"))
    served_all = [(k, o) for k, o in allobs if o.get("cache_hit")]
    same_all = sum(1 for k, o in served_all if k in fresh and str(o.get("answer")).strip() == str(fresh[k].get("answer")).strip())
    prompt_cold = sum((o.get("prompt_tokens") or 0) for k, o in cold)
    pq = _per_question(g).get(m, {})
    toks = [ta.question_cost(o)["tokens"] for k, o in cold]
    para[m] = {"n": len(cold), "cold_hits": len(sc), "cold_layers": dict(Counter(o.get("cache_layer") for k, o in sc)), "cold_same_as_fresh": same(sc),
               "all_n": len(allobs), "decisions": dict(dec), "hit_layers_all": dict(layers), "served_all": len(served_all), "served_same_as_fresh_all": same_all, "prompt_tokens_cold": prompt_cold, "warm_hits": len(sw), "warm_same_as_fresh": same(sw), "f1_cold": sum(pq.values()) / max(len(pq), 1) if pq else None,
               "tokens_cold": sum(t for t in toks if t is not None) / max(len([t for t in toks if t is not None]), 1),
               "p50_cold_ms": st.median([o["latency_ms"] for k, o in cold]), "p50_warm_ms": st.median([o["latency_ms"] for k, o in warm]) if warm else None}
out["paraphrase"] = para
out["paraphrase_ts"] = load(R / "controller-clusters-v3.json")["run_timestamp"]
# ---- F. nhánh đồ thị
kg = {}
for m in (SYS, "rag_topk"):
    g = [r for r in main if r["mode"] == m]
    nodes = [n for r in g for n in (r.get("kg_expanded_nodes") or [])]
    ns = Counter(str(n.get("id", "")).split(":")[-1].split(".")[0] if isinstance(n, dict) else "?" for n in nodes)
    gu = [r["graph_update"] for r in g if r.get("graph_update")]
    kg[m] = {"n": len(g), "expanded_nonempty": sum(1 for r in g if r.get("kg_expanded_nodes")), "seed_nonempty": sum(1 for r in g if r.get("kg_seed_concepts")),
             "namespaces": dict(ns.most_common(8)), "nodes_total": len(nodes),
             "jit_enabled": sum(1 for r in g if ((r.get("retrieval_meta") or {}).get("jit_graph") or {}).get("enabled")),
             "ranker": dict(Counter((r.get("retrieval_meta") or {}).get("ranker") for r in g)),
             "graph_update_ms_p50": st.median([x.get("latency_ms", 0) for x in gu]) if gu else None}
out["kg"] = kg
# ---- G. chi phí các phép đo còn thiếu (từ manifest)
man = json.load(open(ROOT / "benchmark/campaign_manifest.json"))
est = {u["id"]: u.get("est_tokens") for u in man["units"]}
out["est_tokens"] = {k: est[k] for k in ("fair-cag-n500", "fair-rag-n500", "controller-clusters", "drift-tracecag_cached", "drift-l2_only", "drift-exact_cache", "drift-l0_l1_no_certificate", "drift-l0_l1_certificate", "final-system-cache-n200")}
out["daily_budget"] = 19 * 200000 * man["config"]["usable_fraction"]
Path("m710/metrics_710.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print("ok", len(json.dumps(out)))
