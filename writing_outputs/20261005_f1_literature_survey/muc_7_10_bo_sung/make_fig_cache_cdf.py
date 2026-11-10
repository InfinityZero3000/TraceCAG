"""CDF của độ trễ từng câu, lượt lạnh và lượt ấm của TRACE-CAG + bộ đệm (final-system-cache-n200-v3). Số p50 đối chiếu với v7_numbers.json."""
import json, statistics as st
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[3]
R = json.load(open(ROOT / "reports/campaign/reports/final-system-cache-n200-v3.json"))
V = json.load(open("v7_numbers.json"))["cache_repeat"]
cold, warm = {}, {}
for o in R["observations"]:
    if o["mode"] != "rag_topk_ircot_think_guess_cx_cached" or o.get("error"): continue
    (warm if o["is_warm"] else cold)[o["sample_id"]] = o
ids = sorted(set(cold) & set(warm))
c, w = np.sort([cold[i]["latency_ms"] for i in ids]), np.sort([warm[i]["latency_ms"] for i in ids])
hit = sum(1 for i in ids if warm[i]["cache_hit"])
assert abs(st.median(c) - V["cold_p50_ms"]) < 1 and abs(st.median(w) - V["warm_p50_ms"]) < 1, (st.median(c), st.median(w))
print(len(ids), "cặp;", hit, "trúng bộ đệm; p50", st.median(c), st.median(w), "; p95", np.percentile(c, 95), np.percentile(w, 95))

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.edgecolor": "#222", "axes.linewidth": 1.1,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#dde1e8", "axes.axisbelow": True, "savefig.dpi": 250})
GRAY, RED = "#8a919c", "#c62828"
LANG = {"vi": dict(c="lượt lạnh (dựng lại)", w="lượt ấm (bộ đệm)", x="Độ trễ mỗi câu (ms, thang log)", y="Tỷ lệ câu đã xong",
                   cap=f"{len(ids)} câu có đáp án ở cả hai lượt, chạy tuần tự; {hit}/{len(ids)} câu ở lượt ấm được phục vụ từ bộ đệm. Đường nét đứt: p50 (1.574 ms và 6 ms)."),
        "en": dict(c="cold pass (rebuild)", w="warm pass (cache)", x="Latency per question (ms, log scale)", y="Share of questions completed",
                   cap=f"{len(ids)} questions answered in both passes, sequential; {hit}/{len(ids)} warm-pass questions served from the cache. Dashed: p50.")}
for lang, out in (("vi", Path("figs_v7/fig7_7b_cache_cdf.png")), ("en", ROOT / "docs/figures/stats/cache__latency_cdf.png")):
    t = LANG[lang]; fig, ax = plt.subplots(figsize=(7.2, 4.2))
    y = np.arange(1, len(ids) + 1) / len(ids)
    ax.step(c, y, where="post", color=GRAY, lw=2.2, label=t["c"]); ax.step(w, y, where="post", color=RED, lw=2.2, label=t["w"])
    for arr, col in ((c, GRAY), (w, RED)): ax.axvline(st.median(arr), color=col, ls="--", lw=1)
    ax.set_xscale("log"); ax.set_ylim(0, 1.02); ax.set_xlabel(t["x"]); ax.set_ylabel(t["y"]); ax.legend(frameon=False, loc="center", bbox_to_anchor=(0.5, 0.5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
    fig.text(0.5, -0.02, t["cap"], ha="center", va="top", fontsize=9, color="#444", wrap=True)
    fig.savefig(out, bbox_inches="tight", facecolor="white"); plt.close(fig); print("saved", out)
