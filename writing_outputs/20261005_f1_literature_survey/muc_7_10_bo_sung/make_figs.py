import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

m = json.load(open("m710/metrics_710.json"))
OUT = Path("m710/figs")
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.edgecolor": "#222", "axes.linewidth": 1.1,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#dde1e8", "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "figure.dpi": 100, "savefig.dpi": 250})
RED, BLUE, NAVY, GREEN, AMBER, GRAY = "#c62828", "#2a6ebb", "#334155", "#2e7d32", "#b7791f", "#8a919c"
vn = lambda x, nd=3: f"{x:.{nd}f}".replace("-", "−").replace(".", ",")
pct = lambda x: f"{100 * x:.1f}".replace(".", ",")


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---- 1. forest: TRACE-CAG trừ từng đối chứng
sv, A = m["system_vs"], m["main_arms"]
rows = [
    ("grp", "Đối chứng đọc theo công thức gốc (được trả “unknown”)"),
    ("row", "RAG top-5", sv["rag_topk"], False),
    ("row", "CAG ngữ cảnh dài, 50 đoạn", sv["cag_longcontext"], False),
    ("row", "Công thức HippoRAG 2, bộ truy hồi của nhóm", {**sv["ours"]}, False),
    ("grp", "Đối chứng buộc phải trả lời (cùng chính sách đọc ở mức khác nhau)"),
    ("row", "Contriever, ép chốt đáp án", sv["contriever_forced"], False),
    ("row", "Công thức HippoRAG 2, bộ truy hồi của nhóm, ép chốt", sv["ours_forced"], False),
    ("row", "HippoRAG 2 chính thức, ép chốt đáp án", sv["hipporag_forced"], False),
    ("row", "CAG ngữ cảnh dài, cùng chính sách đọc (sơ bộ, 179 câu)", m["fair_cag180_vs_system"], True),
    ("pend", "RAG top-5, cùng chính sách đọc (chưa đo)"),
]
fig, ax = plt.subplots(figsize=(7.6, 4.9))
y, ticks = 0, []
for r in rows:
    if r[0] == "grp":
        ax.text(-0.095, y, r[1], fontsize=10.5, fontweight="bold", va="center", ha="left", color="#222", zorder=5, bbox=dict(fc="white", ec="none", pad=2))
        y += 1
        continue
    if r[0] == "pend":
        ax.plot([-0.08, 0.34], [y, y], ls=(0, (4, 3)), color=GRAY, lw=1.6)
        ax.text(0.13, y - 0.38, "chưa có số đo (Bảng 7.15, dòng 1)", ha="center", fontsize=9.5, color=GRAY)
        ticks.append((y, r[1]))
        y += 1
        continue
    _, lab, d, prelim = r
    sig = d["lo"] > 0 or d["hi"] < 0
    ax.errorbar(d["delta"], y, xerr=[[d["delta"] - d["lo"]], [d["hi"] - d["delta"]]], fmt="o", color=RED if sig else NAVY, ecolor=RED if sig else NAVY,
                mfc=RED if sig else "white", mew=1.6, ms=7, capsize=3.5, lw=1.5)
    ax.text(0.372, y, f"{'+' if d['delta'] >= 0 else '−'}{vn(abs(d['delta']))}  [{vn(d['lo'])}; {vn(d['hi'])}]", va="center", fontsize=9.5)
    ticks.append((y, lab + (" *" if prelim else "")))
    y += 1
ax.axvline(0, color="#222", lw=1.2)
ax.set_yticks([t[0] for t in ticks]); ax.set_yticklabels([t[1] for t in ticks], fontsize=10)
ax.set_xlim(-0.1, 0.53); ax.set_ylim(y - 0.4, -0.7)
ax.set_xticks([-0.1, 0, 0.1, 0.2, 0.3]); ax.set_xticklabels(["−0,1", "0", "0,1", "0,2", "0,3"])
ax.set_xlabel("Hiệu F1 (TRACE-CAG trừ đối chứng), khoảng tin cậy 95%"); ax.grid(axis="y", visible=False)
ax.spines["bottom"].set_bounds(-0.1, 0.3)
ax.legend(handles=[Line2D([], [], marker="o", color=RED, mfc=RED, ls="", label="khoảng tin cậy loại 0"),
                   Line2D([], [], marker="o", color=NAVY, mfc="white", mew=1.6, ls="", label="khoảng tin cậy chứa 0")],
          loc="upper center", frameon=False, fontsize=9.5, bbox_to_anchor=(0.45, -0.17), ncol=2)
fig.text(0.01, -0.12, "* số sơ bộ trên 179 câu; n = 498 ở các hàng còn lại. Hiệu dương nghĩa là TRACE-CAG cao hơn.", fontsize=9, color="#444")
save(fig, "fig1_forest")

# ---- 2. chính sách đọc nâng F1 của mọi đường truy hồi
fm = m["forced_minus_plain"]
labs = [("none", "Không truy hồi"), ("contriever", "Contriever"), ("hipporag", "HippoRAG 2 chính thức"), ("ours", "Bộ truy hồi của nhóm")]
fig, ax = plt.subplots(figsize=(7.2, 3.9))
bars = [(l, fm[k]) for k, l in labs] + [("TRACE-CAG: suy luận + không bỏ cuộc\n(bậc thang, 199 câu)", m["ladder_policy_cum"])]
for i, (l, d) in enumerate(bars):
    c = RED if i == len(bars) - 1 else BLUE
    ax.barh(i, d["delta"], color=c, alpha=0.9, height=0.55)
    ax.errorbar(d["delta"], i, xerr=[[d["delta"] - d["lo"]], [d["hi"] - d["delta"]]], fmt="none", ecolor="#222", capsize=3.5, lw=1.4)
    ax.text(d["hi"] + 0.006, i, f"+{vn(d['delta'])}", va="center", fontsize=10)
i = len(bars)
ax.barh(i, 0.28, color="none", edgecolor=GRAY, hatch="////", ls="--", height=0.55)
ax.text(0.14, i, "RAG top-5 cùng chính sách: chưa đo", ha="center", va="center", fontsize=10, color="#222",
        bbox=dict(fc="white", ec="none", pad=1.5))
ax.set_yticks(range(len(bars) + 1)); ax.set_yticklabels([b[0] for b in bars] + ["RAG top-5"], fontsize=10)
ax.invert_yaxis(); ax.set_xlim(0, 0.28); ax.grid(axis="y", visible=False)
ax.set_xlabel("Tăng F1 do chính sách đọc, khoảng tin cậy 95%")
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
fig.text(0.01, -0.1, "Xanh: ép chốt đáp án so với công thức gốc, 500 câu. Đỏ: suy luận và không bỏ cuộc cộng dồn, cùng đường IRCoT.", fontsize=9, color="#444")
save(fig, "fig2_policy")

# ---- 3. CAG theo cỡ ngữ cảnh và cùng chính sách
sw, F = m["cag_sweep"], m["fair_cag180"]
fig, ax = plt.subplots(figsize=(7.4, 4.6))
xs = [sw[k]["tokens"] for k in ("10", "30", "50")]; ys = [100 * sw[k]["f1"] for k in ("10", "30", "50")]
lo = [100 * (sw[k]["f1"] - sw[k]["f1_lo"]) for k in ("10", "30", "50")]; hi = [100 * (sw[k]["f1_hi"] - sw[k]["f1"]) for k in ("10", "30", "50")]
ax.errorbar(xs, ys, yerr=[lo, hi], fmt="-^", color=BLUE, ecolor=BLUE, capsize=3.5, ms=8, lw=1.4, label="CAG ngữ cảnh dài, 10 / 30 / 50 đoạn (200 câu)")
for x, yv, k in zip(xs, ys, ("10", "30", "50")):
    ax.annotate(f"{k} đoạn", (x, yv), textcoords="offset points", xytext=(24, -16), ha="left", fontsize=9.5, color=BLUE)
def pt(arm, mk, col, lab, hollow=False, ms=9):
    ax.errorbar(arm["tokens"], 100 * arm["f1"], yerr=[[100 * (arm["f1"] - arm["f1_lo"])], [100 * (arm["f1_hi"] - arm["f1"])]], fmt=mk, color=col,
                ecolor=col, mfc="white" if hollow else col, mew=1.6, ms=ms, capsize=3.5, label=lab)
pt(A["rag_topk"], "s", BLUE, "RAG top-5 (500 câu)")
pt(F, "^", BLUE, "CAG 50 đoạn, cùng chính sách đọc (sơ bộ, 180 câu)", True, 10)
pt(A["rag_topk_ircot_think_guess_cx"], "o", RED, "TRACE-CAG, đường dựng lại (500 câu)")
pt(A["hipporag_forced"], "D", NAVY, "HippoRAG 2 chính chức, ép chốt (500 câu)".replace("chính chức", "chính thức"), True, 8)
ax.set_xlabel("Số token trung bình mỗi câu"); ax.set_ylabel("F1 (%)"); ax.set_xlim(0, 7200); ax.set_ylim(0, 62)
ax.annotate("", xy=(A["rag_topk_ircot_think_guess_cx"]["tokens"] + 60, 40), xytext=(F["tokens"] - 60, 40), arrowprops=dict(arrowstyle="<->", color="#444", lw=1.2))
ax.text((A["rag_topk_ircot_think_guess_cx"]["tokens"] + F["tokens"]) / 2, 41.5, f"×{vn(F['tokens'] / A['rag_topk_ircot_think_guess_cx']['tokens'], 1)} token", ha="center", fontsize=9.5)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, frameon=False, fontsize=9.5)
save(fig, "fig3_cag")

# ---- 4. dữ liệu trôi trạng thái
dr = m["drift"]
order = [("l2_only", "Luôn dựng lại"), ("exact_cache", "Chỉ L0"), ("l0_l1_no_certificate", "L0 + L1,\nkhông chứng chỉ"), ("l0_l1_certificate", "L0 + L1,\ncó chứng chỉ"), ("tracecag_cached", "TRACE-CAG\nđầy đủ")]
fig, axs = plt.subplots(1, 2, figsize=(7.8, 3.7), sharey=True)
for ax, key, tot, acc, ci, col, ttl in ((axs[0], "unsafe", "unsafe_total", "unsafe_accepted", "unsafe_ci", RED, "Mẫu không an toàn bị chấp nhận (62 mẫu)"),
                                         (axs[1], "safe", "safe_total", "safe_served", "safe_ci", GREEN, "Mẫu an toàn được phục vụ (60 mẫu)")):
    for i, (k, lab) in enumerate(order):
        d = dr[k]; r = d[acc] / d[tot]; lo_, hi_ = d[ci]
        ax.barh(i, 100 * r, color=col, alpha=0.88, height=0.58)
        ax.errorbar(100 * r, i, xerr=[[max(0, 100 * (r - lo_))], [max(0, 100 * (hi_ - r))]], fmt="none", ecolor="#222", capsize=3, lw=1.3)
        ax.text(104, i, f"{d[acc]}/{d[tot]}", va="center", fontsize=10.5, fontweight="bold")
    ax.set_title(ttl, fontsize=10.5); ax.set_xlim(0, 122); ax.set_xticks([0, 25, 50, 75, 100]); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Tỷ lệ (%), khoảng Wilson 95%")
axs[0].set_yticks(range(5)); axs[0].set_yticklabels([o[1] for o in order], fontsize=9.5); axs[0].invert_yaxis()
fig.text(0.01, -0.03, "Bộ thăm dò do nhóm tự dựng, nhãn chưa duyệt độc lập; kiểm tra bao phủ báo thiếu tình huống “kiểm tra lại lạc quan” ở cả năm biến thể.", fontsize=9, color="#444")
fig.tight_layout()
save(fig, "fig4_drift")

# ---- 5. câu hỏi diễn đạt lại
pp = m["paraphrase"]
order2 = [("l2_only", "Luôn dựng lại"), ("exact_cache", "Chỉ L0"), ("l0_l1_no_certificate", "L0 + L1,\nkhông chứng chỉ"), ("l0_l1_certificate", "L0 + L1,\ncó chứng chỉ"), ("tracecag_cached", "TRACE-CAG\nđầy đủ")]
fig, axs = plt.subplots(1, 2, figsize=(7.8, 3.7), gridspec_kw={"width_ratios": [1.25, 1]})
ax = axs[0]
for i, (k, lab) in enumerate(order2):
    l0, l1 = pp[k]["hit_layers_all"].get("L0", 0), pp[k]["hit_layers_all"].get("L1", 0)
    ax.barh(i, l0, color=BLUE, height=0.58, label="trúng L0" if i == 0 else None)
    ax.barh(i, l1, left=l0, color=AMBER, height=0.58, label="trúng L1 (vá)" if i == 0 else None)
    ax.text(l0 + l1 + 1, i, f"{l0 + l1}/64", va="center", fontsize=10)
ax.set_yticks(range(5)); ax.set_yticklabels([o[1] for o in order2], fontsize=9.5); ax.invert_yaxis(); ax.set_xlim(0, 80)
ax.set_xlabel("Số quan sát phục vụ từ bộ đệm (trên 64)"); ax.grid(axis="y", visible=False)
ax.legend(frameon=False, fontsize=9.5, loc="upper right")
ax = axs[1]
for i, (k, lab) in enumerate(order2):
    ax.barh(i, pp[k]["prompt_tokens_cold"] / 1000, color=NAVY if pp[k]["prompt_tokens_cold"] < 17000 else GRAY, height=0.58)
    ax.text(pp[k]["prompt_tokens_cold"] / 1000 + 0.4, i, f"{pp[k]['prompt_tokens_cold']:,}".replace(",", "."), va="center", fontsize=10)
ax.set_yticks(range(5)); ax.set_yticklabels([]); ax.invert_yaxis(); ax.set_xlim(0, 24); ax.set_xlabel("Token prompt, lượt lạnh (nghìn)"); ax.grid(axis="y", visible=False)
fig.text(0.01, -0.03, "Bộ 32 câu (8 cụm × 4 cách diễn đạt), chạy trước khi sửa bộ đo (21/10/2026); chưa đo lại. Mọi biến thể có F1 0,679.", fontsize=9, color="#444")
fig.tight_layout()
save(fig, "fig5_paraphrase")

# ---- 6. nhánh đồ thị
kg = m["kg"]["rag_topk_ircot_think_guess_cx"]
ns = kg["namespaces"]; tot = kg["nodes_total"]
names = {"grammar": "ngữ pháp (grammar)", "qa": "hỏi đáp (qa)", "vocab": "từ vựng (vocab)", "error": "lỗi sai (error)", "conversation": "hội thoại (conversation)"}
fig, ax = plt.subplots(figsize=(7.0, 3.3))
for i, (k, v) in enumerate(ns.items()):
    ax.barh(i, 100 * v / tot, color=AMBER if k != "qa" else BLUE, height=0.58)
    ax.text(100 * v / tot + 1, i, f"{pct(v / tot)}% ({v:,})".replace(",", "#").replace("#", "."), va="center", fontsize=10) if False else ax.text(100 * v / tot + 1, i, pct(v / tot) + "% (" + f"{v:,}".replace(",", ".") + ")", va="center", fontsize=10)
ax.set_yticks(range(len(ns))); ax.set_yticklabels([names.get(k, k) for k in ns], fontsize=10); ax.invert_yaxis()
ax.set_xlim(0, 100); ax.set_xlabel("Tỷ lệ nút được mở rộng (%), 500 câu, tổng 4.860 nút"); ax.grid(axis="y", visible=False)
fig.text(0.01, -0.12, "Bộ xếp hạng: flat ở 498/500 câu; đồ thị dựng theo đoạn (jit_graph): tắt ở 500/500 câu.", fontsize=9, color="#444")
save(fig, "fig6_kg")

# ---- 7. chi phí quota
est = m["est_tokens"]; B = m["daily_budget"]
items = [("RAG top-5 cùng chính sách\n(fair-rag-n500)", est["fair-rag-n500"]), ("CAG cùng chính sách\n(fair-cag-n500)", est["fair-cag-n500"]),
         ("Trôi trạng thái, 5 biến thể\n(drift-*, chạy lại)", sum(est[k] for k in est if k.startswith("drift-"))), ("Diễn đạt lại, 32 câu\n(controller-clusters)", est["controller-clusters"])]
fig, ax = plt.subplots(figsize=(7.2, 3.5))
for i, (l, v) in enumerate(items):
    ax.barh(i, v / 1e6, color=BLUE, height=0.55)
    ax.text(v / 1e6 + 0.05, i, f"{vn(v / 1e6, 1)} triệu", va="center", fontsize=10)
ax.axvline(B / 1e6, color=RED, ls="--", lw=1.6); ax.text(B / 1e6 + 0.06, 0.0, f"Hạn mức một ngày\n≈ {vn(B / 1e6, 2)} triệu", color=RED, fontsize=9.5, va="center")
ax.set_yticks(range(len(items))); ax.set_yticklabels([i[0] for i in items], fontsize=9.5); ax.invert_yaxis(); ax.set_xlim(0, 4.3); ax.grid(axis="y", visible=False)
ax.set_xlabel("Token ước tính (đã nhân hệ số của kế hoạch chiến dịch)"); ax.set_xlabel("Token ước tính theo kế hoạch chiến dịch (triệu)")
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
save(fig, "fig7_budget")
print("ok")
