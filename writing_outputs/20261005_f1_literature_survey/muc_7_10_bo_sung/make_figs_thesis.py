import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

SLIDES = "slides" in sys.argv[1:]  # python make_figs_thesis.py slides -> figs_v7_slides/ (cỡ chữ ≥ 14 pt ở kích thước trang chiếu)
V7 = "v7" in sys.argv[1:] or SLIDES  # python make_figs_thesis.py v7 -> figs_v7/ (đọc v7_numbers.json); không đối số -> figs_thesis/ như cũ
m = None if V7 else json.load(open("metrics_710.json"))
OUT = Path("figs_v7_slides" if SLIDES else "figs_v7" if V7 else "figs_thesis"); OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.edgecolor": "#222", "axes.linewidth": 1.1,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#dde1e8", "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "figure.dpi": 100, "savefig.dpi": 250})
RED, BLUE, NAVY, GREEN, AMBER, GRAY = "#c62828", "#2a6ebb", "#334155", "#2e7d32", "#b7791f", "#8a919c"
vn = lambda x, nd=3, plus=False: (("+" if plus and round(x, nd) > 0 else "") + f"{x:.{nd}f}").replace("-", "−").replace(".", ",")
pct = lambda x: f"{100 * x:.1f}".replace(".", ",")


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ======================================================================= v7: đọc v7_numbers.json, ghi figs_v7/
LABELS_VI = {
    "trace_cag": "TRACE-CAG, đường dựng lại", "rag_top5": "RAG top-5", "long_context_50": "RAG ngữ cảnh dài, 50 đoạn",
    "hipporag": "HippoRAG 2 chính thức", "hipporag_forced": "HippoRAG 2 chính thức, ép chốt",
    "recipe_own": "Công thức HippoRAG 2, truy hồi của nhóm", "recipe_own_forced": "Công thức HippoRAG 2, truy hồi của nhóm, ép chốt",
    "contriever": "Contriever", "contriever_forced": "Contriever, ép chốt", "none": "Không truy hồi", "none_forced": "Không truy hồi, ép chốt",
    "rag_top5_same_policy": "RAG top-5, cùng chính sách đọc", "long_context_same_policy": "RAG ngữ cảnh dài 50 đoạn, cùng chính sách đọc",
}
FAM = {"trace_cag": RED, "rag_top5": BLUE, "rag_top5_same_policy": BLUE, "long_context_50": AMBER, "long_context_same_policy": AMBER, "hipporag": NAVY,
       "hipporag_forced": NAVY, "recipe_own": GREEN, "recipe_own_forced": GREEN, "contriever": "#8e5ea2", "contriever_forced": "#8e5ea2", "none": GRAY, "none_forced": GRAY}
MK = {"goc": "o", "ep_chot": "s", "cung_chinh_sach": "^", "he_thong": "*"}
POLICY_VI = {"goc": "công thức đọc gốc", "ep_chot": "ép chốt đáp án", "cung_chinh_sach": "cùng chính sách đọc"}
vi = lambda n: f"{n:,.0f}".replace(",", ".")
close = lambda a, b: np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=1e-9)


def build_v7():
    J = json.load(open("v7_numbers.json"))
    K = json.load(open("v7_numbers.json"))  # bản đọc độc lập để đối chiếu phần đã vẽ
    A, P = J["arms_n500"], J["paired"]

    def num(ax, x, y, val, nd=1, pre="", suf="", scale=1.0, **kw):
        s = pre + vn(scale * val, nd) + suf
        back = float(s[len(pre):len(s) - len(suf) if suf else None].replace("−", "-").replace(",", "."))
        assert abs(back - round(scale * val, nd)) < 1e-9, (s, val)
        return ax.text(x, y, s, **kw)

    def numi(ax, x, y, val, pre="", suf="", **kw):
        s = pre + vi(val) + suf
        assert int(s[len(pre):len(s) - len(suf) if suf else None].replace(".", "")) == round(val), (s, val)
        return ax.text(x, y, s, **kw)

    # ---------------- Hình 7.2: F1 theo token
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    order = list(["trace_cag", "rag_top5", "rag_top5_same_policy", "long_context_50", "long_context_same_policy", "hipporag", "hipporag_forced",
                                "recipe_own", "recipe_own_forced", "contriever", "contriever_forced", "none", "none_forced"])
    drawn = []
    OFF = {"trace_cag": (12, 4, "left"), "rag_top5": (8, -13, "left"), "rag_top5_same_policy": (-4, 28, "right"), "long_context_50": (10, -4, "left"),
           "long_context_same_policy": (-18, 36, "right"), "hipporag": (-10, -2, "right"), "hipporag_forced": (22, -26, "left"), "recipe_own": (8, -22, "left"),
           "recipe_own_forced": (12, 4, "left"), "contriever": (10, -14, "left"), "contriever_forced": (10, -4, "left"), "none": (8, -5, "left"), "none_forced": (10, -9, "left")}
    SHORT = {"none_forced": "Không truy hồi,\nép chốt", "rag_top5_same_policy": "RAG top-5,\ncùng chính sách", "long_context_same_policy": "RAG ngữ cảnh dài 50 đoạn,\ncùng chính sách đọc", "long_context_50": "RAG ngữ cảnh dài,\n50 đoạn",
             "hipporag": "HippoRAG 2\nchính thức", "hipporag_forced": "HippoRAG 2 chính thức,\nép chốt", "recipe_own": "Công thức HippoRAG 2\n(nhóm)", "recipe_own_forced": "Công thức HippoRAG 2\n(nhóm), ép chốt"}
    SHIFT = {"long_context_same_policy": -7, "hipporag_forced": 7}  # hai điểm ở ≈6.100 token chồng nhau: chỉ dịch hiển thị ±7 pt, dữ liệu giữ nguyên
    trf = lambda k: ax.transData + matplotlib.transforms.ScaledTranslation(SHIFT.get(k, 0) / 72, 0, fig.dpi_scale_trans)
    for k in order:
        a = A[k]
        c = ax.errorbar(a["tokens"], 100 * a["f1"], yerr=[[100 * (a["f1"] - a["f1_lo"])], [100 * (a["f1_hi"] - a["f1"])]], fmt=MK[a["policy"]], color=FAM[k], ecolor=FAM[k],
                        mfc=FAM[k] if k == "trace_cag" or a["policy"] != "goc" else "white", mew=1.5, ms=15 if k == "trace_cag" else 8, capsize=2.5, lw=1.2, zorder=5 if k == "trace_cag" else 3, transform=trf(k))
        drawn.append(c.lines[0].get_data())
        dx, dy, ha = OFF[k]
        short = "TRACE-CAG" if k == "trace_cag" else SHORT.get(k, LABELS_VI[k])
        ax.annotate(short, (a["tokens"], 100 * a["f1"]), xycoords=trf(k), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=8.8, color=FAM[k], fontweight="bold" if k == "trace_cag" else "normal",
                    arrowprops=dict(arrowstyle="-", color=FAM[k], lw=0.7, shrinkA=0, shrinkB=5) if k in SHIFT else None)
    assert close([d[0][0] for d in drawn], [K["arms_n500"][k]["tokens"] for k in order]) and close([d[1][0] for d in drawn], [100 * K["arms_n500"][k]["f1"] for k in order])
    pts = sorted(((A[k]["tokens"], 100 * A[k]["f1"], k) for k in order))
    front, best = [], -1
    for t, f, k in pts:
        if f > best:
            front.append((t, f)); best = f
    ax.step([p[0] for p in front], [p[1] for p in front], where="post", color="#444", lw=1.1, ls=(0, (4, 3)), zorder=1)
    ax.plot([front[-1][0], 7600], [front[-1][1]] * 2, color="#444", lw=1.1, ls=(0, (4, 3)), zorder=1)
    h = A["hipporag_forced"]
    ax.annotate("", xy=(h["tokens"], 100 * h["f1"] - 4.2), xytext=(h["tokens"], 100 * h["f1"] - 13), xycoords=trf("hipporag_forced"), textcoords=trf("hipporag_forced"), arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.1))
    num(ax, h["tokens"], 100 * h["f1"] - 14, h["index_tokens"] / 1e6, 1, "HippoRAG 2: +", " triệu token\ndựng chỉ mục", ha="center", va="top", fontsize=9, color=NAVY, fontstyle="italic", transform=trf("hipporag_forced"))
    ax.set_xlim(0, 7600); ax.set_ylim(0, 62)
    ax.set_xlabel("Số token trung bình mỗi câu (mọi lần gọi mô hình)"); ax.set_ylabel("F1 (%), khoảng tin cậy 95%")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: vi(v)))
    ax.legend(handles=[Line2D([], [], marker="o", color="#555", mfc="white", mew=1.4, ls="", label="công thức đọc gốc"), Line2D([], [], marker="s", color="#555", ls="", label="ép chốt đáp án"),
                       Line2D([], [], marker="^", color="#555", ls="", label="cùng chính sách đọc"), Line2D([], [], marker="*", color=RED, ms=13, ls="", label="TRACE-CAG"),
                       Line2D([], [], color="#444", ls=(0, (4, 3)), label="biên Pareto")], loc="lower right", frameon=False, fontsize=9, ncol=1)
    fig.text(0.01, -0.06, f"500 câu mỗi nhánh, mẫu lồng nhau seed 42. Token tính mọi lần gọi (gồm IRCoT); chưa tính chi phí dựng chỉ mục một lần.\nHai điểm gần 6.100 token (HippoRAG 2 ép chốt, RAG ngữ cảnh dài cùng chính sách) được tách ngang 14 pt trên hình để không chồng nhau; số liệu giữ nguyên.", fontsize=9, color="#444")
    save(fig, "fig7_2_f1_token")

    # ---------------- Hình 7.3: forest ΔF1
    rows = [("grp", "Đối chứng đọc theo chính sách gốc"), ("row", "RAG top-5", P["rag_top5"]["f1"], P["rag_top5"]["n"]),
            ("row", "RAG ngữ cảnh dài, 50 đoạn", P["long_context_50"]["f1"], P["long_context_50"]["n"]), ("row", "HippoRAG 2 chính thức", P["hipporag"]["f1"], P["hipporag"]["n"]),
            ("row", "Công thức HippoRAG 2, truy hồi của nhóm", P["recipe_own"]["f1"], P["recipe_own"]["n"]),
            ("grp", "Đối chứng ép chốt đáp án"), ("row", "Contriever, ép chốt", P["contriever_forced"]["f1"], P["contriever_forced"]["n"]),
            ("row", "Công thức HippoRAG 2, ép chốt", P["recipe_own_forced"]["f1"], P["recipe_own_forced"]["n"]),
            ("row", "HippoRAG 2 chính thức, ép chốt", P["hipporag_forced"]["f1"], P["hipporag_forced"]["n"]),
            ("grp", "Cùng chính sách đọc"), ("row", "RAG top-5, cùng chính sách", P["rag_top5_same_policy"]["f1"], P["rag_top5_same_policy"]["n"]),
            ("row", "RAG ngữ cảnh dài, cùng chính sách", P["long_context_same_policy"]["f1"], P["long_context_same_policy"]["n"]),
            ("row", "RAG top-5, cùng chính sách, nửa còn lại", J["replication"]["other_half_500"]["f1"], J["replication"]["other_half_500"]["n"]),
            ("row", "RAG top-5, cùng chính sách, gộp 1.000 câu", J["replication"]["pooled_1000"]["f1"], J["replication"]["pooled_1000"]["n"])]
    fig, ax = plt.subplots(figsize=(8.4, 5.6))
    y, ticks, drawn = 0, [], []
    for r in rows:
        if r[0] == "grp":
            ax.text(-0.012, y, r[1], fontsize=10, fontweight="bold", va="center", ha="right", transform=ax.get_yaxis_transform()); y += 1; continue
        _, lab, d, n = r
        sig = d["lo"] > 0 or d["hi"] < 0
        c = ax.errorbar(100 * d["delta"], y, xerr=[[100 * (d["delta"] - d["lo"])], [100 * (d["hi"] - d["delta"])]], fmt="o", color=RED if sig else NAVY, ecolor=RED if sig else NAVY,
                        mfc=RED if sig else "white", mew=1.6, ms=6.5, capsize=3, lw=1.4)
        drawn.append((c.lines[0].get_xdata()[0], c.lines[2][0].get_segments()[0][0][0], c.lines[2][0].get_segments()[0][1][0]))
        ax.text(1.02, y, f"{vn(100 * d['delta'], 1, plus=True)}  [{vn(100 * d['lo'], 1, plus=True)}; {vn(100 * d['hi'], 1, plus=True)}]  n = {n}", va="center", fontsize=9, transform=ax.get_yaxis_transform())
        ticks.append((y, lab)); y += 1
    exp = [(100 * d["delta"], 100 * d["lo"], 100 * d["hi"]) for d in [K["paired"][k]["f1"] for k in ("rag_top5", "long_context_50", "hipporag", "recipe_own", "contriever_forced", "recipe_own_forced", "hipporag_forced", "rag_top5_same_policy", "long_context_same_policy")]
           ] + [(100 * K["replication"][k]["f1"]["delta"], 100 * K["replication"][k]["f1"]["lo"], 100 * K["replication"][k]["f1"]["hi"]) for k in ("other_half_500", "pooled_1000")]
    assert close(drawn, exp)
    ax.axvline(0, color="#222", lw=1.2)
    ax.axvline(-2, color=RED, lw=1.1, ls=(0, (4, 3)))
    ax.text(-2.3, -1.0, "biên không-kém-hơn δ = 2 (hậu kiểm)", color=RED, fontsize=8.8, ha="left", va="center", bbox=dict(fc="white", ec="none", pad=1.5), zorder=6)
    ax.set_yticks([t[0] for t in ticks]); ax.set_yticklabels([t[1] for t in ticks], fontsize=9.5)
    ax.set_xlim(-6, 37); ax.set_ylim(y - 0.4, -1.5); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Hiệu F1, TRACE-CAG trừ đối chứng (điểm %), khoảng tin cậy 95%")
    ax.legend(handles=[Line2D([], [], marker="o", color=RED, mfc=RED, ls="", label="khoảng tin cậy loại 0"), Line2D([], [], marker="o", color=NAVY, mfc="white", mew=1.6, ls="", label="khoảng tin cậy chứa 0")],
              loc="upper center", frameon=False, fontsize=9, bbox_to_anchor=(0.4, -0.12), ncol=2)
    fig.text(0.01, -0.07, "Hiệu dương nghĩa là TRACE-CAG cao hơn. n là số cặp câu hỏi hai vế cùng được trả lời; nửa còn lại và gộp 1.000 câu là phép nhân rộng của RAG top-5 cùng chính sách.", fontsize=8.8, color="#444")
    save(fig, "fig7_3_forest")

    # ---------------- Hình 7.6: chi phí mỗi câu đúng và thời gian nhà cung cấp
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.6, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
    ka = ["trace_cag", "rag_top5", "rag_top5_same_policy", "long_context_same_policy", "recipe_own_forced", "hipporag", "hipporag_forced"]
    for i, k in enumerate(ka):
        a = A[k]
        ax.barh(i, a["tokens_per_correct"], color=FAM[k], height=0.58, alpha=0.9)
        end = a["tokens_per_correct"]
        if k == "hipporag_forced":
            ax.barh(i, a["tokens_per_correct_index_amortised_1000"] - a["tokens_per_correct"], left=a["tokens_per_correct"], color="white", edgecolor=NAVY, hatch="///", height=0.58, lw=1.0)
            end = a["tokens_per_correct_index_amortised_1000"]
            ax.text(end + 700, i, f"{vi(a['tokens_per_correct'])} + {vi(end - a['tokens_per_correct'])} = {vi(end)}", ha="left", va="center", fontsize=9.5)
            assert vi(a["tokens_per_correct"]) and abs((end - a["tokens_per_correct"]) - a["index_per_question_1000"] / a["em"]) < 1e-6
        else:
            numi(ax, end + 700, i, end, ha="left", va="center", fontsize=9.5)
    ax.set_yticks(range(len(ka))); ax.set_yticklabels([LABELS_VI[k].replace("Công thức HippoRAG 2, truy hồi của nhóm", "Công thức HippoRAG 2 (nhóm)") for k in ka], fontsize=9.5)
    ax.invert_yaxis(); ax.grid(axis="y", visible=False); ax.set_xlim(0, 90000)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: vi(v)))
    ax.set_xlabel("Token mỗi câu trả lời đúng (token mỗi câu chia EM)")
    ax.legend(handles=[Patch(fc="white", ec=NAVY, hatch="///", label=f"chỉ mục {vn(A['hipporag_forced']['index_tokens'] / 1e6, 1)} triệu token chia cho 1.000 câu")], loc="upper right", frameon=False, fontsize=9)
    ax.set_title("(a) Chi phí mỗi câu trả lời đúng, 500 câu", fontsize=10.5, loc="left")
    L = J["latency_n30"]["arms"]
    kb = ["rag_topk", "rag_topk_ircot_think_guess_cx", "cag_longcontext_think_guess", "ours_forced", "hipporag", "hipporag_forced"]
    NB = {"rag_topk": "RAG top-5 (gốc)", "rag_topk_ircot_think_guess_cx": "TRACE-CAG", "cag_longcontext_think_guess": "RAG ngữ cảnh dài,\ncùng chính sách", "ours_forced": "Công thức HippoRAG 2\n(nhóm), ép chốt", "hipporag": "HippoRAG 2 (gốc)", "hipporag_forced": "HippoRAG 2, ép chốt"}
    COL = {"rag_topk": BLUE, "rag_topk_ircot_think_guess_cx": RED, "cag_longcontext_think_guess": AMBER, "ours_forced": GREEN, "hipporag": NAVY, "hipporag_forced": NAVY}
    for i, k in enumerate(kb):
        bx.barh(i, L[k]["provider_p50"], color=COL[k], height=0.55, alpha=0.9)
        bx.plot([L[k]["provider_p95"]], [i], marker="D", color="#222", ms=5.5, ls="")
        bx.plot([L[k]["provider_p50"], L[k]["provider_p95"]], [i, i], color="#222", lw=1.1)
        bx.text(L[k]["provider_p95"] + 120, i, f"{vi(L[k]['provider_p50'])} / {vi(L[k]['provider_p95'])}", ha="left", va="center", fontsize=9)
    assert close([bx.patches[i].get_width() for i in range(len(kb))], [K["latency_n30"]["arms"][k]["provider_p50"] for k in kb])
    bx.set_yticks(range(len(kb))); bx.set_yticklabels([NB[k] for k in kb], fontsize=9.5); bx.invert_yaxis(); bx.grid(axis="y", visible=False); bx.set_xlim(0, 6200)
    bx.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: vi(v)))
    bx.set_xlabel("Thời gian lời gọi nhà cung cấp (ms)")
    bx.set_title("(b) Độ trễ, 30 câu chạy tuần tự", fontsize=10.5, loc="left")
    fig.text(0.01, -0.03, "(b) Thanh = p50, chấm đen = p95; số ghi p50 / p95. Thời gian nhà cung cấp không gồm thời gian chờ throttle. “Chậm hơn khoảng 5 lần” chỉ đúng so với RAG top-5 gốc; so với HippoRAG 2 ép chốt, TRACE-CAG nhanh hơn.", fontsize=8.8, color="#444")
    fig.tight_layout()
    save(fig, "fig7_6_cost_latency")

    # ---------------- Hình 7.7: bộ đệm lặp, (a) token, (b) p50, (c) CDF độ trễ từng câu
    C = J["cache_repeat"]
    fig = plt.figure(figsize=(11.6, 3.9)); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.55], wspace=0.32); axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for ax, (ttl, cold_k, warm_k) in zip(axs[:2], [("(a) Token mỗi câu", "cold_tokens_all200", "warm_tokens_all200"), ("(b) Độ trễ p50 (ms)", "cold_p50_ms", "warm_p50_ms")]):
        vals = [C[cold_k], C[warm_k]]
        bars = ax.bar([0, 1], vals, color=[GRAY, RED], width=0.55, alpha=0.9)
        assert close([b.get_height() for b in bars], [K["cache_repeat"][cold_k], K["cache_repeat"][warm_k]])
        for x, v in zip([0, 1], vals):
            numi(ax, x, v * 1.15, v, ha="center", va="bottom", fontsize=10.5, fontweight="bold")
        ax.set_yscale("log"); ax.set_ylim(1, vals[0] * 8); ax.set_xticks([0, 1]); ax.set_xticklabels(["lượt lạnh", "lượt ấm"]); ax.set_title(ttl, fontsize=10.5, loc="left"); ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: vi(v)))
    R = json.load(open("../../../reports/campaign/reports/final-system-cache-n200-v3.json"))
    cd, wm = {}, {}
    for o in R["observations"]:
        if o["mode"] == "rag_topk_ircot_think_guess_cx_cached" and not o.get("error"): (wm if o["is_warm"] else cd)[o["sample_id"]] = o["latency_ms"]
    ids = sorted(set(cd) & set(wm)); cs, ws = np.sort([cd[i] for i in ids]), np.sort([wm[i] for i in ids]); yy = np.arange(1, len(ids) + 1) / len(ids)
    assert len(ids) == C["answered_pairs"] and abs(np.median(cs) - C["cold_p50_ms"]) < 1 and abs(np.median(ws) - C["warm_p50_ms"]) < 1
    ax = axs[2]; ax.step(cs, yy, where="post", color=GRAY, lw=2.2, label="lượt lạnh"); ax.step(ws, yy, where="post", color=RED, lw=2.2, label="lượt ấm")
    for a_, c_ in ((cs, GRAY), (ws, RED)): ax.axvline(np.median(a_), color=c_, ls="--", lw=1)
    ax.set_xscale("log"); ax.set_ylim(0, 1.02); ax.set_xlabel("Độ trễ mỗi câu (ms, thang log)", fontsize=10); ax.set_ylabel("Tỷ lệ câu đã xong", fontsize=10); ax.set_title("(c) Phân phối độ trễ từng câu", fontsize=10.5, loc="left")
    ax.legend(frameon=False, loc="center", bbox_to_anchor=(0.5, 0.45), fontsize=10); ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: vi(v)))
    P95C, P95W = float(np.percentile(cs, 95)), float(np.percentile(ws, 95)); print("p95 lạnh/ấm:", P95C, P95W)
    fig.text(0.01, -0.06, f"Đáp án giống lượt lạnh ở {C['identical_answers']}/{C['answered_pairs']} câu; hỏi lặp 100% nên đây là cận trên của khoản tiết kiệm. (a), (b) theo thang log, 200 câu "
             f"({C['cold_errors']} câu lỗi ở lượt lạnh tính 0 token); (c) {len(ids)} câu có đáp án ở cả hai lượt, chạy tuần tự, nét đứt là p50.", fontsize=8.8, color="#444")
    assert C["identical_answers"] == K["cache_repeat"]["identical_answers"] == 197
    save(fig, "fig7_7_cache")

    # ---------------- Hình 7.8: trôi trạng thái
    DVL = [("l2_only", "Luôn dựng lại"), ("exact_cache", "Chỉ L0"), ("l0_l1_no_certificate", "L0 + L1,\nkhông chứng chỉ"), ("l0_l1_certificate", "L0 + L1,\ncó chứng chỉ"), ("tracecag_cached", "TRACE-CAG\nđầy đủ")]
    new = J["drift"]["v2"] if J["drift"]["v2"].get("status") == "ready" else None
    sem = J["reuse_offline"]["semantic_cache"]
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 5.6 if not new else 6.4), sharey=True)
    ylab = [lab for _, lab in DVL] + [f"Bộ đệm ngữ nghĩa\nτ = {vn(float(t), 2)}" for t in sem]
    drawn = []
    for ax, (ck, kk, nk, cik, col, ttl, sk) in zip(axs, [("unsafe", "unsafe_accepted", "unsafe_total", "unsafe_ci", RED, "Mẫu không an toàn bị chấp nhận", "unsafe_accepted"),
                                                          ("safe", "safe_served", "safe_total", "safe_ci", GREEN, "Mẫu an toàn được phục vụ", "safe_served")]):
        for i, (v, _) in enumerate(DVL):
            versions = [("cũ", J["drift"]["old"][v], 0.7)] + ([("mới", new[v], 1.0)] if new else [])
            for j, (tag, d, al) in enumerate(versions):
                yy = i + (-0.17 + 0.34 * j if new else 0)
                r = d[kk] / d[nk]; lo_, hi_ = d[cik]
                ax.barh(yy, 100 * r, color=col, alpha=al, height=0.3 if new else 0.58)
                ax.errorbar(100 * r, yy, xerr=[[max(0, 100 * (r - lo_))], [max(0, 100 * (hi_ - r))]], fmt="none", ecolor="#222", capsize=2.5, lw=1.2)
                ax.text(106, yy, f"{d[kk]}/{d[nk]}" + ("†" if (v == "tracecag_cached" and ck == "safe") else "") + (f" ({tag})" if new else ""), va="center", fontsize=9.5, fontweight="bold")
                drawn.append((ck, v, tag, 100 * r))
        for i, t in enumerate(sem, start=len(DVL)):
            d = sem[t][sk]; r = d["k"] / d["n"]
            ax.barh(i, 100 * r, color=col, alpha=0.45, height=0.58, hatch="///", edgecolor=col)
            ax.errorbar(100 * r, i, xerr=[[100 * (r - d["ci95"][0])], [100 * (d["ci95"][1] - r)]], fmt="none", ecolor="#222", capsize=2.5, lw=1.2)
            ax.text(106, i, f"{d['k']}/{d['n']}", va="center", fontsize=9.5, fontweight="bold")
            drawn.append((ck, t, "sem", 100 * r))
        ax.axhline(len(DVL) - 0.5, color="#888", lw=0.9, ls=":")
        ax.set_title(ttl, fontsize=10.5); ax.set_xlim(0, 150); ax.set_xticks([0, 25, 50, 75, 100]); ax.grid(axis="y", visible=False); ax.set_xlabel("Tỷ lệ (%), khoảng Wilson 95%")
    exp = [(ck, v, "cũ", 100 * K["drift"]["old"][v][kk] / K["drift"]["old"][v][nk]) for ck, kk, nk in (("unsafe", "unsafe_accepted", "unsafe_total"), ("safe", "safe_served", "safe_total")) for v, _ in DVL]
    got = [d for d in drawn if d[2] == "cũ"]
    assert sorted(g[:3] for g in got) == sorted(e[:3] for e in exp) and close([g[3] for g in sorted(got)], [e[3] for e in sorted(exp)])
    for ck, kk in (("unsafe", "unsafe_accepted"), ("safe", "safe_served")):
        for t in sem:
            assert any(d[:3] == (ck, t, "sem") and abs(d[3] - 100 * K["reuse_offline"]["semantic_cache"][t][kk]["k"] / K["reuse_offline"]["semantic_cache"][t][kk]["n"]) < 1e-9 for d in drawn)
    axs[0].set_yticks(range(len(ylab))); axs[0].set_yticklabels(ylab, fontsize=9.5); axs[0].invert_yaxis()
    if new:
        axs[0].legend(handles=[Patch(fc=RED, alpha=0.7, label="trước khi sửa mã"), Patch(fc=RED, label="sau khi sửa mã (-v2)")], loc="upper center", bbox_to_anchor=(1.1, -0.08), ncol=2, frameon=False, fontsize=9)
    fig.text(0.01, -0.03 if not new else -0.1, "† 60/60 khi có ô vá (giao thức đo): ô vá do bộ đo khai báo, không phải suy ra khi chạy thật. Hàng gạch chéo: bộ đệm ngữ nghĩa mô phỏng offline trên cùng 62 + 60 mẫu.\n"
             "Bộ thăm dò do nhóm tự dựng, nhãn chưa duyệt độc lập." + ("" if new else " Số sau khi sửa mã (-v2): chưa có."), fontsize=8.8, color="#444")
    fig.tight_layout(); save(fig, "fig7_8_drift")

    # ---------------- Hình 7.10: gia sư và cá nhân hóa
    TU = J["kg_tutor"]; PE = J["kg_pers"]
    fig = plt.figure(figsize=(8.6, 7.4)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], width_ratios=[1.1, 1], hspace=0.5, wspace=0.62)
    ax = fig.add_subplot(gs[0, :])
    chain = [("off->on", "Bật đồ thị tri thức (tắt → bật)"), ("on->dense", "Bỏ mở rộng best-first (bật → dày)"), ("on->overlay", "Thêm lớp phủ người học (bật → lớp phủ)"), ("overlay->traversal", "Duyệt theo mức nắm vững (lớp phủ → duyệt)")]
    drawn = []
    for i, (k, lab) in enumerate(chain):
        d = TU["adjacent"][k]["correction_hit"]
        c = ax.errorbar(100 * d["delta"], i, xerr=[[100 * (d["delta"] - d["lo"])], [100 * (d["hi"] - d["delta"])]], fmt="o", color=NAVY, ecolor=NAVY, mfc="white", mew=1.6, ms=7, capsize=3.5, lw=1.4)
        drawn.append((c.lines[0].get_xdata()[0], c.lines[2][0].get_segments()[0][0][0], c.lines[2][0].get_segments()[0][1][0]))
        assert d["lo"] < 0 < d["hi"]
        ax.text(1.02, i, f"{vn(100 * d['delta'], 1, plus=True)}  [{vn(100 * d['lo'], 1, plus=True)}; {vn(100 * d['hi'], 1, plus=True)}]", va="center", fontsize=9.5, transform=ax.get_yaxis_transform())
    assert close(drawn, [tuple(100 * K["kg_tutor"]["adjacent"][k]["correction_hit"][m] for m in ("delta", "lo", "hi")) for k, _ in chain])
    ax.axvline(0, color="#222", lw=1.2); ax.set_yticks(range(len(chain))); ax.set_yticklabels([c[1] for c in chain], fontsize=9.5); ax.invert_yaxis()
    ax.set_xlim(-6, 6); ax.grid(axis="y", visible=False); ax.set_xlabel("Hiệu tỷ lệ sửa đúng (điểm %), khoảng tin cậy 95%, 500 câu")
    ax.set_title("(a) Chuỗi gia sư: mọi khoảng tin cậy chứa 0", fontsize=10.5, loc="left")
    bx = fig.add_subplot(gs[1, 0])
    arms = [("weak", "Yếu ở khái niệm\ncủa lỗi", RED), ("placebo", "Giả dược\n(gợi ý chỗ khác)", GRAY), ("strong", "Vững ở khái niệm\ncủa lỗi", GREEN)]
    drawn = []
    for i, (k, lab, col) in enumerate(arms):
        d = PE["arms"][k]["correction_hit"]
        bx.bar(i, 100 * d["mean"], color=col, width=0.55, alpha=0.9)
        bx.errorbar(i, 100 * d["mean"], yerr=[[100 * (d["mean"] - d["ci_low"])], [100 * (d["ci_high"] - d["mean"])]], fmt="none", ecolor="#222", capsize=3.5, lw=1.3)
        num(bx, i + 0.32, 100 * d["mean"], d["mean"], 1, ha="left", va="center", fontsize=10, scale=100)
        drawn.append(100 * d["mean"])
    assert close(drawn, [100 * K["kg_pers"]["arms"][k]["correction_hit"]["mean"] for k, _, _ in arms])
    bx.set_xticks(range(3)); bx.set_xticklabels([a[1] for a in arms], fontsize=9); bx.set_ylim(40, 62); bx.set_ylabel("Tỷ lệ sửa đúng (%)"); bx.grid(axis="x", visible=False)
    bx.set_title("(b) 221 lượt của người học giả lập", fontsize=10.5, loc="left")
    cx = fig.add_subplot(gs[1, 1])
    rr = [("Toàn bộ 221 câu", PE["primary_correction_hit"]), (f"{PE['primary_unseen_correction_hit']['n']} câu chưa xem", PE["primary_unseen_correction_hit"])]
    drawn = []
    for i, (lab, d) in enumerate(rr):
        c = cx.errorbar(100 * d["mean_delta"], i, xerr=[[100 * (d["mean_delta"] - d["ci_low"])], [100 * (d["ci_high"] - d["mean_delta"])]], fmt="o", color=RED, ecolor=RED, mfc=RED, ms=7, capsize=3.5, lw=1.4)
        drawn.append((c.lines[0].get_xdata()[0], c.lines[2][0].get_segments()[0][0][0], c.lines[2][0].get_segments()[0][1][0]))
        cx.text(4.5, i - 0.3, f"{vn(100 * d['mean_delta'], 1, plus=True)}  [{vn(100 * d['ci_low'], 1, plus=True)}; {vn(100 * d['ci_high'], 1, plus=True)}]", ha="center", fontsize=9, va="bottom")
    assert close(drawn, [tuple(100 * K["kg_pers"][k][m] for m in ("mean_delta", "ci_low", "ci_high")) for k in ("primary_correction_hit", "primary_unseen_correction_hit")])
    cx.axvline(0, color="#222", lw=1.2); cx.set_yticks(range(2)); cx.set_yticklabels([r[0] for r in rr], fontsize=9.5); cx.set_ylim(1.6, -0.5); cx.set_xlim(-4, 12); cx.grid(axis="y", visible=False)
    cx.set_xlabel("Yếu trừ vững (điểm %)"); cx.set_title("(c) Hiệu yếu − vững", fontsize=10.5, loc="left")
    fig.text(0.01, 0.005, f"Người học giả lập; giả dược hỏi cùng gợi ý nhưng sai khái niệm. Độ dài phản hồi yếu dài hơn vững {vn(PE['length_words_weak_minus_strong']['delta'], 1)} từ; "
             f"trên {PE['length_matched_abs_le_10']['pairs']} cặp chênh ≤ 10 từ, hiệu là {vn(100 * PE['length_matched_abs_le_10']['delta'], 1, plus=True)} điểm.\n"
             f"Cả chuỗi gia sư ở (a) tốn gấp {vn(TU['tokens_ratio_traversal_vs_off'], 2)} token so với tắt đồ thị.", fontsize=8.6, color="#444")
    save(fig, "fig7_10_kg_pers")

    # ---------------- Hình 5.5: chi phí theo tỷ lệ trúng và theo epoch
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 4.4), gridspec_kw={"width_ratios": [1, 1.05]})
    c0, w0 = C["cold_tokens_all200"], C["warm_tokens_all200"]
    hh = np.linspace(0, 1, 101)
    ax.plot(hh, (1 - hh) * c0 + hh * w0, color=RED, lw=2.2, label=f"TRACE-CAG (lượt đầu {vi(c0)}, trúng bộ đệm {vi(w0)})")
    for key, col, lab, hk in (("rag_top5", BLUE, "RAG top-5", "breakeven_h_vs_rag_top5"), ("rag_top5_same_policy", NAVY, "RAG top-5, cùng chính sách đọc", "breakeven_h_vs_rag_top5_same_policy")):
        t = A[key]["tokens"]
        ax.axhline(t, color=col, lw=1.6, ls=(0, (5, 3)), label=f"{lab} ({vi(t)})")
        hs = C[hk]
        assert abs(hs - (c0 - t) / (c0 - w0)) < 1e-12
        ax.plot([hs], [t], marker="o", color=col, mfc="white", mew=1.8, ms=8, zorder=5)
        ax.plot([hs, hs], [0, t], color=col, lw=0.9, ls=":")
        num(ax, hs, 70, hs, 2, "h* = ", "", ha="center", fontsize=9.5, color=col, bbox=dict(fc="white", ec="none", pad=1.5))
    assert vi(c0) == "1.976" and vi(w0) == "39"
    ax.set_xlim(0, 1); ax.set_ylim(0, 2200); ax.set_xlabel("Tỷ lệ trúng bộ đệm h (lặp lại hỏi y hệt)"); ax.set_ylabel("Token trung bình mỗi yêu cầu")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: vi(v))); ax.legend(loc="upper right", frameon=False, fontsize=8.8)
    ax.set_title("(a) Hòa vốn về token theo tỷ lệ trúng", fontsize=10.5, loc="left")
    G = J["reuse_offline_epoch"]["grid"]; BETAS = sorted({g["beta_per_ttl"] for g in G}); LAMS = sorted({g["lambda_per_ttl"] for g in G})
    LC = {2: "#2a6ebb", 10: "#2e7d32", 30: "#c62828"}; drawn = []
    for lam in LAMS:
        for scope, ls, mk in (("per_user", "-", "o"), ("shared", (0, (4, 2)), "s")):
            ys = [next(g["h"] for g in G if g["universe"] == 10000 and g["scope"] == scope and g["lambda_per_ttl"] == lam and g["beta_per_ttl"] == b) for b in BETAS]
            bx.plot(range(len(BETAS)), ys, color=LC[lam], ls=ls, marker=mk, ms=6, mfc=LC[lam] if scope == "per_user" else "white", mew=1.4, lw=1.6)
            drawn.append((scope, lam, ys))
    for scope, lam, ys in drawn:
        assert close(ys, [next(g["h"] for g in K["reuse_offline_epoch"]["grid"] if g["universe"] == 10000 and g["scope"] == scope and g["lambda_per_ttl"] == lam and g["beta_per_ttl"] == b) for b in BETAS])
    bx.set_xticks(range(len(BETAS))); bx.set_xticklabels([vn(b, 1) if b % 1 else vn(b, 0) for b in BETAS]); bx.set_xlabel("β: số lần epoch tăng mỗi 30 phút của mỗi người học"); bx.set_ylabel("Tỷ lệ trúng h")
    bx.set_ylim(0, None)
    bx.legend(handles=[Line2D([], [], color=LC[l], lw=2, label=f"λ = {l} câu / 30 phút") for l in LAMS] + [Line2D([], [], color="#444", marker="o", mfc="#444", ls="-", label="theo người dùng"),
              Line2D([], [], color="#444", marker="s", mfc="white", ls=(0, (4, 2)), label="dùng chung")], loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False, fontsize=8.8)
    bx.set_title("(b) Tỷ lệ trúng khi epoch tăng (10.000 câu hỏi khác nhau)", fontsize=10.5, loc="left")
    fig.text(0.01, -0.12, f"Mô phỏng Zipf s = 1, {J['reuse_offline_epoch']['assumptions']['learners']} người học, chỉ tầng L0, TTL 30 phút.  Đường nét đứt ở (a) là RAG top-5 không có bộ đệm.", fontsize=8.8, color="#444")
    fig.tight_layout(); save(fig, "fig5_5_cost_epoch")
    print("v7 ok:", sorted(p.name for p in OUT.glob("*.png")))


# ======================================================================= slides: cỡ chữ ≥ 14 pt ở kích thước đặt trên trang chiếu (20 x 11,25 in)
def build_slides():
    J = json.load(open("v7_numbers.json"))
    K = json.load(open("v7_numbers.json"))
    A = J["arms_n500"]
    plt.rcParams.update({"font.family": "Arial", "font.size": 14, "axes.labelsize": 14, "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14,
                         "axes.titlesize": 14, "axes.grid": True, "grid.color": "#e3e7ee"})
    fs = 14
    num_ = lambda val, nd=1, pre="", suf="", scale=1.0: pre + vn(scale * val, nd) + suf
    EMU = 914400

    def sv(fig, name):  # kích thước đúng bằng khung trên trang chiếu: không cắt biên, để cỡ chữ không bị co
        fig.savefig(OUT / f"{name}.png", facecolor="white")
        plt.close(fig)

    # ---------------- Hình 7.2 (trang 17): khung 9,7 x 5,15 triệu EMU
    fig, ax = plt.subplots(figsize=(9.7e6 / EMU, 5.15e6 / EMU), layout="constrained")
    order = ["trace_cag", "rag_top5", "rag_top5_same_policy", "long_context_50", "long_context_same_policy", "hipporag", "hipporag_forced", "recipe_own", "recipe_own_forced",
             "contriever", "contriever_forced", "none", "none_forced"]
    SHIFT = {"long_context_same_policy": -6, "hipporag_forced": 6}
    trf = lambda k: ax.transData + matplotlib.transforms.ScaledTranslation(SHIFT.get(k, 0) / 72, 0, fig.dpi_scale_trans)
    LAB = {"trace_cag": ("TRACE-CAG", (14, 6, "left")), "rag_top5_same_policy": ("RAG top-5,\ncùng chính sách", (-14, 14, "right")),
           "long_context_same_policy": ("RAG ngữ cảnh dài,\ncùng chính sách", (-20, 34, "right")), "hipporag_forced": ("HippoRAG 2,\nép chốt", (22, -24, "left")),
           "rag_top5": ("RAG top-5 (gốc)", (10, -22, "left"))}
    drawn = []
    for k in order:
        a = A[k]
        key = k in LAB
        c = ax.errorbar(a["tokens"], 100 * a["f1"], yerr=[[100 * (a["f1"] - a["f1_lo"])], [100 * (a["f1_hi"] - a["f1"])]], fmt=MK[a["policy"]], color=FAM[k], ecolor=FAM[k],
                        mfc=FAM[k] if k == "trace_cag" or a["policy"] != "goc" else "white", mew=1.8, ms=22 if k == "trace_cag" else 11, capsize=3, lw=1.6, alpha=1 if key else 0.8,
                        zorder=5 if k == "trace_cag" else 3, transform=trf(k))
        drawn.append(c.lines[0].get_data())
        if key:
            t, (dx, dy, ha) = LAB[k]
            ax.annotate(t, (a["tokens"], 100 * a["f1"]), xycoords=trf(k), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=fs, color=FAM[k] if k != "hipporag_forced" else NAVY,
                        fontweight="bold" if k == "trace_cag" else "normal", arrowprops=dict(arrowstyle="-", color=FAM[k], lw=0.9, shrinkA=0, shrinkB=6) if k in SHIFT else None)
    assert close([d[0][0] for d in drawn], [K["arms_n500"][k]["tokens"] for k in order]) and close([d[1][0] for d in drawn], [100 * K["arms_n500"][k]["f1"] for k in order])
    pts = sorted(((A[k]["tokens"], 100 * A[k]["f1"]) for k in order)); front, best = [], -1
    for t, f in pts:
        if f > best:
            front.append((t, f)); best = f
    ax.step([p[0] for p in front], [p[1] for p in front], where="post", color="#444", lw=1.3, ls=(0, (4, 3)), zorder=1)
    ax.plot([front[-1][0], 7600], [front[-1][1]] * 2, color="#444", lw=1.3, ls=(0, (4, 3)), zorder=1)
    ax.set_xlim(0, 7600); ax.set_ylim(0, 62)
    ax.set_xlabel("Token mỗi câu (mọi lần gọi mô hình)"); ax.set_ylabel("F1 (%), KTC 95%")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: vi(v)))
    fam = [("trace_cag", "TRACE-CAG"), ("rag_top5", "RAG top-5"), ("long_context_50", "RAG ngữ cảnh dài"), ("hipporag", "HippoRAG 2 chính thức"), ("recipe_own", "Công thức HippoRAG 2 (nhóm)"),
           ("contriever", "Contriever"), ("none", "Không truy hồi")]
    h1 = [Line2D([], [], marker="o", color=FAM[k], ls="", ms=9, label=l) for k, l in fam[1:]]
    h2 = [Line2D([], [], marker="o", color="#555", mfc="white", mew=1.6, ls="", ms=9, label="đọc gốc"), Line2D([], [], marker="s", color="#555", ls="", ms=9, label="ép chốt"),
          Line2D([], [], marker="^", color="#555", ls="", ms=9, label="cùng chính sách"), Line2D([], [], color="#444", ls=(0, (4, 3)), label="biên Pareto")]
    l1 = ax.legend(handles=h1, loc="lower right", frameon=True, framealpha=0.92, edgecolor="#ccd", fontsize=13, handletextpad=0.3, borderpad=0.4, labelspacing=0.25, bbox_to_anchor=(1.0, 0.0))
    ax.add_artist(l1)
    ax.legend(handles=h2, loc="lower right", frameon=True, framealpha=0.92, edgecolor="#ccd", fontsize=13, handletextpad=0.3, borderpad=0.4, labelspacing=0.25, bbox_to_anchor=(0.59, 0.0))
    sv(fig, "fig7_2_f1_token")

    # ---------------- Hình 7.7 (trang 20, trái): khung 8,8 x 4,5
    C = J["cache_repeat"]
    fig, axs = plt.subplots(1, 2, figsize=(8.8e6 / EMU, 4.5e6 / EMU), layout="constrained")
    for ax, (ttl, ck, wk) in zip(axs, [("Token mỗi câu", "cold_tokens_all200", "warm_tokens_all200"), ("Độ trễ p50 (ms)", "cold_p50_ms", "warm_p50_ms")]):
        vals = [C[ck], C[wk]]
        bars = ax.bar([0, 1], vals, color=[GRAY, RED], width=0.55, alpha=0.92)
        assert close([b.get_height() for b in bars], [K["cache_repeat"][ck], K["cache_repeat"][wk]])
        for x, v in zip([0, 1], vals):
            assert int(vi(v).replace(".", "")) == round(v)
            ax.text(x, v * 1.2, vi(v), ha="center", va="bottom", fontsize=16, fontweight="bold")
        ax.set_yscale("log"); ax.set_ylim(1, vals[0] * 12); ax.set_xticks([0, 1]); ax.set_xticklabels(["lượt lạnh", "lượt ấm"]); ax.set_title(ttl, fontsize=15, fontweight="bold"); ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: vi(v)))
    assert C["identical_answers"] == K["cache_repeat"]["identical_answers"] == 197
    sv(fig, "fig7_7_cache")

    # ---------------- Hình 5.5b (trang 20, phải): khung 7,29 x 6,0; theo người dùng, U = 1.000 và 10.000
    G = J["reuse_offline_epoch"]["grid"]; BETAS = sorted({g["beta_per_ttl"] for g in G}); LAMS = sorted({g["lambda_per_ttl"] for g in G}); LC = {2: "#2a6ebb", 10: "#2e7d32", 30: "#c62828"}
    fig, bx = plt.subplots(figsize=(7.29e6 / EMU, 6.0e6 / EMU), layout="constrained")
    allh = []
    for lam in LAMS:
        for U, ls, mk in ((10000, "-", "o"), (1000, (0, (3, 2)), "s")):
            ys = [next(g["h"] for g in G if g["universe"] == U and g["scope"] == "per_user" and g["lambda_per_ttl"] == lam and g["beta_per_ttl"] == b) for b in BETAS]
            assert close(ys, [next(g["h"] for g in K["reuse_offline_epoch"]["grid"] if g["universe"] == U and g["scope"] == "per_user" and g["lambda_per_ttl"] == lam and g["beta_per_ttl"] == b) for b in BETAS])
            allh += [(b, y) for b, y in zip(BETAS, ys)]
            bx.plot(range(len(BETAS)), ys, color=LC[lam], ls=ls, marker=mk, ms=8, mfc=LC[lam] if U == 10000 else "white", mew=1.6, lw=2.0)
    lo0, hi0 = min(y for b, y in allh if b == 0), max(y for b, y in allh if b == 0); lo10, hi10 = min(y for b, y in allh if b == 10), max(y for b, y in allh if b == 10)
    t0, t10 = f"{vn(lo0, 2)}–{vn(hi0, 2)}", f"{vn(lo10, 3)}–{vn(hi10, 3)}"
    assert (t0, t10) == ("0,03–0,28", "0,004–0,072"), (t0, t10)
    bx.text(-0.1, 0.335, f"h = {t0} khi β = 0\nh = {t10} khi β = 10", fontsize=fs, fontweight="bold", va="top", ha="left", linespacing=1.25)
    bx.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: vn(v, 2)))
    bx.set_xticks(range(len(BETAS))); bx.set_xticklabels([vn(b, 1) if b % 1 else vn(b, 0) for b in BETAS]); bx.set_xlabel("β: lần tăng epoch / 30 phút / người học"); bx.set_ylabel("Tỷ lệ trúng h")
    bx.set_ylim(0, 0.345); bx.set_xlim(-0.2, 3.2)
    bx.legend(handles=[Line2D([], [], color=LC[l], lw=2.4, label=f"λ = {l} câu / 30 phút") for l in LAMS] + [Line2D([], [], color="#444", marker="o", mfc="#444", ls="-", ms=8, label="U = 10.000 câu khác nhau"),
              Line2D([], [], color="#444", marker="s", mfc="white", mew=1.6, ls=(0, (3, 2)), ms=8, label="U = 1.000")], loc="upper right", frameon=True, framealpha=0.92, edgecolor="#ccd", fontsize=13, bbox_to_anchor=(1.0, 0.84))
    sv(fig, "fig5_5_cost_epoch")

    # ---------------- Hình 7.8 (trang 19): khung 7,95 x 6,3; chỉ vẽ bản sau sửa mã (-v2), ghi số trước sửa khi khác
    DVL = [("l2_only", "Luôn dựng lại"), ("exact_cache", "Chỉ L0"), ("l0_l1_no_certificate", "L0 + L1,\nkhông chứng chỉ"), ("l0_l1_certificate", "L0 + L1,\ncó chứng chỉ"), ("tracecag_cached", "TRACE-CAG\nđầy đủ")]
    new, old = J["drift"]["v2"], J["drift"]["old"]; sem = J["reuse_offline"]["semantic_cache"]
    fig, axs = plt.subplots(1, 2, figsize=(7.95e6 / EMU, 6.3e6 / EMU), sharey=True, layout="constrained")
    ylab = [lab for _, lab in DVL] + [f"Ngữ nghĩa\nτ = {vn(float(t), 2)}" for t in sem]
    drawn = []
    for ax, (ck, kk, nk, cik, col, ttl) in zip(axs, [("unsafe", "unsafe_accepted", "unsafe_total", "unsafe_ci", RED, "Không an toàn\nbị chấp nhận"), ("safe", "safe_served", "safe_total", "safe_ci", GREEN, "An toàn\nđược phục vụ")]):
        for i, (v, _) in enumerate(DVL):
            d = new[v]; r = d[kk] / d[nk]; lo_, hi_ = d[cik]
            ax.barh(i, 100 * r, color=col, height=0.6)
            ax.errorbar(100 * r, i, xerr=[[max(0, 100 * (r - lo_))], [max(0, 100 * (hi_ - r))]], fmt="none", ecolor="#222", capsize=3, lw=1.4)
            o = old[v]; txt = f"{d[kk]}/{d[nk]}"
            if (o[kk], o[nk]) != (d[kk], d[nk]):
                txt += f"\n(trước sửa {o[kk]})"
            ax.text(104, i, txt, va="center", fontsize=fs, fontweight="bold", linespacing=1.15)
            drawn.append((ck, v, 100 * r))
        for i, t in enumerate(sem, start=len(DVL)):
            d = sem[t][kk]; r = d["k"] / d["n"]
            ax.barh(i, 100 * r, color=col, alpha=0.45, height=0.6, hatch="///", edgecolor=col)
            ax.errorbar(100 * r, i, xerr=[[100 * (r - d["ci95"][0])], [100 * (d["ci95"][1] - r)]], fmt="none", ecolor="#222", capsize=3, lw=1.4)
            ax.text(104, i, f"{d['k']}/{d['n']}", va="center", fontsize=fs, fontweight="bold")
            drawn.append((ck, t, 100 * r))
        ax.axhline(len(DVL) - 0.5, color="#888", lw=1.0, ls=":")
        ax.set_title(ttl, fontsize=fs, fontweight="bold"); ax.set_xlim(0, 215); ax.set_xticks([0, 50, 100]); ax.grid(axis="y", visible=False); ax.set_xlabel("%, Wilson 95%")
    for ck, kk, nk in (("unsafe", "unsafe_accepted", "unsafe_total"), ("safe", "safe_served", "safe_total")):
        for v, _ in DVL:
            assert any(d[:2] == (ck, v) and abs(d[2] - 100 * K["drift"]["v2"][v][kk] / K["drift"]["v2"][v][nk]) < 1e-9 for d in drawn)
    axs[0].set_yticks(range(len(ylab))); axs[0].set_yticklabels(ylab, fontsize=fs); axs[0].invert_yaxis()
    sv(fig, "fig7_8_drift")

    # ---------------- Hình 7.10 (trang 21): khung 8,0 x 5,4
    TU = J["kg_tutor"]; PE = J["kg_pers"]
    fig = plt.figure(figsize=(8.0e6 / EMU, 5.4e6 / EMU), layout="constrained"); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.08], width_ratios=[1.0, 1.0])
    ax = fig.add_subplot(gs[0, :])
    chain = [("off->on", "Tắt → bật đồ thị"), ("on->dense", "Bật → bỏ mở rộng"), ("on->overlay", "Bật → lớp phủ"), ("overlay->traversal", "Lớp phủ → duyệt")]
    drawn = []
    for i, (k, lab) in enumerate(chain):
        d = TU["adjacent"][k]["correction_hit"]
        c = ax.errorbar(100 * d["delta"], i, xerr=[[100 * (d["delta"] - d["lo"])], [100 * (d["hi"] - d["delta"])]], fmt="o", color=NAVY, ecolor=NAVY, mfc="white", mew=2, ms=9, capsize=4, lw=1.8)
        drawn.append((c.lines[0].get_xdata()[0], c.lines[2][0].get_segments()[0][0][0], c.lines[2][0].get_segments()[0][1][0]))
        assert d["lo"] < 0 < d["hi"]
        ax.text(1.02, i, f"{vn(100 * d['delta'], 1, plus=True)} [{vn(100 * d['lo'], 1, plus=True)}; {vn(100 * d['hi'], 1, plus=True)}]", va="center", fontsize=fs, transform=ax.get_yaxis_transform())
    assert close(drawn, [tuple(100 * K["kg_tutor"]["adjacent"][k]["correction_hit"][m_] for m_ in ("delta", "lo", "hi")) for k, _ in chain])
    ax.axvline(0, color="#222", lw=1.4); ax.set_yticks(range(len(chain))); ax.set_yticklabels([c[1] for c in chain]); ax.invert_yaxis(); ax.set_xlim(-6, 6); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Hiệu tỷ lệ sửa đúng (điểm %), 500 câu"); ax.set_title("(a) Chuỗi gia sư: mọi KTC chứa 0", fontsize=fs, fontweight="bold", loc="left")
    bx = fig.add_subplot(gs[1, 0])
    arms = [("weak", "Yếu", RED), ("placebo", "Giả dược", GRAY), ("strong", "Vững", GREEN)]
    drawn = []
    for i, (k, lab, col) in enumerate(arms):
        d = PE["arms"][k]["correction_hit"]
        bx.bar(i, 100 * d["mean"], color=col, width=0.6, alpha=0.92)
        bx.errorbar(i, 100 * d["mean"], yerr=[[100 * (d["mean"] - d["ci_low"])], [100 * (d["ci_high"] - d["mean"])]], fmt="none", ecolor="#222", capsize=4, lw=1.6)
        s_ = vn(100 * d["mean"], 1); assert abs(float(s_.replace(",", ".")) - round(100 * d["mean"], 1)) < 1e-9
        bx.text(i, 41, s_, ha="center", va="bottom", fontsize=fs, fontweight="bold", color="white")
        drawn.append(100 * d["mean"])
    assert close(drawn, [100 * K["kg_pers"]["arms"][k]["correction_hit"]["mean"] for k, _, _ in arms])
    bx.set_xticks(range(3)); bx.set_xticklabels([a[1] for a in arms]); bx.set_ylim(40, 66); bx.set_ylabel("Sửa đúng (%)"); bx.grid(axis="x", visible=False)
    bx.set_title("(b) 221 lượt", fontsize=fs, fontweight="bold", loc="left")
    cx = fig.add_subplot(gs[1, 1])
    rr = [("221 câu", PE["primary_correction_hit"]), (f"{PE['primary_unseen_correction_hit']['n']} chưa xem", PE["primary_unseen_correction_hit"])]
    drawn = []
    for i, (lab, d) in enumerate(rr):
        c = cx.errorbar(100 * d["mean_delta"], i, xerr=[[100 * (d["mean_delta"] - d["ci_low"])], [100 * (d["ci_high"] - d["mean_delta"])]], fmt="o", color=RED, ecolor=RED, mfc=RED, ms=9, capsize=4, lw=1.8)
        drawn.append((c.lines[0].get_xdata()[0], c.lines[2][0].get_segments()[0][0][0], c.lines[2][0].get_segments()[0][1][0]))
        cx.text(max(100 * d["ci_low"], 0.4), i - 0.28, f"{vn(100 * d['mean_delta'], 1, plus=True)}\n[{vn(100 * d['ci_low'], 1, plus=True)}; {vn(100 * d['ci_high'], 1, plus=True)}]", ha="left", fontsize=fs, va="bottom", linespacing=1.0)
    assert close(drawn, [tuple(100 * K["kg_pers"][k][m_] for m_ in ("mean_delta", "ci_low", "ci_high")) for k in ("primary_correction_hit", "primary_unseen_correction_hit")])
    cx.axvline(0, color="#222", lw=1.4); cx.set_yticks(range(2)); cx.set_yticklabels([r[0] for r in rr]); cx.set_ylim(1.5, -1.0); cx.set_xlim(-1.5, 13); cx.set_xticks([0, 5, 10]); cx.grid(axis="y", visible=False)
    cx.set_xlabel("Yếu − vững (điểm %)"); cx.set_title("(c) Hiệu yếu − vững", fontsize=fs, fontweight="bold", loc="left")
    sv(fig, "fig7_10_kg_pers")
    print("slides ok:", sorted(p.name for p in OUT.glob("*.png")))


if SLIDES:
    build_slides()
    sys.exit(0)


if V7:
    build_v7()
    sys.exit(0)

# ---- 1. forest: TRACE-CAG trừ từng đối chứng
sv, A = m["system_vs"], m["main_arms"]
rows = [
    ("grp", "Đối chứng đọc theo công thức gốc (được trả “unknown”)"),
    ("row", "RAG top-5", sv["rag_topk"], False),
    ("row", "CAG ngữ cảnh dài, 50 đoạn", sv["cag_longcontext"], False),
    ("row", "Công thức HippoRAG 2, bộ truy hồi của nhóm", {**sv["ours"]}, False),
    ("grp", "Đối chứng buộc phải trả lời"),
    ("row", "Contriever, ép chốt đáp án", sv["contriever_forced"], False),
    ("row", "Công thức HippoRAG 2, bộ truy hồi của nhóm, ép chốt", sv["ours_forced"], False),
    ("row", "HippoRAG 2 chính thức, ép chốt đáp án", sv["hipporag_forced"], False),
    ("row", "CAG ngữ cảnh dài, cùng chính sách đọc (179 câu)", m["fair_cag180_vs_system"], True),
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
fig.text(0.01, -0.12, "* 179 cặp (đo trên 180 câu đầu); n = 498 cặp ở các hàng còn lại. Hiệu dương nghĩa là TRACE-CAG cao hơn.", fontsize=9, color="#444")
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
ax.set_yticks(range(len(bars))); ax.set_yticklabels([b[0] for b in bars], fontsize=10)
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
pt(F, "^", BLUE, "CAG 50 đoạn, cùng chính sách đọc (180 câu)", True, 10)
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
fig.text(0.01, -0.03, "Bộ 32 câu (8 cụm × 4 cách diễn đạt), đo ngày 21/10/2026, trước khi sửa bộ đo. Mọi biến thể có F1 0,679.", fontsize=9, color="#444")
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

print("ok")
