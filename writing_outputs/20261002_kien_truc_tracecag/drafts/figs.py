import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / "figures"; OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 8.5, "figure.dpi": 200, "savefig.bbox": "tight"})
C = {"node": "#e8f0fe", "edge": "#1a73e8", "hit": "#e6f4ea", "hitl": "#188038",
     "miss": "#fce8e6", "missl": "#d93025", "warn": "#fef7e0", "warnl": "#e8710a",
     "gray": "#f1f3f4", "grayl": "#5f6368"}


def box(ax, x, y, w, h, text, fc, ec, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012",
                                facecolor=fc, edgecolor=ec, linewidth=1.3))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.45)


def arrow(ax, p, q, label="", color=None, style="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11,
                                 color=color or C["edge"], linewidth=1.2,
                                 linestyle=style, connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((p[0]+q[0])/2, (p[1]+q[1])/2 + 0.016, label, ha="center",
                fontsize=7.2, color=color or C["edge"], fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.9))


def fig_graph():
    fig, ax = plt.subplots(figsize=(8.6, 5.6)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    box(ax, .33, .885, .34, .075, "input_node\nhồ sơ + lịch sử + epoch người học", C["node"], C["edge"], bold=True)
    box(ax, .33, .735, .34, .085, "cache_gate_node\nL0 → L1 → chứng chỉ κ", C["warn"], C["warnl"], bold=True)
    box(ax, .035, .745, .24, .065, "END\nreuse / patch", C["hit"], C["hitl"], bold=True)
    box(ax, .25, .555, .50, .095,
        "kg_diagnose_node  (asyncio.gather)\nkg_expand ∥ diagnose ∥ JIT soft graph  → overlay người học",
        C["node"], C["edge"], bold=True)
    box(ax, .02, .335, .25, .13, "ask_clarify_node\nconfidence < 0.5\n→ END", C["gray"], C["grayl"], fs=7.6)
    box(ax, .73, .335, .25, .13, "vietnamese_node\ngợi ý bằng tiếng mẹ đẻ\n(xin giải thích,\nhoặc A1/A2 có lỗi)",
        C["gray"], C["grayl"], fs=7.4)
    box(ax, .33, .40, .34, .085, "retrieve_node\ntruy hồi + chọn cửa sổ", C["node"], C["edge"], bold=True)
    box(ax, .33, .245, .34, .085, "generate_node\nLLM (+ IRCoT khi benchmark)", C["node"], C["edge"], bold=True)
    box(ax, .33, .095, .34, .075, "END  —  ghi cache nếu cache_policy = on", C["hit"], C["hitl"], bold=True)

    arrow(ax, (.50, .885), (.50, .820))
    arrow(ax, (.33, .777), (.275, .777), "HIT", C["hitl"])
    arrow(ax, (.50, .735), (.50, .650), "full", C["missl"])
    arrow(ax, (.30, .555), (.10, .47), "", C["grayl"], rad=-.15)
    arrow(ax, (.70, .555), (.90, .47), "", C["grayl"], rad=.15)
    arrow(ax, (.50, .555), (.50, .485))
    arrow(ax, (.73, .4425), (.672, .4425), "", C["grayl"])
    arrow(ax, (.50, .40), (.50, .330))
    arrow(ax, (.50, .245), (.50, .170))
    ax.text(.50, .995, "Luồng xử lý một yêu cầu (LangGraph, 7 nút trên đường chạy)",
            ha="center", fontsize=11, fontweight="bold")
    fig.savefig(OUT / "f1_luong.png"); plt.close(fig)


def fig_cache():
    fig, ax = plt.subplots(figsize=(8.6, 5.0)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    box(ax, .18, .885, .64, .07, "Yêu cầu đến (cache_policy = on, có epoch, có user scope)",
        C["node"], C["edge"], bold=True, fs=8)
    box(ax, .02, .66, .44, .12, "L0 — khoá trùng khít\nmd5(user_scope ‖ query ‖ level\n[‖ benchmark_mode])",
        C["warn"], C["warnl"], bold=True)
    box(ax, .54, .66, .44, .12, "L1 — bucket trạng thái\nbucket hết hạn / lệch phiên bản → xoá\nchọn rank_score cao nhất",
        C["warn"], C["warnl"], bold=True)
    box(ax, .15, .385, .70, .19,
        "Bộ kiểm chứng chỉ (decide_l1_reuse)\n"
        "0) đủ chiều bắt buộc, schema v3\n"
        "1) PCC: level, epoch, intent, evidence_hash, kg/policy/source version… trùng tuyệt đối\n"
        "2) SCAR: ρ ∈ [0,1]     3) kiểm lại token phụ thuộc trước khi phục vụ",
        C["node"], C["edge"], bold=True, fs=8)
    box(ax, .02, .15, .28, .135, "REUSE\nρ ≤ 0.25 và query trùng\n0 lời gọi LLM", C["hit"], C["hitl"], bold=True)
    box(ax, .36, .15, .28, .135, "PATCH\nρ ≤ 0.55, slot đã khai báo,\nhash sự kiện + nguồn\ngiữ nguyên",
        C["warn"], C["warnl"], bold=True, fs=7.4)
    box(ax, .70, .15, .28, .135, "FULL → L2\nkg_diagnose → retrieve\n→ generate → ghi κ", C["miss"], C["missl"], bold=True)
    arrow(ax, (.40, .885), (.24, .78))
    arrow(ax, (.60, .885), (.76, .78))
    arrow(ax, (.24, .66), (.35, .575), "ứng viên", C["edge"])
    arrow(ax, (.76, .66), (.65, .575), "ứng viên", C["edge"])
    arrow(ax, (.30, .385), (.16, .285), "", C["hitl"])
    arrow(ax, (.50, .385), (.50, .285), "", C["warnl"])
    arrow(ax, (.70, .385), (.84, .285), "", C["missl"])
    ax.text(.50, .07, "Production: không chứng chỉ nào khai báo slot vá, nên chỉ có REUSE hoặc FULL.",
            ha="center", fontsize=7.8, color=C["grayl"])
    ax.text(.50, .99, "Cổng cache: trả lời rẻ nhất mà vẫn chứng minh được là còn hợp lệ",
            ha="center", fontsize=11, fontweight="bold")
    fig.savefig(OUT / "f2_cache.png"); plt.close(fig)


def fig_retrieve():
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    xs = [.015, .215, .415, .615, .815]
    rows = [
        (.60, "Chat production", [
            ("Tầng 1\nKG cục bộ +\nnguyên nhân gốc", C["node"], C["edge"]),
            ("Tầng 2 (song song)\nRetrievalServiceV3\n/ MiniLM, ≤ 80 ms", C["node"], C["edge"]),
            ("Tầng 3\ntri thức ngoài khi\n< 3 bằng chứng", C["gray"], C["grayl"]),
            ("Hợp nhất\n0.5·KG + 0.3·vec\n+ 0.2·gần đây\n→ ranker học\n+ overlay", C["warn"], C["warnl"]),
            ("Cửa sổ\nBASE 5\n+ độ phức tạp\ntrần 9", C["hit"], C["hitl"]),
        ]),
        (.13, "Benchmark (corpus)", [
            ("Truy hồi lai\nBM25 + MiniLM\nRRF k = 60", C["node"], C["edge"]),
            ("Cross-encoder\nxếp lại 50 đầu\n→ shortlist 50", C["node"], C["edge"]),
            ("Ranker\nflat (giữ thứ tự)\n| graph | memory", C["warn"], C["warnl"]),
            ("Chọn cửa sổ\nwindow = 5\nphủ anchor → MMR", C["hit"], C["hitl"]),
            ("IRCoT (generate)\nthực thể cầu nối\n→ truy hồi lần 2", C["miss"], C["missl"]),
        ]),
    ]
    for y, title, labels in rows:
        ax.text(.015, y + .30, title, fontsize=9, fontweight="bold", color=C["grayl"])
        for x, (t, fc, ec) in zip(xs, labels):
            box(ax, x, y, .17, .27, t, fc, ec, fs=7.4, bold=True)
        for a, b in zip(xs[:-1], xs[1:]):
            arrow(ax, (a + .17, y + .135), (b, y + .135))
    ax.text(.50, .985, "Truy hồi: hai đường tách hẳn", ha="center", fontsize=11, fontweight="bold")
    ax.text(.50, .035, "Cấu hình chính rag_topk_ircot_think_guess_cx: ranker flat, window 5, IRCoT trên toàn kho",
            ha="center", fontsize=7.6, color=C["grayl"])
    fig.savefig(OUT / "f3_retrieve.png"); plt.close(fig)


for f in (fig_graph, fig_cache, fig_retrieve):
    f(); print("ok:", f.__name__)
