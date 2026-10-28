"""Architecture figures for docs/TRACE_CAG.md.

Every label is taken from the code, not from a paper or a previous figure: the
figures this replaces drew components that do not exist (precomputed KV cache,
community summaries, knowledge prefix, memory cells with KV tensors). If the
code changes, change the label here and re-run:

    ../venv/bin/python docs/figures/make_tracecag_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402

OUT = Path(__file__).resolve().parent

# One palette, one meaning per colour, used the same way in every figure.
STYLE = {
    "node":    ("#E8F1FB", "#2563EB"),   # pipeline step
    "gate":    ("#FEF3C7", "#D97706"),   # cache decision
    "reuse":   ("#E7F6EC", "#15803D"),   # safe reuse / result
    "full":    ("#FDECEC", "#B91C1C"),   # full rebuild
    "store":   ("#F3F4F6", "#6B7280"),   # data store / external state
    "llm":     ("#F1EAFE", "#7C3AED"),   # LLM call
    "note":    ("#FFFFFF", "#9CA3AF"),   # annotation
}
TEXT = "#111827"
MUTED = "#4B5563"
FONT = "DejaVu Sans"  # ships with matplotlib and covers Vietnamese diacritics

plt.rcParams.update({"font.family": FONT, "font.size": 10})


def box(ax, x, y, w, h, title, body="", kind="node", dashed=False, title_size=11, body_size=9):
    fill, edge = STYLE[kind]
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
        facecolor=fill, edgecolor=edge, linewidth=1.6,
        linestyle=(0, (4, 3)) if dashed else "solid", zorder=2,
    ))
    if body:
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top",
                fontsize=title_size, fontweight="bold", color=TEXT, zorder=3)
        ax.text(x + w / 2, y + h - 0.58, body, ha="center", va="top",
                fontsize=body_size, color=MUTED, zorder=3, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=TEXT, zorder=3)
    return (x, y, w, h)


def diamond(ax, cx, cy, w, h, text, kind="gate"):
    fill, edge = STYLE[kind]
    ax.add_patch(Polygon(
        [(cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2), (cx - w / 2, cy)],
        closed=True, facecolor=fill, edgecolor=edge, linewidth=1.6, zorder=2,
    ))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=10, fontweight="bold", color=TEXT, zorder=3)


def arrow(ax, start, end, label="", color="#374151", dashed=False, label_pos=0.5, label_dx=0.0,
          label_dy=0.0, rad=0.0, label_color=None):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=14, linewidth=1.5, color=color,
        linestyle=(0, (4, 3)) if dashed else "solid",
        connectionstyle=f"arc3,rad={rad}", zorder=1,
    ))
    if label:
        lx = start[0] + (end[0] - start[0]) * label_pos + label_dx
        ly = start[1] + (end[1] - start[1]) * label_pos + label_dy
        ax.text(lx, ly, label, ha="center", va="center", fontsize=9, fontweight="bold",
                color=label_color or color, zorder=4,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none"))


def canvas(w, h, title, subtitle=""):
    fig, ax = plt.subplots(figsize=(w, h), dpi=200)
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    ax.text(w / 2, h - 0.35, title, ha="center", va="top", fontsize=15, fontweight="bold", color=TEXT)
    if subtitle:
        ax.text(w / 2, h - 0.82, subtitle, ha="center", va="top", fontsize=10, color=MUTED)
    return fig, ax


def legend(ax, x, y, items):
    ax.text(x, y, "Chú thích", fontsize=10, fontweight="bold", color=TEXT, va="top")
    for i, (kind, label) in enumerate(items):
        fill, edge = STYLE[kind]
        yy = y - 0.42 - i * 0.36
        ax.add_patch(FancyBboxPatch((x, yy - 0.12), 0.38, 0.24, boxstyle="round,pad=0.01,rounding_size=0.05",
                                    facecolor=fill, edgecolor=edge, linewidth=1.3))
        ax.text(x + 0.52, yy, label, fontsize=9, color=MUTED, va="center")


# ---------------------------------------------------------------------------
# Figure 1 -- the LangGraph request flow (graph.py, edges.py)
# ---------------------------------------------------------------------------
def figure_flow() -> Path:
    W, H = 14.2, 11.2
    fig, ax = canvas(W, H, "TRACE-CAG — luồng xử lý một yêu cầu",
                     "StateGraph(TraceCAGState) trong api/services/trace_cag/graph.py")
    cx = 6.4
    bw = 4.2
    side_x, side_w = 9.95, 3.85

    b_in = box(ax, cx - bw / 2, 8.75, bw, 1.0, "input_node",
               "chuẩn hoá câu hỏi, nạp hồ sơ người học")
    b_gate = box(ax, cx - bw / 2, 7.15, bw, 1.15, "cache_gate_node",
                 "cổng RAPID: L0 → L1 (PCC + SCAR-L1)\nquyết định reuse / patch / full", kind="gate")
    b_hit = box(ax, side_x, 7.25, side_w, 0.95, "END — trả câu đã cache",
                "reuse hoặc patch, 0 lời gọi LLM", kind="reuse")
    b_kd = box(ax, cx - bw / 2, 5.45, bw, 1.15, "kg_diagnose_node",
               "kg_expand  ∥  diagnose\n(asyncio.gather, chạy song song)")
    b_clar = box(ax, 0.3, 3.65, 3.4, 1.0, "ask_clarify_node", "hỏi lại khi ý định mơ hồ")
    b_vn = box(ax, side_x, 3.65, side_w, 1.0, "vietnamese_node", "câu hỏi tiếng Việt")
    b_ret = box(ax, cx - bw / 2, 3.65, bw, 1.15, "retrieve_node",
                "truy hồi lai có ngân sách\nKG + vector, điểm hợp nhất")
    b_gen = box(ax, cx - bw / 2, 1.85, bw, 1.25, "generate_node",
                "sinh câu trả lời (LLM), rồi ghi kết quả\n+ chứng chỉ khả nhận vào cache", kind="llm")
    b_end = box(ax, cx - bw / 2, 0.45, bw, 0.75, "END", kind="reuse")

    def mid_top(b):
        return (b[0] + b[2] / 2, b[1] + b[3])

    def mid_bot(b):
        return (b[0] + b[2] / 2, b[1])

    arrow(ax, mid_bot(b_in), mid_top(b_gate))
    arrow(ax, (b_gate[0] + b_gate[2], b_gate[1] + b_gate[3] / 2), (b_hit[0], b_hit[1] + b_hit[3] / 2),
          "cache_hit", color=STYLE["reuse"][1])
    arrow(ax, mid_bot(b_gate), mid_top(b_kd), "process", color=STYLE["full"][1])
    arrow(ax, (b_kd[0] + 0.3, b_kd[1]), (b_clar[0] + b_clar[2] / 2, b_clar[1] + b_clar[3]),
          "cần làm rõ", rad=0.15, label_dx=-0.35)
    arrow(ax, (b_kd[0] + b_kd[2] - 0.3, b_kd[1]), (b_vn[0] + b_vn[2] / 2, b_vn[1] + b_vn[3]),
          "tiếng Việt", rad=-0.15, label_dx=0.35)
    arrow(ax, mid_bot(b_kd), mid_top(b_ret))
    arrow(ax, (b_vn[0], b_vn[1] + b_vn[3] / 2), (b_ret[0] + b_ret[2], b_ret[1] + b_ret[3] / 2))
    arrow(ax, mid_bot(b_ret), mid_top(b_gen))
    arrow(ax, mid_bot(b_gen), mid_top(b_end))
    # ask_clarify ends the graph without reaching generate
    arrow(ax, (b_clar[0] + b_clar[2] / 2, b_clar[1]), (b_end[0], b_end[1] + b_end[3] / 2),
          "không qua generate", rad=0.3, label_pos=0.45, label_dx=-0.55)

    legend(ax, side_x, 2.75, [("node", "bước xử lý"), ("gate", "quyết định cache"),
                              ("llm", "gọi LLM"), ("reuse", "kết thúc / trả kết quả")])
    path = OUT / "tracecag_1_luong_xu_ly.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 2 -- the RAPID cache gate (cache_utils.py, l1_state_cache.py, pcc.py)
# ---------------------------------------------------------------------------
def figure_cache_gate() -> Path:
    W, H = 15.0, 11.6
    fig, ax = canvas(W, H, "Cổng cache RAPID — chỉ tái dùng khi chứng minh được là an toàn",
                     "cache_gate_node · l1_state_cache.decide_l1_reuse · tracecag_benchmark/tracecag/pcc.py")

    b_req = box(ax, 4.6, 9.15, 5.0, 1.05, "yêu cầu + trạng thái người học",
                "trình độ · profile_epoch · ý định · phiên bản KG/chính sách", kind="store")
    b_l0 = box(ax, 4.6, 7.55, 5.0, 1.05, "L0 — khoá chính xác",
               "MD5(câu hỏi chuẩn hoá ‖ trình độ [‖ phạm vi benchmark])", kind="gate")
    b_pcc = box(ax, 4.6, 5.35, 5.0, 1.65, "PCC — cổng cứng (không chấm điểm mềm)",
                "PCC = S ∧ A\nS = Intent ∧ Profile ∧ Concept ∧ Epoch\nA = Version ∧ Fresh ∧ Target ∧ Evidence\n"
                "lệch bất kỳ chiều nào ⇒ FULL", kind="gate")
    b_scar = box(ax, 4.6, 3.15, 5.0, 1.75, "SCAR-L1 — rủi ro tái dùng ρ",
                 "ρ = 0,20·Δý định + 0,30·(1 − J khái niệm)\n+ 0,15·(1 − J quan hệ) + 0,20·Δbằng chứng\n"
                 "+ 0,15·max(tuổi, Δphiên bản)\nJ khái niệm < 0,50 hoặc hết TTL ⇒ FULL",
                 kind="gate", body_size=8.6)

    b_reuse = box(ax, 0.4, 0.8, 3.6, 1.15, "REUSE", "câu chuẩn hoá trùng khớp\nvà ρ ≤ τ₀ = 0,25", kind="reuse")
    b_patch = box(ax, 5.3, 0.8, 3.6, 1.15, "PATCH", "ρ ≤ τ₁ = 0,55\nvá + kiểm hậu điều kiện", kind="reuse")
    b_full = box(ax, 10.2, 0.8, 3.6, 1.15, "FULL — L2", "chạy toàn bộ pipeline\nrồi ghi cache", kind="full")

    def bot(b):
        return (b[0] + b[2] / 2, b[1])

    def top(b):
        return (b[0] + b[2] / 2, b[1] + b[3])

    arrow(ax, bot(b_req), top(b_l0))
    arrow(ax, bot(b_l0), top(b_pcc), "trượt L0 → ứng viên gần-trúng trong bucket khái niệm")
    arrow(ax, bot(b_pcc), top(b_scar), "qua PCC")
    arrow(ax, (b_scar[0] + 0.6, b_scar[1]), top(b_reuse), rad=0.12)
    arrow(ax, bot(b_scar), top(b_patch))
    arrow(ax, (b_scar[0] + b_scar[2] - 0.6, b_scar[1]), top(b_full), "ρ > 0,55", rad=-0.12,
          color=STYLE["full"][1])
    # L0 hit runs down the free left margin, crossing nothing.
    arrow(ax, (b_l0[0], b_l0[1] + b_l0[3] / 2), (b_reuse[0] + 0.9, b_reuse[1] + b_reuse[3]),
          "trúng L0 + chứng chỉ an toàn", rad=0.28, label_pos=0.42, label_dx=-1.15,
          color=STYLE["reuse"][1])

    # What keeps a stored answer honest. It applies to every reuse and patch,
    # so it is a panel, not a node with arrows into one place.
    box(ax, 10.25, 7.2, 4.5, 3.0, "giữ câu trả lời cache trung thực",
        "áp dụng cho mọi lần reuse / patch\n\n"
        "• chứng chỉ khả nhận: ghi lại\n  các phụ thuộc của câu trả lời\n"
        "• kiểm lại ảnh chụp phụ thuộc\n  trước khi phục vụ lại\n"
        "• chỉ mục ngược: đổi một phụ thuộc\n  → huỷ đúng artifact trỏ vào",
        kind="store", body_size=8.6)
    b_ad = box(ax, 10.25, 3.75, 4.5, 1.2, "τ thích nghi (tuỳ chọn)",
               "chỉ khi retrieval_policy = \"adaptive\"\nmặc định tắt", kind="note", dashed=True,
               body_size=8.6)
    arrow(ax, (b_ad[0], b_ad[1] + b_ad[3] / 2), (b_scar[0] + b_scar[2], b_scar[1] + b_scar[3] / 2),
          dashed=True, color=STYLE["note"][1])

    path = OUT / "tracecag_2_cong_cache.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 3 -- the multi-hop QA path that the benchmark measures
# ---------------------------------------------------------------------------
def figure_multihop() -> Path:
    W, H = 17.0, 10.0
    fig, ax = canvas(W, H, "Đường multi-hop QA hiện hành — cái benchmark đo",
                     "mỗi khối là một field khai báo trong ModeSpec, ablate được riêng · "
                     "số đo trên MuSiQue, n=200, trong cùng run")

    def right(b):
        return (b[0] + b[2], b[1] + b[3] / 2)

    def left(b):
        return (b[0], b[1] + b[3] / 2)

    def top(b):
        return (b[0] + b[2] / 2, b[1] + b[3])

    def bot(b):
        return (b[0] + b[2] / 2, b[1])

    # Row 1 -- first retrieval
    y1 = 6.75
    b_q = box(ax, 0.3, y1, 2.0, 1.25, "câu hỏi", kind="store")
    b_bm = box(ax, 2.9, y1 + 0.6, 2.4, 0.8, "BM25 Okapi", title_size=10)
    b_dn = box(ax, 2.9, y1 - 0.55, 2.4, 0.8, "dense MiniLM-L6", title_size=10)
    b_corp = box(ax, 2.9, 4.3, 2.4, 1.15, "corpus", "một đoạn = một\n(tiêu đề, văn bản)",
                 kind="store", body_size=8.6)
    b_rrf = box(ax, 5.9, y1, 2.1, 1.25, "RRF k=60", "→ top-50")
    b_ce = box(ax, 8.6, y1, 2.7, 1.25, "cross-encoder", "ms-marco-MiniLM-L-6\nrerank đúng 50", body_size=8.6)
    b_rank = box(ax, 11.9, y1, 2.0, 1.25, "ranker flat", "giữ nguyên\nthứ tự", body_size=8.6)
    b_win = box(ax, 14.5, y1, 2.1, 1.25, "cửa sổ", "5 đoạn", body_size=8.6)

    arrow(ax, right(b_q), left(b_bm), rad=-0.1)
    arrow(ax, right(b_q), left(b_dn), rad=0.1)
    arrow(ax, top(b_corp), bot(b_dn), "đánh chỉ mục", dashed=True, color=STYLE["store"][1],
          label_color=MUTED)
    arrow(ax, right(b_bm), (b_rrf[0], b_rrf[1] + 0.85))
    arrow(ax, right(b_dn), (b_rrf[0], b_rrf[1] + 0.4))
    arrow(ax, right(b_rrf), left(b_ce))
    arrow(ax, right(b_ce), left(b_rank))
    arrow(ax, right(b_rank), left(b_win))

    # Row 2 -- IRCoT, one bridge hop over the whole corpus. It runs right to
    # left so it starts directly under the window it reads; drawn left to
    # right, its first arrow crossed the corpus hook.
    y2 = 2.65
    b_ent = box(ax, 13.2, y2, 3.4, 1.45, "IRCoT ① thực thể cầu nối",
                "LLM đọc cửa sổ, nêu thực thể\ncần tra tiếp", kind="llm", body_size=8.6)
    b_cs = box(ax, 8.9, y2, 3.7, 1.45, "② tìm trên TOÀN corpus",
               "truy vấn chỉ bằng thực thể, top-2\nbỏ đoạn đã có (so theo văn bản)", body_size=8.6)
    b_con = box(ax, 5.0, y2, 3.3, 1.45, "③ hợp đồng cầu nối",
                "loại đoạn không neo\nvào thực thể", kind="gate", body_size=8.6)
    arrow(ax, bot(b_win), top(b_ent), "cửa sổ 5 đoạn", label_dx=0.75)
    arrow(ax, left(b_ent), right(b_cs))
    arrow(ax, left(b_cs), right(b_con))
    arrow(ax, right(b_corp), (b_cs[0] + 1.6, b_cs[1] + b_cs[3]), "hook _BENCHMARK_CORPUS_SEARCH",
          dashed=True, color=STYLE["store"][1], label_color=MUTED, rad=-0.15, label_pos=0.5, label_dy=0.28)

    # Row 3 -- reader
    b_rd = box(ax, 0.3, 0.3, 4.6, 1.9, "reader qwen3.8-27b",
               "đọc cửa sổ 5 đoạn + đoạn cầu nối\nreasoning_effort = low · max_tokens 320\n"
               "không cho trả \"unknown\"\ncạn ngân sách → trả lời lại không suy luận",
               kind="llm", body_size=8.2)
    arrow(ax, (b_con[0] + 0.6, b_con[1]), (b_rd[0] + b_rd[2] - 0.5, b_rd[1] + b_rd[3]), "+ đoạn cầu nối",
          rad=0.0, label_dx=0.85)

    # Evidence -- a real two-column table in a proportional font: the
    # monospace fallback garbled Vietnamese diacritics.
    x0, xv, xp, y0 = 6.4, 13.9, 14.15, 2.0
    ax.text(x0, y0, "Vì sao từng khối  (ΔF1, cùng run, một field)", fontsize=10, fontweight="bold", color=TEXT)
    rows = [
        ("ranker flat giữ thứ tự  vs  ranker đồ thị", "+0,044", "p = 0,048"),
        ("IRCoT", "+0,083", "p < 0,0001"),
        ("reader có suy luận", "+0,066", "p = 0,0002"),
        ("IRCoT tìm trên toàn corpus  vs  shortlist", "+0,147", "p < 0,0001"),
        ("cửa sổ 20 thay vì 5  (đã loại)", "−0,041", "p = 0,014"),
    ]
    for i, (label, delta, pv) in enumerate(rows):
        yy = y0 - 0.38 - i * 0.32
        ax.text(x0, yy, label, fontsize=9, color=MUTED)
        ax.text(xv, yy, delta, fontsize=9, color=TEXT, fontweight="bold", ha="right")
        ax.text(xp, yy, pv, fontsize=9, color=MUTED)

    path = OUT / "tracecag_3_multihop_qa.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 4 -- CAG as published vs TRACE-CAG (docs/TRACE_CAG.md section 1.2).
# Portrait and 8 inches wide on purpose: the thesis prints it at 16 cm, so the text sizes here
# are the printed sizes (x0.8). The wide 17-inch layouts above are for the docs, not for the thesis.
# ---------------------------------------------------------------------------
def figure_cag_vs_tracecag() -> Path:
    W, H = 8.0, 10.7
    fig, ax = canvas(W, H, "CAG gốc và TRACE-CAG: cùng tiền đề, khác cơ chế",
                     "CAG: Chan et al., WWW'25 · TRACE-CAG: api/services/trace_cag/")
    ts, bs = 9.5, 8.2

    def right(b):
        return (b[0] + b[2], b[1] + b[3] / 2)

    def left(b):
        return (b[0], b[1] + b[3] / 2)

    def top(b, dx=0.0):
        return (b[0] + b[2] / 2 + dx, b[1] + b[3])

    def bot(b, dx=0.0):
        return (b[0] + b[2] / 2 + dx, b[1])

    def panel(y0, y1, head):
        ax.add_patch(FancyBboxPatch((0.15, y0), W - 0.3, y1 - y0, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor="#FAFAFA", edgecolor=STYLE["note"][1], linewidth=1.1, zorder=0))
        ax.text(W / 2, y1 - 0.28, head, ha="center", va="center", fontsize=10.5, fontweight="bold", color=TEXT)

    # ---- top: CAG as published
    panel(6.05, 9.45, "CAG gốc: nạp trước, không truy hồi lúc hỏi")
    ax.text(0.4, 8.85, "một lần, ngoại tuyến", fontsize=8, style="italic", color=MUTED)
    kho = box(ax, 0.4, 7.8, 2.0, 0.95, "kho tri thức", "nhỏ, tĩnh, vừa ngữ cảnh", kind="store", title_size=ts, body_size=bs)
    nap = box(ax, 3.0, 7.8, 2.0, 0.95, "nạp trước", "cả kho vào ngữ cảnh dài", title_size=ts, body_size=bs)
    kv = box(ax, 5.6, 7.8, 2.0, 0.95, "cache KV", "trạng thái của mô hình", kind="store", title_size=ts, body_size=bs)
    arrow(ax, right(kho), left(nap))
    arrow(ax, right(nap), left(kv))
    ax.text(0.4, 7.45, "mỗi câu hỏi", fontsize=8, style="italic", color=MUTED)
    cq = box(ax, 0.4, 6.45, 1.4, 0.75, "câu hỏi", kind="store", title_size=ts)
    llm = box(ax, 2.35, 6.4, 3.2, 0.95, "LLM đọc ngữ cảnh", "dùng KV có sẵn, không truy hồi", kind="llm",
              title_size=ts, body_size=bs)
    ans = box(ax, 6.2, 6.45, 1.4, 0.75, "trả lời", kind="reuse", title_size=ts)
    arrow(ax, right(cq), left(llm))
    arrow(ax, right(llm), left(ans))
    arrow(ax, bot(kv, -0.4), (llm[0] + llm[2] * 0.85, llm[1] + llm[3]), "dùng lại", dashed=True,
          color=STYLE["store"][1], label_color=MUTED)
    ax.text(W / 2, 6.22, "tri thức đổi  →  tính lại cache cho cả kho", ha="center", va="center", fontsize=8.5,
            fontweight="bold", color=STYLE["full"][1])

    # ---- bottom: TRACE-CAG
    panel(0.15, 5.85, "TRACE-CAG: cổng chứng nhận, dựng lại khi cần")
    ax.text(W / 2, 5.18, "không nạp trước gì · không có KV · cache là câu trả lời và gói bằng chứng",
            ha="center", fontsize=8, style="italic", color=MUTED)
    inp = box(ax, 0.4, 4.05, 3.1, 0.8, "yêu cầu", "câu hỏi + trạng thái người học", title_size=ts, body_size=bs)
    gate = box(ax, 0.4, 2.7, 3.1, 1.0, "cổng cache", "L0 khoá chính xác\nPCC (cổng cứng) → SCAR-L1", kind="gate",
               title_size=ts, body_size=bs)
    reuse = box(ax, 0.35, 0.95, 1.95, 1.2, "REUSE / PATCH", "0 lời gọi LLM\ntrả câu đã lưu\nhoặc vá hai slot", kind="reuse",
                title_size=ts, body_size=bs)
    store = box(ax, 0.4, 0.3, 3.1, 0.5, "kho cache ứng dụng", kind="store", title_size=9)
    r1 = box(ax, 4.4, 3.7, 3.3, 1.0, "truy hồi lai", "BM25 + dense → RRF\n→ cross-encoder → 5 đoạn", title_size=ts, body_size=bs)
    r2 = box(ax, 4.4, 2.5, 3.3, 1.0, "IRCoT cầu nối", "tìm thực thể cầu nối\ntrên TOÀN kho", kind="llm", title_size=ts, body_size=bs)
    r3 = box(ax, 4.4, 1.3, 3.3, 1.0, "reader", "đọc cửa sổ + đoạn cầu nối\n→ câu trả lời", kind="llm", title_size=ts, body_size=bs)
    r4 = box(ax, 4.4, 0.3, 3.3, 0.8, "ghi cache + chứng chỉ κ", "phụ thuộc, slot được vá, hash", kind="store",
             title_size=9, body_size=7.8)
    ax.text(4.4, 4.85, "đường dựng lại (L2): khi trượt cổng", fontsize=8.2, fontweight="bold", color=STYLE["full"][1], va="bottom")
    arrow(ax, bot(inp), top(gate))
    arrow(ax, bot(gate, -0.7), top(reuse, 0.0), "trúng + an toàn", color=STYLE["reuse"][1], label_dx=0.95, label_pos=0.5)
    arrow(ax, right(gate), left(r1), "FULL", color=STYLE["full"][1], label_dy=0.35, label_dx=-0.1)
    arrow(ax, bot(r1), top(r2))
    arrow(ax, bot(r2), top(r3))
    arrow(ax, bot(r3), top(r4))
    arrow(ax, left(r4), (store[0] + store[2], store[1] + store[3] / 2))
    arrow(ax, (3.1, store[1] + store[3]), (3.1, gate[1]), "tra cứu", dashed=True,
          color=STYLE["store"][1], label_color=MUTED, label_dx=0.3)

    path = OUT / "tracecag_4_cag_vs_tracecag.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 5 -- the two jobs of TRACE-CAG and where each number comes from.
# Numbers are from reports/campaign/reports/{ladder-n200,final-system-cache-n200,final-n500}.json
# (docs/TRACE_CAG.md sections 4.11-4.12); re-check them there when a run is repeated.
# Portrait, 8 inches wide, for the same reason as figure 4.
# ---------------------------------------------------------------------------
def _vn(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def figure_two_jobs() -> Path:
    W, H = 8.0, 9.5
    fig, ax = canvas(W, H, "TRACE-CAG làm hai việc, đo riêng",
                     "độ chính xác ← đường dựng lại (cache tắt)\nchi phí và tốc độ ← bộ điều khiển cache (chỉ khi lặp)")

    def panel(y0, y1, head):
        ax.add_patch(FancyBboxPatch((0.15, y0), W - 0.3, y1 - y0, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor="#FAFAFA", edgecolor=STYLE["note"][1], linewidth=1.1, zorder=0))
        ax.text(W / 2, y1 - 0.28, head, ha="center", va="center", fontsize=10.5, fontweight="bold", color=TEXT)

    # top: F1 ladder, n=200, each step differs from the previous one in exactly one field
    panel(4.5, 8.15, "Đường dựng lại (L2): độ chính xác")
    ax.text(0.4, 7.5, "MuSiQue, n = 200 · mỗi bước khác bước trước đúng một tham số · F1 [CI 95%]", fontsize=8, color=MUTED)
    steps = [("RAG top-5", 0.242, "0,186–0,300", 625, "node"),
             ("+ IRCoT", 0.297, "0,236–0,357", 1309, "node"),
             ("+ suy luận", 0.389, "0,325–0,453", 1879, "llm"),
             ("+ không bỏ cuộc", 0.476, "0,413–0,541", 1955, "llm"),
             ("+ cầu nối toàn kho", 0.549, "0,485–0,612", 2021, "node")]
    x0, bar_w, y_top = 2.2, 2.6, 7.05
    ax.text(7.6, y_top + 0.28, "token/câu", fontsize=8, color=MUTED, ha="right", va="center")
    for i, (name, f1, ci, tok, kind) in enumerate(steps):
        yy = y_top - i * 0.42
        fill, edge = STYLE[kind]
        ax.text(0.4, yy, name, fontsize=8.8, color=TEXT, va="center", fontweight="bold")
        ax.add_patch(FancyBboxPatch((x0, yy - 0.14), bar_w * f1 / 0.6, 0.28, boxstyle="round,pad=0,rounding_size=0.04",
                                    facecolor=fill, edgecolor=edge, linewidth=1.3))
        ax.text(x0 + bar_w * f1 / 0.6 + 0.1, yy, f"{_vn(f1)}  [{ci}]", fontsize=8.2, color=TEXT, va="center")
        ax.text(7.6, yy, f"{tok:,}".replace(",", "."), fontsize=8.2, color=MUTED, va="center", ha="right")
    ax.text(0.4, 4.85, "+0,128 từ truy hồi (IRCoT, cầu nối) và +0,178 từ chính sách của bộ đọc (suy luận,\n"
                       "không bỏ cuộc). Mọi bước có CI của hiệu loại 0. Số chính ở n = 500: F1 0,522.",
            fontsize=8, color=MUTED, va="center", linespacing=1.35)

    # bottom: cache effect on the final system, n=200, cold pass then warm pass of the same questions
    panel(0.15, 4.3, "Bộ điều khiển cache: chi phí và tốc độ")
    ax.text(0.4, 3.65, "hệ thống cuối + cache, n = 200, lượt lạnh rồi lượt ấm (hỏi lại y hệt)", fontsize=8, color=MUTED)
    metrics = [("token / câu", 1976, 39), ("độ trễ p50 (ms)", 1574, 6)]
    for j, (name, cold, warm) in enumerate(metrics):
        yy = 3.25 - j * 1.05
        ax.text(0.4, yy, name, fontsize=8.8, fontweight="bold", color=TEXT, va="center")
        for k, (lab, v, kind) in enumerate((("lạnh", cold, "full"), ("ấm", warm, "reuse"))):
            fill, edge = STYLE[kind]
            wv = max(4.0 * v / cold, 0.05)
            by = yy - 0.3 - k * 0.3
            ax.text(0.55, by, lab, fontsize=8.2, color=MUTED, va="center")
            ax.add_patch(FancyBboxPatch((1.2, by - 0.1), wv, 0.2, boxstyle="round,pad=0,rounding_size=0.03",
                                        facecolor=fill, edgecolor=edge, linewidth=1.3))
            ax.text(1.2 + wv + 0.1, by, f"{v:,}".replace(",", "."), fontsize=8.2, color=TEXT, va="center")
    ax.text(0.4, 1.05, "197/200 câu trúng L0 ở lượt ấm; đáp án giống lượt lạnh 197/197. F1 lượt lạnh 0,546 so với\n"
                       "0,549 khi tắt cache: cache không làm giảm độ chính xác.",
            fontsize=8, color=MUTED, va="center", linespacing=1.35)
    ax.text(0.4, 0.5, "Đây là cận trên (lượt ấm lặp lại 100% câu hỏi). Câu hỏi lần đầu tốn 2.006 token/câu, gấp 3,1\n"
                      "lần RAG top-5 (650) ở n = 500; tiết kiệm thật tỉ lệ với tỉ lệ yêu cầu lặp.",
            fontsize=8, color=STYLE["full"][1], va="center", linespacing=1.35)

    path = OUT / "tracecag_5_hai_viec.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


if __name__ == "__main__":
    for make in (figure_flow, figure_cache_gate, figure_multihop, figure_cag_vs_tracecag, figure_two_jobs):
        p = make()
        assert p.exists() and p.stat().st_size > 20_000, f"{p.name} was not rendered"
        print(f"wrote {p.relative_to(OUT.parent.parent)}  ({p.stat().st_size // 1024} KB)")
