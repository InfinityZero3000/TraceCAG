"""Audit figures for docs/TRACE_CAG_AUDIT_2026-11-23.md.

Reuses the drawing helpers of make_tracecag_figures_Noto_Sans.py and writes to its
own folder, so the thesis figures are never overwritten:

    ../venv/bin/python docs/figures/make_tracecag_audit_figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from make_tracecag_figures_Noto_Sans import MUTED, STYLE, TEXT, arrow, box, canvas, legend

OUT = Path(__file__).resolve().parent / "audit_2026-11-23"
RED, GREEN, GREY = STYLE["full"][1], STYLE["reuse"][1], STYLE["store"][1]


def L(b, dy=0.0):
    return (b[0], b[1] + b[3] / 2 + dy)


def R(b, dy=0.0):
    return (b[0] + b[2], b[1] + b[3] / 2 + dy)


def T(b, dx=0.0):
    return (b[0] + b[2] / 2 + dx, b[1] + b[3])


def B(b, dx=0.0):
    return (b[0] + b[2] / 2 + dx, b[1])


def panel(ax, x, y, w, h, head=""):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor="#FAFAFA", edgecolor=STYLE["note"][1], linewidth=1.1, zorder=0))
    if head:
        ax.text(x + w / 2, y + h - 0.26, head, ha="center", va="center", fontsize=10.5,
                fontweight="bold", color=TEXT)


def save(fig, name: str) -> Path:
    path = OUT / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def figure_end_to_end() -> Path:
    W, H = 16.4, 13.4
    fig, ax = canvas(W, H, "TRACE-CAG end-to-end: từ lượt chat đến dữ liệu người học",
                     "đường chính là /lexi/stream; nét đứt là luồng bất đồng bộ hoặc vòng phản hồi")
    panel(ax, 4.85, 0.3, 6.15, 12.05, "ai-service · LangGraph + route")

    client = box(ax, 0.3, 10.95, 3.9, 1.05, "Người học", "Flutter / Web, gõ chữ hoặc giọng nói", "store")
    gw = box(ax, 0.3, 9.35, 3.9, 1.05, "nginx gateway", "rate limit · SSE không buffer")
    route = box(ax, 0.3, 7.05, 3.9, 1.75, "Route vào pipeline",
                "/lexi/stream, /lexi/chat\n/topics/…/messages[/stream]\n/voice/stream · /ai/* · integrations",
                body_size=8.6)
    resp = box(ax, 0.3, 0.75, 3.9, 1.35, "Phản hồi SSE", "chunk → done: câu trả lời,\nsửa lỗi, điểm, gợi ý", "reuse")

    cx, cw = 5.15, 5.55
    inp = box(ax, cx, 10.75, cw, 1.0, "input_node", "profile, lịch sử, epoch người học")
    gate = box(ax, cx, 9.35, cw, 1.0, "cache_gate_node", "L0 → L1 → reuse / patch / full", "gate")
    kgd = box(ax, cx, 7.85, cw, 1.1, "kg_diagnose_node", "KG best-first ∥ chẩn đoán LLM ∥ JIT graph\nrồi nạp overlay người học")
    ret = box(ax, cx, 6.35, cw, 1.1, "retrieve_node", "chẩn đoán + KG + dense + L2\n→ fusion → ranker → overlay → top 2–9")
    gen = box(ax, cx, 4.95, cw, 1.0, "generate_node", "JSON: sinh tại đây · SSE: bỏ qua (policy skip)", "llm")
    llm = box(ax, cx, 3.45, cw, 1.1, "stream_llm_tokens", "Groq qwen3.8-27b → Gemini (nếu có key)\nhỏng hết → câu trả lời an toàn", "llm")
    post = box(ax, cx, 0.75, cw, 2.25, "Hậu xử lý của route",
               "sanitize toàn bộ câu rồi mới gửi chunk\nghi cache (chỉ Lexi, khi không có memory/facts)\n"
               "lưu tin nhắn · lưu facts\nspool quan sát người học")

    sx, sw = 11.55, 4.1
    redis = box(ax, sx, 9.85, sw, 1.4, "Redis", "cache câu trả lời, bucket L1,\nprofile, lịch sử, subgraph", "store")
    kuzu = box(ax, sx, 7.75, sw, 1.5, "Kuzu KG", "18.320 khái niệm · 55.506 cạnh\n(snapshot 11/11)", "store")
    provider = box(ax, sx, 5.65, sw, 1.3, "Tavily + tài liệu nội bộ", "L2, chỉ khi thiếu bằng chứng\nhoặc câu có từ khoá tin tức", "store")
    mongo = box(ax, sx, 3.35, sw, 1.45, "MongoDB", "tin nhắn, facts,\nspool quan sát (có lease)", "store")
    backend = box(ax, sx, 0.75, sw, 1.85, "backend-service + Postgres",
                  "/internal/learner-state\nUserSkillScore (CEFR EMA)\nLearnerConceptState (delta + FSRS)", "store", body_size=8.6)

    arrow(ax, B(client), T(gw))
    arrow(ax, B(gw), T(route))
    arrow(ax, R(route), L(inp, -0.2), rad=-0.18)
    for up, down in ((inp, gate), (gate, kgd), (kgd, ret), (ret, gen), (gen, llm), (llm, post)):
        arrow(ax, B(up), T(down))
    arrow(ax, L(gate, -0.2), (3.9, resp[1] + resp[3]), "trúng cache\n0 lời gọi LLM", GREEN, label_pos=0.62, label_dx=-0.02)
    arrow(ax, L(post), R(resp))
    arrow(ax, (0.3, resp[1] + 0.7), (0.3, client[1] + 0.3), color=GREEN, rad=-0.05)

    arrow(ax, (cx + cw, inp[1] + 0.3), L(redis, 0.35), dashed=True, color=GREY)
    arrow(ax, R(gate), L(redis, -0.3), dashed=True, color=GREY)
    arrow(ax, R(kgd), L(kuzu), dashed=True, color=GREY)
    arrow(ax, R(ret), L(provider), dashed=True, color=GREY)
    arrow(ax, R(post, 0.45), L(mongo), dashed=True, color=GREY)
    arrow(ax, B(mongo), T(backend), "forwarder: retry, dead-letter", dashed=True, color=GREY, label_color=MUTED)
    rail, top_y = sx + sw + 0.35, inp[1] + 0.78
    ax.plot([sx + sw, rail, rail], [backend[1] + 0.9, backend[1] + 0.9, top_y], color=RED,
            linewidth=1.5, linestyle=(0, (4, 3)), zorder=1)
    arrow(ax, (rail, top_y), (cx + cw, top_y), dashed=True, color=RED)
    ax.text(sx + sw / 2, top_y + 0.24, "epoch + mastery quay lại (batch-get)", ha="center", fontsize=9,
            fontweight="bold", color=RED)
    return save(fig, "audit_1_end_to_end.png")


def figure_graph_io() -> Path:
    W, H = 15.6, 12.6
    fig, ax = canvas(W, H, "LangGraph thật: điều kiện rẽ nhánh và dữ liệu vào/ra từng node",
                     "StateGraph(TraceCAGState) · graph.py, edges.py, nodes_v2.py")
    cx, bw = 5.2, 5.2

    def io(b, reads, writes):
        ax.text(b[0] - 0.2, b[1] + b[3] / 2, reads, ha="right", va="center", fontsize=8.5, color=MUTED, linespacing=1.25)
        ax.text(b[0] + b[2] + 0.2, b[1] + b[3] / 2, writes, ha="left", va="center", fontsize=8.5, color=MUTED, linespacing=1.25)

    ax.text(cx - 0.2, 11.38, "ĐỌC", ha="right", fontsize=10, fontweight="bold", color=TEXT)
    ax.text(cx + bw + 0.2, 11.38, "GHI", ha="left", fontsize=10, fontweight="bold", color=TEXT)
    inp = box(ax, cx, 10.3, bw, 1.0, "input_node", "song song: Redis (ngân sách 500 ms) + epoch")
    io(inp, "user_input, user_id,\nsession_id, profile", "learner_profile, conversation_history,\nlearner_state_epoch, dependency_events")
    gate = box(ax, cx, 8.75, bw, 1.05, "cache_gate_node", "khoá L0 = MD5(HMAC user ‖ câu ‖ level)", "gate")
    io(gate, "profile, epoch, history,\ncertificate của request", "cache_decision, cache_layer, reuse_risk,\ncache_gate_meta (+ câu trả lời nếu trúng)")
    kgd = box(ax, cx, 7.05, bw, 1.15, "kg_diagnose_node", "gather(kg_expand, diagnose, JIT)\nrồi batch-get overlay")
    io(kgd, "user_input, level,\nexplanation_language", "kg_seed_concepts, kg_expanded_nodes,\ndiagnosis_*, grammar/fluency, jit_soft_graph,\nlearner_concept_states")
    viet = box(ax, 11.25, 5.1, 4.0, 1.15, "vietnamese_node", "gợi ý tiếng mẹ đẻ\n(không chỉ tiếng Việt)", body_size=8.6)
    clar = box(ax, 0.35, 5.1, 3.7, 1.15, "ask_clarify_node", "hỏi lại, kết thúc graph", body_size=8.6)
    ret = box(ax, cx, 4.0, bw, 1.15, "retrieve_node", "KG / dense / L2 → xếp hạng → chọn top 2–9")
    io(ret, "seeds, expanded, errors,\noverlay", "retrieved_context, retrieval_trace,\nretrieval_meta, evidence dependency")
    gen = box(ax, cx, 2.3, bw, 1.15, "generate_node", "policy skip → {} · khác → LLM + ghi cache", "llm")
    io(gen, "context, errors, history,\nhint, persona", "tutor_response, strategy, next_action,\noverall_score, action_plan")
    end = box(ax, cx, 0.65, bw, 0.95, "END → _format_response", "ghép điểm + metadata", "reuse")

    for up, down in ((inp, gate), (ret, gen), (gen, end)):
        arrow(ax, B(up), T(down))
    arrow(ax, B(gate), T(kgd), "full", RED)
    arrow(ax, B(kgd), T(ret), "còn lại", label_pos=0.42)
    arrow(ax, (kgd[0] + 0.2, kgd[1]), T(clar), "confidence < 0,5", label_dx=-0.6, label_dy=0.1)
    arrow(ax, (kgd[0] + kgd[2] - 0.2, kgd[1]), T(viet), "cần tiếng mẹ đẻ\nhoặc A1–A2 có lỗi", label_dx=0.75, label_dy=0.05)
    arrow(ax, L(viet), T(ret, 2.0), rad=0.12)
    arrow(ax, B(clar), L(end), rad=0.25)
    ax.plot([0.25, 0.25], [end[1] + 0.15, gate[1] + 0.1], color=GREEN, linewidth=1.5, zorder=1)
    ax.plot([0.25, gate[0]], [gate[1] + 0.1] * 2, color=GREEN, linewidth=1.5, zorder=1)
    arrow(ax, (0.25, end[1] + 0.15), (end[0], end[1] + 0.15), "reuse / patch", GREEN, label_pos=0.3)
    ax.text(11.25, 3.95, "diagnosis_policy = \"llm\" (topic chat):\nluôn sang retrieve, không rẽ nhánh",
            fontsize=8.5, color=STYLE["gate"][1], va="top", linespacing=1.25)
    return save(fig, "audit_2_graph_io.png")


def figure_retrieval_vectors() -> Path:
    W, H = 16.6, 11.2
    fig, ax = canvas(W, H, "Truy hồi ở sản phẩm: nguồn bằng chứng, vector và công thức xếp hạng",
                     "retrieve.py · kg_service_v3.py · retrieval_service_v3.py · retrieval_ranker.py · learner_overlay.py")
    q = box(ax, 6.2, 8.85, 4.2, 0.85, "câu của người học + trạng thái", kind="store", title_size=10)
    y, h, w = 6.2, 2.05, 3.05
    xs = [0.3, 3.55, 6.8, 10.05, 13.3]
    src = [
        box(ax, xs[0], y, w, h, "Chẩn đoán", "root cause + lỗi\nvăn bản do LLM\n\nkg_depth = 0", kind="llm", body_size=8.6),
        box(ax, xs[1], y, w, h, "KG best-first", "seed: TF-IDF → từ khoá\n→ regex\nPedWeight 1 / 0,7 / 0,3\n2 hop, tối đa 10 nút", body_size=8.6),
        box(ax, xs[2], y, w, h, "Từ khoá IDF", "inverted index\nboost theo CEFR\ntop-8, ≤160 token\nkg_depth = 1", body_size=8.6),
        box(ax, xs[3], y, w, h, "Dense MiniLM", "384 chiều, chuẩn hoá\nroute topic: cos ≥ 0,40\nkhông route: quét toàn bộ\n+ centrality, community", body_size=8.6),
        box(ax, xs[4], y, w, h, "L2 ngoài", "tài liệu nội bộ, Tavily\nkhi <3 bằng chứng\nhoặc regex \"today/news\"\nkg_depth = 3", kind="full", body_size=8.6),
    ]
    for b in src:
        arrow(ax, B(q), T(b), color=GREY)
    merge = box(ax, 0.3, 5.2, 16.05, 0.55, "Gộp ứng viên, khử trùng theo item_id (giữ depth nông nhất, cos cao nhất)", kind="node", title_size=9.5)
    fusion = box(ax, 0.6, 3.05, 5.0, 1.65, "Fusion",
                 "s = 0,5 / (1 + depth) + 0,3 · cos + 0,2 · e^(−0,01 · t)\n⚠ depth của KG bị rơi, luôn = 1\n⚠ t = số lượt của phiên, không phải tuổi item",
                 kind="gate", body_size=8.4)
    ranker = box(ax, 6.0, 3.05, 4.7, 1.65, "Online pairwise ranker",
                 "12 đặc trưng · trộn 0,42\nhọc từ nhãn yếu, chỉ trong RAM\n⚠ không nằm trong policy version",
                 kind="gate", body_size=8.6)
    overlay = box(ax, 11.1, 3.05, 5.2, 1.65, "Learner overlay (read / primary)",
                  "0,50·rel + 0,25·(1−mastery) + 0,15·forget\n+ 0,10·error − 0,20·(1−prereq)\n⚠ error, prereq chưa có dữ liệu thật",
                  kind="gate", body_size=8.4)
    for b in src:
        arrow(ax, B(b), (b[0] + b[2] / 2, merge[1] + merge[3]), color=GREY)
    arrow(ax, (fusion[0] + fusion[2] / 2, merge[1]), T(fusion))
    arrow(ax, R(fusion), L(ranker))
    arrow(ax, R(ranker), L(overlay))
    top = box(ax, 11.1, 1.2, 5.2, 1.25, "Chọn top 2–9", "ngân sách theo độ phức tạp câu hỏi\nrapid: bớt 1 đoạn", body_size=8.6)
    prompt = box(ax, 6.0, 1.2, 4.7, 1.25, "System prompt", "persona, CEFR, cá nhân hoá,\ncontext, lỗi, gợi ý", kind="llm", body_size=8.6)
    box(ax, 0.6, 1.2, 5.0, 1.25, "Ngân sách danh nghĩa 240 ms",
                 "KG 120 · vector 80 · fusion 40\n⚠ L2 được chờ thêm tới 5.000 ms", kind="note", body_size=8.6)
    arrow(ax, B(overlay), T(top))
    arrow(ax, L(top), R(prompt))
    ax.text(W / 2, 0.55, "Khi route được topic: chỉ giữ bằng chứng chẩn đoán + dense, bỏ KG expansion và từ khoá.",
            ha="center", fontsize=9.5, color=MUTED)
    return save(fig, "audit_3_retrieval_vectors.png")


def figure_cache_reality() -> Path:
    W, H = 16.0, 11.6
    fig, ax = canvas(W, H, "Cổng cache: thiết kế và những gì chạy được ở production",
                     "mọi nhãn ⚠ đã tái hiện bằng probe gọi code thật (không LLM, không Redis)")
    req = box(ax, 0.4, 9.15, 5.6, 1.0, "request", "câu · level · epoch · HMAC user", "store")
    guard = box(ax, 0.4, 7.7, 5.6, 1.0, "điều kiện tiên quyết", "có user scope, đọc được epoch người học", "gate")
    l0 = box(ax, 0.4, 6.2, 5.6, 1.05, "L0: khoá chính xác", "⚠ không có session / lịch sử / topic trong khoá", "gate")
    cert = box(ax, 0.4, 4.7, 5.6, 1.05, "decide_l1_reuse + recheck", "PCC cứng → ρ → token phụ thuộc", "gate")
    reuse = box(ax, 0.4, 3.25, 2.65, 1.0, "REUSE", "chạy thật", "reuse")
    full = box(ax, 3.35, 3.25, 2.65, 1.0, "FULL", "chạy thật", "full")
    for up, down in ((req, guard), (guard, l0), (l0, cert)):
        arrow(ax, B(up), T(down))
    arrow(ax, B(cert, -1.3), T(reuse))
    arrow(ax, B(cert, 1.3), T(full))

    l1 = box(ax, 6.7, 6.2, 3.9, 1.05, "L1: bucket khái niệm", "ghi và tìm ứng viên: có chạy")
    r1 = box(ax, 6.7, 4.45, 1.85, 1.2, "L1 reuse", "cần cùng câu\n⇒ cùng khoá\n⇒ bị loại", "full", title_size=9.5, body_size=7.8)
    p1 = box(ax, 8.75, 4.45, 1.85, 1.2, "L1 patch", "slot vá = [ ]\n⇒ luôn bị\ntừ chối", "full", title_size=9.5, body_size=7.8)
    arrow(ax, R(l0), L(l1), "trượt")
    arrow(ax, B(l1, -1.0), T(r1), color=RED)
    arrow(ax, B(l1, 1.0), T(p1), color=RED)
    arrow(ax, B(r1), (full[0] + full[2], full[1] + 0.5), color=RED, rad=-0.15)
    arrow(ax, B(p1), (full[0] + full[2], full[1] + 0.25), color=RED, rad=-0.15)

    panel(ax, 11.0, 2.95, 4.75, 7.4, "Kết quả probe")
    rows = [
        ("P1 · khác hội thoại", "\"what about that one?\"\ntrả câu của hội thoại khác", RED),
        ("P2 · diễn đạt lại", "production: full\ncó hint benchmark: patch", RED),
        ("P3 · epoch tăng", "ghi lại vẫn bị từ chối\nsnapshot_changed", RED),
        ("P4 · hai người học", "token evidence dùng chung,\nngười sau mất cache", RED),
        ("P8 · chứng chỉ thật", "evidence_hash, source,\nfreshness đều rỗng", RED),
    ]
    for i, (head, body, color) in enumerate(rows):
        yy = 9.45 - i * 1.3
        ax.text(11.25, yy, head, fontsize=9.6, fontweight="bold", color=color, va="center")
        ax.text(11.25, yy - 0.5, body, fontsize=8.7, color=MUTED, va="center", linespacing=1.2)

    ax.text(0.4, 2.3, "Đọc hình này thế nào", fontsize=10.5, fontweight="bold", color=TEXT)
    ax.text(0.4, 1.45,
            "Ở production, tầng cache thực chất là L0 cho cùng một người hỏi lại đúng câu cũ. L1, patch và kiểm evidence "
            "chỉ phát huy khi benchmark\nbơm state_hints. Số \"unsafe acceptance 0/62\" và \"L1 −73% token\" đo đường benchmark, "
            "không được dùng làm bằng chứng về production.\nHai lỗi P3, P4 an toàn (từ chối thừa, tốn thêm token); "
            "riêng P1 là lỗi sai nội dung vì trả câu của ngữ cảnh khác.",
            fontsize=9.5, color=MUTED, va="center", linespacing=1.45)
    return save(fig, "audit_4_cache_reality.png")


def figure_lineage() -> Path:
    W, H = 16.0, 10.6
    fig, ax = canvas(W, H, "RAG, CAG và TRACE-CAG: giống gì, khác gì, thực sự thừa kế từ đâu",
                     "TRACE-CAG dùng đường RAG để dựng câu trả lời và thêm bộ điều khiển tái dùng; không nạp trước kho tri thức như CAG")
    cols = [(0.3, "RAG"), (5.65, "CAG (Chan et al., 2024)"), (11.0, "TRACE-CAG")]
    for x, head in cols:
        panel(ax, x, 3.65, 4.95, 5.8, head)

    x = 0.65
    q = box(ax, x, 7.75, 4.25, 0.75, "câu hỏi", kind="store", title_size=10)
    r = box(ax, x, 6.45, 4.25, 0.9, "truy hồi mỗi lần hỏi", "index ngoài ngữ cảnh", body_size=8.6)
    c = box(ax, x, 5.25, 4.25, 0.8, "ghép top-k vào prompt", title_size=10)
    g = box(ax, x, 3.95, 4.25, 0.9, "LLM sinh", "trả phí cho mọi lần hỏi", "llm", body_size=8.6)
    for a, b_ in ((q, r), (r, c), (c, g)):
        arrow(ax, B(a), T(b_))

    x = 6.0
    k = box(ax, x, 7.75, 4.25, 0.75, "toàn bộ kho tri thức", kind="store", title_size=10)
    p = box(ax, x, 6.45, 4.25, 0.9, "nạp trước, một lần", "kho phải vừa ngữ cảnh", body_size=8.6)
    kv = box(ax, x, 5.25, 4.25, 0.8, "cache KV của mô hình", kind="store", title_size=10)
    g2 = box(ax, x, 3.95, 4.25, 0.9, "câu hỏi → LLM", "không truy hồi lúc hỏi", "llm", body_size=8.6)
    for a, b_ in ((k, p), (p, kv), (kv, g2)):
        arrow(ax, B(a), T(b_))

    x = 11.35
    q3 = box(ax, x, 7.75, 4.25, 0.75, "câu hỏi + trạng thái người học", kind="store", title_size=9.5)
    gate = box(ax, x, 6.45, 4.25, 0.9, "cổng chứng nhận", "L0 / L1 · PCC · ρ · phụ thuộc", "gate", body_size=8.6)
    hit = box(ax, x, 5.25, 1.9, 0.8, "tái dùng", kind="reuse", title_size=10)
    miss = box(ax, x + 2.15, 5.25, 2.1, 0.8, "đường RAG", kind="full", title_size=10)
    g3 = box(ax, x, 3.95, 4.25, 0.9, "câu trả lời + chứng chỉ κ", "ghi lại để lần sau kiểm", "llm", body_size=8.6)
    arrow(ax, B(q3), T(gate))
    arrow(ax, B(gate, -1.15), T(hit), color=GREEN)
    arrow(ax, B(gate, 1.15), T(miss), color=RED)
    arrow(ax, B(hit), T(g3, -1.15), color=GREEN)
    arrow(ax, B(miss), T(g3, 1.15), color=RED)

    panel(ax, 0.3, 0.3, 15.65, 3.1, "Thừa kế thực tế của TRACE-CAG")
    items = [
        ("Từ RAG (cơ chế):", "truy hồi lúc hỏi rồi đưa bằng chứng vào prompt. Đây là toàn bộ đường dựng lại L2."),
        ("Từ CAG (chỉ tiền đề):", "không tính lại điều đã tính. Không nạp trước kho tri thức; nhánh KV cục bộ là tuỳ chọn, mặc định tắt."),
        ("Mượn từ nghiên cứu khác:", "BM25, RRF, cross-encoder, IRCoT (chỉ đường benchmark), FSRS, GLiNER."),
        ("Phần tự xây:", "chứng chỉ khả nhận, PCC, SCAR-L1, chỉ mục phụ thuộc ngược, vá có hậu điều kiện, cá nhân hoá theo trạng thái."),
    ]
    for i, (head, body) in enumerate(items):
        yy = 2.55 - i * 0.56
        ax.text(0.65, yy, head, fontsize=10, fontweight="bold", color=TEXT, va="center")
        ax.text(4.05, yy, body, fontsize=10, color=MUTED, va="center")
    return save(fig, "audit_5_rag_cag_tracecag.png")


# ---------------------------------------------------------------------------
# Overview figures: blue = retrieval / generation / app cache, teal = knowledge
# graph, orange = TRACE-CAG decision. The decision edges follow edges.py: L0 and
# L1 (reuse or patch) end the graph with 0 LLM calls; only L2 rebuilds.
# ---------------------------------------------------------------------------
BLUE, TEAL, ORANGE = "#1D4ED8", "#0F766E", "#EA580C"
STYLE.update({
    "blue": ("#FFFFFF", BLUE),
    "teal": ("#FFFFFF", TEAL),
    "trace": ("#FFF7ED", ORANGE),
})


def badge(ax, x, y, label, color, r=0.2):
    ax.add_patch(plt.Circle((x, y), r, facecolor=color, edgecolor="white", linewidth=1.2, zorder=5))
    ax.text(x, y, label, ha="center", va="center", fontsize=9.5 if r < 0.25 else 11.5,
            fontweight="bold", color="white", zorder=6)


def step(ax, x, y, w, h, n, title, body="", kind="blue", body_size=8.4, title_size=10.5, dashed=False):
    b = box(ax, x, y, w, h, title, body, kind, dashed=dashed, title_size=title_size, body_size=body_size)
    badge(ax, x + 0.26, y + h - 0.26, str(n), STYLE[kind][1])
    return b


def zone(ax, x, y, w, h, n, head, color=BLUE):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                facecolor="#F8FAFF", edgecolor=color, linewidth=1.2, alpha=1, zorder=0))
    badge(ax, x + 0.38, y + h - 0.38, str(n), color, r=0.27)
    ax.text(x + 0.8, y + h - 0.38, head, ha="left", va="center", fontsize=13, fontweight="bold", color=color)


def path(ax, pts, color, dashed=False, label="", label_at=None):
    style = (0, (4, 3)) if dashed else "solid"
    xs, ys = zip(*pts[:-1])
    ax.plot(xs, ys, color=color, linewidth=1.6, linestyle=style, zorder=1, solid_capstyle="round")
    arrow(ax, pts[-2], pts[-1], color=color, dashed=dashed)
    if label and label_at:
        ax.text(*label_at, label, ha="center", va="center", fontsize=8.8, fontweight="bold", color=color,
                zorder=4, bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none"))


def color_legend(ax, x, y, items, w=4.3):
    h = 0.5 + 0.42 * len(items)
    ax.add_patch(FancyBboxPatch((x, y - h), w, h, boxstyle="round,pad=0.02,rounding_size=0.1",
                                facecolor="white", edgecolor=BLUE, linewidth=1.1, linestyle=(0, (4, 3)), zorder=2))
    ax.text(x + w / 2, y - 0.28, "CHÚ THÍCH", ha="center", va="center", fontsize=10, fontweight="bold",
            color=TEAL, zorder=3)
    for i, (color, label) in enumerate(items):
        yy = y - 0.7 - i * 0.42
        ax.add_patch(FancyBboxPatch((x + 0.25, yy - 0.1), 0.5, 0.2, boxstyle="round,pad=0.01,rounding_size=0.05",
                                    facecolor=color, edgecolor=color, zorder=3))
        ax.text(x + 0.95, yy, label, fontsize=9.2, color=TEXT, va="center", zorder=3)


def branch(ax, x, y, w, h, letter, title, body):
    b = box(ax, x, y, w, h, "", kind="trace")
    badge(ax, x + 0.34, y + h / 2, letter, ORANGE, r=0.25)
    ax.text(x + 0.72, y + h - 0.27, title, ha="left", va="center", fontsize=10.8, fontweight="bold",
            color=ORANGE, zorder=3)
    ax.text(x + 0.72, y + h - 0.55, body, ha="left", va="top", fontsize=8.6, color=TEXT, zorder=3, linespacing=1.2)
    return b


def card(ax, x, y, w, h, n, title, body, kind="blue"):
    b = box(ax, x, y, w, h, "", kind=kind)
    badge(ax, x + 0.27, y + h - 0.27, str(n), STYLE[kind][1])
    small = h < 2.0
    ax.text(x + w / 2, y + h - (0.62 if small else 0.85), title, ha="center", va="center", fontsize=10.3, fontweight="bold",
            color=TEXT, zorder=3, linespacing=1.15)
    if body:
        body_y = y + h - 1.6 if h > 3.0 else y + (0.36 if small else 0.45)
        ax.text(x + w / 2, body_y, body, ha="center", va="center", fontsize=8.3, color=MUTED, zorder=3,
                linespacing=1.15)
    return b


def figure_overview() -> Path:
    W, H = 20.4, 12.4
    fig, ax = canvas(W, H, "TRACE-CAG tổng quát: chuẩn bị tri thức và định tuyến câu trả lời",
                     "offline dựng đồ thị và chỉ mục một lần; online cổng RAPID chọn L0 / L1 / L2 cho từng lượt hỏi")

    zone(ax, 0.25, 6.45, 19.9, 4.75, 1, "Giai đoạn offline — chuẩn bị tri thức")
    w, gap, y, h = 2.15, 0.3, 8.3, 2.05
    specs = [
        ("Tài liệu nguồn", "giáo trình, ngữ pháp,\ntừ điển mở", "blue"),
        ("Làm sạch và\nchia đoạn", "chuẩn hoá, tách\nđoạn có nguồn", "blue"),
        ("Chuẩn bị dữ liệu\nkhái niệm", "CEFR, nhãn kỹ năng,\nví dụ", "teal"),
        ("Khái niệm và\nquan hệ", "tiên quyết, liên quan,\nlỗi thường gặp", "teal"),
        ("Đồ thị tri thức\n(Kuzu)", "18.320 khái niệm\n55.506 cạnh", "teal"),
        ("Chỉ mục đồ thị", "seed TF-IDF,\nbest-first 2 hop", "teal"),
        ("Chỉ mục văn bản\n/ BM25", "inverted index,\nboost theo CEFR", "blue"),
        ("Chỉ mục vector\n/ Dense", "MiniLM 384 chiều,\nchuẩn hoá", "blue"),
    ]
    off = []
    for i, (title, body, kind) in enumerate(specs):
        b = card(ax, 0.55 + i * (w + gap), y, w, h, i + 1, title, body, kind)
        off.append(b)
        if i:
            arrow(ax, R(off[i - 1]), L(b), color=BLUE)

    note = box(ax, 6.4, 6.75, 7.0, 0.95, "TRACE-CAG lưu câu trả lời, bằng chứng và chứng chỉ\nở tầng ứng dụng "
               "(Redis), kèm chỉ mục phụ thuộc ngược", kind="trace", dashed=True, title_size=10)
    ax.texts[-1].set_color(ORANGE)
    for b in (off[2], off[5], off[6]):
        bx = b[0] + b[2] / 2
        side = note[0] if bx < note[0] + note[2] / 2 else note[0] + note[2]
        path(ax, [(side, note[1] + note[3] / 2), (bx, note[1] + note[3] / 2), (bx, b[1])], ORANGE, dashed=True)
    for b in (off[3], off[4]):
        bx = b[0] + b[2] / 2
        ax.plot([bx, bx], [b[1], note[1] + note[3]], color=TEAL, linewidth=1.4, linestyle=(0, (2, 2)), zorder=1)

    zone(ax, 0.25, 0.15, 19.9, 6.05, 2, "Giai đoạn online — định tuyến và trả lời")
    y2, h2, w2 = 2.85, 2.3, 2.05
    q = card(ax, 0.55, y2, w2, h2, 1, "Truy vấn\nngười dùng", "Flutter / Web,\nchữ hoặc giọng nói")
    norm = card(ax, 2.95, y2, w2, h2, 2, "Chuẩn hoá\nvà tạo khoá", "MD5(HMAC user ‖\ncâu ‖ level) + epoch")
    intent = card(ax, 5.35, y2, w2, h2, 3, "Ý định, khái\nniệm và hồ sơ", "profile, lịch sử,\nepoch người học")
    gate = card(ax, 7.75, y2, w2, h2, 4, "Cổng RAPID\nL0 → PCC →\nSCAR-L1", "cache_gate_node")
    for a, b in ((q, norm), (norm, intent), (intent, gate)):
        arrow(ax, R(a), L(b), color=BLUE)

    bx, bw = 10.45, 4.55
    a_ = branch(ax, bx, 4.55, bw, 0.95, "A", "L0 — Khớp chính xác", "Trả câu trả lời đã lưu · 0 lời gọi LLM")
    b_ = branch(ax, bx, 3.2, bw, 1.15, "B", "L1 — Tái dùng hoặc vá",
                "Kiểm trạng thái, ρ và phụ thuộc\nVá theo slot · 0 lời gọi LLM")
    c_ = branch(ax, bx, 1.95, bw, 0.95, "C", "L2 — Dựng lại từ bằng chứng", "Truy hồi bằng chứng rồi sinh câu trả lời")

    gx = gate[0] + gate[2] + 0.28
    gy = gate[1] + gate[3] / 2
    ax.plot([gate[0] + gate[2], gx], [gy, gy], color=BLUE, linewidth=1.6, zorder=1)
    for br in (a_, b_, c_):
        path(ax, [(gx, gy), (gx, br[1] + br[3] / 2), (br[0], br[1] + br[3] / 2)], BLUE)

    gen = card(ax, 15.45, 0.55, 2.3, 2.0, 5, "Truy hồi + LLM", "KG ∥ BM25 ∥ dense → top 2–9\nqwen3.8-27b · ghi cache")
    ans = card(ax, 18.0, 2.85, 1.9, 2.65, 6, "Câu trả lời", "SSE: chữa lỗi,\nđiểm, gợi ý")
    cy = c_[1] + c_[3] / 2
    path(ax, [R(c_), (15.2, cy), (15.2, gen[1] + 1.0), (gen[0], gen[1] + 1.0)], BLUE)
    path(ax, [R(gen), (ans[0] + ans[2] / 2, gen[1] + 1.0), B(ans)], BLUE)
    path(ax, [R(a_), (ans[0] + ans[2] / 2, a_[1] + a_[3] / 2), T(ans)], BLUE)
    arrow(ax, R(b_), (ans[0], b_[1] + b_[3] / 2), color=BLUE)

    path(ax, [B(off[7]), (off[7][0] + off[7][2] / 2, 6.05), (17.1, 6.05), (17.1, gen[1] + gen[3])], BLUE)
    path(ax, [B(off[6]), (off[6][0] + off[6][2] / 2, 5.8), (16.3, 5.8), (16.3, gen[1] + gen[3])], BLUE, dashed=True)
    path(ax, [B(note), (note[0] + note[2] / 2, 5.95), (gate[0] + gate[2] / 2, 5.95), T(gate)], TEAL, dashed=True)

    kg = box(ax, 5.2, 0.5, 3.6, 1.05, "Mở rộng KG và chẩn đoán", "kg_expand ∥ diagnose ∥ JIT", kind="teal",
             dashed=True, title_size=10, body_size=8.4)
    path(ax, [B(intent), (intent[0] + intent[2] / 2, kg[1] + kg[3])], TEAL, dashed=True)
    path(ax, [R(kg), (9.85, kg[1] + kg[3] / 2), (9.85, c_[1] + 0.25), (c_[0], c_[1] + 0.25)], TEAL, dashed=True)
    ax.text(9.72, 1.3, "chỉ nhánh C", fontsize=8.4, color=TEAL, va="center", ha="right")

    color_legend(ax, 0.55, 1.95, [(BLUE, "Truy hồi, sinh và cache ứng dụng"), (TEAL, "Đồ thị tri thức"),
                                    (ORANGE, "Nhánh quyết định TRACE-CAG")], w=4.4)
    return save(fig, "audit_6_tracecag_overview.png")


def figure_core() -> Path:
    W, H = 17.6, 10.4
    fig, ax = canvas(W, H, "TRACE-CAG thuần: cổng chứng nhận quyết định tái dùng hay dựng lại",
                     "cache_gate_node → edges.route_after_cache · reuse / patch kết thúc graph, chỉ full mới truy hồi và gọi LLM")

    q = card(ax, 0.4, 6.9, 2.6, 1.45, 1, "Lượt hỏi", "câu · level · hồ sơ · epoch")
    key = card(ax, 0.4, 4.9, 2.6, 1.45, 2, "Khoá L0", "MD5(HMAC user ‖ câu ‖ level)")
    pre = card(ax, 0.4, 2.9, 2.6, 1.45, 3, "Điều kiện", "có user scope, đọc được epoch")
    arrow(ax, B(q), T(key), color=BLUE)
    arrow(ax, B(key), T(pre), color=BLUE)

    store = box(ax, 0.4, 0.45, 2.6, 1.85, "Cache ứng dụng", "Redis: câu trả lời,\nbucket L1, chứng chỉ κ,\nchỉ mục phụ thuộc ngược",
                kind="store", title_size=10, body_size=8.2)

    gate = box(ax, 3.7, 2.9, 3.3, 5.45, "", kind="trace")
    badge(ax, gate[0] + 0.27, gate[1] + gate[3] - 0.27, "4", ORANGE)
    ax.text(gate[0] + gate[2] / 2, gate[1] + gate[3] - 0.32, "Cổng RAPID", ha="center", va="center",
            fontsize=12, fontweight="bold", color=TEXT, zorder=3)
    for i, (head, body) in enumerate((("L0", "khớp chính xác khoá"),
                                       ("PCC", "điều kiện cứng: level,\nepoch, phụ thuộc còn hạn"),
                                       ("ρ", "rủi ro tái dùng\ndưới ngưỡng"),
                                       ("SCAR-L1", "bucket khái niệm,\nreuse hoặc vá slot"))):
        yy = 7.4 - i * 1.15
        ax.text(gate[0] + 0.25, yy, head, fontsize=10.5, fontweight="bold", color=ORANGE, va="top", zorder=3)
        ax.text(gate[0] + 1.3, yy, body, fontsize=8.6, color=TEXT, va="top", zorder=3, linespacing=1.15)
    path(ax, [R(pre), L(gate, -1.6)], BLUE)
    path(ax, [(store[0] + store[2], store[1] + store[3] / 2), (gate[0] + gate[2] / 2, store[1] + store[3] / 2),
              B(gate)], GREY, dashed=True, label="đọc ứng viên + κ", label_at=(5.0, store[1] + store[3] / 2))

    bx, bw = 8.0, 4.6
    a_ = branch(ax, bx, 7.2, bw, 1.15, "A", "L0 — Khớp chính xác", "Trả câu đã lưu · 0 lời gọi LLM")
    b_ = branch(ax, bx, 5.2, bw, 1.55, "B", "L1 — Tái dùng hoặc vá",
                "PCC + ρ đạt, phụ thuộc chưa đổi\nVá theo slot có hậu điều kiện\n0 lời gọi LLM")
    c_ = branch(ax, bx, 2.9, bw, 1.85, "C", "L2 — Dựng lại (full)",
                "trượt L0, L1 bị từ chối\nhoặc snapshot đã đổi\n→ đường RAG bên dưới")
    gx = gate[0] + gate[2] + 0.3
    gy = gate[1] + gate[3] / 2
    ax.plot([gate[0] + gate[2], gx], [gy, gy], color=ORANGE, linewidth=1.6, zorder=1)
    path(ax, [(gx, gy), (gx, a_[1] + a_[3] / 2), L(a_)], GREEN, label="trúng", label_at=(gx, 6.95))
    path(ax, [(gx, gy), (gx, b_[1] + b_[3] / 2), L(b_)], GREEN)
    path(ax, [(gx, gy), (gx, c_[1] + c_[3] / 2), L(c_)], RED, label="process", label_at=(gx, 4.3))

    rx = 13.3
    ret = card(ax, bx, 0.45, 2.15, 1.85, 5, "Truy hồi", "KG ∥ dense ∥ L2\n→ fusion → overlay")
    gen = card(ax, bx + 2.45, 0.45, 2.15, 1.85, 6, "Sinh + ghi", "LLM, rồi ghi câu\n+ chứng chỉ κ", kind="llm")
    arrow(ax, (ret[0] + ret[2] / 2, c_[1]), T(ret), color=RED)
    arrow(ax, R(ret), L(gen), color=BLUE)
    path(ax, [B(gen), (gen[0] + gen[2] / 2, 0.22), (store[0] + store[2] / 2, 0.22), B(store)], GREY, dashed=True,
         label="ghi cache + phụ thuộc", label_at=(5.2, 0.22))

    ans = card(ax, rx, 4.75, 3.9, 3.6, 7, "Câu trả lời", "SSE: chữa lỗi, điểm, gợi ý\ncache_hit = true ở A, B",
               kind="reuse")
    arrow(ax, R(a_), (rx, a_[1] + a_[3] / 2), color=GREEN)
    arrow(ax, R(b_), (rx, b_[1] + b_[3] / 2), color=GREEN)
    path(ax, [R(gen), (12.95, gen[1] + gen[3] / 2), (12.95, 5.1), (rx, 5.1)], BLUE)

    color_legend(ax, rx, 4.35, [(BLUE, "Truy hồi, sinh"), (GREEN, "Tái dùng an toàn"), (RED, "Dựng lại"),
                                (ORANGE, "Quyết định TRACE-CAG")], w=3.9)
    inv = box(ax, rx, 0.45, 3.9, 1.3, "Vô hiệu hoá", "epoch tăng hoặc bằng chứng đổi\n→ phụ thuộc ngược gạch mục cũ",
              kind="trace", dashed=True, title_size=10, body_size=8.4)
    ax.texts[-2].set_color(ORANGE)
    return save(fig, "audit_7_tracecag_core.png")

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for make in (figure_end_to_end, figure_graph_io, figure_retrieval_vectors, figure_cache_reality, figure_lineage,
                 figure_overview, figure_core):
        p = make()
        assert p.exists() and p.stat().st_size > 20_000, f"{p.name} was not rendered"
        print(f"wrote {p.name} ({p.stat().st_size // 1024} KB)")
