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


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for make in (figure_end_to_end, figure_graph_io, figure_retrieval_vectors, figure_cache_reality, figure_lineage):
        p = make()
        assert p.exists() and p.stat().st_size > 20_000, f"{p.name} was not rendered"
        print(f"wrote {p.name} ({p.stat().st_size // 1024} KB)")
