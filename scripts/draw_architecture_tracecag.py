"""Kiến trúc tổng thể TRACE-CAG, hai bản:

python scripts/draw_architecture_tracecag.py info [out.png]   # thêm dải thông tin vào phần trống
python scripts/draw_architecture_tracecag.py fit  [out.png]   # không thêm gì, giãn bố cục cho vừa khung 16:9

Nội dung theo writing_outputs/20261002_kien_truc_tracecag/ (kientruc.tex + figma/01,04,07,08,09), đối chiếu mã 2026-10-22.
"""
import sys
from pathlib import Path

from handdrawn import GRAY, INK, ORANGE, RED, ROOT, Canvas, render
from tracecag_vi import TR_VI

LX, RX, LW, RW = 420, 940, 440, 570
GREEN = "#2f9e44"

# Ym: đỉnh khung ai-service; Hm: cao khung; bhl/pl: cao hộp và bước hàng bên trái; bhr/pr: bên phải
MODES = {
    "info": dict(Ym=35, Hm=740, bhl=70, pl=94, bhr=90, pr=120, extra=True, H=1125),
    "fit": dict(Ym=40, Hm=900, bhl=90, pl=126, bhr=102, pr=154, extra=False, H=1125),
    "slide": dict(Ym=35, Hm=740, bhl=70, pl=94, bhr=90, pr=120, extra=False, H=960),
}

STRIP = [
    ("three axes", ["reuse controller → cost · speed", "rebuild path → accuracy", "certificate κ → reuse stays safe"]),
    ("when it goes full", ["a hard dimension differs (PCC)", "concept overlap < 0.50 · entry past TTL", "ρ > 0.55 · a required dimension missing"]),
    ("life of an entry", ["write → L0 · L1 too if PCC-stable", "TTL 30–60 min · bucket TTL 2 h", "dependency changes → evicted"]),
]


def build(mode: str, lang: str = "en") -> Canvas:
    m = MODES[mode]
    Ym, Hm, bhl, pl, bhr, pr = m["Ym"], m["Hm"], m["bhl"], m["pl"], m["bhr"], m["pr"]
    Ys = Ym + 55
    sub_h = Hm - 75
    sub_b = Ys + sub_h
    yb = Ym + Hm + 50
    c = Canvas(2000, m["H"], "playpen" if lang == "vi" else "gaegu")
    c.tr = TR_VI if lang == "vi" else {}
    c.fs = 0.8 if lang == "vi" else 1.0

    # khung ai-service
    c.rect(350, Ym, 1220, Hm, "#fff", INK, 4, 20)
    c.badge(362, Ym + 7, "python", 34)
    c.text(412, Ym + 39, "ai-service · trace-cag", 36)

    # reuse controller
    c.rect(380, Ys, 500, sub_h, "#fff", INK, 3.5, 20, False, "14 10")
    c.text(410, Ys + 52, "reuse controller", 40)
    c.text(850, Ys + 52, "L0 · L1", 30, ORANGE, "end", 400)
    ly = [Ys + 75 + i * pl for i in range(5)]
    rows = [
        ("gray", "input_node", "profile · history · learner epoch"),
        None,
        ("pink", "PCC · hard gate", "any mismatch = full"),
        ("pink", "SCAR · risk ρ", "ρ ≤ 0.25 reuse · ρ ≤ 0.55 patch"),
        ("pink", "recheck dependencies", "versions at serve time"),
    ]
    for y, row in zip(ly, rows):
        if row:
            c.box(LX, y, LW, bhl, row[0], row[1], row[2], None, 38, 25, True)
        else:
            c.box(LX, y, 215, bhl, "yellow", "L0 exact key", "md5(user·query·level)", None, 36, 21, True)
            c.box(LX + 225, y, 215, bhl, "yellow", "L1 state bucket", "intent·epoch·history", None, 36, 21, True)
    for a, b in zip(ly, ly[1:]):
        c.down(LX + LW / 2, a + bhl, b)
    cy_ = ly[-1] + bhl + 29
    for i, (theme, s) in enumerate((("green", "reuse"), ("yellow", "patch"), ("orange", "full"))):
        c.box(LX + i * 155, cy_, 130, 52, theme, s, None, None, 36)
    c.text(LX, cy_ + 52 + 34, "reuse · patch → no llm call", 28, GREEN, "start", 400)

    # rebuild path
    c.rect(910, Ys, 630, sub_h, "#fff", INK, 3.5, 20, False, "14 10")
    c.text(940, Ys + 52, "rebuild path", 40)
    c.text(1510, Ys + 52, "L2 · full", 30, ORANGE, "end", 400)
    items = [
        ("blue", "kg_diagnose", "kg_expand ∥ diagnose ∥ soft graph"),
        ("blue", "hybrid retrieval", "BM25 ∥ dense → RRF → cross-encoder → 5"),
        ("purple", "ircot bridge", "llm names entity → search corpus → top-2"),
        ("green", "reader", "qwen3.8-27b · think low · no abstain"),
        ("yellow", "write cache + κ", "only if the quality gate passes"),
    ]
    ry = [Ys + 75 + i * pr for i in range(5)]
    for (theme, t, sub), y in zip(items, ry):
        c.box(RX, y, RW, bhr, theme, t, sub, None, 40, 26, True)
    for a, b in zip(ry, ry[1:]):
        c.down(RX + RW / 2, a + bhr, b)
    fy = cy_ + 26
    c.poly([(LX + 2 * 155 + 130, fy), (895, fy), (895, ry[0] + bhr / 2), (938, ry[0] + bhr / 2)], ORANGE)

    # external · data
    c.text(1785, Ys + 52, "external · data", 30, GRAY, "middle", 400)
    c.box(1620, ry[0] - 5, 330, bhr + 10, "yellow", "kuzu kg", "kg_expand", None, 38, 25, True)
    c.box(1620, ry[1], 330, bhr, "gray", "tavily", "web search · chat path", None, 38, 25, True)
    c.box(1620, ry[2], 330, ry[3] + bhr + 20 - ry[2], "orange", "groq", "ircot · reader", "groq", 44, 26)
    c.box(1620, ry[4], 330, bhr, "yellow", "mongodb", "chat · evidence spool", "mongodb", 38, 25, True)
    for y in [r + bhr / 2 for r in ry]:
        c.arrow((1510, y), (1618, y), None, ORANGE, 4, "14 10", True, 18)

    # client · gateway · backend (cột trái)
    fl = Ym + 60
    ng = fl + (160 if not m["extra"] else 160) if mode == "info" else fl + 190
    bk = ng + 155 if mode == "info" else ng + 190
    c.text(50, fl - 17, "client · gateway", 30, GRAY, "start", 400)
    c.box(50, fl, 250, 100, "blue", "flutter app", "chat request", "flutter", 38, 25)
    c.down(175, fl + 100, ng)
    c.box(50, ng, 250, 90, "gray", "nginx", "/api/v1/ai", "nginx", 38, 25)
    c.box(50, bk, 250, 100, "green", "backend", "learner epoch · overlay", "fastapi", 38, 25)
    c.arrow((300, ng + 65), (418, ly[0] + 25), (360, ly[0] + 25))
    c.arrow((300, bk + 85), (418, ly[0] + 47), (360, ly[0] + 47))

    # redis, vô hiệu hoá, chứng chỉ
    c.box(50, yb, 250, 100, "gray", "content update", "kg · policy · evidence", None, 36, 25)
    c.box(380, yb, 500, 100, "yellow", "redis", "responses · L1 buckets · reverse index", "redis", 40, 25)
    c.arrow((300, yb + 50), (378, yb + 50), None, RED, 4, "14 10", True, 16)
    c.text(339, yb + 35, "evict", 26, RED, "middle", 400)
    c.arrow((600, sub_b - 2), (600, yb - 2), None, ORANGE, 4, "14 10", True, 16)
    c.text(618, yb - 29, "lookup", 26, ORANGE, "start", 400)
    wy = ry[4] + bhr + 2
    c.arrow((1000, wy), (780, yb - 2), (1000, yb - 30), ORANGE, 4, "14 10", True, 16)
    c.text(770, yb - 20, "write", 26, ORANGE, "end", 400)
    c.rect(910, yb - 5, 660, 110, "#fff", INK, 3.5, 18)
    c.text(940, yb + 33, "certificate κ", 40)
    c.text(1560, yb + 33, "rides on every cache entry", 28, ORANGE, "end", 400)
    c.text(940, yb + 65, "required dims · deps + versions", 28, GRAY, "start", 400)
    c.text(940, yb + 93, "patchable slots · fact hash · source hash", 28, GRAY, "start", 400)
    c.arrow((1225, wy), (1225, yb - 7), None, ORANGE, 4, "14 10", True, 16)
    c.text(1625, yb + 35, "dashed = data / cache flow", 26, GRAY, "start", 400)
    c.text(1625, yb + 71, "solid = control flow", 26, GRAY, "start", 400)
    c.text(1625, yb + 107, "red = invalidation", 26, RED, "start", 400)

    if m["extra"]:
        ys = yb + 130
        for i, (title, lines) in enumerate(STRIP):
            x = 50 + i * 650
            c.rect(x, ys, 600, 150, "#fff", INK, 3.5, 18)
            c.text(x + 30, ys + 42, title, 38)
            for j, line in enumerate(lines):
                c.text(x + 30, ys + 76 + j * 29, line, 27, GRAY, "start", 400)
    return c


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "info"
    out = Path(sys.argv[2] if len(sys.argv) > 2 else ROOT / f"docs/figures/tracecag_architecture_{mode}.png").resolve()
    print(render(build(mode), out, f"tracecag_architecture_{mode}"))
