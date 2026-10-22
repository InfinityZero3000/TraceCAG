"""Pipeline TRACE-CAG một yêu cầu. python scripts/draw_pipeline.py [out.png]

Nội dung theo writing_outputs/20261002_kien_truc_tracecag/final/kientruc.tex (đối chiếu mã 2026-10-22).
"""
import sys
from pathlib import Path

from handdrawn import GRAY, INK, ORANGE, ROOT, Canvas, render
from tracecag_vi import TR_VI

BH, GAP = 70, 26
COLS = [(70, "1 · cache gate", ""), (703, "2 · retrieve", "corpus mode"), (1336, "3 · generate", "")]
CW = 593


def down(c: Canvas, x: float, y1: float, y2: float) -> None:
    c.arrow((x, y1 + 3), (x, y2 - 3), None, INK, 3, "none", True, 14)


def stack(c: Canvas, x: float, items: list, y0: float = 280) -> list[float]:
    """Hộp xếp dọc; trả về toạ độ y đầu của từng hàng. Hàng là dict(h, boxes=[(w, theme, title, sub, badge)])."""
    ys, y = [], y0
    for i, row in enumerate(items):
        ys.append(y)
        n, gap = len(row["boxes"]), 20
        w = (533 - gap * (n - 1)) / n
        for j, (theme, title, sub, badge) in enumerate(row["boxes"]):
            c.box(x + j * (w + gap), y, w, row.get("h", BH), theme, title, sub, badge, row.get("ts", 38), 25)
        if i < len(items) - 1:
            down(c, x + 533 / 2, y + row.get("h", BH), y + row.get("h", BH) + GAP)
        y += row.get("h", BH) + GAP
    return ys


def build(title: bool = True, lang: str = "en") -> Canvas:
    c = Canvas(2000, 1125 if title else 940, "playpen" if lang == "vi" else "gaegu")
    c.tr = TR_VI if lang == "vi" else {}
    c.fs = 0.8 if lang == "vi" else 1.0
    if title:
        c.title(95, 112, "trace-cag · one request")
    else:
        c.dy = -150

    for x, head, tag in COLS:
        c.rect(x, 185, CW, 830, "#fff", INK, 4, 20)
        c.text(x + 30, 245, head, 46)
        if tag:
            c.text(x + CW - 30, 245, tag, 30, ORANGE, "end", 400)
    c.badge(70 + CW - 50, 235, "redis", 32)

    # 1 · cache gate
    x1 = 70 + 30
    stack(c, x1, [
        dict(boxes=[("gray", "input_node", "profile · history · learner epoch", None)]),
        dict(boxes=[("yellow", "L0 exact key", "md5(user‖query‖level)", None), ("yellow", "L1 state bucket", "intent · epoch · history", None)]),
        dict(boxes=[("pink", "PCC · hard gate", "any mismatch = full", None)]),
        dict(boxes=[("pink", "SCAR · risk ρ", "weighted drift score", None)]),
        dict(boxes=[("pink", "recheck dependencies", "versions at serve time", None)]),
    ])
    cx, cy, r = 366, 878, 105
    pt = None
    for t0, t1, col in ((0, 0.25, "#69db7c"), (0.25, 0.55, "#ffd43b"), (0.55, 1, "#ff922b")):
        pt = c.arc(cx, cy, r, t0, t1, col)
    for t, s in ((0.25, "0.25"), (0.55, "0.55")):
        px, py = pt(t)
        c.add(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="7" fill="{INK}"/>')
        c.text(px + (-52 if t < 0.5 else 14), py - 14 if t < 0.5 else py - 10, s, 28, GRAY, "start", 400)
    c.text(cx, cy - 6, "ρ", 54, INK, "middle")
    c.text(cx, cy + 26, "reuse risk", 26, GRAY, "middle", 400)
    for x, theme, s in ((100, "green", "reuse"), (291, "yellow", "patch"), (482, "orange", "full")):
        c.box(x, 950, 150, 52, theme, s, None, None, 36)
    c.text(100, 938, "reuse · patch → answer now, 0 llm calls", 28, "#2f9e44", "start", 400)
    c.poly([(632, 976), (683, 976), (683, 313), (733, 313)], ORANGE)

    # 2 · retrieve
    x2 = 703 + 30
    stack(c, x2, [
        dict(boxes=[("blue", "kg_diagnose", "kg_expand ∥ diagnose ∥ soft graph", None)]),
        dict(boxes=[("gray", "route", "unclear → ask · A1/A2 error → hint", None)]),
        dict(boxes=[("blue", "BM25", "okapi", None), ("blue", "dense", "MiniLM-L6", None)]),
        dict(boxes=[("blue", "RRF · k = 60", "fuse both lists → top-50", None)]),
        dict(boxes=[("blue", "cross-encoder", "ms-marco MiniLM · rerank 50", None)]),
        dict(boxes=[("green", "window = 5", "ranker flat · cover anchors → MMR", None)]),
    ])
    c.text(x2, 900, "corpus: 11,655 passages, one shared pool", 28, GRAY, "start", 400)
    c.text(x2, 940, "chat path: KG + vector + web tiers instead", 28, GRAY, "start", 400)
    c.poly([(1266, 785), (1316, 785), (1316, 313), (1366, 313)], ORANGE)

    # 3 · generate
    x3 = 1336 + 30
    ys = stack(c, x3, [
        dict(boxes=[("purple", "ircot · bridge entity", "llm names the missing link", None)]),
        dict(boxes=[("purple", "search whole corpus", "entity only · top-2 passages", None)]),
        dict(boxes=[("purple", "bridge contract", "drop dupes · must anchor the entity", None)]),
        dict(h=84, boxes=[("green", "reader", "qwen3.8-27b · think low · no abstain", "groq")]),
        dict(h=60, ts=34, boxes=[("green", "answer + decision trace", None, None)]),
        dict(h=90, boxes=[("yellow", "write cache + κ", "only if the quality gate passes", "redis")]),
    ])
    c.text(x3, 945, "κ = deps · patchable slots · hashes", 28, GRAY, "start", 400)

    # feedback: certificate feeds the next request's gate
    c.poly([(1860, ys[-1] + 90 + 4), (1860, 1058), (366, 1058), (366, 1025)], ORANGE)
    c.text(1100, 1046, "κ and dependency edges feed the next request's gate", 30, ORANGE, "middle", 400)
    return c


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "docs/figures/tracecag_pipeline.png").resolve()
    print(render(build(), out, "pipeline"))
