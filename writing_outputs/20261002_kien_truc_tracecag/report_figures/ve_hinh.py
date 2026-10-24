"""Vẽ các hình kiến trúc TRACE-CAG, viết cho người không đọc mã.

Mỗi khung có một dòng tiếng Việt thường; tên trong mã nằm ở dòng phụ, chữ nhỏ màu xám.
Mọi toạ độ tính bằng cm, trục y hướng xuống; hình lưu ở kích thước in nên LaTeX chèn
không co giãn và chữ in ra đúng FS pt.

Mỗi hình xuất ra:
  hNN_*.pdf          bản cho báo cáo (vector, không tiêu đề: báo cáo đã có chú thích hình)
  chia_se/hNN_*.png  bản để gửi người khác: có tiêu đề, một câu giải thích và nguồn
và hinh_tracecag.tex gồm 13 khối figure.

    ../venv/bin/python writing_outputs/20261002_kien_truc_tracecag/report_figures/ve_hinh.py [tên ...]
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.textpath import TextPath

OUT = Path(__file__).resolve().parent
PNG = OUT / "png"
TEXT_WIDTH_CM = 15.8           # vùng chữ A4 của báo cáo (lề 3 cm và 2,2 cm)
FONT = "Times New Roman"
FS = 10.5                      # chữ chính trong khung
FS_SUB = 8.5                   # dòng phụ: tên trong mã, công thức
FS_EDGE = 9.5                  # nhãn trên mũi tên
FS_FIELD = 7.8                 # tên trường trong bảng dữ liệu
FS_MEAN = 9.0                  # ý nghĩa của trường
CM = 1 / 2.54
MARGIN_CM = 0.2                # lề trắng quanh hình
LINE = "#333333"
SUB_COLOR = "#5A5A5A"
SOURCE = "Nguồn: mã ai-service (api/services/trace_cag/) và bộ benchmark, đối chiếu ngày 22/10/2026."

plt.rcParams.update({"pdf.fonttype": 42, "font.family": FONT, "font.size": FS})

TONES = {
    "plain": ("#FFFFFF", "#333333"),
    "ok": ("#DDF5E1", "#4C9A5B"),
    "warn": ("#FFF3C4", "#C9A227"),
    "bad": ("#FBDAD3", "#C8553D"),
    "patch": ("#FFE9D2", "#D98A3A"),
    "info": ("#EAF4FF", "#6FA8DC"),
    "note": ("#EEE6FF", "#8E6CD6"),
    "muted": ("#F4F4F4", "#9A9A9A"),
}


def text_size(text: str, fs: float = FS) -> tuple[float, float]:
    """(rộng, cao) của một khối chữ nhiều dòng, tính bằng cm."""
    prop = FontProperties(family=FONT, size=fs)
    lines = text.split("\n")
    width_pt = max((TextPath((0, 0), line, size=fs, prop=prop).get_extents().width for line in lines if line), default=0)
    return width_pt / 72 * 2.54, len(lines) * fs * 1.22 / 72 * 2.54


PADS = {"diamond": (0.9, 0.7), "hex": (0.55, 0.2), "io": (0.4, 0.18), "sub": (0.55, 0.18),
        "db": (0.25, 0.42), "dot": (0, 0), "end": (0, 0)}


def node_width(text: str, kind: str = "box", sub: str | None = None) -> float:
    """Bề rộng một ô sẽ có khi vẽ, để xếp một hàng ô cách đều nhau."""
    pad_x = PADS.get(kind, (0.35, 0.18))[0]
    return max(text_size(text)[0], text_size(sub, FS_SUB)[0] if sub else 0.0) + 2 * pad_x


class Node:
    def __init__(self, x: float, y: float, w: float, h: float, kind: str):
        self.x, self.y, self.w, self.h, self.kind = x, y, w, h, kind

    def port(self, side: str) -> tuple[float, float]:
        return {
            "n": (self.x, self.y - self.h / 2),
            "s": (self.x, self.y + self.h / 2),
            "e": (self.x + self.w / 2, self.y),
            "w": (self.x - self.w / 2, self.y),
        }[side]


class Diagram:
    def __init__(self, name: str, w: float, h: float, title: str, lead: str):
        self.name, self.w, self.h, self.title, self.lead = name, w, h, title, lead
        self.fig = plt.figure(figsize=(w * CM, h * CM))
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(h, 0)
        self.ax.axis("off")
        self.nodes: dict[str, Node] = {}
        self.bounds = [math.inf, math.inf, -math.inf, -math.inf]

    def grow(self, x0: float, y0: float, x1: float, y1: float) -> None:
        """Ghi nhận một vùng đã vẽ; khi lưu, khung hình được mở vừa đủ để không cắt gì."""
        b = self.bounds
        b[0], b[1], b[2], b[3] = min(b[0], x0), min(b[1], y0), max(b[2], x1), max(b[3], y1)

    def grow_text(self, x: float, y: float, text: str, fs: float, ha: str = "center") -> None:
        tw, th = text_size(text, fs)
        left = x - tw / 2 if ha == "center" else (x if ha == "left" else x - tw)
        self.grow(left - 0.1, y - th / 2 - 0.05, left + tw + 0.1, y + th / 2 + 0.05)

    # ── nút ─────────────────────────────────────────────────────────────────
    def node(self, key: str, x: float, y: float, text: str, kind: str = "box", tone: str = "plain",
             sub: str | None = None, w: float | None = None) -> Node:
        tw, th = text_size(text)
        sw, sh = text_size(sub, FS_SUB) if sub else (0.0, 0.0)
        gap = 0.06 if sub else 0.0
        pad_x, pad_y = PADS.get(kind, (0.35, 0.18))
        bw = w or max(tw, sw) + 2 * pad_x
        bh = th + sh + gap + 2 * pad_y
        if kind in ("dot", "end"):
            bw = bh = 0.32
        fill, edge = TONES[tone]
        ax, z = self.ax, 3
        if kind in ("box", "sub"):
            ax.add_patch(FancyBboxPatch((x - bw / 2, y - bh / 2), bw, bh, boxstyle="round,pad=0,rounding_size=0.08",
                                        fc=fill, ec=edge, lw=0.8, zorder=z))
            if kind == "sub":
                for dx in (0.15, bw - 0.15):
                    ax.plot([x - bw / 2 + dx] * 2, [y - bh / 2, y + bh / 2], color=edge, lw=0.8, zorder=z + 1)
        elif kind == "round":
            ax.add_patch(FancyBboxPatch((x - bw / 2, y - bh / 2), bw, bh,
                                        boxstyle=f"round,pad=0,rounding_size={min(bh / 2, 0.45)}",
                                        fc=fill, ec=edge, lw=0.8, zorder=z))
        elif kind == "hex":
            c = min(bh / 2, 0.45)
            pts = [(x - bw / 2, y), (x - bw / 2 + c, y - bh / 2), (x + bw / 2 - c, y - bh / 2), (x + bw / 2, y),
                   (x + bw / 2 - c, y + bh / 2), (x - bw / 2 + c, y + bh / 2)]
            ax.add_patch(Polygon(pts, closed=True, fc=fill, ec=edge, lw=0.8, zorder=z))
        elif kind == "io":
            s = 0.2
            pts = [(x - bw / 2 + s, y - bh / 2), (x + bw / 2 + s, y - bh / 2), (x + bw / 2 - s, y + bh / 2),
                   (x - bw / 2 - s, y + bh / 2)]
            ax.add_patch(Polygon(pts, closed=True, fc=fill, ec=edge, lw=0.8, zorder=z))
        elif kind == "db":
            e = 0.22
            ax.add_patch(Rectangle((x - bw / 2, y - bh / 2 + e / 2), bw, bh - e, fc=fill, ec="none", zorder=z))
            for sx in (x - bw / 2, x + bw / 2):
                ax.plot([sx] * 2, [y - bh / 2 + e / 2, y + bh / 2 - e / 2], color=edge, lw=0.8, zorder=z + 1)
            ax.add_patch(Ellipse((x, y + bh / 2 - e / 2), bw, e, fc=fill, ec=edge, lw=0.8, zorder=z))
            ax.add_patch(Rectangle((x - bw / 2 + 0.01, y), bw - 0.02, bh / 2 - e / 2, fc=fill, ec="none", zorder=z))
            ax.add_patch(Ellipse((x, y - bh / 2 + e / 2), bw, e, fc=fill, ec=edge, lw=0.8, zorder=z + 1))
        elif kind == "dot":
            ax.add_patch(Ellipse((x, y), bw, bh, fc="#333333", ec="none", zorder=z))
        elif kind == "end":
            ax.add_patch(Ellipse((x, y), bw, bh, fc="white", ec="#333333", lw=0.9, zorder=z))
            ax.add_patch(Ellipse((x, y), bw * 0.55, bh * 0.55, fc="#333333", ec="none", zorder=z + 1))
        if text and kind not in ("dot", "end"):
            shift = 0.1 if kind == "db" else 0.0
            top = y + shift - (th + sh + gap) / 2
            ax.text(x, top + th / 2, text, ha="center", va="center", fontsize=FS, zorder=z + 2, linespacing=1.1)
            if sub:
                ax.text(x, top + th + gap + sh / 2, sub, ha="center", va="center", fontsize=FS_SUB, color=SUB_COLOR,
                        zorder=z + 2, linespacing=1.1)
        node = Node(x, y, bw, bh, kind)
        extra = 0.2 if kind == "io" else 0.0
        self.grow(x - bw / 2 - extra, y - bh / 2, x + bw / 2 + extra, y + bh / 2)
        self.nodes[key] = node
        return node

    def group(self, keys: list[str], title: str, tone: str = "muted", pad: float = 0.3, title_h: float = 0.45,
              bottom: bool = False, title_x: float | None = None) -> tuple[float, float, float, float]:
        """Khung nhóm; tiêu đề ở đáy khi có cạnh đi vào từ phía trên. Trả (x0, y0, x1, y1)."""
        ns = [self.nodes[k] for k in keys]
        x0 = min(n.x - n.w / 2 for n in ns) - pad
        x1 = max(n.x + n.w / 2 for n in ns) + pad
        y0 = min(n.y - n.h / 2 for n in ns) - pad - (0 if bottom else title_h)
        y1 = max(n.y + n.h / 2 for n in ns) + pad + (title_h if bottom else 0)
        fill, edge = TONES[tone]
        self.grow(x0, y0, x1, y1)
        self.ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.12",
                                         fc=fill, ec=edge, lw=0.7, zorder=1))
        ty, va = (y1 - 0.1, "bottom") if bottom else (y0 + 0.1, "top")
        self.ax.text(x0 + 0.2 if title_x is None else title_x, ty, title, ha="left", va=va, fontsize=FS_EDGE,
                     style="italic", zorder=2)
        return x0, y0, x1, y1

    # ── cạnh ────────────────────────────────────────────────────────────────
    def _point(self, ref, side: str | None, other: tuple[float, float]) -> tuple[tuple[float, float], str]:
        if isinstance(ref, tuple):
            return ref, side or "n"
        n = self.nodes[ref]
        if side is None:
            dx, dy = other[0] - n.x, other[1] - n.y
            side = ("s" if dy > 0 else "n") if abs(dy) * 1.6 >= abs(dx) else ("e" if dx > 0 else "w")
        return n.port(side), side

    def edge(self, a, b, text: str = "", dashed: bool = False, src: str | None = None, dst: str | None = None,
             via: list[tuple[float, float]] | None = None, mid: float | None = None, at: float = 0.5,
             label: tuple[float, float] | None = None, head: bool = True) -> None:
        ca = a if isinstance(a, tuple) else (self.nodes[a].x, self.nodes[a].y)
        cb = b if isinstance(b, tuple) else (self.nodes[b].x, self.nodes[b].y)
        p0, s0 = self._point(a, src, via[0] if via else cb)
        p1, s1 = self._point(b, dst, via[-1] if via else ca)
        if via is not None:
            pts = [p0, *via, p1]
        else:
            v0, v1 = s0 in "ns", s1 in "ns"
            if v0 and v1:
                ym = mid if mid is not None else (p0[1] + p1[1]) / 2
                pts = [p0, (p0[0], ym), (p1[0], ym), p1] if abs(p0[0] - p1[0]) > 0.01 else [p0, p1]
            elif not v0 and not v1:
                xm = mid if mid is not None else (p0[0] + p1[0]) / 2
                pts = [p0, (xm, p0[1]), (xm, p1[1]), p1] if abs(p0[1] - p1[1]) > 0.01 else [p0, p1]
            elif v0:
                pts = [p0, (p0[0], p1[1]), p1]
            else:
                pts = [p0, (p1[0], p0[1]), p1]
        xs, ys = zip(*pts)
        self.grow(min(xs), min(ys), max(xs), max(ys))
        self.ax.plot(xs, ys, color=LINE, lw=0.8, ls=(0, (3, 2)) if dashed else "-", zorder=2, solid_capstyle="butt")
        if head:
            self.ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=8, color=LINE,
                                              lw=0.8, shrinkA=0, shrinkB=0, zorder=2))
        if text:
            if label is None:
                seg = [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
                lengths = [math.dist(p, q) for p, q in seg]
                target = sum(lengths) * at
                for (p, q), length in zip(seg, lengths):
                    if target <= length or (p, q) == seg[-1]:
                        t = min(target / length, 1) if length else 0
                        label = (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t)
                        break
                    target -= length
            self.grow_text(label[0], label[1], text, FS_EDGE)
            self.ax.text(*label, text, ha="center", va="center", fontsize=FS_EDGE, zorder=4, linespacing=1.1,
                         bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"))

    def note(self, x: float, y: float, text: str, ha: str = "center", fs: float = FS_EDGE) -> None:
        self.grow_text(x, y, text, fs, ha)
        self.ax.text(x, y, text, ha=ha, va="center", fontsize=fs, style="italic", color="#444444", zorder=4,
                     linespacing=1.1)

    def legend(self, items: list[tuple[str, str]], y: float, x: float = 0.2) -> None:
        """Chú giải màu trên một dòng: (tone, ý nghĩa)."""
        for tone, meaning in items:
            fill, edge = TONES[tone]
            self.ax.add_patch(FancyBboxPatch((x, y - 0.17), 0.5, 0.34, boxstyle="round,pad=0,rounding_size=0.06",
                                             fc=fill, ec=edge, lw=0.8, zorder=3))
            self.ax.text(x + 0.65, y, meaning, ha="left", va="center", fontsize=FS_EDGE, zorder=3)
            x += 0.65 + text_size(meaning, FS_EDGE)[0] + 0.5

    def fit(self) -> None:
        """Đặt khung đúng bằng vùng đã vẽ cộng lề MARGIN_CM, 1 đơn vị = 1 cm, nên không có gì bị cắt."""
        x0, y0, x1, y1 = self.bounds
        x0, y0, x1, y1 = x0 - MARGIN_CM, y0 - MARGIN_CM, x1 + MARGIN_CM, y1 + MARGIN_CM
        self.w, self.h = x1 - x0, y1 - y0
        self.fig.set_size_inches(self.w * CM, self.h * CM)
        self.ax.set_xlim(x0, x1)
        self.ax.set_ylim(y1, y0)

    def save(self) -> Path:
        self.fit()
        path = OUT / f"{self.name}.pdf"
        self.fig.savefig(path)
        PNG.mkdir(exist_ok=True)
        self.fig.savefig(PNG / f"{self.name}.png", dpi=300, facecolor="white")
        plt.close(self.fig)
        return path


# ── sơ đồ tuần tự ──────────────────────────────────────────────────────────
def sequence(name: str, title: str, lead: str, actors: list[tuple[str, str]],
             messages: list[tuple[str, str, str, str]], row: float = 0.62) -> Diagram:
    """actors: (khoá, tên hiển thị). messages: (từ, tới, kiểu, nhãn); kiểu '->' gọi, '-->' trả về, '-)' bất đồng bộ."""
    idx = {k: i for i, (k, _) in enumerate(actors)}
    box_w = [text_size(t)[0] + 0.7 for _, t in actors]
    gaps = [(box_w[i] + box_w[i + 1]) / 2 + 0.3 for i in range(len(actors) - 1)]
    for _ in range(4):
        for frm, to, _, label in messages:
            i, j = sorted((idx[frm], idx[to]))
            if i == j:
                continue
            need = text_size(label, FS_EDGE)[0] + 0.5
            have = sum(gaps[i:j])
            if have < need:
                for k in range(i, j):
                    gaps[k] += (need - have) / (j - i)
    xs = [box_w[0] / 2 + 0.1]
    for g in gaps:
        xs.append(xs[-1] + g)
    selfs = [m for m in messages if m[0] == m[1]]
    width = xs[-1] + box_w[-1] / 2 + 0.1
    head_h = max(text_size(t)[1] for _, t in actors) + 0.36
    height = head_h + 0.9 + row * (len(messages) + 0.6 * len(selfs) + 0.4)
    d = Diagram(name, width, height, title, lead)
    for (k, t), x in zip(actors, xs):
        d.node(k, x, 0.1 + head_h / 2, t)
        d.grow(x, 0.1 + head_h, x, height - 0.1)
        d.ax.plot([x, x], [0.1 + head_h, height - 0.1], color="#9A9A9A", lw=0.7, zorder=1)
    y = head_h + 0.75
    for frm, to, kind, label in messages:
        x0, x1 = xs[idx[frm]], xs[idx[to]]
        if x0 == x1:
            loop = [(x0, y - 0.12), (x0 + 0.55, y - 0.12), (x0 + 0.55, y + 0.18), (x0, y + 0.18)]
            d.edge(loop[0], loop[-1], via=loop[1:-1], src="e", dst="e")
            d.grow_text(x0 + 0.7, y + 0.03, label, FS_EDGE, "left")
            d.ax.text(x0 + 0.7, y + 0.03, label, ha="left", va="center", fontsize=FS_EDGE, zorder=4)
            y += row * 0.6
        else:
            d.ax.plot([x0, x1], [y, y], color=LINE, lw=0.8, ls=(0, (3, 2)) if kind == "-->" else "-", zorder=2)
            d.ax.add_patch(FancyArrowPatch((x1 - math.copysign(0.3, x1 - x0), y), (x1, y),
                                           arrowstyle="-|>" if kind != "-)" else "->", mutation_scale=8, color=LINE,
                                           lw=0.8, shrinkA=0, shrinkB=0, zorder=2))
            d.grow_text((x0 + x1) / 2, y - 0.2, label, FS_EDGE)
            d.ax.text((x0 + x1) / 2, y - 0.2, label, ha="center", va="center", fontsize=FS_EDGE, zorder=4,
                      bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none"))
        y += row
    return d


# ── bảng dữ liệu ───────────────────────────────────────────────────────────
def table_size(title: str, code: str, rows: list[tuple[str, str]]) -> tuple[float, float, float]:
    """(rộng, cao, độ rộng cột tên) của một bảng, để xếp cột trước khi vẽ."""
    w_name = max(text_size(r[0], FS_FIELD)[0] for r in rows) + 0.3
    w_mean = max(text_size(r[1], FS_MEAN)[0] for r in rows) + 0.3
    w = max(w_name + w_mean, text_size(title)[0] + 0.5, text_size(code, FS_SUB)[0] + 0.5)
    return w, 0.82 + 0.46 * len(rows), w_name


def table(d: Diagram, key: str, x: float, y: float, title: str, code: str, rows: list[tuple[str, str]]) -> None:
    """(x, y) là góc trên bên trái; mỗi dòng là (tên trường trong mã, ý nghĩa)."""
    rh, head_h = 0.46, 0.82
    w, h, w_name = table_size(title, code, rows)
    fill, edge = TONES["info"]
    d.ax.add_patch(Rectangle((x, y), w, head_h, fc=fill, ec=edge, lw=0.8, zorder=3))
    d.ax.add_patch(Rectangle((x, y + head_h), w, h - head_h, fc="white", ec=edge, lw=0.8, zorder=3))
    d.ax.text(x + w / 2, y + 0.3, title, ha="center", va="center", fontsize=FS, weight="bold", zorder=4)
    d.ax.text(x + w / 2, y + 0.62, code, ha="center", va="center", fontsize=FS_SUB, color=SUB_COLOR, zorder=4)
    for i, (name, meaning) in enumerate(rows):
        ry = y + head_h + rh * (i + 0.5)
        d.ax.text(x + 0.15, ry, name, ha="left", va="center", fontsize=FS_FIELD, color=SUB_COLOR, zorder=4)
        d.ax.text(x + w_name, ry, meaning, ha="left", va="center", fontsize=FS_MEAN, zorder=4)
    d.grow(x, y, x + w, y + h)
    d.nodes[key] = Node(x + w / 2, y + h / 2, w, h, "table")


# ════════════════════════════════════════════════════════════════════════════
# Các hình
# ════════════════════════════════════════════════════════════════════════════
def h01_kien_truc() -> Diagram:
    d = Diagram("h01_kien_truc", 15.6, 9.7, "Hình 1. TRACE-CAG nằm ở đâu trong LexiLingo",
                "Câu hỏi của người học đi từ ứng dụng, qua cổng nginx, tới dịch vụ AI, nơi TRACE-CAG chạy. "
                "TRACE-CAG đọc dữ liệu ở bốn kho và gọi hai dịch vụ thuê ngoài.")
    d.node("app", 7.8, 0.6, "Ứng dụng LexiLingo", sub="Flutter")
    d.node("nginx", 7.8, 2.45, "Cổng vào", sub="nginx")
    d.node("ai", 5.0, 4.3, "Dịch vụ AI: chạy TRACE-CAG", tone="info", sub="ai-service")
    d.node("be", 12.6, 4.3, "Dịch vụ dữ liệu học tập", sub="backend-service")
    d.node("groq", 2.0, 6.55, "Mô hình ngôn ngữ", kind="hex", tone="muted", sub="Groq")
    d.node("tavily", 2.0, 8.05, "Tìm trên web", kind="hex", tone="muted")
    d.node("redis", 5.9, 7.3, "Bộ nhớ đệm", kind="db", sub="Redis")
    d.node("kuzu", 7.95, 7.3, "Đồ thị\nkiến thức", kind="db", sub="Kuzu")
    d.node("mongo", 10.1, 7.3, "Lịch sử chat", kind="db", sub="MongoDB")
    d.node("pg", 12.6, 7.3, "Tiến độ học", kind="db", sub="PostgreSQL")
    d.group(["groq", "tavily"], "Thuê ngoài", bottom=True)
    d.group(["redis", "kuzu", "mongo", "pg"], "Kho dữ liệu", bottom=True)
    d.edge("app", "nginx", "câu hỏi (HTTPS)")
    d.edge("nginx", "ai", "/api/v1/ai", src="s", dst="n")
    d.edge("nginx", "be", "/api/v1", src="s", dst="n")
    d.edge("ai", "be", "hỏi trình độ,\ngửi kết quả học", src="e", dst="w")
    for k in ("redis", "kuzu", "mongo"):
        d.edge("ai", k, src="s", dst="n", mid=5.75)
    d.edge("ai", "groq", src="w", dst="n", via=[(2.0, 4.3)], dashed=True)
    d.edge("ai", "tavily", src="w", dst="e", via=[(2.6, 4.3), (2.6, 5.45), (3.85, 5.45), (3.85, 8.05)], dashed=True)
    d.edge("be", "pg", src="s", dst="n")
    return d


def h02_langgraph() -> Diagram:
    d = Diagram("h02_langgraph", 15.2, 15.7, "Hình 2. Một câu hỏi đi qua TRACE-CAG như thế nào",
                "Việc đầu tiên là xem có câu trả lời cũ dùng lại được không. Có thì trả ngay, không phải gọi mô hình. "
                "Không có thì phân tích câu hỏi, tìm bằng chứng, nhờ mô hình viết câu trả lời rồi lưu lại.")
    d.node("start", 7.2, 0.5, "Người học gửi câu hỏi", kind="round")
    d.node("input", 7.2, 1.7, "Nạp hồ sơ và lịch sử trò chuyện")
    d.node("gate", 7.2, 3.1, "Có câu trả lời cũ dùng lại được?", kind="hex", tone="warn")
    d.node("hit", 13.3, 3.1, "Trả ngay\ncâu đã lưu", kind="round", tone="ok")
    d.node("kg", 2.9, 5.55, "Tra đồ thị kiến thức", tone="info")
    d.node("diag", 7.2, 5.55, "Chẩn đoán lỗi ngữ pháp", tone="info")
    d.node("jit", 11.5, 5.55, "Rút quan hệ trong câu", tone="info")
    gx0, gy0, gx1, gy1 = d.group(["kg", "diag", "jit"], "Ba việc chạy cùng lúc",
                                 tone="info")
    d.node("overlay", 7.2, 7.5, "Ghép với điểm mạnh, điểm yếu của người học")
    d.node("route", 7.2, 8.8, "Chọn hướng xử lý", kind="hex", tone="warn")
    d.node("clarify", 2.0, 10.75, "Hỏi lại\nngười học", tone="muted")
    d.node("native", 12.9, 10.75, "Thêm gợi ý bằng\ntiếng mẹ đẻ", tone="muted")
    d.node("retrieve", 7.2, 11.8, "Tìm bằng chứng")
    d.node("generate", 7.2, 13.1, "Mô hình viết câu trả lời")
    d.node("write", 11.6, 14.4, "Lưu lại kèm chứng chỉ", kind="db", tone="ok")
    d.node("end", 7.2, 15.15, "Gửi câu trả lời", kind="round")
    d.edge("start", "input")
    d.edge("input", "gate")
    d.edge("gate", "hit", "có", src="e", dst="w")
    d.edge("gate", (7.2, gy0), "chưa có", src="s")
    d.edge((7.2, gy1), "overlay", dst="n")
    d.edge("overlay", "route")
    d.edge("route", "clarify", "chưa chắc hiểu câu hỏi", src="w", dst="n", label=(3.35, 8.8))
    d.edge("route", "native", "cần giải thích bằng\ntiếng mẹ đẻ", src="e", dst="n", label=(12.9, 9.55))
    d.edge("route", "retrieve", "bình thường", at=0.42)
    d.edge("native", "retrieve", src="s", dst="e")
    d.edge("retrieve", "generate")
    d.edge("generate", "write", "nếu bật cache", src="e", dst="n")
    d.edge("generate", "end", at=0.45)
    d.edge("write", "end", src="s", dst="e", via=[(11.6, 15.15)])
    d.edge("clarify", "end", src="s", dst="w", via=[(2.0, 15.15)])
    return d


def h03_cong_cache() -> Diagram:
    d = Diagram("h03_cong_cache", 15.6, 10.5, "Hình 3. Cổng cache: khi nào được dùng lại câu trả lời cũ",
                "Tìm câu cũ ở hai tầng: L0 (câu hỏi giống hệt) rồi L1 (câu hỏi gần giống, cùng trạng thái người học). "
                "Câu cũ nào tìm được cũng phải qua bước kiểm chứng chỉ (Hình 4) mới được dùng.")
    d.node("req", 5.0, 0.5, "Câu hỏi đến", kind="round")
    d.node("pre", 5.0, 1.75, "Được phép dùng cache cho lượt này?", kind="hex", tone="warn")
    d.node("f0", 13.3, 1.75, "Tính lại\ntừ đầu", kind="round", tone="bad")
    d.node("l0", 5.0, 3.5, "Tầng L0: tìm câu hỏi giống hệt")
    d.node("cert0", 5.0, 5.25, "Kiểm chứng chỉ", kind="sub", tone="note")
    d.node("l1", 12.0, 5.25, "Tầng L1: tìm câu gần giống", sub="cùng khái niệm, cùng trạng thái")
    d.node("cert1", 12.0, 7.3, "Kiểm chứng chỉ\ntừng câu ứng viên", kind="sub", tone="note")
    d.node("reuse", 1.9, 9.75, "Dùng lại\nnguyên câu", kind="round", tone="ok")
    d.node("patch", 6.6, 9.75, "Sửa nhẹ rồi dùng", kind="round", tone="patch", sub="chỉ trong thí nghiệm")
    d.node("miss", 13.3, 9.75, "Tính lại từ đầu", kind="round", tone="bad")
    d.edge("req", "pre")
    d.edge("pre", "f0", "không", src="e", dst="w")
    d.edge("pre", "l0", "có")
    d.edge("l0", "cert0", "tìm thấy")
    d.edge("l0", "l1", "không thấy", src="e", dst="n")
    d.edge("cert0", "l1", "không đạt", src="e", dst="w")
    d.edge("cert0", "reuse", "rủi ro thấp", src="s", dst="n", mid=6.55, label=(2.7, 6.55))
    d.edge("cert0", "patch", "rủi ro vừa", src="s", dst="n", mid=6.55, label=(6.6, 7.15))
    d.edge("l1", "cert1")
    d.edge("cert1", "reuse", "rủi ro thấp", src="s", dst="n", mid=8.55, label=(4.3, 8.55))
    d.edge("cert1", "patch", "rủi ro vừa", src="s", dst="n", mid=8.55, label=(8.9, 8.55))
    d.edge("cert1", "miss", "không câu nào đạt", src="s", dst="n", mid=8.55, label=(12.9, 8.55))
    return d


def h04_chung_chi() -> Diagram:
    d = Diagram("h04_chung_chi", 15.6, 8.5, "Hình 4. Kiểm chứng chỉ: câu trả lời cũ còn dùng được không",
                "Bước 1 loại ngay những câu không còn khớp với người học hoặc tài liệu hiện tại. "
                "Bước 2 chấm điểm rủi ro ρ, từ 0 (an toàn) tới 1 (rủi ro), để quyết định dùng lại, sửa nhẹ hay tính lại.")
    d.node("inp", 6.3, 0.5, "Câu hỏi mới + một câu trả lời cũ", kind="io")
    d.node("hard", 6.3, 2.3, "Bước 1: điều kiện bắt buộc", tone="warn",
           sub="cùng trình độ, tiếng mẹ đẻ, ý định câu hỏi, hồ sơ,\n"
               "bằng chứng, phiên bản tài liệu; còn hạn sử dụng")
    d.node("fh", 14.5, 2.3, "Loại:\ntính lại", kind="round", tone="bad")
    d.node("scar", 6.3, 5.0, "Bước 2: chấm điểm rủi ro ρ", tone="note",
           sub="ý định 20%  ·  khái niệm 30%  ·  quan hệ 15%\n"
               "bằng chứng 20%  ·  phiên bản, tuổi 15%")
    d.node("reuse", 1.9, 7.7, "Dùng lại nguyên câu", kind="round", tone="ok", sub="ρ ≤ 0,25 và câu hỏi trùng")
    d.node("patch", 6.3, 7.7, "Sửa nhẹ", kind="round", tone="patch", sub="ρ ≤ 0,55")
    d.node("fr", 10.7, 7.7, "Tính lại", kind="round", tone="bad", sub="ρ > 0,55")
    d.edge("inp", "hard")
    d.edge("hard", "fh", "không qua", src="e", dst="w")
    d.edge("hard", "scar", "qua hết")
    d.edge("scar", "reuse", src="s", dst="n", mid=6.7)
    d.edge("scar", "patch", src="s", dst="n")
    d.edge("scar", "fr", src="s", dst="n", mid=6.7)
    return d


def h05_truy_hoi_benchmark() -> Diagram:
    d = Diagram("h05_truy_hoi_benchmark", 15.8, 11.4, "Hình 5. Tìm bằng chứng cho câu hỏi nhiều bước",
                "Câu hỏi nhiều bước cần ghép hai, ba sự kiện. Hệ thống tìm 50 đoạn văn, chọn 5 đoạn tốt nhất, "
                "rồi hỏi mô hình còn thiếu thông tin gì để tìm thêm một lần nữa (IRCoT). Đây là cấu hình chính khi đo.")
    d.node("q", 1.35, 2.0, "Câu hỏi", kind="io")
    d.node("bm25", 4.5, 1.45, "Tìm theo từ khoá", tone="info", sub="BM25")
    d.node("dense", 4.5, 2.6, "Tìm theo nghĩa", tone="info", sub="MiniLM")
    d.node("rrf", 8.0, 2.0, "Trộn hai\nbảng xếp hạng", tone="info", sub="RRF")
    d.node("ce", 11.85, 2.0, "Chấm lại kỹ\n50 đoạn đầu", tone="info", sub="cross-encoder")
    d.group(["bm25", "dense", "rrf", "ce"], "Bước 1: tìm 50 đoạn trong cả kho", tone="info")
    d.node("ranker", 11.85, 5.55, "Giữ nguyên\nthứ tự xếp hạng", tone="warn")
    d.node("sel", 6.6, 5.55, "Mỗi thực thể trong câu hỏi\nphải có ít nhất một đoạn", tone="warn",
           sub="phủ thực thể, rồi MMR")
    d.group(["ranker", "sel"], "Bước 2: chọn 5 đoạn", tone="warn")
    d.node("gate", 1.3, 8.8, "Cần tìm\nthêm?", kind="hex", tone="note")
    d.node("reason", 4.4, 8.8, "Hỏi mô hình\ncòn thiếu gì?", tone="note")
    d.node("search", 7.65, 8.8, "Tìm lại trong kho\ntheo tên đó", tone="note")
    d.node("add", 10.2, 8.8, "Thêm\n2 đoạn", tone="note")
    d.node("reader", 12.15, 8.8, "Mô hình\ntrả lời", tone="note")
    d.group(["gate", "reason", "search", "add", "reader"], "Bước 3: suy luận rồi tìm thêm (IRCoT)", tone="note",
            title_x=1.95)
    d.node("ans", 14.05, 8.8, "Đáp án", kind="io")
    d.edge("q", "bm25", src="e", dst="w")
    d.edge("q", "dense", src="e", dst="w")
    d.edge("bm25", "rrf", src="e", dst="w")
    d.edge("dense", "rrf", src="e", dst="w")
    d.edge("rrf", "ce")
    d.edge("ce", "ranker", "50 đoạn", src="s", dst="n")
    d.edge("ranker", "sel", src="w", dst="e")
    d.edge("sel", "gate", "5 đoạn", src="w", dst="n", via=[(1.3, 5.55)], label=(2.6, 5.55))
    d.edge("gate", "reason", "có", src="e", dst="w")
    d.edge("reason", "search", src="e", dst="w")
    d.edge("search", "add", src="e", dst="w")
    d.edge("add", "reader", src="e", dst="w")
    d.edge("reader", "ans", src="e", dst="w")
    d.edge("add", "reason", "lặp lại nếu nhiều vòng", src="s", dst="s",
           via=[(10.2, 9.9), (4.4, 9.9)], dashed=True, label=(7.5, 9.9))
    d.edge("gate", "reader", "không", src="s", dst="s", via=[(1.3, 10.6), (12.15, 10.6)], label=(11.2, 10.6))
    return d


def h06_ircot() -> Diagram:
    return sequence(
        "h06_ircot", "Hình 6. Một vòng IRCoT theo thời gian",
        "Mô hình được hỏi hai lần: lần đầu để biết cần tìm thêm gì (ngắn, tối đa 32 token), lần sau để trả lời. "
        "Cả hai lần đều được ghi vào sổ token, nên chi phí báo cáo là chi phí thật.",
        [("gen", "Bước viết\ncâu trả lời"), ("gate", "Cổng IRCoT"), ("llm", "Mô hình\n(Groq)"),
         ("ret", "Bộ tìm kiếm"), ("led", "Sổ token")],
        [("gen", "gate", "->", "có nên tìm thêm?"),
         ("gate", "gen", "-->", "có"),
         ("gen", "llm", "->", "còn thiếu thực thể nào?"),
         ("llm", "gen", "-->", "tên thực thể cầu nối"),
         ("gen", "led", "->", "ghi token lần hỏi này"),
         ("gen", "ret", "->", "tìm theo tên thực thể"),
         ("ret", "gen", "-->", "các đoạn tìm được"),
         ("gen", "gen", "->", "bỏ đoạn đã có, giữ 2 đoạn mới"),
         ("gen", "llm", "->", "đọc 7 đoạn và trả lời"),
         ("llm", "gen", "-->", "đáp án"),
         ("gen", "led", "->", "ghi token lần trả lời")])


def h07_vong_doi() -> Diagram:
    d = Diagram("h07_vong_doi", 15.4, 10.6, "Hình 7. Vòng đời của một câu trả lời trong cache",
                "Câu trả lời được lưu kèm chứng chỉ. Nó bị bỏ khi tài liệu nó dựa vào thay đổi, hoặc khi hết hạn. "
                "Chỉ câu hỏi đủ ổn định mới được đưa lên tầng L1 để dùng cho cả câu hỏi gần giống.")
    d.node("s", 6.8, 0.3, "", kind="dot")
    d.node("gen", 6.8, 1.2, "Câu trả lời vừa được viết", kind="round")
    d.node("disc", 1.5, 4.35, "Không lưu", kind="round", tone="muted")
    d.node("in", 4.0, 4.35, "", kind="dot")
    d.node("l0", 8.6, 3.65, "Chỉ dùng khi hỏi giống hệt (L0)", kind="round", tone="info")
    d.node("l1", 8.6, 5.05, "Dùng cả khi hỏi gần giống (L1)", kind="round", tone="info")
    x0, y0, x1, y1 = d.group(["in", "l0", "l1"], "Đang nằm trong cache", tone="info", bottom=True)
    d.node("evict", 3.3, 7.95, "Bị xoá", kind="round", tone="bad")
    d.node("unserv", 8.6, 7.95, "Còn đó nhưng\nkhông được dùng", kind="round", tone="patch")
    d.node("exp", 13.6, 7.95, "Hết hạn", kind="round", tone="muted")
    d.node("e", 6.8, 9.9, "", kind="end")
    d.edge("s", "gen")
    d.edge("gen", "disc", "cache tắt, hoặc lỗi", src="w", dst="n", label=(1.5, 2.4))
    d.edge("gen", (6.8, y0), "lưu lại", src="s", label=(6.8, (1.6 + y0) / 2))
    d.edge("in", "l0", "chưa đủ ổn định", src="e", dst="w", via=[(5.0, 4.35), (5.0, 3.65)],
           label=(5.0, 3.2))
    d.edge("in", "l1", "câu ổn định", src="e", dst="w", via=[(5.0, 4.35), (5.0, 5.05)], label=(5.0, 5.4))
    d.edge((3.3, y1), "evict", "tài liệu bị đổi", src="s", dst="n", label=(3.3, 6.95))
    d.edge((8.6, y1), "unserv", "tài liệu đổi khi kiểm lại", src="s", dst="n", label=(8.6, 6.95))
    d.edge((x1, 4.35), "exp", "sau 30–60 phút", src="e", dst="n", via=[(13.6, 4.35)], label=(13.6, 6.0))
    d.edge("unserv", "exp", "hết hạn", src="e", dst="w")
    d.edge("disc", "e", src="s", dst="w", via=[(1.5, 9.9)])
    d.edge("evict", "e", src="s", dst="n", via=[(3.3, 9.2), (6.8, 9.2)])
    d.edge("exp", "e", src="s", dst="e", via=[(13.6, 9.9)])
    return d


def h08_du_lieu() -> Diagram:
    tables = {
        "rev": ("Chỉ mục ngược", "REVERSE_INDEX", [("dependencyKey", "tài liệu"), ("artifactKeys", "các câu dùng nó")]),
        "bucket": ("Nhóm câu gần giống", "L1_BUCKET", [("bucket", "mã nhóm"), ("nuGraph", "phiên bản đồ thị"),
                                                      ("nuPolicy", "phiên bản prompt"), ("tRefresh", "ghi lần cuối")]),
        "token": ("Phiên bản hiện hành", "TOKEN", [("key", "tài liệu"), ("currentVersion", "bản mới nhất")]),
        "entry": ("Câu trả lời đã lưu", "CACHE_ENTRY", [("cacheKey", "khoá tra cứu"), ("response", "câu trả lời"),
                                                         ("retrievalTrace", "đoạn đã dùng"), ("ttl", "thời gian sống")]),
        "dep": ("Phụ thuộc", "DEPENDENCY", [("key", "dựa vào tài liệu nào"), ("version", "phiên bản lúc lưu"),
                                             ("required", "bắt buộc khớp?")]),
        "cert": ("Chứng chỉ κ", "CERTIFICATE", [("level", "trình độ"), ("profileEpoch", "phiên bản hồ sơ"),
                                                 ("intent", "ý định câu hỏi"), ("evidenceHash", "vân tay bằng chứng"),
                                                 ("kgVersion", "phiên bản đồ thị"), ("patchableSlots", "phần được sửa"),
                                                 ("factualHash", "vân tay nội dung")]),
    }
    size = {k: table_size(*v) for k, v in tables.items()}
    gap1, gap2 = 1.3, 0.9
    c1 = 0.1
    c2 = c1 + max(size[k][0] for k in ("rev", "bucket", "token")) + gap1
    c3 = c2 + max(size[k][0] for k in ("entry", "dep")) + gap2
    width = c3 + size["cert"][0] + 0.1
    d = Diagram("h08_du_lieu", width, 9.6, "Hình 8. Cache lưu những gì",
                "Mỗi câu trả lời được lưu kèm một chứng chỉ ghi lại nó dựa vào những gì. Chỉ mục ngược cho biết: "
                "khi một tài liệu đổi, những câu trả lời nào phải bị xoá. Cột chữ xám là tên trường trong mã.")
    entry_y, dep_y = 0.3, 6.4
    entry_mid = entry_y + size["entry"][1] / 2
    dep_mid = dep_y + size["dep"][1] / 2
    place = {"entry": (c2, entry_y), "dep": (c2, dep_y), "cert": (c3, 1.0),
             "rev": (c1, entry_mid - size["rev"][1] / 2), "bucket": (c1, 3.45),
             "token": (c1, dep_mid - size["token"][1] / 2)}
    for k, (x, y) in place.items():
        table(d, k, x, y, *tables[k])

    def rel(a: str, b: str, ca: str, cb: str, text: str, src: str, dst: str, **kw) -> None:
        d.edge(a, b, text, src=src, dst=dst, head=False, **kw)
        for key, side, card in ((a, src, ca), (b, dst, cb)):
            px, py = d.nodes[key].port(side)
            off = {"e": (0.15, -0.2), "w": (-0.15, -0.2), "n": (0.2, -0.18), "s": (0.2, 0.2)}[side]
            d.ax.text(px + off[0], py + off[1], card, ha="center", va="center", fontsize=FS_EDGE, weight="bold",
                      zorder=4)

    g1 = c2 - gap1 / 2
    g2 = c3 - gap2 / 2
    rel("rev", "entry", "n", "n", "trỏ tới", "e", "w", label=(g1, entry_mid - 0.32))
    rel("bucket", "entry", "n", "n", "gom", "e", "w", mid=g1, label=(g1, 3.2))
    rel("token", "dep", "1", "n", "so với", "e", "w", label=(g1, dep_mid + 0.28))
    rel("entry", "cert", "1", "1", "mang", "e", "w", mid=g2, label=(g2, 2.2))
    rel("dep", "cert", "n", "1", "thuộc về", "e", "s", label=(g2 + 1.3, dep_mid))
    d.note(0.15, 9.35, "1, n ở hai đầu đường nối: một hay nhiều.", ha="left")
    return d


def h09_vo_hieu_hoa() -> Diagram:
    return sequence(
        "h09_vo_hieu_hoa", "Hình 9. Khi tài liệu thay đổi, câu trả lời cũ bị loại ra sao",
        "Lúc lưu, hệ thống ghi lại mỗi câu trả lời dựa vào tài liệu nào. Khi một tài liệu đổi, chỉ những câu dựa vào nó bị xoá. "
        "Trước khi dùng lại một câu, hệ thống kiểm lại một lần nữa phiên bản các tài liệu đó.",
        [("gen", "Bước viết\ncâu trả lời"), ("store", "Cache"), ("rev", "Chỉ mục\nngược"),
         ("upd", "Khi tài liệu\nthay đổi"), ("gate", "Cổng cache")],
        [("gen", "store", "->", "lưu câu trả lời + chứng chỉ"),
         ("gen", "rev", "->", "ghi: câu này dựa vào tài liệu nào"),
         ("upd", "rev", "->", "tài liệu X vừa đổi"),
         ("rev", "upd", "-->", "các câu dựa vào X"),
         ("upd", "store", "->", "xoá đúng các câu đó"),
         ("gate", "store", "->", "lần hỏi sau: tìm câu cũ"),
         ("store", "gate", "-->", "câu còn lại"),
         ("gate", "rev", "->", "tài liệu còn đúng phiên bản?"),
         ("rev", "gate", "-->", "đúng: dùng · đã đổi: tính lại")])


def h10_truy_hoi_production() -> Diagram:
    d = Diagram("h10_truy_hoi_production", 15.0, 10.6, "Hình 10. Tìm bằng chứng khi đang trò chuyện",
                "Trong ứng dụng, bằng chứng đến từ đồ thị kiến thức và từ tìm theo nghĩa, chạy cùng lúc. "
                "Chỉ khi thiếu bằng chứng, hoặc người học hỏi chuyện thời sự, mới tìm thêm trên web.")
    d.node("q", 7.0, 0.5, "Lượt chat của người học", kind="io")
    d.node("s1", 3.1, 1.95, "Kiến thức liên quan\ntrong đồ thị", tone="info")
    d.node("s2", 10.9, 1.95, "Tìm theo nghĩa", tone="info", sub="tối đa 80 ms")
    d.note(7.0, 1.95, "chạy cùng lúc")
    d.node("enough", 7.0, 3.85, "Đủ 3 bằng chứng và không\nhỏi chuyện thời sự?", kind="hex", tone="warn")
    d.node("s3", 13.0, 3.85, "Tìm trên web", tone="muted", sub="Tavily")
    d.node("fuse", 7.0, 5.9, "Chấm điểm từng bằng chứng", sub="50% đồ thị + 30% nghĩa + 20% gần đây")
    d.node("learned", 7.0, 7.25, "Xếp lại theo kinh nghiệm và điểm yếu của người học")
    d.node("budget", 7.0, 8.6, "Giữ 5 đến 7 đoạn tuỳ độ khó câu hỏi")
    d.node("gen", 7.0, 9.85, "Mô hình viết câu trả lời", kind="round")
    d.edge("q", "s1", src="s", dst="n", mid=1.0)
    d.edge("q", "s2", src="s", dst="n", mid=1.0)
    d.edge("s1", "enough", src="s", dst="n", mid=2.9)
    d.edge("s2", "enough", src="s", dst="n", mid=2.9)
    d.edge("enough", "s3", "không", src="e", dst="w")
    d.edge("enough", "fuse", "có")
    d.edge("s3", "fuse", src="s", dst="e")
    d.edge("fuse", "learned")
    d.edge("learned", "budget")
    d.edge("budget", "gen")
    return d


def h11_chon_cua_so() -> Diagram:
    d = Diagram("h11_chon_cua_so", 15.6, 8.6, "Hình 11. Chọn 5 đoạn đưa cho mô hình",
                "Câu hỏi nhắc tới hai người thì cần đoạn nói về cả hai, nên mỗi thực thể được giữ một chỗ trước. "
                "Chỗ còn lại dành cho đoạn điểm cao, nói về thực thể chưa có, và không trùng đoạn đã chọn.")
    d.node("inp", 6.8, 0.5, "Các đoạn đã chấm điểm + các thực thể trong câu hỏi", kind="io")
    d.node("small", 6.8, 1.75, "Số đoạn không vượt số chỗ?", kind="hex", tone="warn")
    d.node("keep", 13.4, 1.75, "Lấy hết", kind="round", tone="ok")
    d.node("p1", 6.8, 3.3, "Bước 1: mỗi thực thể lấy đoạn điểm cao nhất nói về nó", tone="warn")
    d.node("p2", 6.8, 4.95, "Bước 2: lấp chỗ trống: điểm cao, thực thể mới, ít trùng", tone="info",
           sub="MMR = 0,78·điểm + 0,30·thực thể mới − 0,22·trùng tiêu đề")
    d.node("sort", 6.8, 6.65, "Sắp theo điểm; từ đoạn thứ 3 chỉ giữ câu liên quan")
    d.node("out", 6.8, 8.0, "5 đoạn đưa cho mô hình", kind="io")
    d.edge("inp", "small")
    d.edge("small", "keep", "có", src="e", dst="w")
    d.edge("small", "p1", "không")
    d.edge("p1", "p2", "còn chỗ")
    xr = d.nodes["p2"].x + d.nodes["p2"].w / 2
    d.edge((xr, 4.75), (xr, 5.15), src="e", dst="e", via=[(xr + 0.4, 4.75), (xr + 0.4, 5.15)])
    d.note(xr + 0.5, 4.95, "chưa\nđầy", ha="left")
    d.edge("p2", "sort", "đầy, hoặc hết đoạn")
    d.edge("p1", "sort", "đầy", src="w", dst="w", via=[(0.3, 3.3), (0.3, 6.65)], label=(0.3, 4.95))
    d.edge("sort", "out")
    return d


def h12_luot_chat() -> Diagram:
    return sequence(
        "h12_luot_chat", "Hình 12. Một lượt chat khi không có câu trả lời cũ",
        "Đây là đường thường gặp: tra cache không trúng nên TRACE-CAG phân tích, tìm bằng chứng và nhờ mô hình trả lời. "
        "Cache bị tắt khi lượt chat có thông tin cá nhân (XP, chuỗi ngày học, trình độ), vì những con số đó thay đổi.",
        [("app", "Ứng dụng"), ("chat", "Dịch vụ\nchat"), ("tc", "TRACE-CAG"), ("redis", "Cache\n(Redis)"),
         ("be", "Dữ liệu\nhọc tập"), ("groq", "Mô hình\n(Groq)")],
        [("app", "chat", "->", "câu hỏi"),
         ("chat", "tc", "->", "xử lý câu hỏi"),
         ("tc", "redis", "->", "hồ sơ"),
         ("tc", "be", "->", "trình độ hiện tại"),
         ("tc", "redis", "->", "có câu cũ không?"),
         ("redis", "tc", "-->", "không có"),
         ("tc", "tc", "->", "phân tích, tìm bằng chứng"),
         ("tc", "groq", "->", "viết câu trả lời"),
         ("groq", "tc", "-->", "câu trả lời"),
         ("tc", "redis", "->", "lưu kèm chứng chỉ"),
         ("tc", "chat", "-->", "trả lời + bằng chứng"),
         ("chat", "app", "-->", "hiển thị"),
         ("chat", "be", "-)", "kết quả học (gửi sau)")], row=0.58)


def h13_cay_nhanh() -> Diagram:
    d = Diagram("h13_cay_nhanh", 15.7, 13.2, "Hình 13. Các cấu hình được so sánh khi đo",
                "Mỗi mũi tên đổi đúng một thiết lập so với ô trước. Ô xanh lá là cấu hình chính; ô vàng là hai phương "
                "pháp đối chứng.")

    def row(y: float, items: list[tuple], x0: float, x1: float) -> None:
        """Đặt một hàng ô trong [x0, x1], khoảng trống giữa các ô bằng nhau."""
        ws = [node_width(t, "box", kw.get("sub")) for _, t, kw in items]
        gap = (x1 - x0 - sum(ws)) / (len(items) - 1)
        x = x0
        for (key, text, kw), w in zip(items, ws):
            d.node(key, x + w / 2, y, text, **kw)
            x += w + gap

    d.node("cag", 3.4, 0.8, "Đọc cả 50 đoạn", tone="warn", sub="kiểu CAG")
    d.node("cag30", 1.05, 2.55, "Đọc\n30 đoạn")
    d.node("rag", 9.2, 2.55, "Chỉ đọc 5 đoạn")
    d.node("cag10", 1.05, 4.9, "Đọc\n10 đoạn")
    row(4.9, [("norr", "Bỏ chấm lại", {}), ("mem", "Xếp hạng\nmemory", {}), ("trace", "Xếp hạng\nđồ thị", {}),
              ("hippo", "HippoRAG", {"tone": "warn", "sub": "đối chứng"}), ("ircot", "+ IRCoT", {})], 2.3, 15.2)
    tx = d.nodes["trace"].x
    row(7.15, [("dec", "Tách câu hỏi", {}), ("tir", "+ IRCoT", {}), ("tca", "+ cache", {})], tx - 3.9, tx + 3.9)
    cx_x = d.nodes["ircot"].x
    d.node("think", cx_x, 7.15, "+ suy luận")
    d.node("guess", cx_x, 8.95, "+ bắt buộc\ntrả lời")
    d.node("cx", cx_x, 10.85, "+ cầu nối\ntrên cả kho", tone="ok", sub="cấu hình chính")
    r2w = node_width("+ nhiều vòng")
    cxcw = node_width("+ cache L0/L1")
    d.node("r2", 15.2 - r2w / 2, 12.7, "+ nhiều vòng")
    d.node("cxc", 15.2 - r2w - 0.6 - cxcw / 2, 12.7, "+ cache L0/L1", tone="info")
    d.edge("cag", "cag30", src="s", dst="n", mid=1.55)
    d.edge("cag", "rag", src="s", dst="n", mid=1.55)
    d.edge("cag30", "cag10")
    for k in ("norr", "mem", "trace", "hippo", "ircot"):
        d.edge("rag", k, src="s", dst="n", mid=3.4)
    for k in ("dec", "tir", "tca"):
        d.edge("trace", k, src="s", dst="n", mid=6.0)
    d.edge("ircot", "think")
    d.edge("think", "guess")
    d.edge("guess", "cx")
    d.edge("cx", "cxc", src="s", dst="n", mid=11.85)
    d.edge("cx", "r2", src="s", dst="n", mid=11.85)
    return d


FIGURES = [h01_kien_truc, h02_langgraph, h03_cong_cache, h04_chung_chi, h05_truy_hoi_benchmark, h06_ircot,
           h07_vong_doi, h08_du_lieu, h09_vo_hieu_hoa, h10_truy_hoi_production, h11_chon_cua_so, h12_luot_chat,
           h13_cay_nhanh]

CAPTIONS = {
    "h01_kien_truc": ("TRACE-CAG nằm trong dịch vụ AI; dữ liệu học tập do backend-service giữ. Nét đứt là dịch vụ thuê ngoài.", "kientruc"),
    "h02_langgraph": ("Một câu hỏi đi qua TRACE-CAG: dùng lại câu cũ nếu được, nếu không thì phân tích, tìm bằng chứng, viết và lưu câu trả lời.", "langgraph"),
    "h03_cong_cache": ("Cổng cache tìm câu cũ ở tầng L0 (giống hệt) rồi L1 (gần giống); câu nào tìm được cũng phải qua kiểm chứng chỉ. Sửa nhẹ (PATCH) chỉ xảy ra trong thí nghiệm.", "congcache"),
    "h04_chung_chi": ("Kiểm chứng chỉ (\\texttt{decide\\_l1\\_reuse}): điều kiện bắt buộc trước, điểm rủi ro $\\rho$ sau.", "chungchi"),
    "h05_truy_hoi_benchmark": ("Tìm bằng chứng cho câu hỏi nhiều bước trong cấu hình chính khi đo trên MuSiQue: tìm 50 đoạn, chọn 5, rồi IRCoT tìm thêm một lần.", "truyhoibench"),
    "h06_ircot": ("Một vòng IRCoT: mô hình được hỏi hai lần, cả hai lần đều ghi vào sổ token.", "ircot"),
    "h07_vong_doi": ("Vòng đời một câu trả lời trong cache.", "vongdoi"),
    "h08_du_lieu": ("Dữ liệu của cache: câu trả lời, chứng chỉ $\\kappa$ và các phụ thuộc; chỉ mục ngược cho biết câu nào phải xoá khi một tài liệu đổi.", "dulieu"),
    "h09_vo_hieu_hoa": ("Khi tài liệu đổi, chỉ những câu trả lời dựa vào nó bị xoá; trước khi dùng lại, phiên bản được kiểm thêm một lần.", "vohieuhoa"),
    "h10_truy_hoi_production": ("Tìm bằng chứng trong ứng dụng chat: đồ thị kiến thức và tìm theo nghĩa chạy cùng lúc; web chỉ khi cần.", "truyhoiprod"),
    "h11_chon_cua_so": ("Chọn 5 đoạn: mỗi thực thể trong câu hỏi giữ một chỗ trước, chỗ còn lại theo MMR.", "cuaso"),
    "h12_luot_chat": ("Một lượt chat khi không có câu trả lời cũ dùng lại được.", "luotchat"),
    "h13_cay_nhanh": ("Các cấu hình được so sánh khi đo; mỗi mũi tên đổi đúng một thiết lập so với ô trước.", "caynhanh"),
}


def write_tex(names: list[str]) -> None:
    out = ["% Sinh bởi report_figures/ve_hinh.py; hình vẽ ở kích thước in, chèn không co giãn.",
           "% Đối chiếu với mã ai-service ngày 22/10/2026."]
    for name in names:
        cap, lab = CAPTIONS[name]
        out += ["", "\\begin{figure}[htbp]", "  \\centering", f"  \\includegraphics{{figures/tracecag/{name}.pdf}}",
                f"  \\caption{{{cap}}}", f"  \\label{{fig:tc-{lab}}}", "\\end{figure}"]
    (OUT / "hinh_tracecag.tex").write_text("\n".join(out) + "\n")


def main(selected: list[str]) -> None:
    manifest = []
    too_wide = 0
    for fn in FIGURES:
        d = fn()
        if selected and fn.__name__ not in selected:
            plt.close(d.fig)
            continue
        path = d.save()
        over = d.w > TEXT_WIDTH_CM + 1e-6
        print(f"{path.name:32s} {d.w:5.2f} x {d.h:5.2f} cm" + ("   <-- RỘNG QUÁ 15,8 cm" if over else ""))
        too_wide += over
        manifest.append({"name": d.name, "w_cm": round(d.w, 3), "h_cm": round(d.h, 3), "title": d.title})
    if not selected:
        PNG.mkdir(exist_ok=True)
        (PNG / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    write_tex([fn.__name__ for fn in FIGURES])
    if too_wide:
        sys.exit(f"{too_wide} hình rộng hơn vùng chữ 15,8 cm: chỉnh lại bố cục")


if __name__ == "__main__":
    main(sys.argv[1:])
