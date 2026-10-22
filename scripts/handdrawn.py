"""Bộ vẽ style "slide hand-drawn" (Gaegu + pastel + khung đen mảnh), dùng chung cho các sơ đồ.

Cần Google Chrome (headless) và mạng ở lần chạy đầu để tải font/icon vào .cache/handdrawn/.
"""
import base64
import math
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache" / "handdrawn"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
W, H = 2000, 1125

FONT_URL = "https://fonts.gstatic.com/s/gaegu/v23/TuGSUVB6Up9NU573jvw7.ttf"
DEVICON = "https://cdn.jsdelivr.net/gh/devicons/devicon/icons/{0}/{0}-original.svg"
LOBE = "https://cdn.jsdelivr.net/npm/@lobehub/icons-static-svg@latest/icons/{}.svg"
ICONS = {
    "flutter": DEVICON.format("flutter"),
    "react": DEVICON.format("react"),
    "nginx": DEVICON.format("nginx"),
    "fastapi": DEVICON.format("fastapi"),
    "python": DEVICON.format("python"),
    "postgresql": DEVICON.format("postgresql"),
    "mongodb": DEVICON.format("mongodb"),
    "redis": DEVICON.format("redis"),
    "docker": DEVICON.format("docker"),
    "groq": LOBE.format("groq"),
    "mcp": LOBE.format("mcp"),
}
MONO = {"groq": "#F55036", "mcp": "#1e1e1e"}

FONTS = {
    "gaegu": dict(family="Gaegu", spacing=-0.6),  # Latin, không có dấu tiếng Việt đầy đủ
    "playpen": dict(family="Playpen Sans", spacing=-0.5,
                    css="https://fonts.googleapis.com/css2?family=Playpen+Sans:wght@400;700&display=swap"),  # có tiếng Việt
}

INK = "#1e1e1e"
GRAY = "#6b6b6b"
ORANGE = "#e8590c"
RED = "#e03131"
THEMES = {
    "pink": ("#ffc9de", "#c2255c"),
    "green": ("#b8f5c4", "#2f9e44"),
    "yellow": ("#fdeaa0", "#e8890c"),
    "blue": ("#a5d8ff", "#1c7ed6"),
    "purple": ("#d9ccff", "#7048e8"),
    "orange": ("#ffd8a8", "#e8590c"),
    "gray": ("#f4f5f7", "#444444"),
    "red": ("#ffd6d6", "#e03131"),
    "cyan": ("#c5f6fa", "#1098ad"),
    "navy": ("#2b5fae", "#12408a"),
}


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-fsSL", "-o", str(dest), url], check=True)
    return dest


def icon_uri(name: str) -> str:
    svg = fetch(ICONS[name], CACHE / "icons" / f"{name}.svg").read_text()
    if name in MONO:
        svg = svg.replace("currentColor", MONO[name]).replace('height="1em"', 'height="24"').replace('width="1em"', 'width="24"')
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def font_css(name: str) -> str:
    f = FONTS[name]
    if "css" not in f:
        font = fetch(FONT_URL, CACHE / "gaegu700.ttf")
        return f'@font-face{{font-family:Gaegu;font-weight:700;src:url("file://{font}")}}'
    cdir = CACHE / name
    cdir.mkdir(parents=True, exist_ok=True)
    css_file = cdir / "font.css"
    if not css_file.exists():
        raw = subprocess.run(["curl", "-fsSL", "-A", "Mozilla/5.0 (Macintosh) Chrome/120", f["css"]], check=True, capture_output=True, text=True).stdout
        out = []
        for i, url in enumerate(re.findall(r"url\((https://[^)]+)\)", raw)):
            local = fetch(url, cdir / f"{i}.woff2")
            raw = raw.replace(url, f"file://{local}")
        css_file.write_text(raw)
    return css_file.read_text()


class Canvas:
    def __init__(self, w: int = 2000, h: int = 1125, font: str = "gaegu") -> None:
        self.parts: list[str] = []
        self.w, self.h, self.font = w, h, font
        self.tr: dict = {}  # bảng dịch chuỗi lúc vẽ
        self.fs = 1.0  # hệ số co cỡ chữ (font rộng hơn font bố cục gốc)
        self.dy = 0  # dịch toàn bộ nội dung theo trục y

    def add(self, s: str) -> None:
        self.parts.append(s)

    def text(self, x, y, s, size=40, fill=INK, anchor="start", weight=700):
        s = self.tr.get(s, s)
        size = size * self.fs
        self.add(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>')

    def title(self, x, y, s, width=None):
        width = width or int(len(s) * 34.3)
        self.add(f'<rect x="{x}" y="{y + 28}" width="{width}" height="11" rx="5.5" fill="#fbe9a0"/>')
        self.text(x, y, s, 78)

    def rect(self, x, y, w, h, fill="#fff", stroke=INK, sw=3.5, r=16, shadow=True, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        f = ' filter="url(#sh)"' if shadow else ""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}{f}/>')

    def badge(self, cx, cy, name, r=34):
        self.add(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#fff" stroke="#333" stroke-width="2.5"/>')
        s = r * 1.15
        self.add(f'<image href="{icon_uri(name)}" x="{cx - s / 2}" y="{cy - s / 2}" width="{s}" height="{s}"/>')

    def box(self, x, y, w, h, theme, title, sub=None, badge=None, tsize=46, ssub=27, compact=None):
        fill, stroke = THEMES[theme]
        self.rect(x, y, w, h, fill, stroke, 3.5, 14)
        cy = y + h / 2
        compact = h <= 90 if compact is None else compact
        ty = (cy - 2 if sub else cy + tsize * 0.34) if compact else cy + (4 if sub else 16)
        self.text(x + w / 2, ty, title, tsize, anchor="middle")
        if sub:
            self.text(x + w / 2, cy + (26 if compact else 38), sub, ssub, GRAY, "middle", 400)
        if badge:
            self.badge(x + w - 14, y + 8, badge)

    def pill(self, x, y, w, h, s, fill="#fff", stroke="#555", size=30, color=INK, rot=0):
        t = f' transform="rotate({rot} {x + w / 2} {y + h / 2})"' if rot else ""
        self.add(f'<g{t}><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{h / 2}" fill="{fill}" stroke="{stroke}" stroke-width="2.5"/>')
        self.text(x + w / 2, y + h / 2 + size * 0.34, s, size, color, "middle")
        self.add("</g>")

    def arrow(self, p0, p1, c=None, color=ORANGE, sw=4, dash="14 10", head=True, hl=22):
        c = c or ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2)
        self.add(f'<path d="M{p0[0]} {p0[1]} Q{c[0]} {c[1]} {p1[0]} {p1[1]}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linecap="round" stroke-dasharray="{dash}"/>')
        if head:
            a = math.atan2(p1[1] - c[1], p1[0] - c[0])
            for d in (0.5, -0.5):
                self.add(f'<line x1="{p1[0]}" y1="{p1[1]}" x2="{p1[0] - hl * math.cos(a - d)}" y2="{p1[1] - hl * math.sin(a - d)}" stroke="{color}" stroke-width="{sw}" stroke-linecap="round"/>')

    def down(self, x, y1, y2):
        self.arrow((x, y1 + 3), (x, y2 - 3), None, INK, 3, "none", True, 14)

    def poly(self, pts, color=ORANGE, sw=4, dash="14 10", hl=22):
        d = "M" + " L".join(f"{x} {y}" for x, y in pts)
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="{dash}"/>')
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        a = math.atan2(y1 - y0, x1 - x0)
        for d_ in (0.5, -0.5):
            self.add(f'<line x1="{x1}" y1="{y1}" x2="{x1 - hl * math.cos(a - d_)}" y2="{y1 - hl * math.sin(a - d_)}" stroke="{color}" stroke-width="{sw}" stroke-linecap="round"/>')

    def arc(self, cx, cy, r, t0, t1, color, sw=26):
        """Cung nửa trên của gauge; t0..t1 trong [0,1] chạy trái sang phải."""
        pt = lambda t: (cx - r * math.cos(math.pi * t), cy - r * math.sin(math.pi * t))
        (x0, y0), (x1, y1) = pt(t0), pt(t1)
        self.add(f'<path d="M{x0:.1f} {y0:.1f} A{r} {r} 0 0 1 {x1:.1f} {y1:.1f}" fill="none" stroke="{color}" stroke-width="{sw}"/>')
        return pt

    def cross(self, x, y, s=24, color=RED):
        self.add(f'<path d="M{x - s} {y - s} L{x + s} {y + s} M{x + s} {y - s} L{x - s} {y + s}" stroke="{color}" stroke-width="9" stroke-linecap="round"/>')

    def ellipse(self, cx, cy, rx, ry, theme, shadow=True):
        fill, stroke = THEMES[theme]
        f = ' filter="url(#sh)"' if shadow else ""
        self.add(f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="{fill}" stroke="{stroke}" stroke-width="3.5"{f}/>')

    def diamond(self, cx, cy, w, h, theme):
        fill, stroke = THEMES[theme]
        pts = f"{cx},{cy - h / 2} {cx + w / 2},{cy} {cx},{cy + h / 2} {cx - w / 2},{cy}"
        self.add(f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="3.5" stroke-linejoin="round" filter="url(#sh)"/>')

    def line(self, p0, p1, color=INK, sw=3.5, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{p0[0]}" y1="{p0[1]}" x2="{p1[0]}" y2="{p1[1]}" stroke="{color}" stroke-width="{sw}" stroke-linecap="round"{d}/>')

    def person(self, cx, cy, r, theme):
        fill, stroke = THEMES[theme]
        self.add(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="3.5" filter="url(#sh)"/>')
        self.add(f'<circle cx="{cx}" cy="{cy - r * 0.22}" r="{r * 0.28}" fill="{stroke}"/>')
        self.add(f'<path d="M{cx - r * 0.55} {cy + r * 0.62} Q{cx - r * 0.55} {cy + r * 0.12} {cx} {cy + r * 0.12} Q{cx + r * 0.55} {cy + r * 0.12} {cx + r * 0.55} {cy + r * 0.62} Z" fill="{stroke}"/>')

    def dot(self, cx, cy, s, theme, r=24, size=26):
        _, stroke = THEMES[theme]
        self.add(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{stroke}" stroke="#fff" stroke-width="3"/>')
        self.text(cx, cy + size * 0.35, s, size, "#fff", "middle")

    def lines(self, x, y, rows, size=34, fill=INK, anchor="start", weight=700, leading=1.3):
        for i, r in enumerate(rows):
            self.text(x, y + i * size * leading, r, size, fill, anchor, weight)

    def label(self, cx, cy, s, size=30, color=INK, stroke="#bbb", fill="#fff"):
        w = len(s) * size * 0.56 + 36
        self.pill(cx - w / 2, cy - size * 0.85, w, size * 1.7, s, fill, stroke, size, color)

    def card(self, x, y, w, h, theme, title, subs=(), tsize=44, ssize=34, badge=None, r=14):
        """Hộp có tiêu đề và vài dòng phụ, căn giữa theo chiều dọc."""
        fill, stroke = THEMES[theme]
        self.rect(x, y, w, h, fill, stroke, 3.5, r)
        block = tsize * 1.15 + len(subs) * ssize * 1.25
        top = y + (h - block) / 2
        self.text(x + w / 2, top + tsize * 0.95, title, tsize, "#fff" if theme == "navy" else INK, "middle")
        for i, sub in enumerate(subs):
            self.text(x + w / 2, top + tsize * 1.15 + (i + 1) * ssize * 1.25 - ssize * 0.2, sub, ssize, "#dbe7ff" if theme == "navy" else GRAY, "middle", 400)
        if badge:
            self.badge(x + w - 14, y + 8, badge)

    def svg(self) -> str:
        f = FONTS[self.font]
        return f"""<!doctype html><html><head><meta charset="utf-8"><style>
{font_css(self.font)}
html,body{{margin:0;background:#fff}} text{{font-family:'{f["family"]}',cursive;letter-spacing:{f["spacing"]}px}}
</style></head><body><svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}">
<defs><filter id="sh" x="-10%" y="-10%" width="120%" height="130%"><feDropShadow dx="0" dy="5" stdDeviation="5" flood-color="#000" flood-opacity="0.14"/></filter></defs>
<rect width="{self.w}" height="{self.h}" fill="#fff"/><g transform="translate(0,{self.dy})">{''.join(self.parts)}</g></svg></body></html>"""


def render(canvas: Canvas, out: Path, name: str, scale: int = 2) -> Path:
    html = CACHE / f"{name}.html"
    html.parent.mkdir(parents=True, exist_ok=True)
    html.write_text(canvas.svg())
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--force-device-scale-factor={scale}",
                    "--virtual-time-budget=5000", f"--window-size={canvas.w},{canvas.h}", f"--screenshot={out}", f"file://{html}"],
                   check=True, capture_output=True)
    return out
