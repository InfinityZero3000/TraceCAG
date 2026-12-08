"""Vẽ lại sơ đồ kiến trúc TRACE-CAG bằng font chữ viết tay có đủ tiếng Việt; không sửa file nào trong repo.
python draw_arch_hand.py <out.png> <font> [fs] [scale]"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/nguyenhuuthang/Documents/RepoGitHub/LexiLingo/ai-service/model-development")
FONTDIR = Path(__file__).resolve().parent / "fontcache"
sys.path.insert(0, str(ROOT / "scripts"))
import handdrawn as hd  # noqa: E402

# key: (họ font, truy vấn Google Fonts, hệ số co chữ mặc định, letter-spacing)
CAND = {
    "patrick": ("Patrick Hand", "Patrick+Hand", 0.95, 0),
    "pangolin": ("Pangolin", "Pangolin", 0.90, 0),
    "mali": ("Mali", "Mali:wght@400;700", 0.80, 0),
    "itim": ("Itim", "Itim", 0.85, 0),
    "shantell": ("Shantell Sans", "Shantell+Sans:wght@400;700", 0.75, 0),
    "playpen": ("Playpen Sans", "Playpen+Sans:wght@400;700", 0.80, -0.5),
}
key = sys.argv[2]
family, query, fs_default, spacing = CAND[key]
FS = float(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] else fs_default
SCALE = int(sys.argv[4]) if len(sys.argv) > 4 else 2


def font_css(name: str) -> str:
    FONTDIR.mkdir(exist_ok=True)
    css_file = FONTDIR / f"{key}.css"
    if not css_file.exists():
        raw = subprocess.run(["curl", "-fsSL", "-A", "Mozilla/5.0 (Macintosh) Chrome/120",
                              f"https://fonts.googleapis.com/css2?family={query}&display=swap"],
                             check=True, capture_output=True, text=True).stdout
        for i, url in enumerate(re.findall(r"url\((https://[^)]+)\)", raw)):
            local = FONTDIR / f"{key}_{i}.ttf"
            subprocess.run(["curl", "-fsSL", "-o", str(local), url], check=True)
            raw = raw.replace(url, f"file://{local}")
        css_file.write_text(raw)
    return css_file.read_text()


hd.font_css = font_css
# Noto Sans lấy chữ Hy Lạp (ρ, κ) và ≤; Arial lấy mũi tên mà font viết tay không có
hd.FONTS[key] = dict(family=f"{family}', 'Noto Sans', 'Arial", spacing=spacing)

import draw_architecture_tracecag as d  # noqa: E402


class HandCanvas(hd.Canvas):
    fs = property(lambda self: FS, lambda self, v: None)
    font = property(lambda self: key, lambda self, v: None)

    def text(self, x, y, s, *a, **k):
        super().text(x, y, self.tr.get(s, s).replace("∥", "‖"), *a, **k)


d.Canvas = HandCanvas
print(hd.render(d.build("fit", "vi"), Path(sys.argv[1]), f"tracecag_architecture_{key}", scale=SCALE))
