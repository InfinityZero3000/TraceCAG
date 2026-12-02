"""Sơ đồ TRACE-CAG kiểu hand-drawn (Mali, tiếng Việt) cho khóa luận. Không sửa file nào trong repo.
python handfig.py <tên hình> <out.png> [scale]"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/nguyenhuuthang/Documents/RepoGitHub/LexiLingo/ai-service/model-development")
HERE = Path(__file__).resolve().parent
FONTDIR = HERE / "fontcache"
sys.path.insert(0, str(ROOT / "scripts"))
import handdrawn as hd  # noqa: E402
from handdrawn import GRAY, INK, ORANGE, RED, THEMES  # noqa: E402

GREEN = "#2f9e44"
PURPLE = "#7048e8"
FAMILY, QUERY = "Mali", "Mali:wght@400;700"


def font_css(name: str) -> str:
    FONTDIR.mkdir(exist_ok=True)
    css_file = FONTDIR / "mali.css"
    if not css_file.exists():
        raw = subprocess.run(["curl", "-fsSL", "-A", "Mozilla/5.0 (Macintosh) Chrome/120",
                              f"https://fonts.googleapis.com/css2?family={QUERY}&display=swap"],
                             check=True, capture_output=True, text=True).stdout
        for i, url in enumerate(re.findall(r"url\((https://[^)]+)\)", raw)):
            local = FONTDIR / f"mali_{i}.ttf"
            subprocess.run(["curl", "-fsSL", "-o", str(local), url], check=True)
            raw = raw.replace(url, f"file://{local}")
        css_file.write_text(raw)
    return css_file.read_text()


hd.font_css = font_css
# Noto Sans lấy ρ, κ, ≤; Arial lấy mũi tên mà Mali không có
hd.FONTS["mali"] = dict(family=f"{FAMILY}', 'Noto Sans', 'Arial", spacing=0)


class C(hd.Canvas):
    font = property(lambda self: "mali", lambda self, v: None)

    def text(self, x, y, s, size=30, fill=INK, anchor="start", weight=700):
        super().text(x, y, s.replace("∥", "‖"), size, fill, anchor, weight)

    def halo(self, x, y, s, size=22, fill=INK, anchor="start", weight=400, bg="#fff"):
        """Chữ trên nền trắng để đọc được khi đè lên đường kẻ."""
        w = len(s) * size * 0.5 + 12
        x0 = x - w / 2 if anchor == "middle" else x - 6
        self.add(f'<rect x="{x0:.1f}" y="{y - size * 0.95:.1f}" width="{w:.1f}" height="{size * 1.3:.1f}" rx="5" fill="{bg}"/>')
        self.text(x, y, s, size, fill, anchor, weight)

    # hộp gọn: tiêu đề + dòng phụ
    def bx(self, x, y, w, h, theme, title, sub=None, ts=32, ss=23, badge=None):
        self.box(x, y, w, h, theme, title, sub, badge, ts, ss, True)

    def dbox(self, x, y, w, h, theme, title, sub, note, ts=32, ss=22, ns=21):
        """Hộp nét đứt có thêm dòng ghi chú (cấu hình riêng)."""
        fill, stroke = THEMES[theme]
        self.rect(x, y, w, h, fill, stroke, 3.5, 14, True, "12 8")
        cx = x + w / 2
        self.text(cx, y + 38, title, ts, INK, "middle")
        self.text(cx, y + 69, sub, ss, GRAY, "middle", 400)
        self.text(cx, y + 97, note, ns, stroke, "middle", 400)

    def lab(self, x, y, s, color=GRAY, size=22, anchor="start"):
        self.text(x, y, s, size, color, anchor, 400)

    def dn(self, x, y1, y2, color=INK, dash="none", sw=3):
        self.arrow((x, y1 + 3), (x, y2 - 3), None, color, sw, dash, True, 15)

    def rt(self, y, x1, x2, color=INK, dash="none", sw=3):
        self.arrow((x1 + 3, y), (x2 - 3, y), None, color, sw, dash, True, 15)


def fig_arch() -> C:
    c = C(1300, 1440)
    # hàng trên: máy khách, cổng, dịch vụ nghiệp vụ
    c.bx(40, 25, 270, 80, "blue", "Flutter app", "ứng dụng người học", 30, 22, None)
    c.badge(300, 33, "flutter", 28)
    c.rt(65, 312, 378)
    c.bx(380, 25, 270, 80, "gray", "nginx", "cổng /api/v1/ai", 30, 22)
    c.badge(640, 33, "nginx", 28)
    c.bx(880, 25, 380, 80, "green", "backend", "epoch · trạng thái người học", 30, 22)
    c.badge(1248, 33, "fastapi", 28)

    # khung ai-service
    c.rect(20, 150, 1260, 860, "#fff", INK, 4, 20)
    c.badge(62, 160, "python", 30)
    c.text(108, 172, "ai-service · trace-cag", 30)
    c.bx(70, 200, 1160, 70, "gray", "input_node", "hồ sơ · lịch sử · epoch người học", 30, 22)
    c.dn(515, 105, 200)
    c.arrow((1070, 108), (1070, 197), None, ORANGE, 4, "14 10", True, 18)
    c.lab(1086, 132, "epoch, trạng thái", ORANGE, 22)

    # bộ điều khiển tái dùng
    c.rect(40, 295, 600, 690, "#fff", INK, 3.5, 20, False, "14 10")
    c.text(65, 345, "điều khiển tái dùng", 34)
    c.text(615, 342, "L0 · L1", 26, ORANGE, "end", 400)
    c.dn(340, 270, 296)
    c.bx(65, 375, 270, 78, "yellow", "L0 khoá", "md5(user·query·level)", 30, 21)
    c.bx(345, 375, 270, 78, "yellow", "L1 bucket", "ý định·epoch·lịch sử", 30, 21)
    c.bx(65, 490, 550, 78, "pink", "PCC · cổng cứng", "lệch một chiều = full", 30, 23)
    c.bx(65, 605, 550, 78, "pink", "SCAR · rủi ro ρ", "ρ ≤ 0,25 reuse · ρ ≤ 0,55 patch", 30, 23)
    c.bx(65, 720, 550, 78, "pink", "kiểm lại phụ thuộc", "phiên bản lúc phục vụ", 30, 23)
    for a, b in ((453, 490), (568, 605), (683, 720)):
        c.dn(340, a, b)
    c.dn(340, 798, 832)
    for i, (theme, s) in enumerate((("green", "reuse"), ("yellow", "patch"), ("orange", "full"))):
        c.bx(65 + i * 185, 835, 160, 54, theme, s, None, 30)
    c.lab(65, 935, "reuse · patch → không gọi LLM", GREEN, 24)

    # đường dựng lại
    c.rect(670, 295, 590, 690, "#fff", INK, 3.5, 20, False, "14 10")
    c.text(695, 345, "đường dựng lại", 34)
    c.text(1235, 342, "L2 · full", 26, ORANGE, "end", 400)
    c.bx(695, 375, 540, 78, "blue", "kg_diagnose", "kg_expand ‖ chẩn đoán", 30, 23)
    c.bx(695, 490, 540, 78, "blue", "truy hồi lai", "BM25 ‖ dense → RRF → cross-encoder → 5", 30, 22)
    c.dbox(695, 605, 540, 108, "purple", "IRCoT cầu nối", "LLM nêu thực thể → tìm trên kho → top-2",
           "chỉ ở cấu hình hỏi đáp nhiều bước")
    c.bx(695, 750, 540, 78, "green", "bộ đọc", "qwen3.8-27b · sinh phản hồi", 30, 23)
    c.bx(695, 865, 540, 78, "yellow", "ghi cache + κ", "chỉ khi qua cổng chất lượng", 30, 23)
    for a, b in ((453, 490), (568, 605), (713, 750), (828, 865)):
        c.dn(965, a, b)
    c.poly([(552, 862), (655, 862), (655, 414), (693, 414)], ORANGE, 4, "14 10", 18)

    # kho dữ liệu và dịch vụ ngoài
    xs = (25, 345, 665, 985)
    c.card(xs[0], 1065, 285, 120, "yellow", "redis", ("phản hồi · bucket L1", "chỉ mục ngược"), 32, 22, "redis")
    c.card(xs[1], 1065, 285, 120, "yellow", "KuzuDB", ("đồ thị khái niệm", "nhúng, cho kg_expand"), 32, 22)
    c.card(xs[2], 1065, 285, 120, "orange", "groq", ("chẩn đoán · IRCoT", "bộ đọc"), 32, 22, "groq")
    c.card(xs[3], 1065, 285, 120, "yellow", "mongodb", ("chat · spool quan sát", "gửi lô sang backend"), 32, 22, "mongodb")
    for x, t in zip(xs, ("đọc · ghi", "truy vấn", "gọi LLM", "ghi")):
        cx = x + 142
        c.arrow((cx, 1013), (cx, 1062), None, ORANGE, 4, "14 10", True, 18)
        c.lab(cx + 14, 1045, t, ORANGE, 22)

    # chứng chỉ
    c.rect(25, 1225, 1250, 130, "#fff", INK, 3.5, 18)
    c.text(55, 1268, "chứng chỉ κ", 34)
    c.text(1245, 1265, "đi kèm mọi mục đệm", 24, ORANGE, "end", 400)
    c.lab(55, 1304, "chiều bắt buộc · phụ thuộc + phiên bản · slot vá được · băm sự kiện · băm nguồn", GRAY, 23)
    c.lab(55, 1337, "đổi một phụ thuộc → chỉ mục ngược loại đúng các mục đệm trỏ tới nó", RED, 23)

    c.lab(40, 1395, "nét liền = điều khiển · đứt nét = dữ liệu / cache · đỏ = vô hiệu hóa", GRAY, 23)
    c.lab(40, 1425, "hộp tím nét đứt: chỉ chạy ở cấu hình hỏi đáp nhiều bước (Chương 7), không có trong luồng chat sản phẩm", PURPLE, 23)
    return c


def panel(c, y0, y1, head, sub=None):
    c.rect(20, y0, 1260, y1 - y0, "#fafafa", "#8a8a8a", 2.5, 20, False)
    c.text(650, y0 + 52, head, 30, INK, "middle")
    if sub:
        c.lab(650, y0 + 88, sub, GRAY, 22, "middle")


def fig_cag() -> C:
    c = C(1300, 1290)
    panel(c, 20, 520, "CAG gốc: nạp trước cả kho, không truy hồi khi hỏi")
    c.lab(45, 122, "một lần, ngoại tuyến", GRAY, 22)
    c.bx(40, 135, 330, 95, "gray", "kho tri thức", "nhỏ, cố định, vừa ngữ cảnh", 30, 22)
    c.bx(480, 135, 340, 95, "blue", "nạp trước", "cả kho vào ngữ cảnh dài", 30, 22)
    c.bx(930, 135, 330, 95, "gray", "cache KV", "trạng thái của mô hình", 30, 22)
    c.rt(182, 372, 478)
    c.rt(182, 822, 928)
    c.lab(45, 300, "mỗi câu hỏi", GRAY, 22)
    c.bx(40, 322, 250, 100, "gray", "câu hỏi", None, 30)
    c.bx(375, 322, 500, 100, "purple", "mô hình đọc ngữ cảnh", "dùng KV có sẵn, không truy hồi", 30, 22)
    c.bx(950, 322, 310, 100, "green", "câu trả lời", None, 30)
    c.rt(372, 292, 373)
    c.rt(372, 877, 948)
    c.arrow((1090, 232), (800, 320), (1050, 296), GRAY, 3, "10 8", True, 16)
    c.lab(1062, 288, "dùng lại", GRAY, 22)
    c.text(650, 485, "tri thức đổi  →  tính lại cache cho cả kho", 26, RED, "middle")

    panel(c, 550, 1270, "TRACE-CAG: cổng chứng nhận, dựng lại khi cần",
          "không nạp trước gì · không có KV · cái được lưu là phản hồi và gói bằng chứng")
    c.bx(40, 665, 440, 90, "blue", "yêu cầu", "câu hỏi + trạng thái người học", 30, 22)
    c.card(40, 800, 440, 120, "yellow", "cổng bộ đệm", ("L0 khoá chính xác", "L1: PCC cứng → SCAR"), 30, 22)
    c.card(40, 985, 440, 120, "green", "REUSE / PATCH", ("trả phản hồi đã lưu hoặc đã vá", "không gọi LLM"), 30, 22)
    c.dn(260, 755, 800)
    c.dn(260, 920, 985, GREEN)
    c.lab(280, 962, "trúng và an toàn", GREEN, 22)

    c.bx(820, 665, 440, 90, "blue", "truy hồi lai", "BM25 ‖ dense → RRF → cross-encoder", 30, 21)
    c.bx(820, 795, 440, 95, "purple", "IRCoT cầu nối", "tìm thực thể cầu nối trên toàn kho", 30, 21)
    c.bx(820, 930, 440, 90, "green", "bộ đọc", "đọc cửa sổ 5 đoạn + đoạn cầu nối", 30, 21)
    c.bx(820, 1060, 440, 95, "yellow", "ghi cache + chứng chỉ κ", "phụ thuộc · slot vá · băm nguồn", 30, 21)
    for a, b in ((755, 795), (890, 930), (1020, 1060)):
        c.dn(1040, a, b)
    c.arrow((482, 825), (818, 712), None, RED, 4, "none", True, 18)
    c.lab(520, 742, "FULL: dựng lại (L2)", RED, 22)

    c.bx(400, 1175, 400, 70, "gray", "kho bộ đệm", "phản hồi, chứng chỉ, chỉ mục ngược", 28, 20)
    c.poly([(1040, 1155), (1040, 1210), (802, 1210)], INK, 3, "none", 15)
    c.lab(905, 1198, "ghi", GRAY, 22)
    c.poly([(560, 1173), (560, 880), (484, 880)], GRAY, 3, "10 8", 15)
    c.lab(572, 1040, "tra cứu", GRAY, 22)
    return c


def diamond_text(c, cx, cy, w, h, theme, l1, l2=None, size=24):
    c.diamond(cx, cy, w, h, theme)
    if l2:
        c.text(cx, cy - 4, l1, size, INK, "middle")
        c.text(cx, cy + 27, l2, size, INK, "middle")
    else:
        c.text(cx, cy + 8, l1, size, INK, "middle")


def dot_end(c, cx, cy):
    c.add(f'<circle cx="{cx}" cy="{cy}" r="20" fill="#fff" stroke="{INK}" stroke-width="3.5"/>')
    c.add(f'<circle cx="{cx}" cy="{cy}" r="11" fill="{INK}"/>')


def dot_start(c, cx, cy):
    c.add(f'<circle cx="{cx}" cy="{cy}" r="16" fill="{INK}"/>')


def fig_flow() -> C:
    c = C(1300, 1590)
    X, W = 170, 560
    cx = X + W / 2
    dot_start(c, cx, 28)
    c.dn(cx, 44, 65)
    c.bx(X, 65, W, 75, "gray", "nhận yêu cầu", "văn bản, hoặc bản chép lời giọng nói", 28, 21)
    c.dn(cx, 140, 180)
    c.bx(X, 180, W, 75, "blue", "input_node: nạp ngữ cảnh", "câu hỏi · hồ sơ · lịch sử · trình độ", 28, 21)
    c.dn(cx, 255, 295)
    c.bx(X, 295, W, 75, "yellow", "cache_gate_node: cổng bộ đệm", "L0, rồi L1 với PCC và SCAR (đọc Redis)", 28, 21)
    c.dn(cx, 370, 395)
    diamond_text(c, cx, 470, 420, 150, "yellow", "có mục đệm", "dùng được?")
    c.rt(470, 662, 828)
    c.lab(715, 455, "có", GREEN, 24)
    c.bx(830, 430, 430, 80, "green", "trả phản hồi đã lưu", "hoặc đã vá (REUSE, PATCH)", 28, 21)
    c.dn(1045, 510, 540)
    dot_end(c, 1045, 560)
    c.dn(cx, 545, 585)
    c.lab(465, 570, "không", GRAY, 22)

    c.bx(X, 585, W, 90, "blue", "kg_diagnose_node", "mở rộng đồ thị khái niệm ‖ chẩn đoán lỗi (song song)", 28, 21)
    c.dn(cx, 675, 710)
    diamond_text(c, cx, 785, 420, 150, "gray", "độ tin cậy", "chẩn đoán ≥ 0,5?")
    c.rt(785, 662, 828, INK)
    c.lab(700, 770, "không", GRAY, 22)
    c.bx(830, 745, 430, 80, "gray", "ask_clarify_node", "hỏi lại để làm rõ yêu cầu", 28, 21)
    c.dn(1045, 825, 850)
    dot_end(c, 1045, 870)
    c.dn(cx, 860, 900)
    c.lab(465, 880, "có", GREEN, 22)
    diamond_text(c, cx, 975, 420, 150, "blue", "cần giải thích", "bằng tiếng mẹ đẻ?")
    c.rt(975, 662, 828)
    c.lab(715, 960, "có", GREEN, 24)
    c.card(830, 925, 430, 100, "blue", "vietnamese_node", ("thêm gợi ý tiếng Việt", "khi yêu cầu rõ, hoặc A1/A2 có lỗi"), 28, 20)
    c.dn(cx, 1050, 1095)
    c.lab(465, 1078, "không", GRAY, 22)

    c.bx(X, 1095, W, 85, "cyan", "retrieve_node: truy hồi lai", "đồ thị khái niệm + vectơ MiniLM, có ngân sách", 28, 21)
    c.poly([(1045, 1027), (1045, 1115), (732, 1115)], INK, 3, "none", 15)
    c.dbox(800, 1195, 460, 108, "purple", "IRCoT một vòng", "bộ đọc nêu thực thể cầu nối", "chỉ ở cấu hình hỏi đáp nhiều bước")
    c.poly([(732, 1160), (770, 1160), (770, 1230), (798, 1230)], PURPLE, 3, "10 8", 15)
    c.poly([(798, 1280), (770, 1280), (770, 1332), (734, 1332)], PURPLE, 3, "10 8", 15)
    c.dn(cx, 1180, 1290)
    c.bx(X, 1290, W, 85, "green", "generate_node: sinh phản hồi", "mô hình ngôn ngữ, từ ngữ cảnh đã chọn", 28, 21)
    c.dn(cx, 1375, 1410)
    c.bx(X, 1410, W, 80, "yellow", "ghi mục đệm kèm chứng chỉ", "vào Redis, nếu đủ điều kiện ghi", 28, 21)
    c.rt(1450, 732, 828, GRAY, "10 8")
    c.bx(830, 1410, 430, 80, "gray", "gửi quan sát học tập", "về backend qua vùng đệm MongoDB", 26, 20)
    c.dn(cx, 1490, 1520)
    dot_end(c, cx, 1540)
    return c


def fig_ircot() -> C:
    c = C(1300, 1350)
    X, W = 130, 740
    cx = X + W / 2
    c.bx(cx - 200, 25, 400, 70, "gray", "câu hỏi q", None, 30)
    c.dn(cx, 95, 135)
    c.card(X, 135, W, 125, "blue", "truy hồi lần đầu", ("BM25 ‖ dense → RRF (50 đoạn) → cross-encoder", "cửa sổ D = 5 đoạn đầu"), 30, 22)
    c.dn(cx, 260, 300)
    c.card(X, 300, W, 115, "purple", "bước suy luận thứ nhất", ("bộ đọc xem q và D", "nêu thực thể cầu nối e còn thiếu"), 30, 22)
    c.dn(cx, 415, 450)
    diamond_text(c, cx, 540, 560, 170, "gray", "có thực thể e và", "câu hỏi nhiều bước?", 26)
    c.dn(cx, 625, 680)
    c.lab(cx + 14, 658, "có", GREEN, 24)
    c.card(X, 680, W, 125, "blue", "truy hồi lần hai", ("tìm trên toàn kho chỉ bằng e, lấy 2 đoạn đầu", "bỏ đoạn đã có trong D"), 30, 22)
    c.dn(cx, 805, 845)
    c.card(X, 845, W, 110, "yellow", "hợp đồng cầu nối", ("chỉ giữ đoạn có nhắc tới e", "đoạn không neo vào e bị loại"), 30, 22)
    c.dn(cx, 955, 1020)
    c.card(X, 1020, W, 165, "green", "bước đọc cuối", ("bộ đọc xem D cùng các đoạn cầu nối",
           "suy luận mức thấp, ngân sách 320 token, không được trả lời “unknown”",
           "hết ngân sách mà nội dung rỗng → gọi lại không suy luận"), 30, 21)
    c.poly([(cx + 280, 540), (1120, 540), (1120, 1100), (X + W + 3, 1100)], INK, 3, "none", 15)
    c.lab(900, 520, "không: chỉ đọc D", GRAY, 22)
    c.dn(cx, 1185, 1230)
    c.bx(cx - 160, 1230, 320, 70, "green", "câu trả lời", None, 30)
    return c


def fig_tiers() -> C:
    c = C(1300, 1000)
    X, W = 40, 720
    cx = X + W / 2
    c.bx(X, 25, W, 85, "gray", "yêu cầu", "câu hỏi · trình độ · hồ sơ người học", 30, 22)
    c.dn(cx, 110, 170)
    c.card(X, 170, W, 125, "blue", "tầng L0: tra khóa chính xác", ("khóa băm = (người dùng, câu hỏi chuẩn hóa, trình độ)",), 30, 22)
    c.dn(cx, 295, 365)
    c.lab(cx + 14, 338, "không trúng", GRAY, 22)
    c.card(X, 365, W, 170, "blue", "tầng L1: ứng viên gần đúng",
           ("ứng viên cùng nhóm khái niệm với câu hỏi", "chấm bằng PCC (cổng cứng) và SCAR (điểm rủi ro ρ)",
            "chọn ứng viên có điểm xếp hạng cao nhất"), 30, 22)
    c.dn(cx, 535, 610)
    c.lab(cx + 14, 580, "không có ứng viên an toàn", GRAY, 22)
    c.card(X, 610, W, 140, "cyan", "tầng L2: dựng lại phản hồi", ("chẩn đoán lỗi · truy hồi lai · bộ đọc", "IRCoT ở cấu hình hỏi đáp nhiều bước"), 30, 22)
    c.dn(cx, 750, 820)
    c.bx(X, 820, W, 90, "yellow", "ghi vào bộ đệm kèm chứng chỉ", "chỉ khi thỏa điều kiện ghi", 30, 22)
    # kết quả khi trúng
    c.card(850, 190, 410, 330, "green", "trả phản hồi", ("đã lưu (REUSE)", "hoặc đã vá (PATCH)", "", "không gọi LLM"), 30, 24)
    c.rt(232, 762, 848, GREEN)
    c.lab(775, 214, "trúng", GREEN, 22)
    c.rt(450, 762, 848, GREEN)
    c.lab(775, 432, "trúng", GREEN, 22)
    c.lines(850, 580, ["mọi lần trúng đều qua", "PCC, SCAR và kiểm lại", "phụ thuộc trước khi trả"], 22, GRAY, "start", 400, 1.35)
    # điều kiện dừng sớm
    c.rect(800, 25, 460, 112, "#fff", RED, 3, 14, False, "12 8")
    c.lines(1030, 57, ["dừng ngay ở FULL nếu bộ đệm tắt,", "không đọc được epoch hồ sơ, hoặc", "không xác định được phạm vi người dùng"], 21, RED, "middle", 400, 1.3)
    return c


def fig_decision() -> C:
    c = C(1300, 1170)
    cx = 440
    c.bx(cx - 260, 25, 520, 80, "gray", "ứng viên trong bộ đệm", "kèm chứng chỉ", 30, 22)
    c.dn(cx, 105, 150)
    diamond_text(c, cx, 240, 600, 170, "yellow", "PCC: mọi ràng buộc cứng", "đều được thỏa?", 25)
    c.rt(240, 742, 898, RED)
    c.lab(770, 225, "không", RED, 22)
    c.bx(900, 205, 360, 70, "red", "FULL: dựng lại", None, 28)
    c.dn(cx, 325, 375)
    c.lab(cx + 14, 355, "có", GREEN, 24)
    c.card(cx - 380, 375, 760, 160, "pink", "SCAR: tính điểm rủi ro ρ",
           ("ρ = 0,20·δý định + 0,30·(1 − Jkhái niệm) + 0,15·(1 − Jquan hệ)", "+ 0,20·δbằng chứng + 0,15·max(tuổi, δphiên bản)"), 30, 22)
    c.dn(cx, 535, 590)
    diamond_text(c, cx, 690, 640, 190, "gray", "ρ ≤ 0,25 và câu chuẩn hóa", "trùng với ứng viên?", 25)
    c.rt(690, 762, 898, GREEN)
    c.lab(790, 675, "có", GREEN, 24)
    c.card(900, 645, 360, 100, "green", "REUSE", ("trả nguyên văn", "sau khi kiểm lại phụ thuộc"), 30, 21)
    c.dn(cx, 785, 840)
    c.lab(cx + 14, 820, "không", GRAY, 22)
    diamond_text(c, cx, 950, 640, 190, "gray", "ρ ≤ 0,55 và chỗ khác nhau", "nằm trong các ô được vá?", 25)
    c.rt(950, 762, 898, GREEN)
    c.lab(790, 935, "có", GREEN, 24)
    c.card(900, 880, 360, 140, "yellow", "PATCH", ("vá trình độ và dòng “xem thêm”", "kiểm sau vá: băm sự kiện", "và băm nguồn khớp chứng chỉ"), 30, 20)
    c.dn(cx, 1045, 1090)
    c.lab(cx + 14, 1075, "không", GRAY, 22)
    c.bx(cx - 180, 1090, 360, 65, "red", "FULL: dựng lại", None, 28)
    c.poly([(1080, 1022), (1080, 1122), (622, 1122)], RED, 3, "10 8", 15)
    c.lab(1092, 1070, "sai: FULL", RED, 21)
    return c


def kv(c, x, y, kw, vw, h, key, lines, vtheme="white", ks=22, vs=21):
    kfill, kstroke = THEMES["gray"]
    vfill, vstroke = THEMES[vtheme] if vtheme in THEMES else ("#fff", "#1c7ed6")
    c.rect(x, y, kw, h, kfill, kstroke, 3, 12, False)
    c.text(x + kw / 2, y + h / 2 + 8, key, ks, INK, "middle")
    c.rect(x + kw + 8, y, vw, h, vfill, vstroke, 3, 12, False)
    top = y + h / 2 - (len(lines) - 1) * 13 + 7
    for i, ln in enumerate(lines):
        c.text(x + kw + 22, top + i * 27, ln, vs, INK, "start", 400)


def fig_entry() -> C:
    c = C(1300, 950)
    c.bx(30, 25, 640, 62, "blue", "mục đệm", None, 30)
    kv(c, 30, 97, 190, 440, 72, "khóa", ["băm (câu hỏi chuẩn hóa, trình độ,", "phạm vi người dùng)"], "gray")
    kv(c, 30, 179, 190, 440, 52, "phản hồi", ["văn bản đã sinh"], "gray")
    kv(c, 30, 241, 190, 440, 52, "gói bằng chứng", ["các đoạn và nguồn đã dùng"], "gray")
    c.rect(20, 315, 660, 535, "#fff", "#8a8a8a", 2.5, 18, False, "12 8")
    c.lab(42, 352, "chứng chỉ (cấu trúc phiên bản 3)", GRAY, 24)
    kv(c, 36, 372, 190, 440, 100, "chiều bắt buộc", ["ý định, trình độ, epoch hồ sơ,", "phiên bản chính sách, phiên bản", "đồ thị, đích câu trả lời"], "cyan")
    kv(c, 36, 482, 190, 440, 75, "phụ thuộc", ["danh sách các thứ phản hồi dựa vào,", "mỗi thứ kèm phiên bản lúc ghi"], "cyan")
    kv(c, 36, 567, 190, 440, 75, "ô được phép vá", ["nhãn trình độ;", "dòng “xem thêm” các khái niệm"], "cyan")
    kv(c, 36, 652, 190, 440, 75, "băm sự kiện", ["băm phần sự kiện của phản hồi,", "khi bỏ hai ô vá"], "cyan")
    kv(c, 36, 737, 190, 440, 55, "băm nguồn", ["băm danh sách nguồn bằng chứng"], "cyan")

    c.bx(830, 25, 440, 62, "blue", "chỉ mục phụ thuộc ngược", None, 28)
    for i, (k, v) in enumerate((("phụ thuộc d₁", "→ mục a, mục b"), ("phụ thuộc d₂", "→ mục b"), ("phụ thuộc d₃", "→ mục a, mục c"))):
        kv(c, 830, 97 + i * 62, 190, 242, 52, k, [v], "white")
    c.poly([(682, 520), (740, 520), (740, 160), (828, 160)], ORANGE, 4, "14 10", 18)
    c.lines(748, 330, ["đăng ký", "khi ghi"], 22, ORANGE, "start", 400, 1.25)
    c.dn(1050, 285, 345)
    c.card(830, 345, 440, 112, "red", "phụ thuộc d₂ đổi phiên bản", ("(ví dụ: hồ sơ người học được cập nhật)",), 26, 20)
    c.dn(1050, 457, 520)
    c.card(830, 520, 440, 150, "green", "loại đúng các mục trỏ tới d₂", ("(mục b); các mục khác giữ nguyên,", "không xóa cả bộ đệm"), 26, 21)
    c.rect(830, 720, 440, 120, "#fff", INK, 3, 14, False, "12 8")
    c.lines(1050, 765, ["trước khi phục vụ: đối chiếu lại", "bản chụp phiên bản phụ thuộc", "với giá trị hiện tại"], 21, INK, "middle", 400, 1.3)
    c.rect(20, 872, 1250, 62, "#fff", INK, 3, 14, False, "12 8")
    c.text(645, 912, "nhóm L1 theo khái niệm mang phiên bản theo epoch hồ sơ: hồ sơ đổi thì cả nhóm cũ hết hiệu lực", 22, INK, "middle", 400)
    return c


def fig_seq() -> C:
    c = C(1300, 1290)
    xs = [120, 375, 630, 885, 1140]
    TOP_BG, BOT_BG = "#eefbf0", "#fff3ee"
    # vùng alt: phía trên (có ứng viên an toàn), phía dưới (dựng lại)
    c.rect(20, 655, 1260, 275, TOP_BG, GREEN, 3, 14, False, "12 8")
    c.rect(20, 935, 1260, 310, BOT_BG, ORANGE, 3, 14, False, "12 8")
    for x in xs:
        c.line((x, 105), (x, 1268), "#9aa0a6", 3, "12 9")
    heads = (("Điều phối", "gray", None, None), ("Cổng bộ đệm", "yellow", "L0 · L1", None), ("Redis", "yellow", "kho đệm", "redis"),
             ("Backend", "green", "dịch vụ nghiệp vụ", "fastapi"), ("Đường dựng lại", "cyan", "L2", None))
    for x, (n, th, sb, bd) in zip(xs, heads):
        c.bx(x - 108, 20, 216, 85, th, n, sb, 26, 20)
        if bd:
            c.badge(x + 96, 28, bd, 24)
    c.pill(36, 668, 290, 38, "có ứng viên an toàn", "#fff", GREEN, 22, GREEN)
    c.pill(36, 948, 640, 38, "không có ứng viên an toàn, hoặc phụ thuộc đã đổi", "#fff", ORANGE, 22, ORANGE)

    def msg(x0, x1, y, text, n=None, color=INK, dashed=False, bg="#fff"):
        c.arrow((x0, y), (x1, y), None, color, 3.5, "10 8" if dashed else "none", True, 16)
        if n is not None:
            dx = min(x0, x1) + 26
            c.dot(dx, y - 25, str(n), "gray" if color == INK else ("green" if color == GREEN else "orange"), 17, 20)
            c.halo(dx + 28, y - 14, text, 23, INK, "start", 400, bg)
        else:
            c.halo((x0 + x1) / 2, y - 12, text, 22, color if color != INK else GRAY, "middle", 400, bg)

    msg(xs[0], xs[1], 172, "yêu cầu (câu hỏi, trình độ, phạm vi người dùng)", 1)
    msg(xs[1], xs[3], 245, "đọc epoch hồ sơ", 2)
    msg(xs[3], xs[1], 300, "epoch", None, "#1c7ed6", True)
    msg(xs[1], xs[2], 368, "tra khóa chính xác (L0)", 3)
    msg(xs[2], xs[1], 423, "trúng hoặc không trúng", None, "#1c7ed6", True)
    msg(xs[1], xs[2], 491, "lấy ứng viên cùng nhóm khái niệm (L1)", 4)
    msg(xs[2], xs[1], 546, "ứng viên kèm chứng chỉ", None, "#1c7ed6", True)
    c.bx(412, 566, 640, 74, "pink", "PCC · SCAR", "chọn ứng viên có điểm xếp hạng cao nhất", 26, 21)
    c.dot(xs[1], 603, "5", "pink", 18, 21)
    msg(xs[1], xs[2], 760, "đối chiếu bản chụp phụ thuộc", 6, INK, False, TOP_BG)
    msg(xs[2], xs[1], 815, "phiên bản hiện tại", None, "#1c7ed6", True, TOP_BG)
    msg(xs[1], xs[0], 890, "phản hồi nguyên văn (REUSE) hoặc đã vá (PATCH)", 7, GREEN, False, TOP_BG)
    msg(xs[1], xs[4], 1045, "dựng lại (FULL)", 8, ORANGE, False, BOT_BG)
    msg(xs[4], xs[1], 1100, "phản hồi mới và gói bằng chứng", None, ORANGE, True, BOT_BG)
    msg(xs[1], xs[2], 1165, "ghi mục đệm, chứng chỉ, chỉ mục ngược (nếu đủ điều kiện ghi)", 9, INK, False, BOT_BG)
    msg(xs[1], xs[0], 1225, "phản hồi mới", 10, INK, False, BOT_BG)
    return c


FIGS = {"entry": fig_entry, "seq": fig_seq, "arch": fig_arch, "cag": fig_cag, "flow": fig_flow, "ircot": fig_ircot, "tiers": fig_tiers, "decision": fig_decision}

if __name__ == "__main__":
    name, out = sys.argv[1], Path(sys.argv[2])
    scale = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    print(hd.render(FIGS[name](), out, f"thesis_{name}", scale=scale))
