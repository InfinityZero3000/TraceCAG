"""Hình cho slide khoá luận (tiếng Việt, style hand-drawn, font Playpen Sans).

python scripts/draw_deck_figures.py [tên ...]      # mặc định: tất cả, ghi vào docs/figures/deck/
Mỗi hình có cùng tỉ lệ với khung ảnh trong slide để thay thẳng vào .pptx.
"""
import sys
from pathlib import Path

from handdrawn import GRAY, INK, ORANGE, RED, ROOT, Canvas, render

OUT = ROOT / "docs" / "figures" / "deck"
FIGS: dict = {}
TS, SS = 44, 34  # cỡ chữ tiêu đề / dòng phụ trong hộp (px trên canvas rộng 1600)


def fig(name, w, h):
    def deco(fn):
        FIGS[name] = (w, h, fn)
        return fn
    return deco


def A(c, p0, p1, ctrl=None, color=INK, dash="none", hl=24, sw=4):
    c.arrow(p0, p1, ctrl, color, sw, dash, True, hl)


@fig("s10_context", 1600, 900)
def s10(c: Canvas):
    c.card(500, 30, 600, 140, "cyan", "Nhà cung cấp AI", ["LLM · STT · TTS"], TS, SS)
    c.card(480, 300, 640, 270, "navy", "LEXILINGO", ["Nền tảng học tiếng Anh", "Phản hồi theo trạng thái người học"], 52, 36)
    c.person(140, 440, 62, "blue")
    c.text(140, 565, "Người học", 40, INK, "middle")
    c.person(1460, 440, 62, "green")
    c.text(1460, 565, "Quản trị viên", 40, INK, "middle")
    c.card(70, 690, 540, 150, "yellow", "Nguồn nội dung", ["Từ vựng · Báo · Video"], TS, SS)
    c.card(990, 690, 540, 150, "purple", "Dịch vụ danh tính", ["Thông báo · Quyền lợi"], TS, SS)
    A(c, (800, 172), (800, 298))
    A(c, (210, 440), (478, 440))
    A(c, (1390, 440), (1122, 440))
    c.poly([(340, 688), (340, 600), (620, 600), (620, 572)], INK, 4, "none", 24)
    c.poly([(1260, 688), (1260, 600), (980, 600), (980, 572)], INK, 4, "none", 24)
    c.text(800, 880, "Ranh giới hệ thống: ứng dụng, dịch vụ nghiệp vụ, AI và dữ liệu", 30, GRAY, "middle", 400)



def col(theme):
    from handdrawn import THEMES
    return THEMES[theme][1]


def box_dash(c, x, y, w, h, theme, title, subs=(), tsize=TS, ssize=SS, dash="12 8"):
    from handdrawn import THEMES
    fill, stroke = THEMES[theme]
    c.rect(x, y, w, h, fill, stroke, 3.5, 14, False, dash)
    block = tsize * 1.15 + len(subs) * ssize * 1.25
    top = y + (h - block) / 2
    c.text(x + w / 2, top + tsize * 0.95, title, tsize, INK, "middle")
    for k, sub in enumerate(subs):
        c.text(x + w / 2, top + tsize * 1.15 + (k + 1) * ssize * 1.25 - ssize * 0.2, sub, ssize, GRAY, "middle", 400)


def region(c, x, y, w, h, fill, stroke, title, tcolor, tsize=28, tx=None):
    c.rect(x, y, w, h, fill, stroke, 3, 30, False, "14 10")
    tw = len(title) * tsize * 0.62 + 40
    tx = x + 40 if tx is None else tx
    c.rect(tx, y - tsize * 0.95, tw, tsize * 1.9, "#fff", stroke, 2.5, tsize * 0.95, False)
    c.text(tx + tw / 2, y + tsize * 0.35, title, tsize, tcolor, "middle")


def usecase_list(c, items, cy0, pitch, cx=840, rx=400, ry=44, size=38):
    groups = {"blue": "blue", "cyan": "cyan", "green": "green"}
    for k, (n, text, theme) in enumerate(items):
        y = cy0 + k * pitch
        c.ellipse(cx, y, rx, ry, theme)
        c.text(cx + 30, y + size * 0.35, text, size, INK, "middle")
        c.dot(cx - rx + 66, y, n, theme, 26, 26)


@fig("s12_usecase_learner", 1600, 1120)
def s12(c: Canvas):
    c.rect(330, 20, 940, 1080, "#f5f9ff", "#c6d3e6", 3, 30, False)
    c.pill(535, 36, 530, 66, "HỆ THỐNG LEXILINGO", "#fff", "#12408a", 34, "#12408a")
    items = [("01", "Quản lý tài khoản", "blue"), ("02", "Thiết lập mục tiêu, xếp lớp", "blue"), ("03", "Học bài theo lộ trình", "blue"),
             ("04", "Ôn tập từ vựng", "blue"), ("05", "Hội thoại cá nhân hóa", "cyan"), ("06", "Luyện nói, phát âm", "cyan"),
             ("07", "Chơi trò chơi ngôn ngữ", "green"), ("08", "Học qua nội dung thực tế", "green"),
             ("09", "Theo dõi năng lực, thăng bậc", "green"), ("10", "Nhận thưởng, quản lý vật phẩm", "green")]
    for k, (n, t, th) in enumerate(items):
        c.line((205, 560), (440, 165 + k * 96), col(th), 3)
    usecase_list(c, items, 165, 96, size=36)
    c.person(150, 560, 58, "blue")
    c.text(150, 680, "Người học", 40, INK, "middle")
    c.add('<circle cx="1450" cy="560" r="58" fill="#c5f6fa" stroke="#1098ad" stroke-width="3.5" filter="url(#sh)"/>')
    c.text(1450, 580, "AI", 52, "#1098ad", "middle")
    c.lines(1450, 680, ["Nhà cung cấp", "AI"], 38, INK, "middle")
    c.line((1200, 549), (1392, 560), col("cyan"), 3)
    c.line((1200, 645), (1392, 560), col("cyan"), 3)


@fig("s13_usecase_admin", 1600, 800)
def s13a(c: Canvas):
    c.rect(330, 20, 940, 760, "#f5f9ff", "#c6d3e6", 3, 30, False)
    c.pill(535, 36, 530, 66, "HỆ THỐNG LEXILINGO", "#fff", "#12408a", 34, "#12408a")
    items = [("11", "Quản lý danh mục học liệu", "blue"), ("12", "Sinh bản nháp bằng AI", "blue"), ("13", "Kiểm duyệt, xuất bản", "blue"),
             ("14", "Quản lý người dùng, quyền", "cyan"), ("15", "Giám sát AI và hệ thống", "cyan"), ("16", "Điều phối thông báo", "cyan")]
    for k, (n, t, th) in enumerate(items):
        c.line((205, 400), (440, 165 + k * 106), col(th), 3)
    usecase_list(c, items, 165, 106, size=36)
    c.person(150, 400, 58, "green")
    c.text(150, 520, "Quản trị viên", 40, INK, "middle")
    c.add('<circle cx="1450" cy="400" r="58" fill="#c5f6fa" stroke="#1098ad" stroke-width="3.5" filter="url(#sh)"/>')
    c.text(1450, 420, "AI", 52, "#1098ad", "middle")
    c.lines(1450, 520, ["Nhà cung cấp", "AI"], 38, INK, "middle")
    c.line((1200, 271), (1392, 400), col("blue"), 3)


@fig("s13_flow_publish", 1600, 900)
def s13b(c: Canvas):
    c.card(30, 60, 430, 150, "blue", "Nhập danh sách từ", ["có nhãn CEFR"], 40, SS)
    c.card(585, 60, 430, 150, "cyan", "Sinh khóa học", ["và bài tập"], 40, SS)
    c.card(1140, 60, 430, 150, "blue", "Kiểm tra cấu trúc", ["và lưu bản nháp"], 40, SS)
    c.card(1140, 415, 430, 150, "yellow", "Người duyệt", ["đọc và chỉnh sửa"], 40, SS)
    c.card(30, 415, 430, 150, "red", "Sửa nội dung", ["hoặc sinh lại"], 40, SS)
    c.card(540, 715, 520, 150, "green", "Xuất bản", ["khi không còn lỗi"], 44, SS)
    c.diamond(800, 490, 560, 250, "yellow")
    c.lines(800, 475, ["Đủ điều kiện", "xuất bản?"], 40, INK, "middle", 700, 1.2)
    A(c, (462, 135), (583, 135))
    A(c, (1017, 135), (1138, 135))
    A(c, (1355, 212), (1355, 413))
    A(c, (1138, 490), (1082, 490))
    A(c, (520, 490), (462, 490))
    A(c, (800, 616), (800, 713))
    c.poly([(245, 413), (245, 300), (800, 300), (800, 214)], INK, 4, "none", 24)
    c.label(1100, 440, "Kiểm tra", 28, GRAY)
    c.label(500, 440, "Chưa đạt", 28, GRAY)
    c.label(905, 660, "Đạt", 30, "#2f9e44")


@fig("s14_usecase_complete", 1600, 850)
def s14a(c: Canvas):
    c.person(125, 380, 58, "blue")
    c.text(125, 495, "Người học", 40, INK, "middle")
    c.line((183, 380), (290, 380), col("blue"), 4)
    c.ellipse(560, 380, 270, 95, "blue")
    c.text(560, 395, "Hoàn thành lượt học", 44, INK, "middle")
    c.ellipse(1330, 115, 255, 72, "green"); c.text(1330, 130, "Chấm câu trả lời", 40, INK, "middle")
    c.ellipse(1330, 380, 255, 72, "green"); c.text(1330, 395, "Ghi nhận tiến độ", 40, INK, "middle")
    c.ellipse(1330, 645, 255, 72, "yellow"); c.text(1330, 660, "Trao thưởng hợp lệ", 40, INK, "middle")
    A(c, (700, 296), (1105, 150), None, INK, "12 9")
    A(c, (830, 380), (1073, 380), None, INK, "12 9")
    A(c, (1105, 612), (770, 462), None, INK, "12 9")
    c.label(910, 215, "«include»", 30, "#2f9e44")
    c.label(950, 330, "«include»", 30, "#2f9e44")
    c.label(920, 560, "«extend»", 30, "#e8890c")
    c.rect(950, 745, 600, 80, "#fdeaa0", "#e8890c", 2.5, 14, False)
    c.text(1250, 795, "Điều kiện: đạt chính sách thưởng", 32, INK, "middle", 400)


@fig("s14_flow_complete", 1600, 1210)
def s14b(c: Canvas):
    c.rect(750, 30, 360, 100, "#b8f5c4", "#2f9e44", 3.5, 50)
    c.text(930, 94, "Bắt đầu", 44, INK, "middle")
    c.card(570, 205, 720, 115, "blue", "Xác thực, kiểm tra quyền học", [], 40)
    c.diamond(930, 495, 640, 250, "yellow")
    c.lines(930, 480, ["Bài có nội dung", "hợp lệ?"], 42, INK, "middle", 700, 1.2)
    c.card(30, 415, 440, 160, "red", "Từ chối mở bài", ["Thông báo 409"], 42, SS)
    c.card(570, 680, 720, 115, "blue", "Tạo lượt làm · nhận câu trả lời", [], 40)
    c.card(570, 855, 720, 115, "cyan", "Chấm điểm và hoàn thành lượt", [], 40)
    c.card(460, 1020, 940, 150, "green", "Ghi tiến độ, XP hợp lệ, điểm kỹ năng", ["và quan sát khái niệm nếu ánh xạ được"], 40, 32)
    A(c, (930, 132), (930, 203))
    A(c, (930, 322), (930, 372))
    A(c, (610, 495), (472, 495))
    A(c, (930, 622), (930, 678))
    A(c, (930, 797), (930, 853))
    A(c, (930, 972), (930, 1018))
    c.label(545, 440, "Không", 30, RED)
    c.label(1020, 655, "Có", 30, "#2f9e44")


@fig("s17_architecture", 1600, 1300)
def s17(c: Canvas):
    c.card(50, 30, 420, 150, "blue", "Flutter", ["Ứng dụng người học"], 44, 32)
    c.card(510, 30, 420, 150, "blue", "React", ["Cổng quản trị"], 44, 32)
    c.card(1090, 30, 460, 150, "red", "Nhà cung cấp AI", ["Groq / Gemini / Ollama"], 42, 32)
    c.card(50, 265, 880, 135, "cyan", "Nginx / API Gateway", ["HTTP · SSE · WebSocket"], 44, 32)
    c.card(40, 490, 650, 215, "green", "Backend FastAPI", ["Nghiệp vụ · phân quyền · tiến độ", "Điểm kỹ năng · trạng thái khái niệm"], 44, 31)
    c.card(910, 490, 650, 215, "purple", "AI service FastAPI", ["TRACE-CAG · hội thoại · giọng nói", "Sinh nội dung · ghi quan sát"], 44, 31)
    c.card(25, 815, 330, 150, "yellow", "PostgreSQL", ["Dữ liệu nghiệp vụ"], 40, 28)
    c.card(395, 815, 330, 150, "yellow", "Redis", ["Đệm và hàng đợi"], 40, 28)
    c.card(875, 815, 330, 150, "yellow", "MongoDB", ["Hội thoại và spool"], 40, 28)
    c.card(1245, 815, 330, 150, "yellow", "KuzuDB", ["Đồ thị nhúng"], 40, 28)
    box_dash(c, 45, 1105, 660, 120, "green", "Celery worker / beat", ["xử lý nền"], 42, 32)
    box_dash(c, 910, 1105, 650, 120, "gray", "Prometheus / Grafana", ["quan trắc"], 42, 32)
    A(c, (260, 182), (260, 263)); A(c, (720, 182), (720, 263))
    A(c, (365, 402), (365, 488))
    c.poly([(930, 335), (1100, 335), (1100, 488)], INK, 4, "none", 24)
    A(c, (692, 600), (908, 600))
    c.label(800, 540, "API nội bộ", 28, GRAY)
    A(c, (1320, 488), (1320, 182))
    A(c, (190, 707), (190, 813)); A(c, (560, 707), (560, 813))
    A(c, (1040, 707), (1040, 813)); A(c, (1410, 707), (1410, 813))
    A(c, (190, 967), (190, 1103), None, GRAY, "10 8"); A(c, (560, 967), (560, 1103), None, GRAY, "10 8")


def table(c, x, y, w, title, rows, theme):
    fill, stroke = __import__("handdrawn").THEMES[theme]
    hh, rh = 70, 56
    h = hh + len(rows) * rh + 14
    c.rect(x, y, w, h, "#fff", stroke, 3.5, 16)
    c.add(f'<path d="M{x} {y + hh} L{x} {y + 16} Q{x} {y} {x + 16} {y} L{x + w - 16} {y} Q{x + w} {y} {x + w} {y + 16} L{x + w} {y + hh} Z" fill="{stroke}"/>')
    c.text(x + w / 2, y + 48, title, 36, "#fff", "middle")
    for k, (key, name) in enumerate(rows):
        ry = y + hh + 8 + k * rh
        if key:
            c.pill(x + 16, ry + 6, 62, 40, key, fill, stroke, 24, stroke)
        c.text(x + 96, ry + 40, name, 34, INK, "start", 400)
    return h


@fig("s19_erd", 1600, 1230)
def s19(c: Canvas):
    W = 440
    table(c, 30, 30, W, "users", [("PK", "id")], "blue")
    table(c, 580, 30, W, "courses", [("PK", "id")], "cyan")
    table(c, 1130, 30, W, "units", [("PK", "id"), ("FK", "course_id")], "cyan")
    table(c, 30, 340, W, "learner_state_profiles", [("PK", "user_id"), ("", "state_epoch")], "green")
    table(c, 580, 340, W, "user_course_progress", [("PK", "id"), ("FK", "user_id"), ("FK", "course_id")], "yellow")
    table(c, 1130, 340, W, "lessons", [("PK", "id"), ("FK", "course_id"), ("FK", "unit_id"), ("", "content (JSON)")], "cyan")
    table(c, 30, 850, W, "learner_concept_states", [("PK", "id"), ("FK", "user_id"), ("", "concept_id")], "green")
    table(c, 580, 850, W, "lesson_attempts", [("PK", "id"), ("FK", "user_id"), ("FK", "lesson_id")], "yellow")
    table(c, 1130, 850, W, "question_attempts", [("PK", "id"), ("FK", "lesson_attempt_id")], "yellow")
    A(c, (250, 172), (250, 338)); c.label(250, 255, "1 : 0..1", 28, GRAY)
    c.poly([(472, 100), (525, 100), (525, 450), (578, 450)], INK, 4, "none", 22); c.label(525, 330, "1 : N", 28, GRAY)
    c.poly([(525, 450), (525, 940), (472, 940)], INK, 4, "none", 22)
    A(c, (1022, 100), (1128, 100)); c.label(1075, 50, "1 : N", 26, GRAY)
    A(c, (800, 172), (800, 338)); c.label(800, 255, "1 : N", 28, GRAY)
    A(c, (1350, 228), (1350, 338)); c.label(1350, 283, "1 : N", 28, GRAY)
    c.poly([(1350, 650), (1350, 745), (800, 745), (800, 848)], INK, 4, "none", 22); c.label(1075, 745, "1 : N", 28, GRAY)
    A(c, (1022, 960), (1128, 960)); c.label(1075, 910, "1 : N", 26, GRAY)
    c.text(800, 1190, "Lược đồ rút gọn: mũi tên cha → con; bài tập được lưu trong lessons.content (JSON).", 28, GRAY, "middle", 400)


@fig("s20_kg", 1600, 969)
def s20(c: Canvas):
    region(c, 30, 40, 1540, 505, "#eef4fc", "#8fb4e0", "ĐỒ THỊ MIỀN · KUZUDB", "#1c7ed6")
    c.card(40, 115, 400, 125, "blue", "Đại từ nhân xưng", [], 40)
    c.card(600, 115, 400, 125, "blue", "Hiện tại đơn", [], 42)
    c.card(1160, 115, 400, 125, "blue", "Hòa hợp chủ–vị", [], 40)
    c.card(600, 345, 400, 125, "yellow", "Ngôi thứ ba số ít", [], 40)
    c.card(1160, 345, 400, 125, "blue", "Quá khứ đơn", [], 42)
    A(c, (442, 178), (598, 178)); c.label(520, 128, "tiên quyết", 26, GRAY)
    A(c, (1002, 178), (1158, 178)); c.label(1080, 128, "liên quan", 26, GRAY)
    A(c, (800, 242), (800, 343))
    A(c, (1002, 408), (1158, 408)); c.label(1080, 360, "dễ nhầm", 26, GRAY)
    region(c, 30, 640, 1540, 270, "#eef9f2", "#79c99a", "TRẠNG THÁI NGƯỜI HỌC · POSTGRESQL", "#2f9e44", tx=430)
    c.card(100, 690, 640, 175, "green", "Người học A", ["concept_id = ngôi thứ ba", "m = 0,42; S = 2 ngày"], 42, 32)
    c.card(860, 690, 640, 175, "green", "Người học B", ["concept_id = ngôi thứ ba", "m = 0,87; S = 12 ngày"], 42, 32)
    c.poly([(800, 472), (800, 585), (420, 585), (420, 688)], "#e8890c", 4, "10 8", 22)
    c.poly([(800, 585), (1180, 585), (1180, 688)], "#e8890c", 4, "10 8", 22)
    c.label(800, 585, "concept_id", 28, "#e8890c", "#e8890c")
    c.text(800, 945, "Giá trị minh họa; liên kết concept_id là quan hệ logic, không phải khóa ngoại xuyên CSDL", 26, GRAY, "middle", 400)


def seq_heads(c, xs, names, themes, y=15, w=330, h=95):
    for x, n, th in zip(xs, names, themes):
        fill, stroke = __import__("handdrawn").THEMES[th]
        c.rect(x - w / 2, y, w, h, fill, stroke, 3.5, 44)
        c.text(x, y + 62, n, 42, INK, "middle")


def msg(c, x0, x1, y, text, n, theme, dashed=False, size=32):
    sgn = 1 if x1 > x0 else -1
    color = col(theme)
    c.arrow((x0 + sgn * 4, y), (x1 - sgn * 4, y), None, color, 4, "12 8" if dashed else "none", True, 24)
    c.dot(x0 + sgn * 40, y, str(n), theme, 22, 24)
    w = len(text) * size * 0.52 + 24
    cx = (x0 + x1) / 2
    c.rect(cx - w / 2, y - 22 - size * 0.95, w, size * 1.3, "#fff", "none", 0, 6, False)
    c.text(cx, y - 24, text, size, INK, "middle", 400)


@fig("s21_sequence_observation", 1600, 1200)
def s21a(c: Canvas):
    xs = [200, 600, 1000, 1400]
    c.rect(25, 150, 1550, 645, "#eaf7fc", "#8fd0e3", 3, 30, False)
    c.rect(25, 835, 1550, 355, "#edf8f1", "#8fd3ae", 3, 30, False)
    for x, th in zip(xs, ["cyan", "yellow", "green", "blue"]):
        c.line((x, 110), (x, 1190), col(th), 3, "8 8")
    seq_heads(c, xs, ["AI / Spool", "Worker gửi", "Backend", "PostgreSQL"], ["cyan", "yellow", "green", "blue"])
    c.pill(45, 125, 330, 52, "PHA 1 · TIẾP NHẬN", "#fff", "#1098ad", 28, "#1098ad")
    c.pill(45, 810, 310, 52, "PHA 2 · ÁP DỤNG", "#fff", "#2f9e44", 28, "#2f9e44")
    msg(c, 200, 600, 270, "Nhận sự kiện theo lease", 1, "cyan")
    msg(c, 600, 1000, 370, "Gửi lô observation", 2, "yellow")
    msg(c, 1000, 1400, 470, "INSERT event_id, bỏ trùng", 3, "green")
    msg(c, 1400, 1000, 570, "Commit outbox", 4, "blue", True)
    msg(c, 1000, 600, 670, "ACK", 5, "green", True)
    msg(c, 600, 200, 770, "Đánh dấu đã chuyển", 6, "yellow", True)
    msg(c, 1000, 1400, 940, "Khóa dòng và áp dụng", 7, "green")
    c.poly([(1404, 1030), (1500, 1030), (1500, 1085), (1408, 1085)], col("blue"), 4, "none", 22)
    c.dot(1440, 1030, "8", "blue", 22, 24)
    c.lines(1380, 1020, ["Cập nhật trạng thái", "khái niệm + state_epoch"], 30, INK, "end", 400, 1.25)
    msg(c, 1400, 1000, 1165, "Commit trạng thái applied", 9, "blue", True)


@fig("s21_state_outbox", 1600, 850)
def s21b(c: Canvas):
    c.card(60, 120, 320, 160, "yellow", "pending", [], 54)
    c.card(640, 120, 320, 160, "cyan", "processing", [], 54)
    c.card(1220, 120, 320, 160, "green", "applied", [], 54)
    c.card(640, 570, 320, 160, "yellow", "retry", [], 54)
    c.card(1220, 570, 320, 160, "red", "dead", [], 54)
    A(c, (382, 200), (638, 200)); c.label(510, 150, "claim", 30, GRAY)
    A(c, (962, 200), (1218, 200)); c.label(1090, 150, "commit", 30, GRAY)
    A(c, (800, 282), (800, 568)); c.label(800, 425, "lỗi có thể thử lại", 30, GRAY)
    A(c, (962, 650), (1218, 650)); c.label(1090, 600, "hết ngưỡng", 30, GRAY)
    c.poly([(638, 650), (220, 650), (220, 284)], INK, 4, "none", 24)
    c.label(470, 460, "đến hạn thử lại / thu hồi lease", 28, GRAY)


@fig("s23_langgraph", 1600, 1530)
def s23(c: Canvas):
    box_dash(c, 30, 30, 410, 125, "gray", "STT hoàn tất bên ngoài", ["(nếu đầu vào là giọng nói)"], 30, 24)
    c.card(480, 30, 640, 125, "blue", "input_node", ["Nạp ngữ cảnh"], 46, 34); c.dot(500, 30, "1", "blue", 26, 28)
    c.card(480, 230, 640, 125, "green", "cache_gate_node", [], 46); c.dot(500, 230, "2", "green", 26, 28)
    c.card(1210, 230, 360, 125, "green", "END", ["Tái dùng / vá an toàn"], 42, 28)
    c.card(390, 430, 820, 185, "yellow", "kg_diagnose_node", ["Mở rộng KG và chẩn đoán (song song)", "Ghép trạng thái người học"], 46, 33); c.dot(410, 430, "3", "yellow", 26, 28)
    c.diamond(800, 785, 560, 200, "red"); c.dot(560, 725, "4", "red", 26, 28)
    c.lines(800, 770, ["Chọn nhánh", "xử lý"], 42, INK, "middle", 700, 1.2)
    c.card(20, 718, 420, 135, "red", "ask_clarify_node", ["Hỏi làm rõ → END"], 36, 30)
    c.card(1160, 718, 420, 135, "red", "vietnamese_node", ["Gợi ý tiếng mẹ đẻ"], 36, 30)
    c.card(480, 965, 640, 125, "cyan", "retrieve_node", ["Truy xuất lại"], 46, 34); c.dot(500, 965, "5", "cyan", 26, 28)
    c.card(480, 1150, 640, 125, "navy", "generate_node", ["Sinh phản hồi"], 46, 34); c.dot(500, 1150, "6", "navy", 26, 28)
    c.rect(620, 1330, 360, 95, "#b8f5c4", "#2f9e44", 3.5, 48)
    c.text(800, 1393, "END", 46, INK, "middle")
    A(c, (442, 92), (478, 92), None, INK, "none", 20)
    A(c, (800, 157), (800, 228)); A(c, (1122, 293), (1208, 293))
    A(c, (800, 357), (800, 428)); c.label(985, 393, "Không trúng", 28, GRAY)
    A(c, (800, 617), (800, 683))
    A(c, (522, 785), (442, 785)); c.label(480, 850, "< 0,5", 26, GRAY)
    A(c, (1078, 785), (1158, 785))
    A(c, (800, 887), (800, 963))
    c.poly([(1370, 855), (1370, 1025), (1124, 1025)], INK, 4, "none", 24)
    A(c, (800, 1092), (800, 1148)); A(c, (800, 1277), (800, 1328))
    c.text(800, 1490, "Nhánh tiếng mẹ đẻ: yêu cầu tường minh hoặc A1/A2 có lỗi", 30, GRAY, "middle", 400)


def steps5(c: Canvas, rows_list):
    steps = list(zip(["blue", "cyan", "green", "yellow", "navy"], rows_list))
    from handdrawn import THEMES
    for k, (th, rows) in enumerate(steps):
        x = 20 + k * 320
        fill, stroke = THEMES[th]
        c.rect(x, 40, 280, 250, fill, stroke, 3.5, 22)
        c.lines(x + 140, 165 - (len(rows) - 1) * 22 + 6, rows, 36, "#fff" if th == "navy" else INK, "middle", 700, 1.15)
        c.dot(x + 20, 40, str(k + 1), th, 28, 30)
        if k < 4:
            A(c, (x + 284, 165), (x + 316, 165), None, "#5a6472", "none", 16, 4)


@fig("s25_retrieval_steps", 1600, 330)
def s25(c: Canvas):
    steps5(c, [["Khớp khái", "niệm hạt", "giống"], ["Mở rộng KG", "có ngân", "sách"], ["Truy xuất", "ngữ nghĩa"], ["Hợp nhất,", "loại trùng"], ["Chọn ngữ", "cảnh và", "nguồn"]])


@fig("s31_review_steps", 1600, 330)
def s31(c: Canvas):
    steps5(c, [["Chọn từ", "đến hạn"], ["Trả lời / tự", "đánh giá"], ["Kiểm tra", "điểm 0–5"], ["Cập nhật", "m, S, d"], ["Tính ngày", "ôn kế tiếp"]])


@fig("s35_etl_steps", 1600, 330)
def s35(c: Canvas):
    steps5(c, [["Nguồn đã", "định danh"], ["Kiểm", "checksum"], ["Chuẩn hóa", "từ vựng"], ["Lưu nguồn", "gốc"], ["Làm giàu", "học liệu"]])


@fig("s26_cache_gate", 1600, 1050)
def s26(c: Canvas):
    c.card(390, 35, 620, 120, "gray", "Lấy ứng viên L0 / L1", [], 44)
    c.card(390, 225, 620, 150, "blue", "Kiểm tra chứng chỉ", ["Phạm vi · phiên bản · hạn dùng"], 44, 32)
    c.card(390, 445, 620, 150, "cyan", "Tính rủi ro SCAR", ["Kiểm tra phụ thuộc lần cuối"], 44, 32)
    c.card(1150, 440, 420, 160, "red", "FULL", ["Truy xuất và sinh mới"], 46, 32)
    c.card(50, 760, 400, 160, "green", "REUSE", ["Giữ phản hồi hợp lệ"], 46, 32)
    c.card(500, 760, 400, 160, "yellow", "PATCH", ["Vá phần được phép"], 46, 32)
    c.card(950, 760, 400, 160, "red", "FULL", ["Không đủ điều kiện"], 46, 32)
    c.rect(150, 960, 1300, 75, "#fdeaa0", "#e8890c", 2.5, 14, False)
    c.text(800, 1010, "Ngưỡng rủi ro không được vượt qua ràng buộc cứng của chứng chỉ", 30, INK, "middle", 400)
    A(c, (700, 157), (700, 223)); A(c, (700, 377), (700, 443))
    c.poly([(1012, 300), (1360, 300), (1360, 438)], INK, 4, "none", 24)
    c.label(1190, 300, "Vi phạm ràng buộc", 28, RED, "#bbb")
    c.line((700, 597), (700, 690), INK, 4); c.line((250, 690), (1150, 690), INK, 4)
    A(c, (250, 689), (250, 758)); A(c, (700, 689), (700, 758)); A(c, (1150, 689), (1150, 758))


@fig("s27_decay", 1600, 850)
def s27(c: Canvas):
    x0, x1, y1, y0 = 135, 1415, 155, 662   # t:0..30, R:1.0..0.6
    X = lambda t: x0 + (x1 - x0) * t / 30
    Y = lambda r: y0 - (y0 - y1) * (r - 0.6) / 0.4
    for r in (0.6, 0.7, 0.8, 0.9, 1.0):
        c.line((x0, Y(r)), (x1, Y(r)), "#d9dfe8", 3)
        c.text(x0 - 22, Y(r) + 12, f"{r:.1f}".replace(".", ","), 32, "#555", "end", 400)
    for t in range(0, 31, 5):
        c.text(X(t), y0 + 52, str(t), 32, "#555", "middle", 400)
    c.line((x0, y1 - 5), (x0, y0), "#8a94a6", 6)
    c.line((x0, y0), (x1 + 5, y0), "#8a94a6", 6)
    c.line((x0, Y(0.9)), (x1, Y(0.9)), "#e8890c", 5, "26 14")
    for S, color in ((2, "#e03131"), (6, "#1c7ed6"), (12, "#2f9e44")):
        pts = []
        for k in range(0, 301):
            t = k / 10
            r = (1 + (19 / 81) * t / S) ** -0.5
            if r < 0.6:
                break
            pts.append(f"{X(t):.1f},{Y(r):.1f}")
        c.add(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="9" stroke-linecap="round" stroke-linejoin="round"/>')
        c.add(f'<circle cx="{X(S):.1f}" cy="{Y(0.9):.1f}" r="18" fill="#fff" stroke="{color}" stroke-width="9"/>')
    c.pill(310, 36, 215, 60, "S = 2 ngày", "#ffd6d6", "#e03131", 32, "#e03131")
    c.pill(655, 36, 215, 60, "S = 6 ngày", "#a5d8ff", "#1c7ed6", 32, "#1c7ed6")
    c.pill(995, 36, 240, 60, "S = 12 ngày", "#b8f5c4", "#2f9e44", 32, "#2f9e44")
    c.add('<circle cx="1275" cy="66" r="16" fill="#fff" stroke="#e8890c" stroke-width="6"/>')
    c.text(1305, 78, "R(S) = 0,9", 34, "#e8890c", "start")
    c.text(775, 785, "Thời gian kể từ lần tương tác (ngày)", 40, INK, "middle")
    c.text(800, 835, "Lý thuyết của delta-fsrs-v3; không phải dữ liệu người học thực.", 30, GRAY, "middle", 400)


@fig("s36_sequence_chat", 1600, 1100)
def s36(c: Canvas):
    xs = [200, 600, 1000, 1400]
    th = ["blue", "purple", "cyan", "yellow"]
    for x, t in zip(xs, th):
        c.line((x, 110), (x, 1080), col(t), 3, "8 8")
    seq_heads(c, xs, ["Flutter", "AI service", "TRACE-CAG", "MongoDB"], th)
    msg(c, 200, 600, 250, "Gửi câu hỏi và phiên", 1, "blue")
    msg(c, 600, 1000, 360, "Phân tích ngữ cảnh", 2, "purple")
    msg(c, 1000, 600, 485, "Phản hồi / dữ liệu truy xuất", 3, "cyan", True)
    msg(c, 600, 200, 610, "Các đoạn văn bản SSE", 4, "purple", True)
    msg(c, 600, 1400, 735, "Lưu hội thoại, upsert quan sát", 5, "purple")
    msg(c, 1400, 600, 860, "Xác nhận ghi bền vững", 6, "yellow", True)
    msg(c, 600, 200, 985, "Sự kiện kết thúc", 7, "purple", True)


@fig("s38_deployment", 1600, 1000)
def s38(c: Canvas):
    c.card(140, 30, 560, 150, "blue", "Flutter / Trình duyệt", ["Thiết bị người dùng"], 42, 32)
    c.card(900, 30, 560, 150, "blue", "Cổng quản trị React", ["Hosting web"], 42, 32)
    c.card(520, 275, 560, 120, "yellow", "Cloudflare → Nginx", [], 46)
    region(c, 30, 480, 1540, 465, "#f6f7f9", "#a9b3c2", "MÁY CHỦ ỨNG DỤNG — MẠNG DOCKER NỘI BỘ", "#6b7a90", 27)
    c.card(65, 570, 450, 140, "green", "Backend", ["+ Celery"], 44, 32)
    c.card(575, 570, 450, 140, "purple", "AI service", ["+ KuzuDB"], 44, 32)
    c.card(1085, 570, 450, 140, "gray", "Quan trắc", ["Prometheus / Grafana"], 42, 30)
    c.card(65, 775, 450, 100, "yellow", "PostgreSQL volume", [], 38)
    c.card(575, 775, 450, 100, "yellow", "MongoDB volume", [], 38)
    box_dash(c, 1085, 775, 450, 100, "cyan", "Redis (tái tạo được)", [], 38)
    c.poly([(420, 182), (420, 335), (518, 335)], INK, 4, "none", 24)
    c.poly([(1180, 182), (1180, 335), (1082, 335)], INK, 4, "none", 24)
    A(c, (800, 397), (800, 478))
    c.text(800, 980, "Sơ đồ cấu hình trong kho mã; không biểu thị một phép kiểm tra uptime trực tiếp", 26, GRAY, "middle", 400)



def tc_extra():
    import draw_architecture_tracecag as arch
    import draw_pipeline as pipe
    return {"tc_architecture": lambda: arch.build("slide", "vi"), "tc_pipeline": lambda: pipe.build(False, "vi")}


def build_all(names):
    OUT.mkdir(parents=True, exist_ok=True)
    extra = tc_extra()
    for n in names or [*FIGS, *extra]:
        if n in extra:
            c = extra[n]()
            print(render(c, OUT / f"{n}.png", n, 1))
            continue
        w, h, fn = FIGS[n]
        c = Canvas(w, h, "playpen")
        fn(c)
        print(render(c, OUT / f"{n}.png", n, 1))


if __name__ == "__main__":
    build_all(sys.argv[1:])
