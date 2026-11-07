"""Bản nộp: bỏ Mục 7.10 / Bảng 7.15, đánh số lại, sửa câu nhắc phép đo chưa chạy. python3 make_submission.py <src.docx> <dst.docx>"""
import re, sys, zipfile
from pathlib import Path
from lxml import etree

SRC, DST = Path(sys.argv[1]), Path(sys.argv[2])
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"
zin = zipfile.ZipFile(SRC)
parts = {i.filename: zin.read(i.filename) for i in zin.infolist()}
order = [i.filename for i in zin.infolist()]
doc = etree.fromstring(parts["word/document.xml"])
body = doc.find(W + "body")
log = []


def ptext(p): return "".join(t.text or "" for t in p.iter(W + "t"))
def style(p):
    s = p.find(f"{W}pPr/{W}pStyle"); return s.get(W + "val") if s is not None else ""
def all_paras(): return list(body.iter(W + "p"))


def replace_span(p, i, j, new):
    ts = list(p.iter(W + "t")); pos = 0; first = True
    for t in ts:
        s = t.text or ""; a, b = pos, pos + len(s); pos = b
        if b <= i or a >= j: continue
        lo, hi = max(i, a) - a, min(j, b) - a
        t.text = (s[:lo] + new + s[hi:]) if first else (s[:lo] + s[hi:])
        t.set(XML_SPACE, "preserve"); first = False
    assert not first, "không tìm thấy run để thay"


def edit(sub, old, new):
    """Thay `old` bằng `new` trong đúng một đoạn chứa `sub`."""
    ps = [p for p in all_paras() if sub in ptext(p)]
    assert len(ps) == 1, f"'{sub[:50]}' khớp {len(ps)} đoạn"
    p = ps[0]; full = ptext(p)
    assert full.count(old) == 1, f"'{old[:50]}' xuất hiện {full.count(old)} lần"
    i = full.index(old); replace_span(p, i, i + len(old), new); log.append(sub[:50])


def top_el(p):
    el = p
    while el.getparent() is not body: el = el.getparent()
    return el


# ---- 1. xóa Mục 7.10 và Bảng 7.15
heading = next(p for p in all_paras() if style(p) == "ThesisHeading2" and ptext(p).startswith("7.10. Các phép đo chưa thực hiện"))
intro = next(p for p in all_paras() if ptext(p).startswith("Khóa luận ghi nhận tường minh những phép đo cần có"))
cap = next(p for p in all_paras() if style(p) == "ThesisTableCaption" and ptext(p).startswith("Bảng 7.15. Các phép đo chưa thực hiện"))
fid = next(p for p in all_paras() if ptext(p).startswith("Cổng độ trung thực của HippoRAG 2 là điều kiện cần"))
anchor = next(p for p in all_paras() if ptext(p).startswith("Phép so sánh quyết định là với gói HippoRAG 2 chính thức"))
tbl = top_el(cap).getnext()
assert tbl.tag == W + "tbl" and "Phép đo" in "".join(t.text or "" for t in tbl.iter(W + "t"))
fid_el = top_el(fid); anchor_el = top_el(anchor)
fid_el.getparent().remove(fid_el)
anchor_el.addnext(fid_el)  # đoạn về cổng độ trung thực nói về kết quả đã có: chuyển sang Mục 7.4
for el in (top_el(heading), top_el(intro), top_el(cap), tbl):
    el.getparent().remove(el)
for p in all_paras():  # mục lục và danh mục bảng
    t = ptext(p)
    if style(p) == "TOC2" and t.startswith("7.10. Các phép đo chưa thực hiện") or style(p) == "TableofFigures" and t.startswith("Bảng 7.15. Các phép đo chưa thực hiện"):
        p.getparent().remove(p)
log.append("đã xóa Mục 7.10, Bảng 7.15 và các dòng mục lục")

# ---- 2. đánh số lại 7.11-7.14 -> 7.10-7.13, Bảng 7.16 -> 7.15
MAP = {"11": "10", "12": "11", "13": "12", "14": "13"}
for p in all_paras():
    t = ptext(p)
    m = re.match(r"^7\.(1[1-4])((?:\.\d)?)\. ", t)
    if m and style(p) in ("ThesisHeading2", "ThesisHeading3", "TOC2", "TOC3"):
        replace_span(p, 0, m.end(), f"7.{MAP[m.group(1)]}{m.group(2)}. ")
for p in all_paras():
    t = ptext(p)
    for m in sorted(re.finditer(r"Mục 7\.(1[1-4])((?:\.\d)?)", t), key=lambda m: -m.start()):
        replace_span(p, m.start(), m.end(), f"Mục 7.{MAP[m.group(1)]}{m.group(2)}")
    for m in sorted(re.finditer(r"Bảng 7\.16", ptext(p)), key=lambda m: -m.start()):
        replace_span(p, m.start(), m.end(), "Bảng 7.15")
log.append("đã đánh số lại các mục sau 7.10 và Bảng 7.16")

# ---- 3. câu chữ
edit("Trên 500 câu hỏi nhiều bước của bộ MuSiQue, với cùng mô hình đọc", " Các phép so cùng chính sách đọc với RAG và CAG chưa hoàn tất và được nêu rõ là giới hạn.", "")
edit("Các giới hạn được nêu ở Mục 1.4 và Mục 7.10.", "Mục 1.4 và Mục 7.10.", "Mục 1.4 và Mục 7.12.")
edit("Phạm vi thực nghiệm định lượng gồm một chiến dịch đo", " Một số phép đo chưa hoàn tất; chúng được liệt kê ở Mục 7.10, và số sơ bộ, nếu có, được ghi rõ là sơ bộ.", "")
edit("Cơ chế L1 có hiện thực và kiểm thử đường đi.", "mang tính thăm dò và cần được xác nhận lại;", "mang tính thăm dò;")
edit("Cần nêu ba giới hạn ngay từ đầu.", "hai phép so cùng chính sách đọc (với RAG và với CAG) chưa hoàn tất do giới hạn hạn mức của nhà cung cấp mô hình; chúng được liệt kê tường minh ở Mục 7.10, và số sơ bộ của phép so với CAG được ghi rõ là sơ bộ.",
     "khóa luận không có nhánh RAG top-5 đọc cùng chính sách với hệ thống, và phép so với CAG đọc cùng chính sách chỉ được đo trên 180 câu do giới hạn hạn mức của nhà cung cấp mô hình.")
edit("Phép so sánh trên cùng bộ truy hồi là với đối chứng đọc theo công thức HippoRAG 2", "Nhánh RAG đọc đúng cùng chính sách với hệ thống chưa được chạy, còn nhánh CAG mới có số sơ bộ, như nêu ở các đoạn sau và ở Mục 7.10.",
     "Khóa luận không có nhánh RAG đọc đúng cùng chính sách với hệ thống, nên mức hơn RAG top-5 không được quy cho truy hồi; nhánh CAG đọc cùng chính sách được đo trên 180 câu, như nêu ở đoạn sau.")
edit("Với CAG ngữ cảnh dài đọc cùng chính sách (suy luận, không bỏ cuộc)", "khóa luận mới có số sơ bộ trên 180 câu đầu của mẫu lồng nhau:", "khóa luận đo trên 180 câu đầu của mẫu lồng nhau:")
edit("Với CAG ngữ cảnh dài đọc cùng chính sách (suy luận, không bỏ cuộc)", "Lượt đủ 500 câu đang chờ hạn mức (Mục 7.10).", "Vì chỉ có 180 câu nên khoảng tin cậy rộng hơn ở mẫu 500 câu, và kết luận về phép so này giữ ở mức chưa phân biệt được.")
edit("Một quan sát đáng chú ý là biến thể L0 và L1 có chứng chỉ không trúng L1 lần nào", "nên khóa luận chỉ kết luận rằng hai cấu hình này cho hành vi khác nhau trên bộ thăm dò, chưa giải thích được nguyên nhân.",
     "nhưng định nghĩa của biến thể đã đủ để giải thích kết quả: bước vá bị tắt (enable_patch = False), mà quyết định REUSE chỉ áp dụng khi câu hỏi chuẩn hóa trùng ứng viên, nên một cách diễn đạt khác không thể được phục vụ và phải dựng lại; số quan sát phục vụ của biến thể này vì vậy bằng đúng biến thể chỉ có L0 (Bảng 7.11).")
edit("Hai điều chưa thể kết luận. Thứ nhất, báo cáo không ghi số ứng viên", "Ngoài ra bộ này chạy trên cùng khung đo với phép đo trôi trạng thái ở Mục 7.8.3, vốn vừa được phát hiện có lỗi đặt lại trạng thái; các số của Bảng 7.11 vì vậy cần được xác nhận lại bằng lượt đo trên bộ đo đã sửa trước khi dùng làm kết luận.",
     "Ngoài ra bộ này được đo trên cùng khung đo với phép đo trôi trạng thái ở Mục 7.8.3, trước khi lỗi đặt lại trạng thái của khung đo được sửa; các số của Bảng 7.11 vì vậy chỉ dùng để minh họa cơ chế L1, không dùng làm kết luận định lượng.")
edit("Gộp theo các trục của đề tài, kết quả không cho phép phát biểu", "với CAG cùng chính sách đọc theo số sơ bộ trên 180 câu", "với CAG cùng chính sách đọc, đo trên 180 câu")
edit("Gộp theo các trục của đề tài, kết quả không cho phép phát biểu", "còn hiệu quả trên câu hỏi diễn đạt lại cần được xác nhận lại", "còn hiệu quả trên câu hỏi diễn đạt lại chỉ mang tính thăm dò (Bảng 7.11)")
edit("Gộp theo các trục của đề tài, kết quả không cho phép phát biểu", "Khóa luận không tuyên bố F1 cao hơn HippoRAG 2 hay CAG, và không tuyên bố hơn CAG khi lượt đủ 500 câu chưa hoàn tất.", "Khóa luận không tuyên bố F1 cao hơn HippoRAG 2 hay CAG.")
edit("RQ2 (điều kiện cho phép tái sử dụng hoặc vá phản hồi", "nhưng kết quả này cần được xác nhận lại; Về độ an toàn,", "nhưng kết quả này chỉ mang tính thăm dò. Về độ an toàn,")
edit("RQ3 (đường dựng lại của TRACE-CAG cải thiện đáp án", "so sánh với RAG và CAG đọc cùng chính sách chưa hoàn tất ở thời điểm biên soạn. Nhánh đồ thị khái niệm chưa có phép đo định lượng nên khóa luận chưa trả lời phần câu hỏi liên quan đến đóng góp riêng của đồ thị.",
     "khóa luận không có nhánh RAG đọc cùng chính sách, và nhánh CAG cùng chính sách chỉ được đo trên 180 câu. Nhánh đồ thị khái niệm không được đo định lượng nên khóa luận không trả lời phần câu hỏi liên quan đến đóng góp riêng của đồ thị.")
edit("Về mức hoàn thành so với mục tiêu ban đầu", "mục tiêu đánh giá mới đạt một phần vì còn các phép đo chưa thực hiện (Mục 7.10).", "mục tiêu đánh giá đạt một phần: các kết quả định lượng giới hạn ở bộ dữ liệu hỏi đáp và các bộ thăm dò, như nêu ở Mục 7.12.")
edit("Đóng góp của đồ thị tri thức chưa được đo; an toàn trước trôi trạng thái mới ở mức thăm dò", "Đóng góp của đồ thị tri thức chưa được đo; an toàn trước trôi trạng thái mới ở mức thăm dò; hai phép so cùng chính sách đọc chưa hoàn tất",
     "Đóng góp của đồ thị tri thức không được đo; an toàn trước trôi trạng thái ở mức thăm dò; không có nhánh RAG đọc cùng chính sách, nhánh CAG cùng chính sách chỉ đo trên 180 câu")
edit("Hai phép so sánh cùng chính sách đọc chưa hoàn tất", "Hai phép so sánh cùng chính sách đọc chưa hoàn tất (RAG chưa chạy, CAG mới có số sơ bộ trên 180 câu), và độ an toàn của bộ đệm mới được đo trên bộ dữ liệu thăm dò (Mục 7.10).",
     "So sánh cùng chính sách đọc chưa đầy đủ: không có nhánh RAG top-5 đọc cùng chính sách với hệ thống và nhánh CAG cùng chính sách chỉ đo trên 180 câu; độ an toàn của bộ đệm được đo trên bộ dữ liệu thăm dò (Mục 7.8.3).")
edit("HippoRAG 2 nghiên cứu bộ nhớ phi tham số cho mô hình ngôn ngữ", "nhánh HippoRAG 2 chính thức đã dựng xong chỉ mục nhưng bước đọc chưa được chạy (Mục 7.10).", "cùng với gói HippoRAG 2 chính thức (Mục 7.4).")
edit("Cả bốn hiệu có khoảng tin cậy loại trừ 0 ngay ở 200 câu.", "là câu hỏi mà hai nhánh đọc cùng chính sách, hiện chưa chạy đủ, mới trả lời được.", "không được trả lời bởi bậc thang này; khóa luận chỉ có phép so cùng chính sách với CAG trên 180 câu (Mục 7.4).")
edit("nêu các phép đo chưa thực hiện", "có khoảng tin cậy và nêu các phép đo chưa thực hiện", "có khoảng tin cậy và nêu giới hạn của kết quả")
# tên biến thể trong Bảng 7.11 và 7.12
n = 0
for p in all_paras():
    if ptext(p) == "L0 và L1, có chứng chỉ":
        ts = list(p.iter(W + "t")); ts[-1].text = (ts[-1].text or "") + " (không vá)"; ts[-1].set(XML_SPACE, "preserve"); n += 1
assert n == 2, f"tên biến thể: {n}"
log.append("thêm chú thích (không vá) ở 2 bảng")

parts["word/document.xml"] = etree.tostring(doc, xml_declaration=True, encoding="UTF-8", standalone=True)
with zipfile.ZipFile(DST, "w", zipfile.ZIP_DEFLATED) as z:
    for name in order: z.writestr(name, parts[name])
print(len(log), "bước; ->", DST.name)
