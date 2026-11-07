"""Chương 7: in đậm giá trị tốt nhất, chú giải, nhận xét ưu và nhược điểm, ghi chú về hạt giống và lượt lặp. python3 chapter7_tables.py <src.docx> <dst.docx>"""
import copy, sys, zipfile
from pathlib import Path
from lxml import etree

SRC, DST = Path(sys.argv[1]), Path(sys.argv[2])
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"; SP = "{http://www.w3.org/XML/1998/namespace}space"
zin = zipfile.ZipFile(SRC); parts = {i.filename: zin.read(i.filename) for i in zin.infolist()}; order = [i.filename for i in zin.infolist()]
doc = etree.fromstring(parts["word/document.xml"]); body = doc.find(W + "body")
ptext = lambda e: "".join(t.text or "" for t in e.iter(W + "t"))
def style(p):
    s = p.find(f"{W}pPr/{W}pStyle"); return s.get(W + "val") if s is not None else ""
def children(): return list(body)


def caption_idx(prefix):
    c = [i for i, e in enumerate(children()) if e.tag == W + "p" and style(e) == "ThesisTableCaption" and ptext(e).startswith(prefix)]
    assert len(c) == 1, f"{prefix}: {len(c)}"; return c[0]


def table_after(prefix):
    ch = children(); i = caption_idx(prefix); t = ch[i + 1]; assert t.tag == W + "tbl"; return t, i


def bold_cell(tc):
    for r in tc.iter(W + "r"):
        rPr = r.find(W + "rPr")
        if rPr is None: rPr = etree.Element(W + "rPr"); r.insert(0, rPr)
        if rPr.find(W + "b") is not None: continue
        pos = 0
        for k, e in enumerate(rPr):
            if e.tag in (W + "rStyle", W + "rFonts"): pos = k + 1
        b = etree.Element(W + "b"); bcs = etree.Element(W + "bCs"); rPr.insert(pos, b); rPr.insert(pos + 1, bcs)


def bold(prefix, cells):
    t, _ = table_after(prefix); rows = t.findall(W + "tr")
    for r, c, expect in cells:
        tc = rows[r].findall(W + "tc")[c]; assert ptext(tc).strip() == expect, f"{prefix} [{r},{c}]: '{ptext(tc).strip()}' != '{expect}'"
        bold_cell(tc)


def para_with_lead(lead, text):
    p = etree.Element(W + "p")
    for t, b in ((lead + " ", True), (text, False)):
        r = etree.SubElement(p, W + "r")
        if b: etree.SubElement(etree.SubElement(r, W + "rPr"), W + "b")
        x = etree.SubElement(r, W + "t"); x.text = t; x.set(SP, "preserve")
    return p


def append_text(p, text):
    runs = [r for r in p.findall(W + "r")]; r = copy.deepcopy(runs[-1]) if runs else etree.SubElement(p, W + "r")
    for t in list(r.findall(W + "t")): r.remove(t)
    for d in list(r): 
        if d.tag != W + "rPr": r.remove(d)
    x = etree.SubElement(r, W + "t"); x.text = text; x.set(SP, "preserve")
    (runs[-1].addnext(r) if runs else None)


LEGEND = " In đậm: giá trị tốt nhất của cột (cao nhất với F1, EM, tỷ lệ phục vụ và định tuyến đúng; thấp nhất với token, lời gọi, độ trễ và số mẫu bị chấp nhận sai); đây là ước lượng điểm và không hàm ý khác biệt có ý nghĩa thống kê."
LEAD = "Nhận xét và đánh giá."

# ---- 1. in đậm
bold("Bảng 7.5.", [(1, 1, "52,2 (48,1–56,2)"), (1, 2, "44,2"), (2, 3, "650"), (3, 4, "1,00"), (6, 4, "1,00"), (8, 4, "1,00"), (10, 4, "1,00")])
bold("Bảng 7.6.", [(5, 1, "54,9 (48,5–61,2)"), (5, 2, "46,5"), (1, 3, "625"), (3, 4, "+9,3 (5,5–13,4)")])
bold("Bảng 7.8.", [(2, 1, "280 / 667"), (2, 2, "345 / 830"), (1, 3, "+945 (799–1.087)")])
bold("Bảng 7.9.", [(1, 1, "26,3"), (1, 2, "61,5% (123/200)"), (1, 3, "1.013")])
bold("Bảng 7.10.", [(2, 2, "197/200 (98,5%)"), (3, 2, "39"), (4, 2, "6"), (5, 2, "0")])
bold("Bảng 7.11.", [(3, 1, "76,6"), (5, 1, "76,6"), (2, 2, "43,8"), (4, 2, "43,8"), (3, 3, "65,6"), (5, 3, "65,6"), (3, 5, "6.678"), (5, 5, "6.678")])
bold("Bảng 7.12.", [(1, 1, "0/62 (0,0–5,8)"), (2, 1, "0/62 (0,0–5,8)"), (4, 1, "0/62 (0,0–5,8)"), (5, 1, "0/62 (0,0–5,8)"),
                   (3, 2, "60/60 (94,0–100)"), (5, 2, "60/60 (94,0–100)"), (5, 4, "122/122 (100%)"), (1, 5, "0"), (3, 5, "0"), (4, 5, "0"), (5, 5, "0")])
bold("Bảng 7.13.", [(1, 1, "165"), (1, 2, "59,1")])
bold("Bảng 7.14.", [(3, 3, "74,4"), (3, 4, "84,0")])

# ---- 2. chú giải ở ghi chú bảng
for prefix, startswith in (("Bảng 7.5.", "Nguồn:"), ("Bảng 7.6.", "Nguồn:"), ("Bảng 7.8.", "Nguồn:"), ("Bảng 7.11.", "Tỷ lệ tính trên"), ("Bảng 7.12.", "Nguồn:"), ("Bảng 7.13.", "Nhóm (a) là")):
    t, i = table_after(prefix); note = children()[i + 2]; assert ptext(note).startswith(startswith), f"{prefix}: '{ptext(note)[:30]}'"
    append_text(note, LEGEND)

# ---- 3. nhận xét và đánh giá
EVAL = {
 "Bảng 7.5.": "Ưu điểm của Bảng 7.5 là mọi nhánh dùng cùng mô hình đọc, cùng 500 câu và cùng giao thức, nên các hiệu ghép cặp so sánh được và mỗi số đều có khoảng tin cậy. Đường dựng lại đạt F1 và EM cao nhất với 2.006 token mỗi câu, ít hơn 67% so với HippoRAG 2 chính thức ép chốt (6.135) nhưng gấp 3,1 lần RAG top-5, nhánh rẻ nhất (650 token) với F1 thấp hơn 30 điểm. Hạn chế là giá trị in đậm chỉ là ước lượng điểm cao nhất: khoảng tin cậy của đường dựng lại (48,1–56,2) chồng với HippoRAG 2 ép chốt (44,3–52,3) nên không đủ để nói hơn. Các nhánh ép chốt đáp án lệch khỏi công thức công bố, RAG top-5 và CAG được phép trả “unknown” nên F1 thấp phần lớn phản ánh chính sách đọc, và toàn bộ kết quả dựa trên một mô hình đọc, một bộ dữ liệu và một hạt giống chọn mẫu (seed 42), nên khoảng tin cậy chỉ nói về độ ngẫu nhiên của mẫu câu hỏi (Mục 7.12.1).",
 "Bảng 7.6.": "Ưu điểm của bảng là mỗi bước khác bước trước đúng một tham số, nên hiệu F1 quy được về từng bước và cả bốn hiệu đều có khoảng tin cậy loại trừ 0 ngay ở 200 câu; hiệu lớn nhất thuộc bước thêm suy luận (+9,3 điểm), còn chi phí token chủ yếu tăng ở hai bước đầu. Hạn chế là cỡ mẫu chỉ 200 câu nên khoảng tin cậy của F1 rộng khoảng ±6 điểm, mẫu này dễ hơn mẫu 500 câu (54,9% so với 52,2%), các bước không cộng tách bạch được vì phụ thuộc thứ tự thêm thành phần, và bốn khoảng tin cậy của hiệu chồng nhau nên không thể khẳng định thứ tự độ lớn giữa các bước.",
 "Bảng 7.7.": "Bảng 7.7 có ưu điểm là so cùng cửa sổ năm đoạn đầu của hai nhánh trên cùng 500 câu, nên cho thấy trực tiếp rằng mức tăng F1 không đến từ việc chọn đoạn đầu tốt hơn. Hạn chế là các chỉ số theo đoạn chỉ đo sự có mặt của bằng chứng trong cửa sổ chứ không đo việc bộ đọc có dùng nó hay không, và chênh lệch không quá 0,2 điểm ở mọi chỉ số nhỏ hơn nhiều so với khoảng tin cậy ở 500 câu, vì vậy bảng này không in đậm giá trị nào.",
 "Bảng 7.8.": "Ưu điểm là các số đo chạy từng câu một, tách được thời gian trong lời gọi nhà cung cấp khỏi tổng thời gian và có hiệu ghép cặp kèm khoảng tin cậy; RAG top-5 nhanh nhất ở cả hai cột, còn đường dựng lại thêm 945 ms trong lời gọi nhà cung cấp mỗi câu, ít hơn mọi nhánh còn lại. Hạn chế là chỉ có 30 câu nên p95 do hai hoặc ba câu chậm nhất quyết định, cột “Tổng” không so được giữa mọi nhánh, các dòng đánh dấu (*) chạy ở lượt riêng, và độ trễ phụ thuộc tải của nhà cung cấp nên các số chỉ có giá trị về bậc độ lớn.",
 "Bảng 7.9.": "Bảng 7.9 có ưu điểm là chỉ thay đổi một yếu tố, cỡ ngữ cảnh, trên cùng 200 câu và cùng bộ đọc; cỡ nhỏ nhất (10 đoạn) vừa có F1 điểm cao nhất vừa rẻ nhất, cho thấy đọc thêm đoạn không giúp ích. Hạn chế là cả hai khoảng tin cậy của hiệu chứa 0 nên chỉ kết luận được là không có bằng chứng về lợi ích của ngữ cảnh dài; cỡ ngữ cảnh bị chặn ở khoảng 50–60 đoạn bởi giới hạn token của nhà cung cấp; và vì bộ đọc được phép trả “unknown” ở 61,5–68,5% số câu, kết quả chỉ áp dụng cho chính sách đọc cho phép bỏ cuộc. Ở bảng này, in đậm là giá trị tốt nhất của cột (F1 cao nhất; tỷ lệ “unknown” và token thấp nhất).",
 "Bảng 7.10.": "Ưu điểm của Bảng 7.10 là khoản tiết kiệm lớn mà không làm giảm độ chính xác: lượt ấm dùng 39 thay vì 1.976 token mỗi câu và p50 6 thay vì 1.574 ms, trong khi đáp án giống lượt lạnh ở 197/197 câu; giá trị in đậm là bên tốt hơn ở từng dòng. Hạn chế là phép đo hỏi lặp y hệt nên là cận trên của lợi ích, chỉ kiểm tra tầng L0, chỉ có 200 câu (3 câu lỗi ở lượt lạnh) và không phản ánh lưu lượng thật của người học.",
 "Bảng 7.11.": "Bảng 7.11 cho thấy tầng L1 hoạt động: hai biến thể có bước vá phục vụ 76,6% số quan sát và giảm token prompt ở lượt lạnh từ 17.731 xuống 6.678, khoảng 62%, trong khi hai biến thể không có bước vá chỉ phục vụ được 43,8% qua L0. Hạn chế là bộ chỉ có 32 câu và không kèm khoảng tin cậy; mọi cách diễn đạt trong một cụm có chung đáp án nên việc F1 giống nhau ở mọi biến thể không chứng minh chất lượng được giữ; tỷ lệ trúng ở lượt lạnh phản ánh việc các cách diễn đạt cùng cụm chia sẻ bộ đệm; và bộ này được đo trước khi lỗi của khung đo được sửa, nên bảng chỉ minh họa cơ chế.",
 "Bảng 7.12.": "Bảng 7.12 có ưu điểm là kèm khoảng Wilson cho mọi tỷ lệ và tách được vai trò của chứng chỉ: số mẫu không an toàn bị chấp nhận giảm từ 56/62 xuống 0/62 khi có chứng chỉ, và biến thể đầy đủ vừa không chấp nhận mẫu không an toàn nào vừa phục vụ 60/60 mẫu an toàn và định tuyến đúng 122/122. Hạn chế là bộ dữ liệu do nhóm tự dựng và nhãn chưa được duyệt độc lập, nhóm đổi quan hệ chỉ có 2 mẫu, cận trên Wilson của 0/62 vẫn là 5,8%, các nhóm mẫu không an toàn trùng với những chiều mà cổng cứng kiểm tra, và chưa có tình huống kiểm tra lại lạc quan, nên kết quả 100% chưa khái quát được.",
}
for prefix, text in EVAL.items():
    t, i = table_after(prefix); ch = children(); after = ch[i + 2]
    if prefix == "Bảng 7.8.": pass
    after.addnext(para_with_lead(LEAD, text))
# 7.13 và 7.14: một nhận xét chung, sau chú thích Hình 7.9
cap = next(e for e in children() if e.tag == W + "p" and style(e) == "ThesisFigureCaption" and ptext(e).startswith("Hình 7.9."))
cap.addnext(para_with_lead(LEAD, "Ưu điểm của phân tích lỗi ở Bảng 7.13 và 7.14 là dùng các quan sát tính được từ dữ liệu ghi lại thay vì đọc thủ công, với các nhóm loại trừ nhau; nhóm lớn nhất, cạn ngân sách suy luận (165 câu, 59,1%), được in đậm, và Bảng 7.14 cho thấy EM cao nhất (74,4%) khi ngân sách không cạn và đáp án nằm trong cửa sổ. Hạn chế là thứ tự ưu tiên của phân loại làm nhóm (a) lớn hơn thực tế vì 123 trong 165 câu cũng thiếu đáp án trong cửa sổ, chuỗi đáp án nằm trong ngữ cảnh chỉ là điều kiện cần, nhóm (b/c) không phân định được, và số bước của câu hỏi được suy ra từ định danh câu hỏi."))

# ---- 4. hạt giống, ± và độ lặp
def edit(prefix, old, new):
    ps = [p for p in body.iter(W + "p") if ptext(p).startswith(prefix)]; assert len(ps) == 1, f"{prefix}: {len(ps)}"
    p = ps[0]; full = ptext(p); assert full.count(old) == 1, old[:40]
    i = full.index(old); j = i + len(old); pos = 0; first = True
    for t in list(p.iter(W + "t")):
        s = t.text or ""; a, b = pos, pos + len(s); pos = b
        if b <= i or a >= j: continue
        lo, hi = max(i, a) - a, min(j, b) - a
        t.text = (s[:lo] + new + s[hi:]) if first else (s[:lo] + s[hi:]); t.set(SP, "preserve"); first = False

edit("Mẫu chính có 500 câu, cho khoảng tin cậy 95% của F1 rộng khoảng ±4 điểm",
     "Kết quả cũng chỉ ứng với một hạt giống ngẫu nhiên và một lần chạy cho mỗi nhánh; biến thiên giữa các lần gọi mô hình cùng cấu hình chưa được đo.",
     "Kết quả chỉ ứng với một hạt giống chọn mẫu (seed 42) và mỗi nhánh được chạy một lần, nên khóa luận không ghi độ lệch chuẩn giữa các hạt giống (dạng trung bình ± độ lệch chuẩn); độ không chắc chắn được biểu diễn bằng khoảng tin cậy trên câu hỏi. Biến thiên giữa các lần gọi mô hình chỉ được đo gián tiếp: cấu hình của hệ thống đã được chạy độc lập ba lượt (lượt bậc thang, lượt lạnh của phép đo bộ đệm và lượt 500 câu; lượt 500 câu dùng phiên bản mã khác), cho F1 55,2%, 55,4% và 55,4% trên 197 câu chung không lỗi, độ lệch chuẩn 0,10 điểm, và đáp án giống lượt bậc thang ở 196/200 câu ở cả hai lượt còn lại. Chỉ có ba lần lặp nên con số này chưa đủ để ước lượng độ lệch chuẩn đáng tin cậy, nhưng nó nhỏ hơn rất nhiều so với nửa chiều rộng khoảng ±4 điểm của khoảng tin cậy ở 500 câu.")
n4 = [p for p in body.iter(W + "p") if ptext(p).startswith("Ghi chú: các tham số giải mã")]; assert len(n4) == 1
append_text(n4[0], " Các bảng kết quả không dùng dạng trung bình ± độ lệch chuẩn vì chỉ có một hạt giống; mỗi giá trị đi kèm khoảng tin cậy tính trên câu hỏi.")

parts["word/document.xml"] = etree.tostring(doc, xml_declaration=True, encoding="UTF-8", standalone=True)
with zipfile.ZipFile(DST, "w", zipfile.ZIP_DEFLATED) as z:
    for n in order: z.writestr(n, parts[n])
print("xong ->", DST.name)
