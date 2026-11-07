"""Chèn năm hình kiểm định thống kê vào Chương 7. python3 add_stat_figs.py <src.docx> <dst.docx> <figs_dir>"""
import copy, re, sys, zipfile
from pathlib import Path
from lxml import etree

SRC, DST, FIGS = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main", "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
      "a": "http://schemas.openxmlformats.org/drawingml/2006/main", "pic": "http://schemas.openxmlformats.org/drawingml/2006/picture", "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
W, R = "{%s}" % NS["w"], "{%s}" % NS["r"]
REL = "http://schemas.openxmlformats.org/package/2006/relationships"
IMG = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"
SP = "{http://www.w3.org/XML/1998/namespace}space"
zin = zipfile.ZipFile(SRC)
parts = {i.filename: zin.read(i.filename) for i in zin.infolist()}
order = [i.filename for i in zin.infolist()]
doc = etree.fromstring(parts["word/document.xml"]); rels = etree.fromstring(parts["word/_rels/document.xml.rels"])
body = doc.find(W + "body")
ptext = lambda p: "".join(t.text or "" for t in p.iter(W + "t"))
def style(p):
    s = p.find(f"{W}pPr/{W}pStyle"); return s.get(W + "val") if s is not None else ""
paras = lambda: list(body.iter(W + "p"))


def replace_span(p, i, j, new):
    pos, first = 0, True
    for t in list(p.iter(W + "t")):
        s = t.text or ""; a, b = pos, pos + len(s); pos = b
        if b <= i or a >= j: continue
        lo, hi = max(i, a) - a, min(j, b) - a
        t.text = (s[:lo] + new + s[hi:]) if first else (s[:lo] + s[hi:]); t.set(SP, "preserve"); first = False


def find(prefix, sty=None):
    ps = [p for p in paras() if ptext(p).startswith(prefix) and (sty is None or style(p) == sty) and style(p) not in ("TOC2", "TOC3", "TableofFigures")]
    assert len(ps) == 1, f"'{prefix[:50]}' khớp {len(ps)} đoạn"; return ps[0]


# ---- 1. đổi số hai hình cũ: 7.3 -> 7.4, 7.4 -> 7.9 (chú thích dùng trường SEQ có đặt lại số)
MAP = {"3": "4", "4": "9"}
for p in paras():
    if style(p) == "ThesisFigureCaption":
        m = re.match(r"Hình 7\.([34])\.", ptext(p))
        if m:
            new = MAP[m.group(1)]
            fld = p.find(W + "fldSimple")
            fld.set(W + "instr", re.sub(r"\\r \d+", rf"\\r {new}", fld.get(W + "instr")))
            for t in fld.iter(W + "t"): t.text = new
for p in paras():
    if style(p) == "ThesisFigureCaption": continue
    for m in sorted(re.finditer(r"Hình 7\.([34])(?!\d)", ptext(p)), key=lambda m: -m.start()):
        replace_span(p, m.start(), m.end(), f"Hình 7.{MAP[m.group(1)]}")

# ---- 2. mẫu
cap2 = next(p for p in paras() if style(p) == "ThesisFigureCaption" and ptext(p).startswith("Hình 7.2."))
fig2 = cap2.getprevious()
assert fig2.find(".//a:blip", NS) is not None
tof2 = next(p for p in paras() if style(p) == "TableofFigures" and ptext(p).startswith("Hình 7.2."))
ids = [int(e.get(W + "id")) for e in doc.iter(W + "bookmarkStart")]; nextbm = [max(ids) + 1]
dids = [int(e.get("id")) for e in doc.iter("{%s}docPr" % NS["wp"])]; nextdoc = [max(dids) + 1]

FIGSPEC = [
    # khóa, tên file, số, tiêu đề, neo (đoạn đứng trước), đoạn dẫn
    ("forest", "fig1_forest", 3, "Hiệu F1 ghép cặp giữa đường dựng lại và các đối chứng (KTC bootstrap 95%)", "Với CAG ngữ cảnh dài đọc cùng chính sách (suy luận, không bỏ cuộc)",
     "Hình 7.3 tổng hợp các hiệu F1 ghép cặp giữa đường dựng lại và từng đối chứng, kèm khoảng tin cậy bootstrap 95%. Ba đối chứng đọc theo công thức gốc cho hiệu lớn nhất (+30,2 điểm với RAG top-5, +30,5 với CAG ngữ cảnh dài và +18,1 với công thức HippoRAG 2 dùng bộ truy hồi của nhóm), trong đó RAG top-5 và CAG được phép trả “unknown”. Khi mọi đối chứng đều phải trả lời, hiệu thu hẹp theo chất lượng truy hồi của đối chứng: từ +15,2 điểm với Contriever xuống +6,6 điểm với công thức HippoRAG 2 dùng bộ truy hồi của nhóm và +3,8 điểm với gói HippoRAG 2 chính thức. Chỉ hai hàng đầu loại được 0; hiệu với gói chính thức và với CAG cùng chính sách đọc (179 cặp) có khoảng tin cậy chứa 0."),
    ("policy", "fig2_policy", 5, "Mức tăng F1 do chính sách đọc trên các nhánh đo", "Ký hiệu ở (b): +I là thêm IRCoT",
     "Hình 7.5 tách riêng hiệu ứng của chính sách đọc. Bước ép chốt đáp án tăng F1 ở mọi bộ truy hồi, từ +5,4 điểm khi không truy hồi đến +11,5 điểm với bộ truy hồi của nhóm (500 câu, mọi khoảng tin cậy loại trừ 0), và hai tham số suy luận và không bỏ cuộc cộng dồn thêm +17,8 điểm trên bậc thang (199 câu; KTC 95%: 12,9 đến 22,9). Các nhánh này khác nhau về cơ chế và cỡ mẫu nên các số không cộng được với nhau; hình chỉ cho thấy chiều và cỡ của riêng hiệu ứng chính sách đọc, và đó là lý do phần lớn mức hơn RAG top-5 không được quy cho truy hồi."),
    ("cag", "fig3_cag", 6, "F1 theo token mỗi câu của các nhánh CAG và các nhánh tham chiếu", "Tăng ngữ cảnh từ 10 lên 50 đoạn làm token mỗi câu tăng",
     "Hình 7.6 đặt các nhánh CAG trên mặt phẳng F1 và token mỗi câu. Với chính sách đọc gốc, tăng ngữ cảnh từ 10 lên 50 đoạn làm token tăng mà F1 không tăng. Khi bộ đọc của CAG dùng cùng chính sách với hệ thống, F1 của nó lên 50,4% (KTC 95%: 43,8 đến 57,1; 180 câu) nhưng tốn 6.386 token mỗi câu, gấp 3,2 lần đường dựng lại (2.006) ở mức F1 chưa phân biệt được."),
    ("para", "fig5_paraphrase", 7, "Quan sát được phục vụ từ bộ đệm và token prompt ở lượt lạnh trên bộ câu hỏi diễn đạt lại", "Biến thể chỉ có L0 không phục vụ được cách diễn đạt khác",
     "Hình 7.7 minh họa Bảng 7.11. Hai biến thể có bước vá phục vụ 49/64 quan sát (7 qua L0 và 42 qua L1) và dùng 6.678 token prompt ở lượt lạnh, so với 17.731 của biến thể luôn dựng lại; hai biến thể không có bước vá chỉ phục vụ 28/64 quan sát qua L0. Đây là phép đo thăm dò trên 32 câu."),
    ("drift", "fig4_drift", 8, "Mẫu không an toàn bị chấp nhận và mẫu an toàn được phục vụ theo biến thể của bộ điều khiển", "Kết quả cho thấy hai điều.",
     "Hình 7.8 vẽ lại Bảng 7.12 kèm khoảng Wilson 95%. Biến thể không có chứng chỉ chấp nhận 56/62 mẫu không an toàn, còn ba biến thể có chứng chỉ hoặc khớp chính xác chấp nhận 0/62 (cận trên Wilson 5,8%). Hệ thống đầy đủ phục vụ 60/60 mẫu an toàn trong khi hai biến thể không có bước vá chỉ phục vụ 40/60, thiếu đúng 20 mẫu diễn đạt lại cần quyết định vá."),
]


def new_para(text):
    p = etree.Element(W + "p"); r = etree.SubElement(p, W + "r"); t = etree.SubElement(r, W + "t"); t.text = text; t.set(SP, "preserve"); return p


def new_caption(num, title, bmid, bmname):
    p = etree.Element(W + "p"); pPr = etree.SubElement(p, W + "pPr"); etree.SubElement(pPr, W + "pStyle").set(W + "val", "ThesisFigureCaption")
    bs = etree.SubElement(p, W + "bookmarkStart"); bs.set(W + "id", str(bmid)); bs.set(W + "name", bmname)
    r = etree.SubElement(p, W + "r"); t = etree.SubElement(r, W + "t"); t.text = "Hình 7."
    f = etree.SubElement(p, W + "fldSimple"); f.set(W + "instr", f" SEQ Hình \\* ARABIC \\r {num} ")
    fr = etree.SubElement(f, W + "r"); etree.SubElement(etree.SubElement(fr, W + "rPr"), W + "noProof"); etree.SubElement(fr, W + "t").text = str(num)
    r2 = etree.SubElement(p, W + "r"); t2 = etree.SubElement(r2, W + "t"); t2.text = ". " + title; t2.set(SP, "preserve")
    etree.SubElement(p, W + "bookmarkEnd").set(W + "id", str(bmid)); return p


def new_figure(png_path, key, descr):
    p = copy.deepcopy(fig2)
    for e in p.iter(W + "lastRenderedPageBreak"): e.getparent().remove(e)
    png = png_path.read_bytes(); w_px, h_px = int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")
    media = f"media/stat_{key}.png"; rid = f"rIdSt{key}"
    parts["word/" + media] = png; order.append("word/" + media)
    rel = etree.SubElement(rels, f"{{{REL}}}Relationship"); rel.set("Id", rid); rel.set("Type", IMG); rel.set("Target", media)
    p.find(".//a:blip", NS).set(R + "embed", rid)
    cx = int(p.find(".//wp:extent", NS).get("cx")); cy = round(cx * h_px / w_px)
    p.find(".//wp:extent", NS).set("cy", str(cy)); x = p.find(".//pic:spPr/a:xfrm/a:ext", NS); x.set("cx", str(cx)); x.set("cy", str(cy))
    dp = p.find(".//wp:docPr", NS); dp.set("id", str(nextdoc[0])); dp.set("name", f"Picture {nextdoc[0]}"); dp.set("descr", descr); nextdoc[0] += 1
    p.find(".//pic:cNvPr", NS).set("name", f"stat_{key}.png"); return p


def new_tof(template, num, title, bmname):
    p = copy.deepcopy(template)
    h = p.find(W + "hyperlink"); h.set(W + "anchor", bmname)
    ts = list(h.iter(W + "t")); ts[0].text = f"Hình 7.{num}. {title}"
    for it in h.iter(W + "instrText"): it.text = f" PAGEREF {bmname} \\h "
    return p


tof_prev = tof2
for key, fname, num, title, anchor_prefix, intro in FIGSPEC:
    anchor = find(anchor_prefix)
    bmid = nextbm[0]; nextbm[0] += 1; bmname = f"_TocStat{key}"
    cap = new_caption(num, title, bmid, bmname)
    fig = new_figure(FIGS / f"{fname}.png", key, f"Hình 7.{num}. {title}")
    intro_p = new_para(intro)
    anchor.addnext(intro_p); intro_p.addnext(fig); fig.addnext(cap)
    tof = new_tof(tof2, num, title, bmname); tof_prev.addnext(tof); tof_prev = tof
    # danh mục hình: sau dòng của hình đứng ngay trước (7.2, rồi các hình mới theo thứ tự); riêng hình 7.5 phải đứng sau Hình 7.4 (bậc thang)
    if key == "forest":
        ladder_tof = next(p for p in paras() if style(p) == "TableofFigures" and ptext(p).startswith("Hình 7.4."))
        tof_prev = ladder_tof
parts["word/document.xml"] = etree.tostring(doc, xml_declaration=True, encoding="UTF-8", standalone=True)
parts["word/_rels/document.xml.rels"] = etree.tostring(rels, xml_declaration=True, encoding="UTF-8", standalone=True)
with zipfile.ZipFile(DST, "w", zipfile.ZIP_DEFLATED) as z:
    for n in order: z.writestr(n, parts[n])
print("đã chèn", len(FIGSPEC), "hình ->", DST.name)
