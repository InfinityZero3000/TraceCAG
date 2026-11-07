"""Thay hình TRACE-CAG trong khóa luận bằng bản hand-drawn và sửa chữ đi kèm.
python3 apply_tracecag.py <src.docx> <dst.docx> <figs_dir>
Tìm hình theo chú thích (không theo chỉ số phần tử) để chạy lại được trên bản mới của người dùng."""
import re
import sys
import zipfile
from pathlib import Path

from lxml import etree

SRC, DST, FIGS = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "pic": "http://schemas.openxmlformats.org/drawingml/2006/picture",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}
W = "{%s}" % NS["w"]
R = "{%s}" % NS["r"]
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
IMG_TYPE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"

# số hình -> file ảnh mới
FIGMAP = {"5.1": "cag", "5.3": "arch", "5.5": "flow", "5.6": "ircot", "5.7": "tiers", "5.8": "entry", "5.9": "decision", "5.10": "seq"}

zin = zipfile.ZipFile(SRC)
parts = {i.filename: zin.read(i.filename) for i in zin.infolist()}
order = [i.filename for i in zin.infolist()]
doc = etree.fromstring(parts["word/document.xml"])
rels = etree.fromstring(parts["word/_rels/document.xml.rels"])
body = doc.find(W + "body")
assert b'Extension="png"' in parts["[Content_Types].xml"], "thiếu Default png"


def ptext(p) -> str:
    return "".join(t.text or "" for t in p.iter(W + "t"))


def replace_text(p, old: str, new: str) -> None:
    ts = list(p.iter(W + "t"))
    full = "".join(t.text or "" for t in ts)
    assert full.count(old) == 1, f"'{old[:50]}' xuất hiện {full.count(old)} lần"
    i = full.index(old)
    j = i + len(old)
    pos, first = 0, True
    for t in ts:
        s = t.text or ""
        a, b = pos, pos + len(s)
        pos = b
        if b <= i or a >= j:
            continue
        lo, hi = max(i, a) - a, min(j, b) - a
        t.text = (s[:lo] + new + s[hi:]) if first else (s[:lo] + s[hi:])
        t.set(XML_SPACE, "preserve")
        first = False


def paras_with(sub: str):
    return [p for p in body.iter(W + "p") if sub in ptext(p)]


def one(sub: str):
    ps = paras_with(sub)
    assert len(ps) == 1, f"'{sub[:60]}' khớp {len(ps)} đoạn"
    return ps[0]


# ---- 1. thay ảnh
def style_of(p):
    s = p.find(f"{W}pPr/{W}pStyle")
    return s.get(W + "val") if s is not None else ""


children = list(body)
report = []
for num, key in FIGMAP.items():
    cap = [c for c in children if c.tag == W + "p" and style_of(c) == "ThesisFigureCaption" and ptext(c).startswith(f"Hình {num}.")]
    assert len(cap) == 1, f"chú thích Hình {num}: {len(cap)}"
    idx = children.index(cap[0])
    pic_p = next(children[k] for k in range(idx - 1, idx - 5, -1) if children[k].find(".//a:blip", NS) is not None)
    blip = pic_p.find(".//a:blip", NS)
    old_rid = blip.get(R + "embed")
    png = (FIGS / f"{key}.png").read_bytes()
    w_px, h_px = int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")
    media = f"media/tc_{key}.png"
    new_rid = f"rIdTc{key}"
    parts["word/" + media] = png
    if "word/" + media not in order:
        order.append("word/" + media)
    rel = etree.SubElement(rels, f"{{{REL_NS}}}Relationship")
    rel.set("Id", new_rid)
    rel.set("Type", IMG_TYPE)
    rel.set("Target", media)
    blip.set(R + "embed", new_rid)
    ext = pic_p.find(".//wp:extent", NS)
    cx = int(ext.get("cx"))
    cy = round(cx * h_px / w_px)
    ext.set("cy", str(cy))
    pic_p.find(".//pic:spPr/a:xfrm/a:ext", NS).set("cy", str(cy))
    pic_p.find(".//pic:spPr/a:xfrm/a:ext", NS).set("cx", str(cx))
    pic_p.find(".//wp:docPr", NS).set("descr", ptext(cap[0]))
    pic_p.find(".//pic:cNvPr", NS).set("name", f"tc_{key}.png")
    report.append((num, old_rid, new_rid, f"{cx / 360000:.1f}x{cy / 360000:.1f} cm"))

# gỡ ảnh cũ nếu không còn nơi nào dùng
used = {e.get(R + "embed") for e in doc.iter("{%s}blip" % NS["a"])}
other_rel_targets = set()
for name, data in parts.items():
    if name.endswith(".rels") and name != "word/_rels/document.xml.rels":
        other_rel_targets |= set(re.findall(rb'Target="([^"]+)"', data))
removed = 0
for num, old_rid, _, _ in report:
    if old_rid in used:
        continue
    r_el = next((r for r in rels if r.get("Id") == old_rid), None)
    if r_el is None:
        continue
    tgt = r_el.get("Target")
    rels.remove(r_el)
    if ("media/" + tgt.split("/")[-1]).encode() not in other_rel_targets and "word/" + tgt in parts:
        del parts["word/" + tgt]
        order.remove("word/" + tgt)
        removed += 1

# ---- 2. chữ
NEW_TITLE = "Kiến trúc và các thành phần của TRACE-CAG"
cap_ps = paras_with("Hình 5.3. Phân rã thành phần TRACE-CAG")
assert len(cap_ps) == 2, f"Hình 5.3 (mục lục + chú thích): {len(cap_ps)}"
for p in cap_ps:
    replace_text(p, "Phân rã thành phần TRACE-CAG", NEW_TITLE)

p = one("Hình 5.3 phân rã TRACE-CAG thành các thành phần")
replace_text(p, ptext(p),
    "Hình 5.3 vẽ kiến trúc của TRACE-CAG trong dịch vụ AI và chỉ rõ kho dữ liệu hoặc dịch vụ ngoài mà mỗi thành phần dùng. "
    "Yêu cầu của ứng dụng đi qua cổng nginx vào nút input_node; dịch vụ nghiệp vụ cấp cho nút này số hiệu phiên bản hồ sơ (epoch) "
    "và trạng thái của người học. Kiến trúc được chia thành bốn nhóm; hộp tím nét đứt trong hình đánh dấu thành phần chỉ chạy "
    "ở cấu hình hỏi đáp nhiều bước của Chương 7.")
replace_text(one("Nhóm thứ nhất là bộ điều phối"), "IRCoT một vòng và bộ đọc (các Mục 5.4 đến 5.6)",
             "IRCoT một vòng (chỉ ở cấu hình hỏi đáp nhiều bước của Chương 7) và bộ đọc (các Mục 5.4 đến 5.6)")
replace_text(one("Tầng L1 xử lý trường hợp gần đúng"), "mục đệm có thời hạn 30 phút, nhóm ứng viên",
             "mục đệm có thời hạn 30 phút, hoặc 60 phút nếu lượt đó có lỗi của người học được chẩn đoán; nhóm ứng viên")
replace_text(one("ghi mục (k, y, gói bằng chứng, κ) với thời hạn 30 phút"), "với thời hạn 30 phút",
             "với thời hạn 30 phút (60 phút nếu lượt đó có lỗi được chẩn đoán)")
replace_text(one("Trong hiện thực, mở rộng đồ thị tri thức và chẩn đoán là hai việc"), "chạy trong một lượt.",
             "chạy trong một lượt. Trong Hình 5.5, IRCoT được vẽ bằng nét đứt vì nó chỉ chạy ở cấu hình hỏi đáp nhiều bước "
             "được đo ở Chương 7; luồng chat của sản phẩm đi thẳng từ truy hồi sang sinh phản hồi.")

parts["word/document.xml"] = etree.tostring(doc, xml_declaration=True, encoding="UTF-8", standalone=True)
parts["word/_rels/document.xml.rels"] = etree.tostring(rels, xml_declaration=True, encoding="UTF-8", standalone=True)
with zipfile.ZipFile(DST, "w", zipfile.ZIP_DEFLATED) as zout:
    for name in order:
        zout.writestr(name, parts[name])
for r in report:
    print("Hình", *r)
print("ảnh cũ đã gỡ:", removed, "->", DST.name)
