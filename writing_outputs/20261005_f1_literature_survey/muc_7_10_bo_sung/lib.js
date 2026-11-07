const fs = require("fs");
const D = require("./node_modules/docx");
const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType, AlignmentType, ImageRun, BorderStyle, Footer, PageNumber, LevelFormat, VerticalAlign } = D;
const FONT = "Times New Roman";
const TEXT_W = 9071; // A4, lề trái 3 cm, phải 2 cm

function runs(s, base = {}) {
  // **đậm**, __nghiêng__
  const out = [];
  let bold = false, ital = false, buf = "";
  const flush = () => { if (buf) out.push(new TextRun({ text: buf, font: FONT, bold: bold || base.bold, italics: ital || base.italics, size: base.size, color: base.color })); buf = ""; };
  for (let i = 0; i < s.length; i++) {
    if (s.startsWith("**", i)) { flush(); bold = !bold; i++; }
    else if (s.startsWith("__", i)) { flush(); ital = !ital; i++; }
    else buf += s[i];
  }
  flush();
  return out;
}
const P = (s, o = {}) => new Paragraph({ children: runs(s, { size: o.size || 26, bold: o.bold, italics: o.italics, color: o.color }),
  alignment: o.align || AlignmentType.JUSTIFIED, spacing: { line: o.line || 312, after: o.after ?? 120, before: o.before || 0 }, indent: o.indent ? { firstLine: 567 } : undefined, keepNext: o.keepNext });
const H1 = (s) => new Paragraph({ children: [new TextRun({ text: s, font: FONT, bold: true, size: 28 })], spacing: { before: 320, after: 140 }, keepNext: true, outlineLevel: 0 });
const H2 = (s) => new Paragraph({ children: [new TextRun({ text: s, font: FONT, bold: true, size: 26 })], spacing: { before: 240, after: 100 }, keepNext: true, outlineLevel: 1 });
const H3 = (s) => new Paragraph({ children: [new TextRun({ text: s, font: FONT, bold: true, italics: true, size: 26 })], spacing: { before: 160, after: 80 }, keepNext: true, outlineLevel: 2 });
const BUL = (s) => new Paragraph({ children: runs(s, { size: 26 }), numbering: { reference: "bul", level: 0 }, alignment: AlignmentType.JUSTIFIED, spacing: { line: 300, after: 60 } });

const border = { style: BorderStyle.SINGLE, size: 4, color: "8A919C" };
const borders = { top: border, bottom: border, left: border, right: border };
function cell(s, w, o = {}) {
  const lines = String(s).split("\n");
  return new TableCell({
    width: { size: w, type: WidthType.DXA }, borders, verticalAlign: VerticalAlign.CENTER,
    shading: o.fill ? { fill: o.fill, type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    children: lines.map((l) => new Paragraph({ children: runs(l, { size: o.size || 20, bold: o.bold }), alignment: o.align || AlignmentType.LEFT, spacing: { line: 250, after: 20 } })),
  });
}
function table(widths, head, rows, o = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const mk = (r, isHead) => new TableRow({ tableHeader: isHead, cantSplit: true, children: r.map((c, i) => cell(c, widths[i], { fill: isHead ? "E3E9F2" : undefined, bold: isHead, size: o.size, align: isHead || (o.center && o.center.includes(i)) ? AlignmentType.CENTER : AlignmentType.LEFT })) });
  return new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths, rows: [mk(head, true), ...rows.map((r) => mk(r, false))] });
}
function box(s, fill = "F3F6FA") {
  return new Table({ width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: [TEXT_W], rows: [new TableRow({ children: [new TableCell({
    width: { size: TEXT_W, type: WidthType.DXA }, borders, shading: { fill, type: ShadingType.CLEAR, color: "auto" }, margins: { top: 100, bottom: 100, left: 160, right: 160 },
    children: String(s).split("\n").map((l) => new Paragraph({ children: runs(l, { size: 23 }), alignment: AlignmentType.JUSTIFIED, spacing: { line: 276, after: 60 } })) })] })] });
}
function png(path) {
  const buf = fs.readFileSync(path);
  return { buf, w: buf.readUInt32BE(16), h: buf.readUInt32BE(20) };
}
function fig(path, widthPx = 560) {
  const { buf, w, h } = png(path);
  return new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
    children: [new ImageRun({ type: "png", data: buf, transformation: { width: widthPx, height: Math.round((widthPx * h) / w) } })] });
}
const CAP = (s) => new Paragraph({ children: runs(s, { size: 22, italics: true }), alignment: AlignmentType.CENTER, spacing: { after: s.startsWith("__Bảng") ? 80 : 200, line: 264 }, keepNext: s.startsWith("__Bảng") });
const GAP = () => new Paragraph({ children: [], spacing: { after: 100 } });

function build(title, sub, children, outPath) {
  const doc = new Document({
    creator: "LexiLingo", title,
    numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 567, hanging: 283 } } } }] }] },
    styles: { default: { document: { run: { font: FONT, size: 26 } } } },
    sections: [{
      properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1418, bottom: 1418, left: 1701, right: 1134 } } },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: sub + "  ·  trang ", font: FONT, size: 18, color: "666666" }), new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 18, color: "666666" })] })] }) },
      children,
    }],
  });
  return Packer.toBuffer(doc).then((b) => { fs.writeFileSync(outPath, b); console.log("wrote", outPath, b.length); });
}
module.exports = { P, H1, H2, H3, BUL, table, box, fig, CAP, GAP, build, TEXT_W, runs, FONT, Paragraph, TextRun, AlignmentType };
