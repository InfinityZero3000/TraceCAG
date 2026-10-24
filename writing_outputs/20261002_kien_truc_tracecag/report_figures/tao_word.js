// Ghép các hình trong png/ thành một file Word. Tên hình là chú thích Word (số tự đánh), không nằm trong ảnh.
//   DOCX_LIB=<thư mục có node_modules/docx> node tao_word.js
// Chạy ve_hinh.py trước để có png/ và png/manifest.json.
const fs = require("fs");
const path = require("path");
const requireFrom = process.env.DOCX_LIB ? require("module").createRequire(path.join(process.env.DOCX_LIB, "x.js")) : require;
const {
  Document, Packer, Paragraph, TextRun, ImageRun, SimpleField, Table, TableRow, TableCell, WidthType,
  ShadingType, BorderStyle, AlignmentType, HeadingLevel, Footer, PageNumber,
} = requireFrom("docx");

const DIR = __dirname;
const OUT = path.join(DIR, "..", "TRACE-CAG_hinh_minh_hoa.docx");
const manifest = JSON.parse(fs.readFileSync(path.join(DIR, "png", "manifest.json"), "utf8"));
const byName = Object.fromEntries(manifest.map((m) => [m.name, m]));

const FONT = "Times New Roman";
const PX_PER_CM = 96 / 2.54;
// A4, lề trái 3 cm, phải 2,2 cm, trên và dưới 2,5 cm: cùng khổ với quyển báo cáo, vùng chữ rộng 15,8 cm.
const PAGE = { width: 11906, height: 16838 };
const MARGIN = { top: 1417, bottom: 1417, left: 1701, right: 1247 };
const CONTENT_W = PAGE.width - MARGIN.left - MARGIN.right; // 8958 DXA

const SECTIONS = [
  ["Tổng quan", ["h01_kien_truc", "h02_langgraph", "h12_luot_chat"]],
  ["Dùng lại câu trả lời cũ", ["h03_cong_cache", "h04_chung_chi", "h07_vong_doi", "h08_du_lieu", "h09_vo_hieu_hoa"]],
  ["Tìm bằng chứng", ["h10_truy_hoi_production", "h05_truy_hoi_benchmark", "h11_chon_cua_so", "h06_ircot"]],
  ["Cách đo và so sánh", ["h13_cay_nhanh"]],
];

// Phần chữ đã bỏ khỏi hình nên ghi ở đây.
const NOTES = {
  h08_du_lieu: "Số 1 và n ở hai đầu đường nối là một và nhiều.",
  h13_cay_nhanh: "Mỗi mũi tên đổi đúng một thiết lập so với ô trước. Ô xanh lá là cấu hình chính, ô vàng là hai phương pháp đối chứng.",
};

const COLORS = [
  ["DDF5E1", "4C9A5B", "Dùng lại được, hoặc lưu lại"],
  ["FFE9D2", "D98A3A", "Sửa nhẹ"],
  ["FBDAD3", "C8553D", "Phải tính lại"],
  ["FFF3C4", "C9A227", "Điểm quyết định"],
  ["EAF4FF", "6FA8DC", "Một nhóm bước, hoặc nơi TRACE-CAG chạy"],
  ["EEE6FF", "8E6CD6", "Kiểm chứng chỉ, hoặc suy luận IRCoT"],
  ["F4F4F4", "9A9A9A", "Nhánh phụ, hoặc dịch vụ thuê ngoài"],
];

const GLOSSARY = [
  ["Chứng chỉ", "Ghi chú đi kèm mỗi câu trả lời được lưu: viết cho trình độ nào, dựa vào tài liệu nào, phiên bản nào."],
  ["L0, L1", "Hai cách tìm câu trả lời cũ. L0 tìm câu hỏi giống hệt, L1 tìm câu hỏi gần giống."],
  ["Điểm rủi ro ρ", "Từ 0 (an toàn) đến 1 (rủi ro): câu cũ khác yêu cầu mới bao nhiêu."],
  ["Thực thể", "Người, nơi chốn, tác phẩm… mà câu hỏi nhắc tới."],
  ["BM25", "Cách tìm đoạn văn theo từ khoá."],
  ["MiniLM", "Mô hình nhỏ để tìm đoạn văn theo nghĩa."],
  ["RRF", "Trộn hai bảng xếp hạng thành một, theo thứ hạng của từng đoạn."],
  ["Cross-encoder", "Mô hình đọc từng cặp (câu hỏi, đoạn văn) để chấm điểm lại kỹ hơn."],
  ["MMR", "Chọn đoạn vừa có điểm cao vừa ít trùng với đoạn đã chọn."],
  ["IRCoT", "Hỏi mô hình còn thiếu thông tin gì, rồi tìm thêm một lần nữa."],
  ["Kiểu CAG", "Đưa cả 50 đoạn đã tìm cho mô hình đọc một lần, thay vì chỉ 5 đoạn."],
  ["HippoRAG", "Phương pháp tìm đoạn văn bằng đồ thị, dùng làm đối chứng."],
  ["Token", "Đơn vị tính chi phí khi gọi mô hình, xấp xỉ một từ ngắn hoặc một phần của từ."],
];

const run = (text, o = {}) => new TextRun({ text, font: FONT, size: 24, ...o });
const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };
const cellMargins = { top: 60, bottom: 60, left: 100, right: 100 };

function heading(text) {
  return new Paragraph({
    heading: HeadingLevel.HEADING_1,
    keepNext: true,
    spacing: { before: 360, after: 160 },
    children: [run(text, { bold: true, size: 28 })],
  });
}

function figure(name, n) {
  const m = byName[name];
  if (!m) throw new Error(`thiếu hình ${name} trong manifest`);
  const title = m.title.replace(/^Hình \d+\.\s*/, "");
  const png = fs.readFileSync(path.join(DIR, "png", `${name}.png`));
  const note = NOTES[name];
  const out = [
    new Paragraph({
      alignment: AlignmentType.CENTER,
      keepNext: true,
      spacing: { before: 200, after: 80 },
      children: [new ImageRun({
        type: "png",
        data: png,
        transformation: { width: Math.round(m.w_cm * PX_PER_CM), height: Math.round(m.h_cm * PX_PER_CM) },
        altText: { title, description: title, name },
      })],
    }),
    new Paragraph({
      style: "Caption",
      alignment: AlignmentType.CENTER,
      keepLines: true,
      spacing: { after: note ? 40 : 280 },
      children: [run("Hình ", { bold: true, size: 22 }), new SimpleField("SEQ Hình \\* ARABIC", String(n)),
        run(". ", { bold: true, size: 22 }), run(title, { size: 22 })],
    }),
  ];
  if (note) {
    out.push(new Paragraph({
      alignment: AlignmentType.CENTER, spacing: { after: 280 },
      children: [run(note, { italics: true, size: 20 })],
    }));
  }
  return out;
}

function colorTable() {
  const w = [700, CONTENT_W - 700];
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: w,
    rows: COLORS.map(([fill, edge, text]) => new TableRow({
      cantSplit: true,
      children: [
        new TableCell({
          width: { size: w[0], type: WidthType.DXA }, margins: cellMargins,
          borders: { ...borders, left: { style: BorderStyle.SINGLE, size: 12, color: edge } },
          shading: { type: ShadingType.CLEAR, fill, color: "auto" },
          children: [new Paragraph({ children: [run("", { size: 20 })] })],
        }),
        new TableCell({
          width: { size: w[1], type: WidthType.DXA }, margins: cellMargins, borders,
          children: [new Paragraph({ children: [run(text, { size: 22 })] })],
        }),
      ],
    })),
  });
}

function glossaryTable() {
  const w = [2100, CONTENT_W - 2100];
  const head = (t, i) => new TableCell({
    width: { size: w[i], type: WidthType.DXA }, margins: cellMargins, borders,
    shading: { type: ShadingType.CLEAR, fill: "E7E6E6", color: "auto" },
    children: [new Paragraph({ children: [run(t, { bold: true, size: 22 })] })],
  });
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: w,
    rows: [
      new TableRow({ tableHeader: true, children: [head("Thuật ngữ", 0), head("Nghĩa", 1)] }),
      ...GLOSSARY.map(([t, d]) => new TableRow({
        cantSplit: true,
        children: [
          new TableCell({ width: { size: w[0], type: WidthType.DXA }, margins: cellMargins, borders,
            children: [new Paragraph({ children: [run(t, { bold: true, size: 22 })] })] }),
          new TableCell({ width: { size: w[1], type: WidthType.DXA }, margins: cellMargins, borders,
            children: [new Paragraph({ children: [run(d, { size: 22 })] })] }),
        ],
      })),
    ],
  });
}

let n = 0;
const body = [
  new Paragraph({
    heading: HeadingLevel.TITLE,
    spacing: { after: 120 },
    children: [run("Các hình minh hoạ TRACE-CAG", { bold: true, size: 36 })],
  }),
  new Paragraph({
    spacing: { after: 240 },
    children: [run("Đối chiếu với mã nguồn ai-service ngày 22/10/2026.", { italics: true, size: 22 })],
  }),
  heading("Chú thích màu"),
  colorTable(),
];
for (const [title, names] of SECTIONS) {
  body.push(heading(title));
  for (const name of names) body.push(...figure(name, ++n));
}
body.push(new Paragraph({ pageBreakBefore: true, children: [] }));
body.push(heading("Phụ lục. Thuật ngữ trong hình"));
body.push(glossaryTable());

const doc = new Document({
  creator: "TRACE-CAG",
  title: "Các hình minh hoạ TRACE-CAG",
  styles: {
    default: { document: { run: { font: FONT, size: 24 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 36, bold: true }, paragraph: { spacing: { after: 120 } } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 28, bold: true }, paragraph: { spacing: { before: 360, after: 160 }, outlineLevel: 0 } },
      { id: "Caption", name: "caption", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 22 }, paragraph: { spacing: { after: 280 } } },
    ],
  },
  sections: [{
    properties: { page: { size: PAGE, margin: MARGIN } },
    footers: {
      default: new Footer({
        children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 })] })],
      }),
    },
    children: body,
  }],
});

Packer.toBuffer(doc).then((buf) => {
  fs.writeFileSync(OUT, buf);
  console.log(`${path.basename(OUT)}: ${n} hình, ${(buf.length / 1024 / 1024).toFixed(1)} MB`);
});
