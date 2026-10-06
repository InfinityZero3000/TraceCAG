# Result-Focused Weekly Report Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rút báo cáo tuần còn ba mục tập trung vào bài toán, kết quả thử nghiệm và kết luận/giới hạn, đồng thời giữ nguyên trang bìa và các bằng chứng bắt buộc.

**Architecture:** Chỉ sửa một tệp LaTeX hiện có, bỏ mục pipeline và gom nội dung theo chủ đề thay vì theo ngày. Dùng trích xuất văn bản để kiểm tra nội dung bắt buộc và render PNG để kiểm tra bố cục trước khi giao PDF.

**Tech Stack:** LaTeX/Tectonic, Poppler (`pdftotext`, `pdftoppm`, `pdfinfo`), shell utilities.

---

## Chunk 1: Rút gọn và xác minh báo cáo

### Task 1: Gom nội dung thành ba mục

**Files:**
- Modify: `output/pdf/weekly_thesis_2026-10-05/weekly_thesis_report.tex:87-447`
- Reference: `docs/superpowers/specs/2026-10-06-result-focused-weekly-report-design.md`

- [ ] **Step 1: Lưu bản đối chiếu trang bìa**

Run:

```bash
mkdir -p tmp/pdfs/result-focused-report
pdftoppm -f 1 -l 1 -singlefile -png -r 140 output/pdf/weekly_thesis_2026-10-05/weekly_thesis_report.pdf tmp/pdfs/result-focused-report/cover-before
pdftotext -f 1 -l 1 output/pdf/weekly_thesis_2026-10-05/weekly_thesis_report.pdf tmp/pdfs/result-focused-report/cover-before.txt
```

Expected: ảnh và văn bản trang bìa được tạo để so sánh sau khi biên dịch.

- [ ] **Step 2: Thay phần nội dung bằng cấu trúc ba mục**

Giữ nguyên phần từ `\begin{document}` đến hết trang bìa. Thay các mục từ “Pipeline TRACE-CAG và thuật toán cốt lõi” đến cuối báo cáo bằng đúng ba `\section`:

1. `Bối cảnh bài toán và cách đánh giá`: giải thích ngắn vì sao candidate pool/evidence budget có thể làm sai lệch F1/EM và phân biệt chất lượng retrieval với reader.
2. `Các thay đổi và kết quả thử nghiệm`: gom audit benchmark, ranker/evidence budget, trần F1, reader, phân rã câu hỏi và corpus thật; giữ các bảng/biểu đồ/số liệu bắt buộc trong đặc tả; bỏ pipeline, thuật toán dài, chi tiết triển khai và đoạn trùng.
3. `Kết luận và giới hạn`: giữ kết luận có căn cứ và giới hạn so sánh; bỏ “Kế hoạch tuần tới” và “Tài liệu nội bộ đã sử dụng”.

Không thêm số liệu mới. Không để lệnh `\source{...}` hoặc danh sách tài liệu nội bộ trong bản rút gọn.

- [ ] **Step 3: Kiểm tra tĩnh cấu trúc và nội dung bị cấm**

Run:

```bash
rg -n '^\\section' output/pdf/weekly_thesis_2026-10-05/weekly_thesis_report.tex
rg -n 'Pipeline TRACE-CAG|Kế hoạch tuần tới|Tài liệu nội bộ|\\source\{' output/pdf/weekly_thesis_2026-10-05/weekly_thesis_report.tex
```

Expected: lệnh đầu trả đúng ba mục mới; lệnh sau không có kết quả.

### Task 2: Biên dịch và nghiệm thu PDF

**Files:**
- Regenerate: `output/pdf/weekly_thesis_2026-10-05/weekly_thesis_report.pdf`
- Temporary: `tmp/pdfs/result-focused-report/`

- [ ] **Step 1: Biên dịch bằng Tectonic**

Run:

```bash
tectonic -X compile weekly_thesis_report.tex --outdir . --keep-logs
```

Working directory: `output/pdf/weekly_thesis_2026-10-05/`

Expected: exit code 0 và PDF mới được ghi.

- [ ] **Step 2: Kiểm tra trang bìa và nội dung bắt buộc**

Run:

```bash
pdftotext -f 1 -l 1 weekly_thesis_report.pdf ../../../tmp/pdfs/result-focused-report/cover-after.txt
diff -u ../../../tmp/pdfs/result-focused-report/cover-before.txt ../../../tmp/pdfs/result-focused-report/cover-after.txt
pdftoppm -f 1 -l 1 -singlefile -png -r 140 weekly_thesis_report.pdf ../../../tmp/pdfs/result-focused-report/cover-after
cmp ../../../tmp/pdfs/result-focused-report/cover-before.png ../../../tmp/pdfs/result-focused-report/cover-after.png
pdftotext weekly_thesis_report.pdf ../../../tmp/pdfs/result-focused-report/report.txt
for token in '53/53' '23/23' '80/80' '0.897' '0.871' '0.491' '0.7530' '0.6580' '0.286' '0.604' '0.390' '0.711' '15.7%' '6,287' '1.000' '0.602' '0.250' '433 pass / 1 fail'; do rg -F -- "$token" ../../../tmp/pdfs/result-focused-report/report.txt >/dev/null || { printf 'Missing PDF token: %s\n' "$token"; exit 1; }; done
for token in 'budget 9--10 trên pool 10' 'budget_sweep.pdf' 'error_map.pdf' 'f1_progress.pdf' '\lambda_g=3.0' 'budget \(=5\)' '[-0.057,+0.221]' '92 câu' 'reader là nút thắt' 'không được nói 0.711 thắng 0.549' 'gold recall giảm từ 1.000 xuống 0.602' 'all-support giảm từ 1.000 xuống 0.250' 'Kết quả chính' 'Giới hạn cần báo cáo' 'chưa đủ để khẳng định F1 vượt baseline' 'Memory proxy không phải HippoRAG thật' 'chỉ hợp lệ trong cùng harness' 'không phải tuyên bố SOTA'; do rg -F -- "$token" weekly_thesis_report.tex >/dev/null || { printf 'Missing source token: %s\n' "$token"; exit 1; }; done
```

Expected: văn bản và ảnh trang bìa giống hệt; từng số liệu, biểu đồ, cảnh báo so sánh và mục kết luận/giới hạn bắt buộc đều được tìm thấy. Các bảng về lỗi metric, TEST ba dataset, phân rã 92 câu và can thiệp reader được kiểm tra trực quan ở Step 4 để xác nhận tiêu đề/cột vẫn đầy đủ.

- [ ] **Step 3: Kiểm tra lỗi biên dịch và số trang**

Run:

```bash
rg -n 'Overfull|LaTeX Error|Emergency stop|Fatal error' weekly_thesis_report.log
pdfinfo weekly_thesis_report.pdf | rg '^(Pages|Page size)'
```

Expected: không có lỗi/overfull; khổ A4; mục tiêu mềm 5–6 trang.

- [ ] **Step 4: Render và xem toàn bộ PDF**

Run:

```bash
pdftoppm -png -r 120 weekly_thesis_report.pdf ../../../tmp/pdfs/result-focused-report/page
```

Inspect every rendered page for clipped text, overlap, broken glyphs, inconsistent section transitions, header/footer errors, and unreadable tables/charts.

- [ ] **Step 5: Dọn tệp tạm**

Delete only `tmp/pdfs/result-focused-report/` after all checks pass. Keep the final `.tex`, `.pdf`, and `.log` in the report output directory.
