# Natural Student Tone Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Viết lại phần diễn giải của báo cáo theo giọng sinh viên nghiêm túc, đơn giản và xóa header đầu trang nhưng giữ số trang.

**Architecture:** Chỉ sửa nội dung và cấu hình `fancyhdr` trong tệp LaTeX hiện có. Giữ nguyên cấu trúc, số liệu, bảng, biểu đồ, cảnh báo và điều kiện diễn giải; sau đó biên dịch và kiểm tra văn bản lẫn ảnh render.

**Tech Stack:** LaTeX/Tectonic, Poppler (`pdftotext`, `pdftoppm`, `pdfinfo`).

---

## Chunk 1: Chỉnh văn phong, header và nghiệm thu

### Task 1: Viết lại phần diễn giải

**Files:**
- Modify: `output/pdf/weekly_thesis_2026-10-05/weekly_thesis_report.tex`
- Reference: `docs/superpowers/specs/2026-10-06-natural-student-tone-design.md`

- [ ] Lưu bản sao LaTeX hiện tại dưới `/tmp` để đối chiếu cấu trúc và mọi token số sau khi sửa.
- [ ] Giữ nguyên trang bìa, thứ tự mục, bảng, biểu đồ, số liệu, cảnh báo và giới hạn.
- [ ] Viết lại các đoạn văn theo mẫu câu trực tiếp: “Nhóm đã…”, “Kết quả cho thấy…”, “Từ kết quả này…”.
- [ ] Thay từ tiếng Anh không cần thiết bằng tiếng Việt; giữ nguyên tên metric, dataset, model và các thuật ngữ cần đối chiếu.
- [ ] Xóa cách viết bóng bẩy hoặc máy móc như “nút thắt”, “tín hiệu tích cực nhất”, “bài toán thật”, “làm tròn nhiệm vụ”.

### Task 2: Xóa header nhưng giữ số trang

**Files:**
- Modify: `output/pdf/weekly_thesis_2026-10-05/weekly_thesis_report.tex:51-56`

- [ ] Xóa nội dung `\lhead`/`\rhead` và đặt `\headrulewidth` thành `0pt`.
- [ ] Giữ `\cfoot{\small\sffamily\thepage}` và trang bìa `\thispagestyle{empty}`.

### Task 3: Biên dịch và kiểm tra

- [ ] Chạy Tectonic; yêu cầu exit code 0, 6 trang A4, không `Overfull`, `LaTeX Error`, `Emergency stop` hoặc `Fatal error`.
- [ ] Xác nhận source không còn `\lhead`, `\rhead`, và `\headrulewidth` bằng `0pt`; không kiểm tra toàn cục chữ `TRACE-CAG` vì tên này vẫn phải xuất hiện trong nội dung.
- [ ] So sánh trước/sau: đúng ba `\section`; danh sách `\section`/`\subsection`, số lượng và thứ tự bảng, hình, `warningbox`, `summarybox`, cùng toàn bộ token số phải khớp hoàn toàn.
- [ ] Đọc diff các khối cảnh báo/giới hạn/điều kiện diễn giải để xác nhận chỉ đổi câu chữ, không đổi ý nghĩa.
- [ ] Render đủ 6 trang sang PNG và kiểm tra trực quan: vị trí header và đường kẻ đầu trang đã trống, `TRACE-CAG` trong nội dung vẫn còn, có số trang, không cắt/chồng chữ, bảng và biểu đồ vẫn rõ.
