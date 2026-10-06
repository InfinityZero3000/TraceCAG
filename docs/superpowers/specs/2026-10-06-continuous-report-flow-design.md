# Thiết kế dàn nội dung báo cáo liên tục

## Mục tiêu

Bỏ các ngắt trang thủ công giữa các mục nội dung trong `output/pdf/weekly_thesis_2026-10-05/weekly_thesis_report.tex` để báo cáo chạy liên tục và giảm khoảng trắng.

## Thay đổi

- Giữ `\clearpage` ngay sau trang bìa để bìa vẫn đứng riêng.
- Xóa bốn `\clearpage` còn lại trước các trang nội dung cũ 3, 4, 5 và 6.
- Xóa các chú thích `% PAGE 2` đến `% PAGE 6` vì số trang không còn cố định.
- Giữ nguyên toàn bộ tiêu đề, đoạn văn, bảng, biểu đồ, số liệu, cảnh báo và số trang chân trang.
- Không ép mục lớn hoặc mục con bắt đầu ở trang mới; LaTeX tự dàn trang.

## Nghiệm thu

- Chỉ còn một `\clearpage` sau trang bìa.
- Nội dung và mọi token số không đổi.
- PDF A4 biên dịch thành công, không có lỗi hoặc nội dung bị cắt/chồng.
- Trang bìa vẫn là trang 1 riêng; phần nội dung bắt đầu ở trang 2 và chạy liên tục.
