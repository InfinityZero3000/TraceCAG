# Thiết kế rút gọn báo cáo tuần theo kết quả

## Mục tiêu

Rút báo cáo nguồn `output/pdf/weekly_thesis_2026-10-05/weekly_thesis_report.tex` về các kết quả đã làm được trong tuần, dễ trình bày với giảng viên và tránh lặp lại nội dung. Giữ nguyên trang 1 của PDF hiện tại làm trang bìa chuẩn và đối chiếu bằng ảnh render trước/sau.

## Cấu trúc mới

1. **Bối cảnh bài toán và cách đánh giá**
   - Giải thích ngắn bài toán cần giải quyết, ý nghĩa của F1/EM và chất lượng bằng chứng.
   - Không trình bày lại toàn bộ kiến trúc pipeline hoặc các tầng L0/L1/L2.
2. **Các thay đổi và kết quả thử nghiệm**
   - Gom audit benchmark, tinh chỉnh ranker/evidence budget, phân tích trần F1, thử nghiệm reader, phân rã câu hỏi và thiết kế benchmark corpus.
   - Ưu tiên bảng số liệu, biểu đồ, so sánh trước/sau và kết luận rút ra từ từng thử nghiệm.
   - Gộp các nhận xét trùng nhau và bỏ diễn giải thuật toán không trực tiếp giúp hiểu kết quả.
3. **Kết luận và giới hạn**
   - Tóm tắt các phát hiện chính và các giới hạn cần báo cáo trung thực.

## Nội dung loại bỏ

- Toàn bộ mục “Pipeline TRACE-CAG và thuật toán cốt lõi” cùng sơ đồ pipeline.
- “Kế hoạch tuần tới”.
- “Tài liệu nội bộ đã sử dụng”.
- Các đoạn lặp lại cùng một nhận xét, chi tiết triển khai và giải thích kỹ thuật không liên quan trực tiếp đến kết quả.

## Kết quả bắt buộc giữ

- Audit benchmark: nguyên nhân budget 9–10 trên pool 10, rò rỉ 53/53 gold answer, các nhóm lỗi metric và kết quả kiểm thử 23/23, 80/80.
- Tinh chỉnh ranker: biểu đồ `budget_sweep.pdf`, bảng TEST của ba dataset, cấu hình \(\lambda_g=3.0\), budget 5 và giới hạn khoảng tin cậy F1 còn chứa 0.
- Phân tích trần F1: bảng phân rã 92 câu, biểu đồ `error_map.pdf` và kết luận reader là nút thắt lớn.
- Thử nghiệm reader: biểu đồ `f1_progress.pdf`, bảng các can thiệp, kết quả tốt nhất F1 0.7530/EM 0.6580 và các kết quả âm giúp loại hướng không hiệu quả.
- Phân rã câu hỏi: kết quả ghép cặp EM 0.286 lên 0.604, F1 0.390 lên 0.711; hop cache giảm 15.7% số dẫn xuất; giữ cảnh báo không so trực tiếp khác harness.
- Benchmark corpus thật: 6,287 passage, gold recall 1.000 xuống 0.602, all-support 1.000 xuống 0.250 và trạng thái kiểm thử 433 pass/1 fail.
- Kết luận cuối cùng và các giới hạn cần báo cáo trung thực.

## Tiêu chí hoàn thành

- Báo cáo còn ba mục nội dung lớn, đánh số lại liên tục.
- Phần mở đầu vẫn giúp người đọc hiểu bài toán và ý nghĩa các chỉ số.
- Toàn bộ nội dung trong danh sách “Kết quả bắt buộc giữ” được giữ, không tạo thêm kết quả mới.
- PDF không lỗi bố cục; trang bìa không đổi; văn phong dễ đọc và ít thuật ngữ.
- Khoảng 5–6 trang A4, bao gồm trang bìa, là mục tiêu mềm; nếu xung đột thì ưu tiên giữ đủ các kết quả bắt buộc.
