# Thiết kế báo cáo weekly khóa luận - 2026-10-05

## Mục tiêu

Tạo báo cáo LaTeX/PDF tiếng Việt dài 8-10 trang để trình bày với giảng viên về các thay đổi, thí nghiệm và nghiên cứu tối ưu pipeline TRACE-CAG gần đây. Báo cáo cần giải thích kỹ nhưng dễ đọc, hạn chế thuật ngữ, không có phụ lục và không phóng đại kết quả.

## Cách kể chuyện

Báo cáo dùng cấu trúc nhật ký thí nghiệm theo thời gian. Mỗi thí nghiệm trả lời bốn câu hỏi: vấn đề quan sát được là gì, giả thuyết nào được đặt ra, đã thay đổi hoặc đo như thế nào, và kết luận nào có thể rút ra. Các thử nghiệm thất bại vẫn được giữ lại khi chúng giúp loại trừ một hướng nghiên cứu.

Mạch chính dự kiến:

1. Bối cảnh và mục tiêu của tuần.
2. Kiểm tra lại benchmark và phát hiện evidence budget làm mất khả năng phân biệt giữa các mode.
3. Sửa các lỗi đo lường, chống rò rỉ dữ liệu và bổ sung kiểm thử.
4. Tinh chỉnh ranker: tăng graph weight và giảm evidence budget.
5. Phân tích trần F1 và bản đồ lỗi reader/retrieval.
6. Thử prompt siết answer span, reader 120B, voting/verifier và các hướng không hiệu quả.
7. Phân rã pipeline để tìm nút thắt thật sự, kèm so sánh trước-sau và với baseline.
8. Kết luận trung thực, hạn chế hiện tại và kế hoạch tuần kế tiếp.

## Nội dung kỹ thuật

Báo cáo mô tả pipeline ở mức vừa đủ: dữ liệu/candidate pool -> xếp hạng và bridge graph -> chọn bằng chứng -> reader -> câu trả lời; đồng thời giải thích L0/L1/L2, PCC và SCAR ở phần nền. Thuật toán được trình bày bằng giả mã ngắn và công thức có chú giải tiếng Việt.

Quét toàn bộ `docs` để lập danh mục nguồn; sử dụng mọi tài liệu liên quan, đồng thời ưu tiên tài liệu ngày 2026-09-30 đến 2026-10-05 khi có số liệu trùng hoặc cập nhật hơn. Mỗi số liệu và kết luận phải truy vết được đến tệp nguồn cụ thể. Nếu các nguồn mâu thuẫn, dùng kết quả mới nhất có điều kiện đo rõ ràng và nêu bất nhất trong báo cáo.

Mọi số liệu phải gắn với dataset, split, cỡ mẫu và điều kiện đo. `answer_in_context` và `all_support` được ghi là chỉ số retrieval hoặc trần F1, không gọi nhầm là F1. Các kết quả có khoảng tin cậy chứa 0 được ghi là xu hướng sơ bộ, không tuyên bố vượt baseline. Mọi so sánh trước-sau hoặc với baseline phải dùng cùng dataset, split, cỡ mẫu và giao thức đánh giá; nếu không tương đương, chỉ ghi là tham khảo và không kết luận cải thiện.

## Hình ảnh và bảng

- Một sơ đồ pipeline tổng quát, ưu tiên tái sử dụng hình có sẵn trong `docs` nếu rõ và đúng.
- Biểu đồ ảnh hưởng của graph weight hoặc evidence budget đến chất lượng retrieval.
- Biểu đồ so sánh F1/EM giữa cấu hình trước và sau tối ưu.
- Biểu đồ phân rã nguồn lỗi: thiếu bằng chứng, reader sai, sai định dạng câu trả lời.
- Một timeline ngắn của các thí nghiệm trong tuần.
- Các bảng tóm tắt chỉ dùng khi cần đọc con số chính xác.

Biểu đồ được dựng trực tiếp từ số liệu đã ghi trong tài liệu, không nội suy thành kết quả mới. Màu sắc nhất quán, thân thiện khi in, nhãn tiếng Việt và có chú thích đủ để đọc độc lập.

Chỉ tạo từng biểu đồ khi tài liệu có đủ số liệu gốc tương ứng; nếu thiếu, thay bằng bảng hoặc mô tả định tính có ghi rõ giới hạn, không suy diễn số liệu.

## Hình thức

Khổ A4, 8-10 trang tính trên toàn bộ PDF, không có phụ lục; trang tiêu đề và mục lục đều nằm trong giới hạn này. Báo cáo dùng phong cách học thuật nhẹ, có số trang, mục lục ngắn, header/footer gọn. Văn phong liên tục, ưu tiên đoạn văn và bảng thay vì danh sách dài. Trang đầu có tiêu đề, tuần báo cáo, đề tài và các trường thông tin người thực hiện/giảng viên để trống nếu kho mã nguồn không cung cấp.

Đầu ra nằm trong `output/pdf/weekly_thesis_2026-10-05/`, gồm tối thiểu tệp `.tex`, tài nguyên hình/biểu đồ và PDF đã biên dịch.

## Kiểm chứng

- Biên dịch bằng XeLaTeX để hỗ trợ tiếng Việt.
- Kiểm tra log không có lỗi nghiêm trọng hoặc tham chiếu hỏng.
- Trích xuất văn bản để xác nhận PDF có đủ nội dung và số trang phù hợp.
- Render toàn bộ trang thành PNG và kiểm tra trực quan: không tràn lề, không chồng chữ, bảng/biểu đồ rõ, không có trang trắng ngoài ý muốn.
- Kiểm tra toàn bộ tham chiếu nguồn và đối chiếu từng số liệu trong PDF với tài liệu gốc.
- Ghi lại lệnh biên dịch và tạo biểu đồ đủ để tái tạo PDF.
- Giữ nguyên mọi thay đổi đang tồn tại của người dùng; chỉ thêm thư mục đầu ra riêng cho báo cáo.
