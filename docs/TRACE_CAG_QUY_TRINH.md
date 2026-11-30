# Quy trình TRACE-CAG — giải thích cho người đọc ngoài nhóm

*Cập nhật 2026-11-30. Chi tiết kỹ thuật, số đo và nguồn: `TRACE_CAG.md`. So sánh với CAG gốc: `CAG_vs_TRACE_CAG.md`.*

## 1. TRACE-CAG giải quyết việc gì

LexiLingo có một trợ giảng AI tên Lexi. Mỗi lần người học hỏi hoặc viết một câu, hệ thống phải làm ba việc cùng lúc:

1. **Trả lời đúng**, có căn cứ trong kho tri thức. Kho này lớn hơn những gì mô hình đọc được trong một lần.
2. **Trả lời đúng người, đúng lúc.** Không đưa lại một câu trả lời cũ khi trình độ hay điểm yếu của người học đã đổi. Và trạng thái của người học phải thực sự ảnh hưởng tới điều họ nhận được.
3. **Không tốn công vô ích.** Thứ gì đã tính rồi, và vẫn còn đúng, thì dùng lại.

TRACE-CAG (*Traceable Cache-Augmented Generation*) là cách hệ thống làm việc thứ 2 và thứ 3 một cách **kiểm chứng được**. Mỗi thứ được dùng lại đều mang một "chứng chỉ" (κ) ghi rõ nó hợp lệ trong điều kiện nào và phụ thuộc vào dữ liệu nào. Khi một dữ liệu thay đổi, hệ thống loại đúng những thứ phụ thuộc vào nó, không loại hết.

![Tổng quan TRACE-CAG](figures/audit_2026-11-23/audit_6_tracecag_overview.png)

## 2. Hai giai đoạn

### Giai đoạn offline: chuẩn bị tri thức (làm một lần)

Tài liệu nguồn (giáo trình, ngữ pháp, từ điển mở) được làm sạch, chia đoạn và gắn nhãn CEFR. Từ đó dựng:

- **Đồ thị tri thức (Kuzu):** khoảng 18 nghìn khái niệm (điểm ngữ pháp, từ vựng, lỗi thường gặp) và 55 nghìn quan hệ (tiên quyết, liên quan, …).
- **Chỉ mục để tìm nhanh:**
  - chỉ mục đồ thị (tìm khái niệm hạt giống rồi đi theo cạnh);
  - chỉ mục từ khoá;
  - chỉ mục vector (MiniLM 384 chiều).

### Giai đoạn online: một lượt chat đi qua những gì

| Bước | Việc | Ghi chú |
|---|---|---|
| 1. Nhận câu | Câu của người học, cùng hồ sơ: trình độ, mục tiêu, lịch sử vài lượt gần nhất, "epoch" trạng thái | Hồ sơ đọc từ Redis và backend, có ngân sách thời gian |
| 2. Tạo khoá | `HMAC(người dùng) + câu + trình độ + dấu vân tay 4 lượt gần nhất` | Câu "cái đó thì sao?" ở hai hội thoại khác nhau sẽ ra hai khoá khác nhau |
| 3. **Cổng RAPID** | Có câu trả lời nào đã lưu mà còn dùng được không? | Xem mục 3 |
| 4a. Dùng lại (A, B) | Trả câu đã lưu, có thể vá phần diễn đạt | **0 lời gọi LLM** |
| 4b. Dựng lại (C) | Chẩn đoán lỗi ∥ mở rộng khái niệm trên đồ thị → tìm bằng chứng (đồ thị + vector, web khi thiếu) → xếp hạng theo độ liên quan **và theo năng lực người học** → LLM sinh câu trả lời | Đây là nguồn của độ chính xác |
| 5. Ghi lại | Câu trả lời tốt (qua cổng chất lượng) được lưu cùng chứng chỉ κ | Câu trả lời dùng web chưa xác minh, hoặc dùng "trí nhớ riêng" của người học, không được lưu |
| 6. Cập nhật người học | Lỗi đã chẩn đoán trở thành "quan sát" về một khái niệm, gửi sang backend | Xem mục 4 |

## 3. Cổng RAPID quyết định dùng lại hay dựng lại

![Cổng chứng nhận](figures/audit_2026-11-23/audit_7_tracecag_core.png)

Cổng thử lần lượt:

- **L0, khớp chính xác:** cùng khoá thì trả câu đã lưu.
- **L1, gần khớp:** tìm câu đã lưu về cùng khái niệm, rồi cho qua hai lớp:
  - **PCC**, một cổng "có/không": lệch bất kỳ điều kiện bắt buộc nào (trình độ, ý định, hồ sơ, phiên bản đồ thị/chính sách, ngữ cảnh hội thoại) là loại ngay;
  - **SCAR-L1**, điểm rủi ro ρ từ 0 đến 1. ρ thấp thì dùng lại; ρ vừa thì vá; ρ cao thì dựng lại.
- **L2, dựng lại:** mọi trường hợp còn lại.

Trước khi phục vụ, hệ thống **kiểm lại chứng chỉ**: mọi phụ thuộc phải còn đúng phiên bản. Khi hồ sơ người học, đồ thị tri thức hay chính sách sinh câu trả lời thay đổi, **chỉ mục phụ thuộc ngược** loại đúng các câu trả lời trỏ vào thứ đã đổi.

### Điều đo được trên production (2026-11-30)

| Tầng | Trạng thái | Thực tế |
|---|---|---|
| L0 | Bật | Người dùng thật chỉ hỏi lại đúng câu cũ khoảng **2%** số lần (1/53), nên L0 hiếm khi trúng |
| L1 | Chỉ đo ngầm (shadow) | Về logic, L1 "dùng lại" không thể trúng ở production. L1 "vá" thì có thể, nhưng gần như không có ứng viên |
| L2 | Luôn chạy khi không trúng | Đây là đường thường gặp |

**Kết luận:** lưu câu trả lời chat **không mang lại tiết kiệm** với người dùng thật. Giá trị còn lại của cổng là **an toàn**: không bao giờ đưa nhầm câu trả lời của ngữ cảnh khác hay của trạng thái cũ. Hướng đi tiếp theo là dùng lại ở mức hạt lặp nhiều hơn, như khái niệm hoặc bài tập. Mức hạt chỉ được chọn khi số đo cho thấy nó lặp đủ nhiều (ngưỡng đặt trước là 20%; giải thích bài tập hiện mới khoảng 17% trên mẫu nhỏ).

## 4. Vòng dữ liệu người học: cá nhân hoá hoạt động thế nào

```
Chat ─ chẩn đoán lỗi ─┐
Bài học ─ trả lời ────┤──► quan sát (khái niệm, đúng/sai, độ tin cậy)
Ôn từ vựng, game ─────┘                 │
                                        ▼
                 backend: một namespace khái niệm duy nhất
                 → trạng thái người học (mức nắm vững + lịch ôn FSRS)
                                        │
           ┌────────────────────────────┴────────────────────────────┐
           ▼                                                         ▼
 Chat lượt sau: ưu tiên bằng chứng về                 Gợi ý bài học: ưu tiên bài chứa
 khái niệm người này còn yếu / sắp quên               khái niệm yếu hoặc đến hạn ôn
```

- **Mức nắm vững** tăng hoặc giảm theo từng quan sát. Câu trắc nghiệm (dễ đoán mò) có trọng số thấp hơn câu tự gõ.
- **Lịch ôn** theo FSRS: khái niệm nào sắp bị quên thì được ưu tiên.
- **Chỉ những gì chấm được mới thành bằng chứng.** Câu viết tự do, hoặc khái niệm chỉ do đoán, không được ghi.

**Trạng thái (2026-11-30):** cá nhân hoá đã bật nhưng tới hôm nay chưa có tác dụng, vì các lỗi nối dưới đây. Tất cả đã được sửa trong ngày và đã kiểm trên production: một lượt chat có lỗi giờ ghi được khái niệm ngữ pháp, và lượt sau đọc lại được mức nắm vững của khái niệm đó.

1. Chat và bài học gọi cùng một khái niệm bằng hai tên khác nhau, như `concept:grammar.past_simple` và `grammar:past_simple`, nên dữ liệu không bao giờ gặp nhau. **Đã sửa (PR #907):** backend quy mọi tên về một dạng.
2. Khâu gửi quan sát của chat Lexi bỏ mất các khái niệm đã chẩn đoán, do đọc sai tên trường. **Đã sửa (PR #908).**
3. Chẩn đoán lỗi trong chat chưa ánh xạ được sang khái niệm trong đồ thị. Chế độ ánh xạ `closed` đã qua cổng đánh giá đặt trước (recall 0,33, precision 0,65, chất lượng sửa lỗi không giảm). **Đã bật trên production ngày 2026-11-30.**

## 5. Cái gì được đo, đo ở đâu

| Câu hỏi | Đo ở | Kết quả hiện có |
|---|---|---|
| Đường dựng lại trả lời đúng tới đâu? | Benchmark MuSiQue, 1.000 câu, n=500 | F1 0,522; hơn RAG chuẩn cùng chính sách +0,133; ngang HippoRAG 2 và LC-50 về F1 với khoảng ⅓ token |
| Cổng có ngăn dùng lại sai không? | 123 tình huống trạng thái thay đổi, có nhãn | Tỉ lệ nhận sai từ 56/62 xuống 0/62 khi có chứng chỉ |
| Người dùng thật có lặp lại không? | Production, chỉ đọc, loại tài khoản test | Câu hỏi ≈2%; cặp (bài tập, đáp án sai) ≈17% |
| Cá nhân hoá có đổi điều người học nhận không? | Production | Vòng dữ liệu đã chạy đầu-cuối (kiểm ngày 2026-11-30). Mức thay đổi thứ hạng và hiệu quả học tập chưa đo |

**Lưu ý khi đọc số:** đường benchmark dùng bộ tìm kiếm mạnh hơn đường chat (thêm BM25, cross-encoder, IRCoT). Vì vậy F1 0,522 là của đường benchmark, không phải chất lượng chat.

## 6. Thuật ngữ

| Từ | Nghĩa |
|---|---|
| Artifact | Một sản phẩm đã tính, có thể dùng lại: câu trả lời, gói bằng chứng, lời giải thích |
| Chứng chỉ κ | Bản ghi đi kèm artifact: hợp lệ với trạng thái nào, phụ thuộc vào gì (kèm phiên bản), phần nào được vá, hash nội dung và nguồn |
| PCC | *Profile Cache Compatibility*: cổng có/không trên các điều kiện bắt buộc |
| SCAR-L1 | Điểm rủi ro dùng lại ρ cho các câu gần khớp |
| Epoch | Bộ đếm tăng mỗi khi trạng thái người học thay đổi |
| Drift | Trạng thái người học hoặc bằng chứng đã đổi kể từ khi artifact được tạo |
| Shadow | Tính quyết định và đo, nhưng không dùng để trả lời thật |
