# CAG gốc và TRACE-CAG: giống gì, khác gì

Đối chiếu ngày 2026-11-30 giữa hai nguồn:

- **CAG gốc:** B. J. Chan, C.-T. Chen, J.-H. Cheng, H.-H. Huang, *"Don't Do RAG: When Cache-Augmented Generation is All You Need for Knowledge Tasks"*, Companion Proceedings of the ACM Web Conference 2025 (WWW Companion '25), Sydney, short paper. arXiv [2412.15605](https://arxiv.org/abs/2412.15605) (v1 20/12/2024, v2 23/02/2025), DOI [10.1145/3701716.3715490](https://doi.org/10.1145/3701716.3715490). Code: <https://github.com/hhhuang/CAG>. Đã đọc toàn văn bản HTML v2; chưa đọc repo code.
- **TRACE-CAG:** `pdf/Trace-CAG.pdf` (*TRACE-CAG: Traceable Cache-Augmented Generation with State-Certified Reuse under State Drift*, 11/2026), các mục 1, 2.1–2.4, 3, 8.5, 10.

Câu chốt (khớp `TRACE_CAG.md` §1.2 và `TRACE-CAG.tex` §2.2): **TRACE-CAG không phát triển từ cơ chế của CAG và cũng không phải bản mở rộng của nó.** Hai bên chung tiền đề (tái dùng là mặc định), mục tiêu (không tính lại điều đã tính) và một phần tên gọi. Cơ chế thì khác hẳn.

---

## 1. Kiến trúc CAG gốc (theo bài báo)

CAG có ba pha:

| Pha | Bài báo mô tả | Ký hiệu |
|---|---|---|
| 1. Nạp trước tri thức (offline) | Tập tài liệu D = {d₁, d₂, …} được định dạng cho vừa cửa sổ ngữ cảnh mở rộng. LLM M (tham số θ) xử lý D một lần và lưu trạng thái suy luận (KV cache) ra đĩa hoặc bộ nhớ. Chi phí xử lý D chỉ trả **một lần**, dù sau đó có bao nhiêu câu hỏi. | `C_KV = KV-Encode(D)` (Eq. 1) |
| 2. Suy luận | Nạp KV cache cùng câu hỏi q rồi sinh câu trả lời. **Không có bước truy hồi** lúc hỏi. | `r = M(D ⊕ q) = M(q │ C_KV)` (Eq. 2) |
| 3. Đặt lại cache | KV cache chỉ nối thêm (append-only) các token câu hỏi t₁…t_k. Đặt lại là cắt bỏ phần token nối thêm đó, nên không phải nạp lại D từ đĩa. | cắt bỏ t₁…t_k |

**Giả định và giới hạn do chính bài báo nêu:**

- Tri thức phải **vừa cửa sổ ngữ cảnh**. Phần Limitations nói cách này "impractical for significantly larger datasets". Ví dụ ứng dụng là kho tri thức nội bộ nhỏ, FAQ, tổng đài.
- Bài báo **không bàn** việc cập nhật cache khi tài liệu thay đổi. Cụm "tri thức tĩnh" là cách các bài khác (kể cả TRACE-CAG) diễn giải phạm vi của CAG, không phải câu chữ của bài báo.
- Ngữ cảnh dài có thể làm chất lượng giảm: khoảng cách giữa CAG và RAG "narrows slightly" khi dữ liệu lớn dần.
- Hướng tương lai: lai với truy hồi, tức nạp trước một ngữ cảnh nền và chỉ truy hồi cho các trường hợp biên.

**Thí nghiệm của bài báo:**

- **Mô hình:** Llama 3.1 8B (ngữ cảnh tối đa 128k), chạy trên 8 GPU V100 32G.
- **Dữ liệu:** SQuAD 1.0 với 21k / 32k / 50k token, và HotpotQA với 21k / 43k / 85k token.
- **Đối chứng:** RAG thưa (BM25) và RAG dày, top-k = 1, 3, 5, 10. Thước đo là BERTScore.
- **Độ chính xác:** CAG có BERTScore cao nhất ở 5/6 cấu hình. Ngoại lệ là HotpotQA-Large, nơi BM25 top-5 đạt 0,7535 so với 0,7407 của CAG.
- **Tốc độ (Bảng 3, HotpotQA):** CAG nhanh hơn nhiều so với nhồi toàn bộ tài liệu vào ngữ cảnh mỗi lần hỏi (in-context learning): 2,26 s so với 92,08 s ở cỡ Large.
- **So với RAG thưa:** CAG **chậm hơn BM25 top-3** ở cả ba cỡ (ví dụ 2,26 s so với 0,67 s ở Large).
- **So với RAG dày top-3:** CAG chỉ nhanh hơn ở cỡ Small.

Vì vậy câu "comparable or superior response times" của bài báo chỉ đúng một phần nếu đọc theo bảng số của chính nó.

---

## 2. Kiến trúc TRACE-CAG (theo `Trace-CAG.pdf`)

TRACE-CAG là **bộ điều khiển ở tầng ứng dụng**, đặt trên một đường RAG. Luồng xử lý (Algorithm 1):

1. **Cổng TRACE Gate** xử lý câu hỏi q cùng trạng thái P, thử lần lượt:
   - **L0:** khớp chính xác. Khoá là MD5 của câu hỏi đã chuẩn hoá và level.
   - **L1:** tìm ứng viên gần trùng trong bucket khái niệm cục bộ của đồ thị. Ứng viên phải qua hai bước:
     - **PCC:** cổng cứng kiểu Boolean. Lệch hoặc thiếu bất kỳ chiều trạng thái bắt buộc nào thì đi nhánh full.
     - **SCAR-L1:** điểm rủi ro ρ ∈ [0, 1], so với hai ngưỡng τ_reuse và τ_patch.
2. Cổng trả ra một trong ba quyết định:
   - **reuse:** trả câu trả lời đã lưu, kèm vết quyết định.
   - **patch:** vá các slot được phép. Bản vá chỉ được nhận khi hash nội dung sự kiện và hash nguồn vẫn khớp chứng chỉ (hậu điều kiện).
   - **full:** đi đường dựng lại L2.
3. **Đường dựng lại L2:** truy hồi lai (BM25 + dense, ghép bằng RRF, xếp lại bằng cross-encoder, cửa sổ 5 đoạn), thêm **một bước cầu nối IRCoT** trên toàn kho, rồi reader sinh câu trả lời.
4. Nếu câu trả lời qua **cổng chất lượng**, nó được ghi vào cache cùng **chứng chỉ κ** và các cạnh của **chỉ mục phụ thuộc ngược**.

Chứng chỉ κ(m) của mỗi mục cache ghi bốn thứ:

1. các chiều trạng thái mà mục đó hợp lệ;
2. tập phụ thuộc K(m) = {(khoá, phiên bản)};
3. các slot được phép vá;
4. hash phần nội dung sự kiện và hash nguồn.

Có chứng chỉ thì luôn trả lời được ba câu hỏi: vì sao câu này được phục vụ, nó phụ thuộc vào gì, và khi một phụ thuộc đổi thì phải loại những mục nào. Đó là nghĩa của chữ "Traceable".

---

## 3. So sánh từng mặt

| Mặt | CAG gốc | TRACE-CAG |
|---|---|---|
| Kho tri thức | Nhỏ, phải vừa cửa sổ ngữ cảnh (thí nghiệm ≤ 85k token) | Cỡ nào cũng được: kho MuSiQue ≈ 1,2M token (11.655 đoạn), chỉ truy hồi khi cần dựng lại |
| Nạp trước | Nạp cả nguồn một lần vào ngữ cảnh | Không nạp trước gì |
| Truy hồi lúc hỏi | Không có | Có, cho mọi yêu cầu không được chứng nhận tái dùng. Câu hỏi lần đầu luôn truy hồi |
| Cái được cache | Trạng thái mô hình (KV cache) của tri thức đã nạp | Câu trả lời đã sinh và gói bằng chứng, ở tầng ứng dụng, không có KV |
| Yêu cầu hạ tầng | Kiểm soát được trạng thái mô hình: mô hình tự host hoặc API mở KV cache | API chat nào cũng chạy được. Prompt caching của nhà cung cấp là phần bổ sung, và không bật trong các run |
| Khi tri thức hoặc trạng thái đổi | Bài báo không bàn. Cách duy nhất là tính lại cache | Kiểm chứng chỉ, chỉ loại các mục phụ thuộc vào thứ đã đổi (chỉ mục ngược), rồi vá hoặc dựng lại |
| Vì sao tin một lần trúng | Ngữ cảnh chứa toàn bộ tri thức | Cổng PCC, điểm rủi ro SCAR-L1, kiểm lại ảnh chụp phụ thuộc ngay trước khi phục vụ |
| Trạng thái người dùng | Không có khái niệm này | Là chiều bắt buộc trong chứng chỉ: level, ý định, epoch hồ sơ, phiên bản chính sách/KG |
| Nguồn độ chính xác | Ngữ cảnh đã nạp sẵn | Đường dựng lại (truy hồi lai, cross-encoder, cầu nối IRCoT, chính sách đọc). Không phụ thuộc cache |
| Nguồn tiết kiệm | Không truy hồi, không mã hoá lại tài liệu lúc hỏi | Bỏ qua cả pipeline khi trúng có chứng nhận. Câu hỏi lần đầu **không** tiết kiệm gì |
| Khả năng kiểm toán | Không có | Mỗi quyết định reuse / patch / full để lại vết |

---

## 4. Giống nhau ở đâu

Chỉ giống ở mức ý định, không ở mức cơ chế:

1. **Tiền đề:** tái dùng là mặc định. Việc đã làm thì không làm lại, chừng nào còn chứng minh được nó vẫn đúng.
2. **Mục tiêu:** giảm chi phí và độ trễ cho các yêu cầu trên cùng một khối tri thức.
3. **Câu hỏi chung:** cả hai đều phải trả lời "khi nào kết quả đã lưu hết hiệu lực". CAG để việc đó cho bước tính lại cache. TRACE-CAG trả lời bằng chứng chỉ.

Chữ "Cache-Augmented" trong tên TRACE-CAG chỉ **cái được cache** (câu trả lời và gói bằng chứng ở tầng ứng dụng), không chỉ **cách CAG cache** (KV của ngữ cảnh nạp trước).

---

## 5. Hệ quả cho việc đánh giá

- **CAG thật không chạy được trên kho này.** Cần nạp ≈ 1,2M token vào một ngữ cảnh, và cần API mở KV cache. Groq không mở KV cache, và gói `on_demand` từ chối mọi yêu cầu trên 7.000 token đầu vào (HTTP 413, đo 2026-10-19). Vì vậy bài so với CAG **về mặt khái niệm** (Bảng 1 của bài).
- **Họ hàng gần nhất chạy được là LC-50.** LC-50 đọc 50 đoạn đã truy hồi trong một ngữ cảnh (≈3,8k token), đúng kiểu "lai với truy hồi" mà bài CAG để làm việc tương lai. Đây **không phải** CAG nạp KV. Gọi đúng tên là "CAG kiểu ngữ cảnh dài, lai truy hồi".
- **Hai phần đo tách nhau:**
  - **Độ chính xác** (F1/EM) là của đường dựng lại, mọi run đều tắt cache.
  - **Tiết kiệm** là của bộ điều khiển, đo trên yêu cầu lặp lại, diễn đạt lại và bị drift.
- **Số chính (n = 500, reader `qwen/qwen3.8-27b`), lấy từ bài:**
  - **So với LC-50 (S):** TRACE-CAG ngang về F1 (+0,029, cận dưới một phía −0,003), hơn về EM (+0,044 [+0,002; +0,087]), với khoảng một phần ba token (2.006 so với 6.118 token/câu).
  - **Drift:** chứng chỉ giảm số lần tái dùng sai từ 56/62 xuống 0/62, mà vẫn phục vụ được 59/60 biến thể an toàn.
- **Chỉ được nói "hơn CAG" theo hai nghĩa:**
  1. tái dùng an toàn khi trạng thái hoặc bằng chứng đổi, mà vẫn tiết kiệm;
  2. chạy được khi kho lớn hơn ngữ cảnh.

  Không nói "hơn CAG ở mọi mặt". Không viết "phát triển từ CAG" hay "CAG tiền nhiệm".

---

## 6. Ghi chú khi đối chiếu bài báo

- Trích dẫn [2] trong `TRACE-CAG.tex` đúng tác giả và tên bài, nhưng mới ghi `arXiv:2412.15605, 2024`. Bài đã được nhận ở **WWW Companion '25** (DOI 10.1145/3701716.3715490), nên có thể bổ sung venue và DOI.
- Bảng 1 của TRACE-CAG ghi phạm vi CAG là "small, static". Phần "small" là đúng câu chữ của bài báo (Limitations). Phần "static" là diễn giải hợp lý (bài báo chỉ cho cách tính lại cache, không có cơ chế cập nhật), nhưng nên giữ chữ "paraphrases" như chú thích của bảng đang làm.
- Bài CAG đo bằng BERTScore trên SQuAD/HotpotQA, với kho ≤ 85k token và Llama 3.1 8B. Các số đó **không đặt cạnh** F1/EM của TRACE-CAG trên MuSiQue.

---

## 7. Cập nhật 2026-11-30: điều này có nghĩa gì cho hướng nghiên cứu

Đo nền trên production (`TRACE_CAG.md` §1.3) cho thấy:
- người dùng thật gần như không hỏi lại cùng một câu (≈2%);
- L1 trên câu hỏi không thể trúng ở production.

Vì vậy phần tiết kiệm mà cache câu trả lời mang lại chỉ đúng trên tải lặp của benchmark. Điểm khác CAG còn giữ được giá trị là **tái dùng có chứng nhận dưới drift**. Bài toán vì thế được phát biểu lại thành tái dùng có chứng nhận **các artifact học tập** (khái niệm, giải thích bài tập), với mức hạt chọn bằng dữ liệu lặp thật (RQ1 trong `TRACE_CAG.md`).

So với CAG, câu chốt không đổi: TRACE-CAG xử lý "khi nào kết quả đã lưu hết hiệu lực", còn "kho phải vừa ngữ cảnh" thì nó né bằng truy hồi.
