# Tổng kết benchmark TRACE-CAG — số đo, vấn đề, việc còn lại, phạm vi

Ngày 2026-10-18. Tài liệu kỹ thuật đầy đủ nằm ở `docs/TRACE_CAG.md`; file này là bản đọc nhanh, giải thích dễ hiểu, và đặt câu hỏi
quan trọng nhất: **đề tài này có đang quá rộng không?** (mục 5).

---

## 1. Đề tài đang làm cái gì (nói đơn giản)

TRACE-CAG (**Traceable Cache-Augmented Generation**) là tầng AI trả lời câu hỏi của người học trong LexiLingo: một bộ điều khiển tái dùng câu trả lời mà mỗi lần tái dùng đều truy vết được đến dữ kiện nó dựa vào, đặt trên một đường RAG.
**Nó không phát triển từ cơ chế của CAG** (không nạp trước, không cache KV); chỉ chung tiền đề "tái dùng là mặc định" và tên gọi (định nghĩa đầy đủ, chung gì khác gì: `docs/TRACE_CAG.md` §1.2). Nó làm **hai việc khác nhau**:

| | Việc | Ý tưởng | Đo bằng gì |
|---|---|---|---|
| **A. Cache an toàn** | Tái dùng câu trả lời đã sinh, nhưng *chỉ khi chứng minh được là an toàn* (người học đổi trình độ, giáo trình đổi thì câu cũ phải bị bỏ) | Đây là phần "cache-augmented" của tên (cache câu trả lời ở tầng ứng dụng) và là **đóng góp chính** theo tài liệu thiết kế | Tỉ lệ phục vụ sai khi trạng thái đổi (unsafe acceptance), độ chính xác định tuyến reuse/patch/full |
| **B. Hỏi đáp nhiều bước** | Trả lời câu hỏi phải ghép 2–4 sự kiện (ví dụ "Ai là vợ của người đạo diễn phim X?") bằng cách tìm đoạn văn rồi để LLM đọc | Truy hồi lai + hỏi tiếp "thực thể cầu nối" (IRCoT) | F1 / EM trên bộ MuSiQue |

Gần 3 tuần qua phần lớn công sức dồn vào **B**, vì B dễ đo và có con số để so với bài báo khác. Điều này quan trọng cho mục 5.

---

## 2. Các chỉ số đạt được hiện tại

**Số mới nhất 2026-11-04 (chi tiết `docs/TRACE_CAG.md` §4.13; chờ `gold-readiness-gate`):** F1 0,522 / EM 0,442, 2.006 token/câu (n=500). So với HippoRAG ép kết luận ΔF1 +0,038 [−0,009; +0,084], so với CAG cùng chính sách (tạm n=180) +0,038 [−0,020; +0,098]: **chưa phân biệt được về độ chính xác**, nhưng tốn khoảng 1/3 token mỗi câu và không cần 16,3M token index như HippoRAG. Drift: unsafe acceptance 0/62 có chứng chỉ, 56/62 không chứng chỉ (bộ probe `exploratory`). Các mục dưới là lịch sử ở n=200.

### 2.1 Phần B — hỏi đáp nhiều bước (MuSiQue, bộ công bằng, 200 câu)

"Bộ công bằng" = đúng 1.000 câu và kho 11.655 đoạn văn của bài HippoRAG 2 (ICML 2025), lấy mẫu 200 câu cố định (seed 42). Mọi nhánh dưới đây
dùng **cùng một reader** (`qwen3.8-27b`) và **cùng 200 câu**.

| Nhánh | F1 | Ghi chú dễ hiểu |
|---|---|---|
| Không truy hồi (reader tự nhớ) | 0,135 / 0,199* | Reader gần như không thuộc sẵn đáp án |
| Contriever + prompt công bố (baseline chuẩn) | 0,314 / 0,412* | "RAG thường" đúng công thức bài báo |
| Retriever của ta + prompt công bố | 0,363 / 0,473* | Retriever của ta tốt hơn Contriever một chút |
| `rag_topk` cũ của ta | 0,237 | **Không phải baseline chuẩn** (prompt cho phép bỏ cuộc) |
| **Hệ thống đầy đủ (hiện tại)** | **0,549** (CI 0,485–0,612), EM 0,465 | |
| — theo số bước | 2-hop 0,618 · 3-hop 0,541 · 4-hop 0,379 | Càng nhiều bước càng khó |

\* Cột thứ hai là bản "ép kết luận": với câu reader suy luận mãi không ra `Answer:`, thêm một lượt yêu cầu chốt đáp án. **Không có trong công thức
công bố**, nên luôn nêu cả hai số.

**Điều rút ra quan trọng nhất:** hệ thống đầy đủ hơn một RAG chuẩn cùng retriever **+0,076 đến +0,186 F1** (tuỳ cách xử lý câu reader không
kết luận). Con số "+0,31" mà ta từng nói là **phóng đại**, vì `rag_topk` cũ là một baseline yếu.

Các thí nghiệm nhỏ khác (cùng 200 câu, so trong cùng một lần chạy):

| Thí nghiệm | Kết quả |
|---|---|
| IRCoT 2 vòng thay vì 1 | F1 0,549 → 0,580 (+0,033, p=0,066): **chưa đủ chắc** |
| IRCoT 3 vòng | Không hơn 2 vòng (−0,007) |
| Cho reader suy luận ở bước hỏi thực thể cầu nối | +0,008 (p=0,34): **không có tác dụng** |
| Đổi nhánh dense sang `bge-base` | Sau bước rerank chỉ +0,5 điểm recall: **không đáng** |

**Độ phủ bằng chứng** (chỗ hệ thống đang yếu): với 86 câu hệ thống trả lời sai, **67% là do đáp án không hề nằm trong những đoạn đưa cho reader**
(4-hop: 81%). Chỉ 33% là reader đọc sai dù có đủ bằng chứng.

**So với số đã công bố** (để biết mình đứng đâu, *không so thẳng được*):

| Nguồn | F1 MuSiQue | Thiết lập |
|---|---|---|
| HippoRAG 2 (ICML 2025) | 48,6 | reader Llama-3.3-70B, đúng 5 đoạn, 1.000 câu |
| Contriever (cùng bài) | 31,3 | như trên |
| Ta, hệ thống đầy đủ | 54,9 | reader qwen3.8-27b có suy luận, thêm đoạn cầu nối, **chỉ 200 câu** (CI ±0,06) |

Không thể kết luận "ta thắng HippoRAG 2": reader khác, ta đọc nhiều đoạn hơn, và mẫu nhỏ. Mốc 0,7 chỉ từng đạt ở thiết lập *đọc hiểu có reader được huấn
luyện* (Beam Retrieval 69,2), không phải thiết lập hỏi đáp trên cả kho văn bản.

### 2.2 Phần A — cache an toàn

> **Cập nhật 2026-11-30** (`TRACE_CAG.md` §1.0, §1.3): cache câu trả lời **không còn** là đóng góp chính. Trên production, người dùng thật chỉ lặp ≈2% câu hỏi (1/53), và L1 reuse không thể trúng (§3.3). Bài toán được phát biểu lại thành tái dùng có chứng nhận **các artifact học tập**, với mức hạt chọn bằng dữ liệu lặp thật (RQ1). Các số dưới đây vẫn đúng, nhưng chỉ cho đường benchmark [bench].

| Kiểm tra | Kết quả |
|---|---|
| Cache nạp ở lượt đầu, trúng ở lượt hai (40 câu) | Lượt 1 trúng 0/40; lượt 2 trúng 12/40 (30%), **đáp án giống hệt 40/40** |
| Trúng nhầm giữa các câu khác nhau | 0 trường hợp |
| Vì sao chỉ 30% trúng | 27/28 câu trượt có đáp án là "unknown", và cổng chất lượng cố ý không tái dùng |
| Preload KV của kho tri thức | **Không tồn tại** trong code (`llama_kv_service.py`, mặc định tắt, chỉ ghim system prompt cục bộ), và không phải mục tiêu: TRACE-CAG không phát triển từ cơ chế CAG. "Cache" trong tên = cache câu trả lời; nhánh baseline `cag_longcontext` = nhét 50 đoạn đã truy hồi vào ngữ cảnh (không phải CAG) |
| Checklist bài báo (101 mục) | **24 mục đã tick**; thiếu 9/11 baseline cache, thống kê Holm/McNemar/cluster bootstrap, 5/12 họ drift, nhãn chưa được duyệt |
| Bộ dữ liệu drift | 20 cụm / 123 biến thể ở tập test, bị gắn `exploratory` |

**Nhận xét thẳng:** phần A, vốn là luận điểm chính, có **ít bằng chứng hơn nhiều** so với phần B.

---

## 3. Các vấn đề đã gặp (và cái nào còn mở)

Hầu hết thời gian đo "nhiều giờ" là để **sửa chính cái thước đo**, không phải để đo hệ thống.

| # | Vấn đề | Hậu quả | Trạng thái |
|---|---|---|---|
| 1 | Benchmark ban đầu không công bằng: phát sẵn đoạn đáp án, kho văn bản làm mất 24% đoạn đúng, chỉ có câu 2-hop, một số nhánh bật IRCoT mà không khai báo | Mọi F1 tuyệt đối trước 14/10 vô nghĩa; chỉ mức tăng *trong cùng run* còn dùng được | Đã sửa; dùng bộ công bằng |
| 2 | Lỗi 429 **có sẵn từ lâu** ở `llm_client.py`: một lỗi giới hạn theo *phút* của Groq bị coi là hết hạn mức *ngày* và tắt Groq ≥5 phút | Mất 74/200 câu ở một nhánh; **production chat cũng bị ảnh hưởng** | Đã sửa + test; **chưa commit** |
| 3 | Embedding Contriever mã hoá trên GPU Mac (MPS) **hỏng ~14% dòng**, mỗi lần một nhóm khác nhau | Baseline Contriever đo sai ở lần đầu (recall 42,1 thay vì 46,6) | Đã sửa (chạy CPU) + chốt chặn kiểm 256 dòng |
| 4 | Reader `qwen3.8-27b` **không chịu kết luận** khi đoạn truy hồi thiếu đáp án, chạm trần 1.000 token | Gần 46% câu baseline không tới `Answer:` | Chưa sửa được tận gốc; dùng bản "ép kết luận" làm đối chiếu |
| 5 | Hạn mức Groq là **tính theo tổ chức** và key benchmark **trùng key production** | Benchmark có thể làm chat thật hết quota | Production đang tắt; đã ghi chú; 19 key/19 tổ chức |
| 6 | Tôi ước tính token **thấp gấp ~2 lần** thực tế | Chạy n=500 làm cạn quota, 66 câu lỗi, kết quả không hợp lệ | Đã ghi quy tắc "nhân đôi" |
| 7 | Retriever của ta từng cho 56,2 và 53,9 thay vì 57,8 trong hai lần đo | Không biết có tái diễn không | **Chưa giải thích được**, không tái hiện trong 5 lần thử |
| 8 | Một câu (`2hop__57638_615257`) bị provider "không phản hồi" lặp lại qua nhiều run | Làm run báo Validation FAIL | **Chưa tìm nguyên nhân** |
| 9 | Bản thảo `pdf/TRACE-CAG.tex` còn mô tả benchmark cũ (nhánh `tracecag_rapid`, số smoke n=4) | Bài báo mâu thuẫn với số đo mới | **Đã viết lại 2026-10-18** (định nghĩa, phạm vi, thuật toán, kết quả trên bộ công bằng). Còn phải cập nhật số khi có lần chạy cuối. Ba bản khác trong `pdf/` (LNCS, IEEE, README_VI) vẫn theo tên và số cũ |
| 10 | Thay đổi chưa commit ở **hai repo**. Repo cha: bản sửa lỗi 429 của `llm_client.py` **đã commit** (`589bc6dd`); còn chưa commit là `qa_generation.py` (IRCoT nhiều vòng, `ircot_bridge_k`; dùng chung với production nhưng chỉ chạy khi benchmark khai báo), cùng `Dockerfile`, `requirements.txt` (không phải của benchmark: cần bạn xem). Repo `model-development`: toàn bộ công việc benchmark, bản thảo, tài liệu | Rủi ro mất công, khó review | **Chưa làm**, bạn chưa trả lời câu hỏi commit |
| 11 | Chi phí và độ trễ không đo đủ: baseline công bố không ghi token; token IRCoT và lần gọi lại không nằm trong `total_tokens`; độ trễ đo khi chạy song song | Không kết luận được trục chi phí và tốc độ | **Đã xây hạ tầng 2026-10-18** (sổ usage, baseline ghi usage, bảng ba trục, cờ độ trễ hợp lệ). **Còn phải chạy lại** để có số: `CLAUDE.md` mục 4b bước 0 |

---

## 4. Việc cần làm tiếp để ra kết quả cuối

Chia theo mức "bắt buộc" và "tuỳ phạm vi bạn chọn" (mục 5).

### 4.1 Phần B — gần xong, chỉ còn 3 bước

1. **Thí nghiệm `ircot_bridge_k`** (mỗi bước chỉ lấy 1 đoạn thay vì 2, vì đoạn hạng 2 chỉ đúng 17% so với 37%): **đã xếp lịch tự chạy 00:06 UTC
   ngày 19/10**, tốn khoảng 1,7M token thực (~45% một ngày quota). Kết quả quyết định cấu hình cuối.
2. **Chốt cấu hình, chạy một lần cuối trên ≥500 câu**, kèm một baseline cùng retriever để so cùng điều kiện. Ước tính ~2,6M token thực, tức **khoảng một ngày
   quota** (nhớ nhân đôi số ghi nhận). Báo cáo: F1 kèm khoảng tin cậy, theo từng số bước, và so với baseline *đã hiệu chuẩn*, không so thẳng với bài báo.
3. **Viết kết quả + hình** (đã có sẵn style và lệnh xuất hình), điền số cuối vào `TRACE-CAG.tex` (cấu trúc bài đã làm lại ngày 18/10: chỉ thay Bảng 5–6, §8.2–8.3, tóm tắt, kết luận).

Sau bước 2 **nên dừng đo phần B**. Thêm thí nghiệm nữa chỉ thu về chênh lệch nhỏ hơn nhiễu ở cỡ mẫu này.

### 4.2 Phần A — *không còn là việc chính* (xem mục 5: giữ ở mức gói bằng chứng tối thiểu; danh sách dưới đây là bản đầy đủ, **không** làm hết)

- Thêm **baseline cache** (hiện 2/11): ít nhất semantic cache và manually version-aware cache.
- **Thống kê đúng chuẩn** cho dữ liệu drift: bootstrap theo cụm, hiệu chỉnh Holm.
- Bổ sung **họ drift còn thiếu** (đổi phiên bản chính sách, chứng chỉ hỏng, cập nhật đồng thời) và **nhãn được duyệt**, nếu không mọi số vẫn bị gắn "thăm dò".
- Ước lượng công sức: **nhiều ngày làm việc**, phần lớn là xây dữ liệu và baseline, không phải chờ quota.

### 4.3 Việc dọn dẹp (nên làm bất kể chọn phạm vi nào)

- Commit hai repo (tách: sửa lỗi 429 ở repo cha; phần benchmark ở `model-development`).
- Tìm nguyên nhân câu `2hop__57638_615257` và (nếu tái diễn) lệch 56,2/53,9.
- Cập nhật số cuối vào `TRACE-CAG.tex` sau lần chạy cuối (phần cấu trúc đã xong).

---

## 5. Phạm vi và cách trình bày: ba trục chi phí · tốc độ · độ chính xác

*(Cập nhật 2026-10-18. Hội đồng chấm theo "kiến trúc này tốt đến đâu", không hỏi nó dùng gì; và mục tiêu đề tài đã chốt là ba trục chi phí, tốc độ, độ chính xác: `CLAUDE.md` mục 0.
Mục này thay cho nhận định cũ "chỉ F1" và nhận định cũ "dồn sức vào cache".)*

**Kết luận: giữ một luận điểm, đo trên một bộ dữ liệu, so với ba mốc, báo ba trục cùng nhau.** Câu cần bảo vệ:

> Trên MuSiQue (bộ của HippoRAG 2: 1.000 câu, 11.655 đoạn), với **cùng một reader**, TRACE-CAG đạt F1 cao hơn RAG chuẩn **Y điểm** (độ chính xác, kèm cái giá token), và bộ điều khiển tái dùng giảm token và độ trễ trên
> yêu cầu lặp mà **không làm giảm độ chính xác**.

Vế đầu có số (F1 0,549, +0,076…+0,186). **Vế sau mới ở mức pilot** (40 câu và 32 câu) và chi phí/độ trễ của baseline công bố chưa được ghi, nên chưa tuyên bố được.

### 5.1 Trong phạm vi / ngoài phạm vi

| Trong phạm vi (có số đo, báo cáo) | Ngoài phạm vi (chỉ nhắc một dòng, hoặc phụ lục) |
|---|---|
| **Một bộ dữ liệu**: MuSiQue bộ công bằng | HotpotQA, 2Wiki, bộ khác |
| **Một reader** (`qwen3.8-27b`) | Đổi hay fine-tune reader |
| **Một cấu hình cuối**, chốt *trước* khi chạy lần cuối | Mọi thí nghiệm nhỏ (bge-base, 3 vòng, suy luận ở bước cầu nối...): ghi "đã thử, không đáng" |
| **Hai baseline chính: CAG (`cag_longcontext`) và HippoRAG (gói chính thức, cùng reader)**; RAG chuẩn công thức công bố làm hiệu chuẩn. Chi tiết, cổng độ trung thực và chi phí index: `CLAUDE.md` mục 1c | Bảng so với toàn bộ SOTA |
| **Chỉ số**: F1, EM, F1 theo 2/3/4-hop, recall@5, **token thật mỗi câu, độ trễ p50/p95, tỉ lệ trúng cache**, khoảng tin cậy | Mở rộng cache/drift quá gói bằng chứng tối thiểu |

**Phần cache giữ ở mức *gói bằng chứng tối thiểu*** (tên TRACE-CAG đã chọn, và cache là nguồn chính của hai trục chi phí và tốc độ): (i) đo lại `cag_longcontext` trên bộ công bằng cùng reader, (ii) drift với
`l2_only` / `exact_cache` / `l0_l1_no_certificate` / `l0_l1_certificate` kèm CI, (iii) tỉ lệ trúng và token/độ trễ tiết kiệm. Lệnh từng bước ở `CLAUDE.md` mục 4b.

### 5.2 Về chuyện "F1 vẫn cao"

- Con số hiện có: **0,549** (hệ thống đầy đủ) so với **0,31–0,41** (RAG chuẩn cùng reader). Mức hơn: **+0,235** so với công thức công bố, **+0,138** so với bản ép kết luận nghiêm hơn.
- **Nêu cả hai.** Đây đã là cách trình bày tốt nhất mà vẫn trung thực; giấu bản nghiêm hơn là chỗ hội đồng dễ hỏi vặn nhất.
- **Đừng chọn nhánh "đẹp nhất" sau khi đã nhìn kết quả** (ví dụ 2 vòng đạt 0,580 nhưng p=0,066). Hãy tuyên bố tiêu chí chọn trước: chỉ nhận thay đổi nếu hơn có ý nghĩa thống kê trên ≥500 câu.
- **Đừng tuyên bố vượt HippoRAG 2 (48,6).** Reader khác, ta đọc thêm đoạn cầu nối, mẫu nhỏ. Nói: *"cao hơn RAG chuẩn cùng reader X điểm"*.

### 5.3 Những câu hỏi khó dự kiến và câu trả lời trung thực

| Hội đồng hỏi | Trả lời (đã có số) | Còn thiếu gì |
|---|---|---|
| "Sao không so với HippoRAG 2?" | Không cùng reader nên không so thẳng; ta dựng lại đúng công thức của họ bằng reader của ta, và retriever dựng lại đạt recall@5 **46,6 = đúng số bài báo** | — |
| "200 câu có đủ không?" | Khoảng tin cậy ±0,06 | **Chạy ≥500 câu** trước khi nộp |
| "F1 cao là do reader giỏi hay do kiến trúc?" | Không truy hồi chỉ 0,14–0,20; RAG chuẩn cùng reader 0,31–0,41; phần hơn là của kiến trúc | — |
| "Khối nào tạo ra mức tăng?" | Chưa có số trên bộ công bằng (số cũ đo trên bộ lỗi, chỉ dùng được mức tăng tương đối) | **Bảng đóng góp từng khối trên bộ công bằng** |
| "Chạy lại có ra cùng số không?" | Có: nhánh chính ra đúng 0,549 / EM 0,465 trong ba lần chạy | — |
| "Ta đọc nhiều đoạn hơn baseline, có công bằng?" | Nói thẳng: 5 đoạn + tối đa 2 đoạn cầu nối. Chi phí ghi nhận: 626 → 994 token/câu so với `rag_topk` (+59%), thật ≈ +190% vì lần gọi IRCoT không được ghi | **Token và độ trễ của baseline công bố chưa ghi**; token IRCoT chưa ghi |
| "Nhanh và rẻ hơn bao nhiêu?" | Mới có pilot: cache lặp −27% token (40 câu); L1 −73% token, 1735→397 ms (n=32) | Khối lượng lặp ≥ vài trăm yêu cầu; độ trễ `full` đo tuần tự |
| "Sao câu 4-hop thấp?" | 0,379; 81% lỗi 4-hop là thiếu bằng chứng; đây là giới hạn đã biết | — |

### 5.4 Việc còn lại để ra số cuối (theo hướng này)

1. **Thí nghiệm `ircot_bridge_k`** đã xếp lịch 00:06 UTC ngày 19/10 (~1,7M token). Dùng kết quả để chốt cấu hình, theo tiêu chí tuyên bố trước.
2. **Chạy cuối ≥500 câu** cấu hình đã chốt, cùng baseline RAG chuẩn ở cùng cỡ mẫu (~1 ngày quota).
3. **Bảng đóng góp từng khối trên bộ công bằng** (RAG thường → +IRCoT → +suy luận → +không bỏ cuộc → +cầu nối trên toàn kho): ~1 ngày quota.
4. **Bằng chứng cache** (gói tối thiểu, mục 5.1) và **ghi đủ token/độ trễ** cho mọi nhánh kể cả baseline công bố (cần sửa code dùng chung với production: hỏi trước).
5. **Viết kết quả + hình** (đã có style và lệnh xuất hình), cập nhật `TRACE-CAG.tex`, rà tiêu đề đề tài.

Tổng cộng khoảng **3–4 ngày quota** (chưa tính bước 4), vì mỗi ngày chỉ chạy được ~một phần ba số này (nhớ nhân đôi số token ghi nhận). Sau bước 3 nên **dừng đo**.

### 5.5 Cổng hoàn tất nghiên cứu (cập nhật 2026-11-03)

Trạng thái chuẩn nằm ở web **Research readiness & reruns** và `/api/research-readiness`. Không dùng một report cho headline trước khi `gold-readiness-gate` PASS. Cổng yêu cầu các nhánh headline n=500 có cùng sample hash, lỗi ≤5%, metric truy hồi trong `[0,1]`, đủ provenance schema v3, cost/provider latency đo thật và attempt ledger không vượt quota phiên. `gold-package` là bundle cuối có checksum; trước khi có bundle này, tài liệu chỉ được ghi “đang chờ”, không ghi “gold”.

Lịch còn lại tận dụng index và observation đã trả phí: tính lại offline trước; hoàn thành Hippo retrieval/reader, fair CAG và fair RAG; chỉ chạy lại latency hoặc `final-n500` nếu strict validation kết luận dữ liệu cũ không phục dựng được. Dự kiến khoảng 7,24M token, 3 ngày quota, tối đa 4 ngày nếu phải chạy lại final.

---

## 6. Các thuật toán đang sử dụng

### 6.1 Luồng sản phẩm và cache (phần A)

| Thuật toán | Việc nó làm |
|---|---|
| **Đồ thị LangGraph 9 nút** (`input → cache_gate → kg_diagnose → retrieve → generate`, nhánh `ask_clarify`, `vietnamese`) | Điều phối một yêu cầu |
| **RAPID cache gate** | Quyết định ba nhánh: *reuse* (ρ ≤ 0,25), *patch* (ρ ≤ 0,55), *full* (còn lại) |
| **L0 exact cache** | Khoá MD5 của (câu hỏi chuẩn hoá + trình độ): trúng khi hỏi lại y nguyên |
| **L1 near-hit theo bucket khái niệm** | Tìm câu trả lời cũ có "trạng thái học" tương thích |
| **PCC (Profile Cache Compatibility)** | Cổng cứng: lệch bất kỳ chiều nào (trình độ, hồ sơ, ý định, phiên bản, bằng chứng) là loại thẳng |
| **SCAR-L1** | Điểm rủi ro tái dùng ρ = 0,20·lệch ý định + 0,30·(1−Jaccard khái niệm) + 0,15·(1−Jaccard quan hệ) + 0,20·lệch bằng chứng + 0,15·max(tuổi, lệch phiên bản) |
| **Chứng chỉ khả nhận + kiểm lại snapshot + chỉ mục phụ thuộc ngược** | Chứng minh được tái dùng là hợp lệ; đổi một phụ thuộc thì chỉ huỷ đúng các câu trả lời trỏ tới nó |
| **Patch có hậu điều kiện** | Chỉ sửa hai chỗ (nhãn trình độ, dòng "Also related"), rồi kiểm hash phần sự kiện và nguồn; vỡ thì tính lại |
| **Hợp nhất điểm truy hồi sản phẩm** | s = 0,5·1/(1+độ sâu KG) + 0,3·cosin + 0,2·exp(−0,01·Δlượt) |
| **KG expand ∥ chẩn đoán lỗi** | Mở rộng khái niệm trên đồ thị Kuzu và chẩn đoán ngữ pháp, chạy song song |

### 6.2 Pipeline hỏi đáp nhiều bước đo ở benchmark (phần B)

| Thuật toán | Việc nó làm |
|---|---|
| **BM25 Okapi** | Truy hồi từ khoá |
| **Dense `all-MiniLM-L6-v2`** | Truy hồi theo nghĩa |
| **RRF (k=60)** | Trộn hai bảng xếp hạng |
| **Cross-encoder `ms-marco-MiniLM-L-6-v2`**, rerank đúng top-50 | Chấm lại độ liên quan của từng đoạn; đây là chỗ quyết định hạng |
| **Ranker "flat"** | Giữ nguyên thứ tự của retriever, không chấm điểm lại |
| **Cửa sổ 5 đoạn** | Chỉ đưa 5 đoạn đầu cho reader |
| **IRCoT một vòng cầu nối trên toàn kho** | LLM nêu thực thể cầu nối → tìm top-2 đoạn theo thực thể → "hợp đồng cầu nối" lọc đoạn không neo vào thực thể → thêm vào ngữ cảnh |
| **IRCoT nhiều vòng** (`ircot_rounds`, mặc định 1) | Lặp lại bước trên, mỗi vòng biết thực thể đã tra |
| **Reader `qwen3.8-27b`** | `reasoning_effort=low`, không cho trả "unknown", tự trả lời lại không suy luận nếu nội dung rỗng |

### 6.3 Cách đo (để số liệu đáng tin)

| Phương pháp | Mục đích |
|---|---|
| **Token-F1 / EM** chuẩn SQuAD, lấy max trên đáp án và alias | Thước đo chính thức của MuSiQue |
| **Bootstrap ghép cặp** (10.000 lần, seed 42) | Khoảng tin cậy và p cho hiệu giữa hai nhánh trên cùng câu hỏi |
| **Mỗi phép so khác đúng một field** (`fairness_report`) | Biết mức tăng là do cái gì; phép so khác nhiều field bị đánh dấu `NOT attributable` |
| **Baseline công bố dựng lại** (HippoRAG 2 `StandardRAG`, Contriever, prompt nguyên bản) | Hiệu chuẩn: cùng công thức, cùng reader |
| **Nhánh closed-book** | Kiểm tra reader có đang thuộc sẵn đáp án không |
| **Kiểm đối chiếu CPU** của embedding | Phát hiện embedding hỏng lặng lẽ |

### 6.4 Đã thử và loại (để khỏi thử lại)

Cửa sổ 10/20/50 đoạn · reranker `bge-reranker-base` · shortlist sâu 100/200 · tăng ngân sách suy luận · nới hợp đồng cầu nối · E2G (bằng chứng → đáp án) ·
mở rộng 2-hop · OpenIE bằng Ollama (không khả thi) · nhánh dense `bge-base` · suy luận ở bước cầu nối · IRCoT 3 vòng · fine-tune reader (không khả thi với hạ tầng hiện có).

---

## 7. Tóm tắt một đoạn

Mục tiêu của TRACE-CAG là **chi phí, tốc độ, độ chính xác**. Về độ chính xác, đường dựng lại đạt **F1 0,549** trên 200 câu MuSiQue công bằng, hơn RAG chuẩn cùng reader **+0,076 đến +0,186**, nhưng **không so thẳng được** với bài báo
(reader khác, mẫu nhỏ) và tốn khoảng **1,6× token theo số ghi nhận, ≈2,9× nếu tính lần gọi IRCoT**. Về chi phí và tốc độ, mới có pilot cho bộ điều khiển cache (−27% / −73% token, 1735→397 ms) và chưa có số của baseline công bố.
Phạm vi giữ một luận điểm trên một bộ dữ liệu, cache ở mức gói bằng chứng tối thiểu. Còn lại khoảng 3–4 ngày quota cho độ chính xác (chốt cấu hình, ≥500 câu, bảng đóng góp), cộng gói bằng chứng cache và việc ghi đủ token/độ trễ, rồi dừng đo và viết.

<!-- TRACE_CAG_GOLD:START -->
## Gold bundle tự động

- Trạng thái: **PASS**; bundle SHA-256 `73c08e57f83519bf7f652da6b594d9823aaf136645f2032e8a959c153c3ffd92`.
- Sample IDs SHA-256: `c5dbeab7fa0bf174f5e391eeadca30103d7e1b36494796596664012d1a48f628`.
- Report headline:
  - `final-n500` → `reports/final-n500-v3.json` (`2e0e094bcc59a262c40d8fd55583386d7a5f119c56d17dbb81642d97efb70609`)
  - `fair-cag-n500` → `reports/fair-cag-n500.json` (`931cd4eb4d225f9394fcaafbd183301ee2be109e7f52ccfe928b4fa046a0f307`)
  - `fair-rag-n500` → `reports/fair-rag-n500.json` (`70548329155d3d7433b9296bcebb8c90c45b0e5c7f02b94d75e39395ebda8e21`)
  - `hippo-reader-n500` → `reports/hippo-reader-n500.json` (`a1931422b154e448218ca907684aefcea846264acc198c6fe36d993386d516db`)
- Được phép kết luận F1/EM, token/câu và provider latency; wall latency chỉ từ run concurrency=1. Chi phí Hippo index báo riêng.
<!-- TRACE_CAG_GOLD:END -->
