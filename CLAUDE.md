# TRACE-CAG — phạm vi, phương hướng và quy trình benchmark

**Đọc mục này trước khi chạm vào benchmark, và ưu tiên nó hơn phần "Scientific Writer" bên dưới** khi hai bên mâu thuẫn (ví dụ "token không giới hạn", "luôn làm hết
không hỏi"): ở đây quota là hữu hạn và có hạn mức ngày. Tài liệu chuẩn duy nhất: `docs/TRACE_CAG.md` (kỹ thuật) và `docs/TONG_KET_BENCHMARK.md` (tổng kết, phạm vi). Cập nhật
chúng, **không tạo tài liệu mới rải rác**. Trả lời người dùng bằng tiếng Việt có đủ dấu.

## 0. Mục tiêu ưu tiên của TRACE-CAG: CHI PHÍ · TỐC ĐỘ · ĐỘ CHÍNH XÁC (chốt 2026-10-18)

### Quy trình gold và nơi đọc trạng thái (cập nhật 2026-11-03)

- Nguồn máy đọc là `benchmark/campaign_manifest.json`; web hiển thị cùng dữ liệu ở panel **Research readiness & reruns** và API `/api/research-readiness`.
- Report dùng cho kết luận phải qua schema v3: `run_validation.passed=true`, dataset/sample/config/prompt/implementation hash, reader policy, fairness và concurrency. Thiếu trường không còn mặc định PASS.
- File `*-v3.json` là bản **tính lại offline** từ observation cũ; file gốc không bị ghi đè. Ưu tiên bản v3 khi web/hình đọc kết quả.
- `valid` dùng được; `recompute` không gọi model; `rerun` mới được tiêu quota; `pending/blocked` chưa phải bằng chứng. Claude phải kiểm tra panel này trước khi chép số vào bài.
- Lịch cuối: `gold-preflight` → `gold-offline-recompute` → phần Hippo/fair còn thiếu → conditional latency/final rerun → `gold-readiness-gate` → `gold-package`. Hai unit conditional tự bỏ qua nếu report cũ vượt strict validation.
- State v2 ghi từng attempt bất biến. Quota đang chạy trên web có nhãn `provisional`; chỉ `charged_tokens` của attempt đã đóng mới là số finalized.
- Recall/precision khử passage trùng trước khi tính và bắt buộc trong `[0,1]`; dùng `retrieved_count_raw` để xem pool gốc và `retrieved_count_unique` cho danh sách dùng tính metric.
- Chạy campaign chỉ bằng `./benchmark/run_campaign.sh` (interpreter `../venv/bin/python`). Không đóng nắp Mac; run có sleep không được dùng làm wall-latency.

**Bài toán một đoạn.** Với một yêu cầu (câu hỏi + trạng thái người học) và một kho tri thức có thể lớn hơn ngữ cảnh, trả về câu trả lời **đúng** (F1/EM cao; không bao giờ tái dùng câu cũ khi trạng thái hay bằng chứng đã đổi)
với **ít token nhất** và **trễ thấp nhất**, và để lại dấu vết cho mọi quyết định tái dùng / vá / dựng lại. Đối chứng: RAG chuẩn cùng reader (và CAG, nếu chạy được). Chi tiết: `docs/TRACE_CAG.md` §1.

Ba trục này là thước đo của cả đề tài. Mọi tuyên bố, thí nghiệm và bảng kết quả phải trả lời được: **so với phương án đối chứng, ba trục này thay đổi thế nào?**

| Trục | Đo bằng | Nguồn cải thiện chính | Số đã có (đo 2026-10-16/18) | Còn thiếu |
|---|---|---|---|---|
| **Chi phí** | token thật mỗi câu (vào + ra, **gồm lần gọi IRCoT**); token tiết kiệm nhờ cache | tái dùng L0/L1 bỏ hẳn lần gọi reader; cửa sổ 5 đoạn | `rag_topk` 626 token/câu; hệ thống đầy đủ 994 *ghi nhận* (+59%), nhưng lần gọi IRCoT (≈800, ước tính) **không nằm trong số ghi nhận**, nên thật ≈ 1.800 (≈2,9×). Cache lặp lại −27% token (40 câu); L1 trên cụm −73% (n=32) | **baseline công bố (Contriever / retriever ta / không truy hồi) không ghi token**; token IRCoT không ghi |
| **Tốc độ** | độ trễ p50/p95 mỗi câu; tỉ lệ trúng L0/L1; chi phí cổng | trúng cache p50 5 ms thay vì 479 ms; cổng ≈ 1 ms | L1 1735→397 ms (n=32); cổng 0,998 ms. `rag_topk` p50 8,4 s, đầy đủ 21,6 s **nhưng đo khi chạy song song dưới hạn mức, và gồm cả KG-expand + `graph_update` (~315 ms) không đóng góp gì cho đường benchmark** | độ trễ `full` sạch (tuần tự, tách thời gian chờ throttle); baseline công bố không ghi độ trễ từng câu |
| **Độ chính xác** | F1, EM theo 2/3/4-hop, recall@5; với tái dùng: unsafe acceptance, safe reuse precision | đường dựng lại: truy hồi lai + IRCoT; cổng cứng PCC | F1 0,549 (n=200), hơn RAG chuẩn cùng reader +0,076…+0,186 | ≥500 câu; bảng đóng góp từng khối |

**Quy tắc đi kèm:**

- **Báo đủ ba trục trong cùng một bảng**, kèm CI. Không đăng "F1 tăng" mà giấu chi phí: đường chính xác nhất tốn **≈1,6× token theo số ghi nhận và ≈2,9× nếu tính lần gọi IRCoT** so với RAG top-5 (so với baseline công bố chưa biết). Phải nêu.
- Không tuyên bố "tốt hơn" nếu một trục xấu đi mà không nói rõ. Hoặc cả ba không tệ hơn, hoặc nêu đổi chác cụ thể (ví dụ +0,08 F1 với +190% token).
- Cache chỉ được tính là thắng khi **độ chính xác không giảm**: so đáp án với lần sinh gốc (hiện: giống hệt 40/40) và báo unsafe acceptance.
- **Độ trễ không đo khi chạy song song dưới hạn mức nhà cung cấp.** Đo trên tập con chạy tuần tự (`TRACECAG_BENCHMARK_CONCURRENCY=1`), hoặc ghi rõ mức song song và thời gian chờ throttle.
- Hai phần đóng góp khác nhau: **đường dựng lại (L2) chủ yếu mua độ chính xác; bộ điều khiển tái dùng (L0/L1/PCC/SCAR-L1) chủ yếu mua chi phí và tốc độ**. Thiếu số của bên nào thì phần đó chưa được tuyên bố.
- **Ngưỡng "đủ tốt" cho chi phí và tốc độ chưa được chốt** (độ chính xác đã có tiêu chí: CI của ΔF1 loại 0 trên ≥500 câu). Chưa có ngưỡng thì chỉ *báo* Δ kèm CI, không viết "đạt".

**Hạ tầng đo ba trục (đã xây 2026-10-18)** — để số cost/speed có nghĩa, cả bốn mảnh dưới đây phải cùng có mặt:

| Mảnh | Ở đâu | Làm gì |
|---|---|---|
| Sổ usage theo yêu cầu | `api/services/trace_cag/benchmark/qa_generation.py` (`_USAGE_LEDGER`, `usage_ledger()`, `summarize_usage_ledger`) | ghi **mọi** lần gọi provider của một câu (reader, `ircot_reason`, gọi lại khi suy luận rỗng, `force`): token vào/ra và `http_ms` (thời gian trong HTTP của provider, không gồm chờ throttle). Kết quả ở `retrieval_meta.llm_usage`. Chỉ thêm metadata, bọc `try/except`, no-op ngoài đường benchmark |
| Baseline công bố ghi usage | `benchmark/published_baseline.py` | mỗi dòng có `llm_usage` và `latency_ms`; bản `_forced` = lần gọi gốc **cộng** lượt ép (`merge_usage`; thiếu một vế thì `None`, không cộng nửa vời) |
| Bảng ba trục | `benchmark/tracecag_bench/reporting/three_axis.py` | mỗi nhánh: F1/EM, token/câu, số lần gọi/câu, `provider_ms` p50/p95, `wall_ms` (kèm cờ `is_latency`); mỗi cặp so sánh: ΔF1, Δtoken (+ tỉ lệ), Δprovider_ms, đều kèm CI ghép cặp. In cuối mỗi lần chạy và lưu ở khoá `three_axis` của báo cáo |
| Xem báo cáo cũ / gộp nhiều báo cáo | `python -m benchmark.tracecag_bench.reporting.three_axis <report> [<report> ...]` | in cùng bảng cho báo cáo đã lưu; gộp báo cáo `public-qa` với báo cáo baseline |

**Nhãn nguồn của cột `cost`** (không bao giờ in số 0 cho thứ chưa đo): `measured` = có sổ usage (so sánh được); `recorded_last_call` = chỉ lần gọi cuối, thiếu lần IRCoT/gọi lại; `estimated` = đếm ký tự (chạy extractive); `missing` = không có gì. Δ chi phí chỉ tính khi **cả hai** nhánh là `measured`; ngược lại ghi `n/a`.
**`wall_ms` chỉ là độ trễ khi nhánh chạy từng câu một** (`is_latency=yes`, tức concurrency = 1: `TRACECAG_BENCHMARK_CONCURRENCY=1`, hoặc `--concurrency 1` cho baseline). Nhánh có cache luôn chạy tuần tự. `provider_ms` đọc được dù chạy song song.

**Hệ quả:** mọi báo cáo trước 2026-10-18 (kể cả `published_baseline_all`, `fair_hippo200`) không có sổ usage: cost của chúng là `recorded_last_call` hoặc `missing`, **không đặt cạnh nhau**. Muốn có số cost/speed phải chạy lại (xem mục 4b, bước 0). Không dùng `--reuse-from` khi cần cost: dòng chép từ báo cáo cũ không có sổ.

## 1. Phạm vi (đã chốt 2026-10-18; hội đồng chấm theo các chỉ số chính, không hỏi kiến trúc dùng gì: đó là ba trục ở mục 0)

**Luận điểm cần bảo vệ:** trên MuSiQue bộ công bằng (`musique_hipporag`: 1.000 câu, 11.655 đoạn), với **cùng một reader**, TRACE-CAG đạt điểm cân bằng tốt hơn **hai baseline CAG và HippoRAG** (RAG chuẩn làm hiệu chuẩn, mục 1c) trên **chi phí, tốc độ, độ chính xác** (mục 0):
truy hồi lai + IRCoT cầu nối cho F1 cao hơn Y điểm (độ chính xác, kèm cái giá token), và bộ điều khiển tái dùng cho chi phí/độ trễ thấp hơn mà không làm giảm độ chính xác.

| Trong phạm vi | Ngoài phạm vi (không tự mở rộng) |
|---|---|
| 1 bộ dữ liệu: `musique_hipporag` | HotpotQA, 2Wiki, bộ khác |
| 1 reader: `qwen/qwen3.8-27b` | đổi hoặc fine-tune reader |
| 1 cấu hình cuối, chốt *trước* khi chạy lần cuối | thí nghiệm mới ngoài danh sách việc còn lại; mọi thứ đã loại ở `TRACE_CAG.md` §6 |
| **2 baseline chính: CAG và HippoRAG** (mục 1c) + RAG chuẩn công thức công bố làm *hiệu chuẩn* (đã có: Contriever recall@5 = 46,6) | bảng so với toàn bộ SOTA |
| chỉ số: F1, EM, F1 theo 2/3/4-hop, recall@5, **token thật mỗi câu (kèm token dựng index một lần), độ trễ p50/p95, tỉ lệ trúng cache**, kèm CI | mở rộng cache/drift quá **gói bằng chứng tối thiểu** ở 1b |

**Nếu một đề xuất hay yêu cầu làm phạm vi rộng thêm, nêu rõ nó mở rộng gì và hỏi trước.** Việc còn lại để ra số cuối (theo thứ tự): (1) chốt cấu hình bằng
`profile ircot_bridge_k_ablation`; (2) chạy cuối ≥500 câu cùng baseline; (3) bảng đóng góp từng khối trên bộ công bằng; (4) viết kết quả, cập nhật `TRACE-CAG.tex` và tiêu đề đề tài. Sau (3) dừng đo.

**Ngoại lệ ghi nhận: nhánh đồ thị tri thức (KG) dùng W&I+LOCNESS (2026-11-07, theo chỉ đạo của người điều phối phiên; chưa có xác nhận riêng của người dùng).** Đây là phạm vi *riêng*, không phải mở rộng luận điểm trên: bộ dữ liệu là W&I+LOCNESS v2.1 (câu của người học, không phải QA nhiều bước), mọi đơn vị có `group: kg`, `optional: true`, `evidence_role: exploratory`, và **không** nằm trong `HEADLINE_UNITS` của gold gate hay gói gold. Giao thức, nhãn và ngưỡng đặt trước ở `docs/TRACE_CAG.md` §5.7 (§5.7.8 cho cầu nối lỗi → khái niệm); chỉ đánh giá cầu nối trên tập **dev** (chưa hệ thống nào đọc), không bao giờ chạy hệ thống trên câu dev ngoài đơn vị đã khai báo. Quota của chúng tính như mọi đơn vị (mục 4), reader vẫn là `qwen/qwen3.8-27b`. Không đưa số của nhánh này vào bảng F1/EM của luận điểm chính. Đơn vị lặp `kg-offline` (0 token, mỗi ngày UTC) chạy ngoài quota. Ngoài danh sách đơn vị `kg-*` trong manifest, mọi mở rộng khác vẫn phải hỏi trước.

## 1b. Định nghĩa và định vị so với CAG (chốt 2026-10-18; tên TRACE-CAG đã được chọn nên phần cache là trụ thứ hai, không bỏ)

- **TRACE-CAG = Traceable Cache-Augmented Generation** (chốt 2026-10-18, thay cho "Trace-augmented Cache-Augmented Generation" vì lặp "augmented"). Định nghĩa đã nằm ở ba nơi, giữ khớp nhau:
  bản thảo `pdf/TRACE-CAG.tex` mục 2 (*Concept, Scope and Method*), `docs/TRACE_CAG.md` §1, và `LexiLingo/docs/technical-report/chapters/08-tracecag.tex`. "TRACE" là phần đầu viết hoa của "Traceable", **không** phải
  viết tắt từng chữ cái; đừng bịa nghĩa cho T-R-A-C-E. Một cache **truy vết được** khi mỗi artifact mang chứng chỉ κ: chiều trạng thái bắt buộc, danh sách phụ thuộc kèm phiên bản, slot được phép vá, hash phần sự kiện và
  hash nguồn. Từ đó trả lời được: vì sao câu này được phục vụ (chiều nào khớp, ρ bao nhiêu), nó phụ thuộc vào gì, và đổi một phụ thuộc thì phải loại những gì.
- **Các bản khác chưa đồng bộ**: `pdf/TRACE-CAG_extended_LNCS.tex`, `pdf/TRACE-CAG_full_conference_IEEE.tex`, `pdf/TRACE-CAG_README_VI.md` (chưa theo dõi git) vẫn dùng tên cũ *Dependency-Compiled State-Consistent Reuse* và số
  của các run cũ. Không dùng số trong đó; chỉ `TRACE-CAG.tex` đã cập nhật theo bộ công bằng.
- **Câu chốt về quan hệ với CAG (2026-10-25; giữ tên TRACE-CAG):** TRACE-CAG **không phát triển từ cơ chế của CAG** (nạp trước tri thức vào ngữ cảnh/KV cache, không truy hồi lúc hỏi) và không phải bản mở rộng của nó. Nó là bộ điều khiển tái dùng câu trả lời có chứng nhận ở tầng ứng dụng, đặt trên một đường RAG (truy hồi lai + IRCoT);
  chung với CAG chỉ tiền đề (tái dùng là mặc định), mục tiêu (không tính lại điều đã tính) và tên gọi. "Cache-augmented" trong tên = cái được cache, không phải cách CAG cache. **Không viết** "phát triển từ CAG", "CAG tiền nhiệm", "CAG mà…", "CAG, không phải RAG", "nguồn gốc ý tưởng: CAG". Chung gì, khác gì: `docs/TRACE_CAG.md` §1.2 và `TRACE-CAG.tex` §2.2.
  **Độ chính xác đến từ đường RAG (cache tắt), tiết kiệm đến từ cache (chỉ khi lặp)**; câu hỏi lần đầu tốn hơn RAG chuẩn. Nhãn nhánh F1 chính trong hình và giao diện: "TRACE-CAG, đường dựng lại (cache tắt)".
- **CAG gốc** (Chan et al., WWW'25 Companion, arXiv 2412.15605): nạp trước toàn bộ tri thức vào ngữ cảnh dài và cache tham số chạy, **không truy hồi lúc hỏi**; dành cho tri thức nhỏ, tĩnh. Nó không xử lý tri thức
  hay hồ sơ người học **đổi** (drift) và không chạy khi kho vượt ngữ cảnh.
- **Đóng góp lõi của ta** (bản thảo tự nói "không phải retriever, index hay KV-cache mới"): **bộ điều khiển tái dùng có chứng nhận** = PCC (cổng cứng) + SCAR-L1 (điểm rủi ro) + chứng chỉ + vô hiệu hoá theo phụ thuộc
  + patch có hậu điều kiện. Truy hồi lai + IRCoT là lớp chất lượng hỗ trợ, không phải lõi.
- **Chỉ được nói "hơn CAG" theo hai nghĩa**: (a) tái dùng **an toàn dưới drift** mà vẫn tiết kiệm; (b) hoạt động khi **kho vượt ngữ cảnh** (MuSiQue pooled ước ~1,2M token; 6.287 đoạn ≈ 670k). **Không** nói "hơn CAG ở mọi mặt": CAG gốc không chạy được ở kho này
  và API Groq không mở KV cache. Nhánh `cag_longcontext` chỉ là CAG theo nghĩa nhét 50 đoạn đã truy hồi vào ngữ cảnh.
- **Gói bằng chứng tối thiểu cho phần cache** (cần có trước khi nộp, và chưa có): (i) đo lại `cag_longcontext` trên bộ công bằng cùng reader (hiện chỉ có số trên bộ cũ); (ii) drift: `l2_only`,
  `exact_cache`, `l0_l1_no_certificate`, `l0_l1_certificate`, báo unsafe acceptance kèm CI; (iii) tiết kiệm: tỉ lệ trúng và token tiết kiệm trên khối lượng lặp.

## 1c. Baseline: CAG và HippoRAG (chốt 2026-10-19)

Hai baseline chính của đề tài. RAG chuẩn theo công thức HippoRAG 2 (`published_baseline.py`) giữ lại làm **hiệu chuẩn**, không phải baseline chính: nó chứng minh reader, prompt và pipeline đo đúng
(Contriever dựng lại cho recall@5 = 46,6, bằng bài báo), và rẻ.

| | **CAG** | **HippoRAG** |
|---|---|---|
| Là gì | `cag_longcontext`: đọc cả danh sách 50 đoạn đã truy hồi (≈3,8k token/câu) trong một ngữ cảnh, cùng reader. **Không phải CAG nạp KV**; gọi đúng tên là "CAG kiểu ngữ cảnh dài, lai truy hồi" (bài CAG gốc ghi hướng lai này là việc tương lai) | **Gói chính thức HippoRAG 2** (`OSU-NLP-Group/HippoRAG`, 2.0.0a5 từ GitHub), cùng reader `qwen3.8-27b` cho OpenIE, cùng prompt QA đã ghim |
| Vì sao không là bản "thật" | CAG thật nạp cả kho (≈1,2M token) vào KV cache: lớn hơn mọi ngữ cảnh, và API Groq không có KV cache | — |
| Giữ bằng nhau với hệ thống | reader, 1.000 câu, corpus, seed, scorer, retriever tầng một | reader, 1.000 câu, corpus, seed, scorer, prompt QA, top-5 |
| Khác (phải khai báo) | cách đọc: cả 50 đoạn so với cửa sổ 5 + cầu nối | **cách truy hồi** (đồ thị + PPR thay hybrid + cross-encoder) và **embedder** (nhỏ, xem dưới) |
| Cổng độ trung thực | recall của danh sách 50 đoạn = recall của retriever ta (đã đo) | HippoRAG(Contriever) recall@5 gần **52,1** (số công bố của HippoRAG gốc, MuSiQue, Bảng 2; 51,9 là bản ColBERTv2) và hơn dense Contriever **≈ +5 điểm** (bài báo, Bảng 7: 69,7→74,7). Không đạt thì chưa được báo số HippoRAG |
| Chi phí một lần (index) | không có | OpenIE (NER + triple, 2 lần gọi mỗi đoạn) trên 11.655 đoạn. **Đo thật 2026-10-21 trên 20 đoạn: 1.522 token/đoạn** (NER 419 + triple 1.018, gồm lần gọi lại khi bị cắt cụt) ⇒ **≈17,7M token ≈ 4,7 ngày quota đầy đủ**. Ghi trong `index_meta.json` và in ở bảng ba trục |
| Chi phí mỗi câu | ≈3,8k token (1 lần đọc) | truy hồi thêm **≈3.050 token/câu** (một lần gọi nhận diện fact của LLM; đo 3 câu) cộng lần đọc ≈0,7k: **≈5–6× token mỗi câu của `rag_topk`** |
| Trạng thái | chạy được ngay | **hạ tầng xong và đã thử thật**: image Docker `hipporag-pooled:1438aba`, cầu nối Groq (`benchmark/hipporag_groq_proxy.py`), bộ chạy (`baselines/hipporag_real/adapter_pooled.py`), nhánh `hipporag` trong `published_baseline.py`. **Index 11.655 đoạn chưa dựng** (tốn ≈4,7 ngày quota) |

**Giới hạn đã đo, quyết định thiết kế:**

- **Groq `on_demand` từ chối mọi yêu cầu > 7.000 token vào** (HTTP 413, đo 2026-10-19: yêu cầu 7.871 và 16.847 token đều bị từ chối, 0 token bị tính). Nên **không thể** nạp 100k-token ngữ cảnh kiểu CAG thật,
  và khảo sát "CAG theo cỡ kho" chỉ làm được tới ≈55-60 đoạn mỗi ngữ cảnh. Muốn hơn phải đổi hạng Groq, đổi nhà cung cấp, hoặc dùng mô hình cục bộ (mất "cùng reader").
- **Gói chính thức mặc định `openie_ner_max_tokens=2048`, `openie_triple_max_tokens=4096`**: Groq coi `max_tokens` là giữ chỗ trên OTPM 1.000 token/phút/key (đã từng bị từ chối ở 1.024), nên phải hạ xuống trong cấu hình.
- **Gói chính thức chỉ nhận một khoá API**; benchmark có 19 khoá / 19 tổ chức. Cần một **cầu nối cục bộ tương thích OpenAI** xoay khoá, tôn trọng throttle, và **ghi usage từng lần gọi** (cho `index_tokens` và token truy vấn).
- **Máy này là Intel x86_64: không có wheel `torch==2.5.1`** (PyPI dừng ở 2.2.2 cho nền tảng này), nên gói chính thức chạy trong **Docker** với đúng các ghim của nó (`python:3.11`, commit `1438aba3…` cùng commit với prompt đã ghim, thêm `accelerate` mà bộ nạp Contriever cần). Không cài vào venv chính.
- **Embedder**: bài báo dùng NV-Embed-v2 (7B). Máy này 34 GB RAM nhưng MPS giới hạn 6,77 GB; chạy CPU được về nguyên tắc (chậm, chưa thử). Dùng embedder nhỏ (Contriever/bge) thì **không thể** đạt recall 74,7 tuyệt đối; vì vậy cổng ở bảng trên là cổng tương đối.
- **Hai lỗi thật tìm ra khi thử với Groq thật (20 đoạn)**: (1) cầu nối chưa nạp khoá từ môi trường benchmark nên 180/180 lần gọi trả 503 (không tính token); đã sửa. (2) **Gói chính thức huỷ cả đợt `index()` khi chỉ một đoạn lỗi**; với trần `max_tokens` 640, 1/20 lần gọi triple bị cắt cụt thành JSON hỏng. Cầu nối giờ gọi lại **một lần** với trần 960 khi `finish_reason=length` (cả hai lần đều tính vào chi phí), và bộ chạy chia đợt nhỏ (100 đoạn) và thử lại 3 lần.
- Bản cài lại trong repo (`tracecag_bench/hipporag.py`, gộp 5 đoạn/lần, ≈3,5M token) **không dùng làm baseline**: chỉ gói chính thức mới gọi được là HippoRAG.

**Quy tắc so sánh với hai baseline này:** cùng bảng ba trục; HippoRAG báo cả chi phí dựng index (một lần) lẫn chi phí mỗi câu; CAG báo chi phí mỗi câu (≈3,8k token, không có chi phí dựng).

**Cùng chính sách đọc (chốt 2026-10-22).** Ở n=500, `rag_topk` và `cag_longcontext` trả "unknown" cho 58% và 70% câu (CAG: 200 câu có chuỗi đáp án ngay trong ngữ cảnh), nên phần lớn ΔF1 +0,30 của hệ thống so với chúng là do **chính sách**, không phải phương pháp; trên các câu CAG có trả lời, CAG còn hơn (0,725 so với 0,694). Vì vậy:

| Vai trò | Nhánh | Đọc thế nào |
|---|---|---|
| Baseline chính | `hipporag_forced`, `cag_longcontext_think_guess` (đơn vị `fair-cag-n500`) | phải trả lời: ép kết luận / suy luận + không bỏ cuộc, như hệ thống |
| Đối chứng chính | `ours_forced` (công thức HippoRAG 2, retriever ta) | ép kết luận |
| Đối chứng cùng pipeline | `rag_topk_think_guess` (`fair-rag-n500`, cùng run với TRACE-CAG): khác hệ thống đúng `enable_ircot` + `ircot_corpus`; khác CAG công bằng đúng `read_all` | suy luận + không bỏ cuộc |
| Hiệu chuẩn | `ours`, `contriever(_forced)`, `none(_forced)`, `hipporag` (công thức gốc) | như bài báo |
| **Tham khảo, không làm tiêu đề** | `rag_topk`, `cag_longcontext` | được trả "unknown" |

Provider ms đo khi chạy song song (×7) gồm hàng đợi của Groq: TRACE-CAG p50 11.122 ms song song nhưng 1.319 ms tuần tự (n=30). Chỉ báo độ trễ từ run tuần tự.
Không đặt số của chúng cạnh số công bố của HippoRAG 2 (48,6: reader Llama-3.3-70B, embedder NV-Embed-v2).

## 2. Quy tắc tuyên bố kết quả

- **Không tuyên bố vượt số đã công bố** (HippoRAG 2: 48,6). Reader khác, ta đọc thêm đoạn cầu nối, mẫu nhỏ. Nói "cao hơn RAG chuẩn **cùng reader** X điểm".
- **Luôn nêu cả hai baseline**: công thức gốc và bản "ép kết luận" (`published_baseline.py --force-answer`, nhãn `_forced`, *lệch khỏi công thức công bố*). Giấu bản nghiêm hơn là sai.
- **Chọn cấu hình bằng tiêu chí đặt trước**: chỉ nhận một thay đổi nếu CI của hiệu loại 0 trên ≥500 câu. Không chọn nhánh "đẹp nhất" sau khi đã xem kết quả.
- **Chỉ so Δ trong cùng run** (hoặc ghép cặp trên cùng câu hỏi). F1 tuyệt đối giữa các run không cộng được. Số đo trên bộ `musique` cũ (trước 2026-10-14, kho văn bản lỗi, chỉ 2-hop) chỉ dùng mức tăng tương đối.
- Mọi Δ báo kèm CI 95%, p, thắng/thua, n. Phép so khác nhiều field thì ghi **NOT attributable**; nhánh có >5% câu lỗi thì **không hợp lệ**, không báo số của nó.
- Kết quả âm hoặc không đáng cũng ghi vào `TRACE_CAG.md` §6 ("đã thử và loại") để không thử lại.

## 3. Thước đo và dữ liệu

- Lấy mẫu **chỉ qua** `load_public_qa(seed=42)`; không đọc file theo thứ tự (từng làm hai bộ số không so được).
- **Cỡ mẫu theo tầng** (chi tiết và bảng bộ dữ liệu ở `docs/TRACE_CAG.md` §5.1b): ≤40 kiểm chức năng · 100 thăm dò · 200 xác nhận · **≥500 số báo cáo cuối** · 1.000 toàn bộ. Mẫu **lồng nhau** (200 ⊂ 500 ⊂ 1.000). Độ lệch chuẩn ghép cặp đo được ≈0,47, nên CI ± của một hiệu là ±0,065 ở n=200 và ±0,041 ở n=500; không kết luận một hiệu nhỏ hơn nửa-bên CI của tầng đang dùng. Chỉ số truy hồi ở n=1.000 không đặt cạnh F1 ở n=200.
- Token-F1/EM chuẩn SQuAD, max trên đáp án và alias (`metrics/text.py`); **không cài lại F1**. Bootstrap ghép cặp 10.000 lần, `seed=42` (`reporting/paired.py`).
- **Mỗi phép so khác đúng một field** của `ModeSpec` (`catalog.py`), khai báo trong `compare_to`, có test "khác đúng một field". Field mới: mặc định phải giữ hành vi cũ, có test.
- Chỉ số truy hồi tính **theo đoạn** (title + văn bản), không theo tiêu đề (tiêu đề trùng làm sai).
- Corpus phải khớp bộ công bố (`test_fair_musique.py`). Mọi baseline công bố dựng lại **phải khớp số gốc của chính nó trước khi tin** (Contriever: recall@5 = 46,6).

## 4. Trước khi chạy tốn quota

1. **Ước tính token rồi NHÂN ĐÔI số ghi nhận.** `total_tokens` của quan sát chỉ tính lần gọi reader; mỗi vòng IRCoT và mỗi lần ép kết luận thêm các lần gọi không được ghi.
2. **Hạn mức tính theo tổ chức, không theo key**: mỗi tổ chức 200k token/ngày, reset 00:00 UTC. Hiện 19 key / 19 tổ chức ≈ 3,8M/ngày; **đếm tổ chức** (mã trong thân 429), đừng đếm key.
3. **Production dùng chung key**: 7 key đầu trùng `.env.production.secrets`. Khi production bật lại: loại 7 key đó khỏi benchmark hoặc giới hạn ≤50%/ngày. Hiện (2026-10-18) production tắt.
4. Không bắt đầu run nếu quota còn lại < ước tính đã nhân đôi; run dở để lại số nửa vời. Tái dùng thay vì chạy lại: `--resume`, `--reuse-from` (chỉ chép khi prompt giống hệt, đã kiểm bằng hỏi lại).
5. Chạy **nền**, log ra file, **không bọc `timeout`**; `TRACECAG_BENCHMARK_CONCURRENCY` (mặc định 7; đặt 1 khi đo độ trễ). Kiểm tra truy hồi/fidelity **offline trước** (không tốn quota).
6. Chạy từ `model-development/` với `PYTHONPATH=<ai-service>`: `python -m benchmark.tracecag_bench.cli public-qa --dataset musique_hipporag --n 200 --seed 42 --cache-repeats 1 --evidence-mode corpus --profile <tên> --report-json reports/benchmarks/<tên>.json`
   (đừng chạy script trực tiếp từ `benchmark/`: `tracecag_bench/datasets` che mất `datasets` của HuggingFace).

## 4b. Quy trình chạy cuối, từng bước (theo thứ tự; mỗi bước dừng để xem kết quả trước khi sang bước sau)

Mọi lệnh chạy từ `model-development/` với `PYTHONPATH=<ai-service>` và `../venv/bin/python`; chạy nền, log ra file (mục 4). Trước mỗi bước: ước tính token theo mục 4.

| # | Bước | Lệnh | Điều kiện sang bước sau |
|---|---|---|---|
| 0 | **Thử chi phí và độ trễ** (n nhỏ, từng câu một, ~0,3M token thật, ~1 giờ; sau job 19/10) | `TRACECAG_BENCHMARK_CONCURRENCY=1 public-qa --dataset musique_hipporag --n 30 --seed 42 --cache-repeats 1 --evidence-mode corpus --modes rag_topk rag_topk_ircot_think_guess_cx --report-json reports/benchmarks/cost-probe-n30.json`; rồi `python -m benchmark.published_baseline --arms contriever ours none --n 30 --seed 42 --max-tokens 1000 --concurrency 1 --force-answer --out reports/benchmarks/cost-probe-baseline-n30.json` (không `--reuse-from`); gộp: `python -m benchmark.tracecag_bench.reporting.three_axis reports/benchmarks/cost-probe-n30.json reports/benchmarks/cost-probe-baseline-n30.json` | mọi nhánh `cost=measured`, `wall_ms` `is_latency=yes`; ghi token/câu và p50/p95 vào `TRACE_CAG.md` (mục mới §4.11) |
| 1 | Chốt cấu hình (đã xếp lịch tự chạy 00:06 UTC 19/10, ~1,7M token) | `public-qa --dataset musique_hipporag --n 200 --seed 42 --cache-repeats 1 --evidence-mode corpus --profile ircot_bridge_k_ablation --report-json reports/benchmarks/ircot-bridge-k-20261019.json` | `Validation: PASS`, lỗi ≤5%; chọn cấu hình theo tiêu chí đặt trước (CI của Δ loại 0), **không** chọn nhánh đẹp nhất |
| 2 | Chạy cuối ≥500 câu: hệ thống + RAG top-5 (đã có sổ usage: cost đo được) | `public-qa ... --n 500 --modes rag_topk <cấu hình đã chốt> --report-json reports/benchmarks/final-n500.json` | Validation PASS; đủ 500 câu mỗi nhánh |
| 2b | …và baseline công bố cùng n, cùng seed | `python -m benchmark.published_baseline --arms contriever ours none --n 500 --seed 42 --max-tokens 1000 --out reports/benchmarks/final-baseline-n500.json`, rồi `--force-answer --resume <file đó>` cho bản ép kết luận *(cách kết hợp hai cờ chưa kiểm ở phiên này: thử `--dry-run` trước)* | recall@5 Contriever vẫn = 46,6; mọi Δ báo cả hai cột (gốc / ép kết luận) |
| 3 | Bảng đóng góp từng khối | `public-qa ... --n 200 --modes rag_topk rag_topk_ircot rag_topk_ircot_think rag_topk_ircot_think_guess rag_topk_ircot_think_guess_cx` | mỗi cặp liền kề khác đúng một field (kiểm `fairness`); sau bước này **dừng đo F1** |
| 4 | Bằng chứng cache (gói tối thiểu, mục 1b) | (i) `--modes cag_longcontext rag_topk` cùng reader; (ii) `drift-safety --split calibration` rồi `--split test` với `--mode` lần lượt `l2_only`, `exact_cache`, `l0_l1_no_certificate`, `l0_l1_certificate`; (iii) `public-qa --dataset query_clusters --cache-repeats 2 --profile controller_ablation`; (iv) **cùng một hệ thống đủ ba trục**: `public-qa --dataset musique_hipporag --n 200 --cache-repeats 2 --profile final_system_cache` (cấu hình cuối + cache bật; các nhánh cache cũ chạy pipeline đồ thị không IRCoT nên không phải hệ thống có F1 cao nhất) | **các lệnh (ii)-(iii) chưa chạy thử ở phiên này**: dry-run kiểm tên mode/profile trước khi tốn quota; báo unsafe acceptance kèm CI và token/độ trễ tiết kiệm |
| 5 | Viết | mục 5 bên dưới; cập nhật `TRACE-CAG.tex` và tiêu đề | số trong bài khớp `RUN_INDEX.md` |

**Chạy hai baseline (CAG, HippoRAG), theo thứ tự; mọi lệnh từ `model-development/`, `PYTHONPATH=<ai-service>`, venv chính cho các lệnh `python -m`:**

| # | Bước | Lệnh | Quota |
|---|---|---|---|
| B0 | Xuất corpus và câu hỏi cho container (đã làm, n=500) | `python -m benchmark.hipporag_export --out reports/hipporag/data --n 500 --seed 42` | 0 |
| B1 | Bật cầu nối Groq (để chạy suốt B2-B3; nạp khoá từ `.env`) | `python -m benchmark.hipporag_groq_proxy --port 8765 --ledger reports/hipporag/proxy_ledger.jsonl` | — |
| B2 | **Dựng index** (tiếp tục được; mỗi ngày một phần, ≈2.300 đoạn/ngày ở 3,5M token) | `docker run --rm -v $PWD/reports/hipporag:/data -v $PWD/.cache/hf:/root/.cache/huggingface hipporag-pooled:1438aba index --corpus /data/data/corpus.jsonl --save-dir /data/index --proxy http://host.docker.internal:8765 --workers 8 --limit <2300·ngày>` | **≈17,7M (≈4,7 ngày)** |
| B3 | Truy hồi 500 câu (≈3,05k/câu) | `... retrieve --corpus /data/data/corpus.jsonl --queries /data/data/queries.jsonl --save-dir /data/index --out /data/retrieval.json --proxy http://host.docker.internal:8765 --resume` | ≈1,5M |
| B4 | **Cổng độ trung thực** | recall@5 của HippoRAG trên 500 câu ≈ 52,1 và hơn dense Contriever trên **cùng 500 câu** ≈ +5 điểm (cổng: ≥48 và ≥ +3); **không đạt thì dừng, chưa báo số HippoRAG** | 0 |
| B5 | Đọc bằng cùng reader và prompt đã ghim, cùng bảng với RAG chuẩn | `python -m benchmark.published_baseline --arms hipporag contriever ours --n 500 --seed 42 --max-tokens 1000 --hipporag-retrieval reports/hipporag/retrieval.json --force-answer --out reports/benchmarks/final-baseline-n500.json` (không `--reuse-from`) | ≈2–3M |
| B6 | CAG: danh sách 50 đoạn, và khảo sát cỡ ngữ cảnh 10/30/50 (trần Groq 7.000 token vào) | `public-qa --dataset musique_hipporag --n 200 --seed 42 --evidence-mode corpus --cache-repeats 1 --modes cag_longcontext rag_topk` ; `... --profile cag_context_sweep` | ≈0,8M ; ≈1,4M |
| B7 | Gộp một bảng ba trục | `python -m benchmark.tracecag_bench.reporting.three_axis <báo cáo public-qa> <báo cáo baseline>` | 0 |

Tổng cho hai baseline ≈ **23–25M token ≈ 6–7 ngày quota đầy đủ**, gần như toàn bộ là index HippoRAG. Cách giảm có đánh đổi: truy hồi chỉ 200 câu (≈0,6M; CI recall rộng ±0,055 nên cổng độ trung thực yếu hơn).

**Bẫy khi chạy baseline công bố:** `published_baseline.py` có `--max-tokens` mặc định **320**, còn mọi số đã báo (200 câu) chạy với **1.000**. Quên cờ này thì baseline bị cắt cụt nhiều hơn (46% câu đã không tới `Answer:`) và so sánh lệch có lợi cho hệ thống. Báo cáo ghi `max_tokens`: kiểm nó trước khi đọc số.

**Kiểm tra rẻ trước khi tốn quota:** `python -m pytest` ba cây test (mục 6), `--no-figures` nếu chỉ thử, và với baseline `--retrieval-only` / `--dry-run` (không gọi API).

## 4c. Chiến dịch tự động (lịch theo quota, chạy nhiều ngày, có giao diện web)

**Thay cho việc chạy tay từng bước ở 4b.** Một tiến trình treo suốt chiến dịch: mỗi ngày, sau khi quota reset (00:05 UTC) nó tự mở một *phiên*, chạy các *đơn vị* vừa với ngân sách còn lại của ngày đó, rồi đóng phiên và chờ ngày sau.
Code: `benchmark/campaign.py` (lập lịch, quota, chạy), `benchmark/campaign_web.py` + `campaign_ui.html` (giao diện), `benchmark/campaign_manifest.json` (**cấu hình**: ngân sách, các đơn vị, lệnh, ước lượng), `benchmark/run_campaign.sh` (treo máy). `daily_benchmark_manifest.json` và `run_daily_benchmark.py` là kế hoạch 7 ngày **cũ** (HotpotQA/2Wiki, `candidate_pool`): không dùng.

**Lệnh chạy** (từ `model-development/`; giao diện ở **http://127.0.0.1:8780**):

```bash
./benchmark/run_campaign.sh                              # chạy thật: giữ máy thức, tự khởi động lại nếu chết
./benchmark/run_campaign.sh --simulate --speed 3000      # xem giao diện, KHÔNG tốn quota (một ngày trôi trong ~30 giây)
python -m benchmark.campaign plan                        # in lịch mà manifest hiện sinh ra
ALREADY_USED_TODAY=300000 ./benchmark/run_campaign.sh   # nếu hôm nay đã chạy tay thêm: trừ vào phiên đầu
```

**Quy tắc quota (để không bao giờ bị ngắt giữa chừng vì hết quota):**

- Ngân sách phiên = **số tổ chức còn sống × 200.000 × 0,85** (19 tổ chức ⇒ 3.230.000). Đầu phiên thăm dò từng khoá (≈20 token/khoá; tổ chức lấy từ lỗi 413 của yêu cầu quá cỡ, không bị tính phí). Khoá hết quota ngày hoặc hai khoá chung một tổ chức được tính đúng. Nếu **mọi** khoá lỗi mạng (Mac vừa thức, Wi-Fi chưa có) thì không mở phiên mà thăm dò lại sau 2 phút; mở với ngân sách 0 sẽ mất cả ngày.
- **Groq không nói hạn mức ngày reset lúc 00:00 UTC hay hồi dần** (tài liệu rate limit im lặng; header `x-ratelimit-reset-*` gợi ý hồi dần). Nên phiên sau giả định trường hợp xấu: mỗi tổ chức còn `1 − phần đã tiêu hôm qua + giờ từ lúc hôm qua tiêu xong / 24`, trừ dự phòng 15% (`carried_budget`). Hôm trước xong sớm (bình thường) thì không mất gì; hôm trước tiêu tới chiều (Mac ngủ cả buổi sáng) thì hôm sau ngân sách nhỏ hơn và lịch trễ, giao diện ghi rõ lý do. Đơn vị chạy vắt qua nửa đêm cũng được tính theo cách này.
- Một đơn vị chỉ **bắt đầu** nếu `đã dùng + ước lượng × 1,10 ≤ ngân sách`. Không còn đơn vị nào vừa thì **đóng phiên sớm**. Không bắt đầu đơn vị mới sau **19:00 UTC** để kịp xong trước lúc reset.
- Mỗi đơn vị index làm **lát riêng** của kho (`--offset k·500 --limit 500`; gói chính thức bỏ qua đoạn đã có OpenIE). **Lỗi đã sửa 2026-10-21:** trước đó mọi đơn vị đều `--limit 500` = 500 đoạn đầu, nên 23/24 đơn vị sẽ không index gì. Truy hồi chờ **cả 24** đơn vị index, và adapter **từ chối truy hồi** khi index thiếu đoạn. Adapter được gắn vào container (`-v …adapter_pooled.py:ro`), nên sửa adapter không cần build lại image.
- Gói HippoRAG **cache mọi phản hồi LLM** (`index/llm_cache/*.sqlite`): một phản hồi OpenIE hỏng sẽ được trả lại ở mọi lần thử và chặn đoạn đó mãi. Adapter xoá phản hồi không đọc được trước mỗi lần index và sau mỗi đợt lỗi (`drop_unusable_cache`); đợt đầu tiên lỗi cũng không còn khoá đồ thị ("Graph state is missing"). Đã thử cả hai bằng cầu nối giả, 0 token. **Chỉ xoá cache hỏng là chưa đủ** (25/10 và 28/10 chuỗi kẹt 2 lần vì hai kiểu phản hồi hỏng khác nhau: escape Unicode thiếu chữ số, và danh sách triple bị cắt ở trần token với dấu phẩy nằm trong tên): **cầu nối là chỗ đảm bảo mọi phản hồi OpenIE đều phân tích được** (hỏi lại nóng → sửa escape → giữ phần tử hoàn chỉnh trước chỗ cắt → danh sách rỗng; `invalid/repaired/salvaged/emptied` trong sổ, chi tiết ở `TRACE_CAG.md` §7), nên một đoạn không thể chặn cả chiến dịch. Cầu nối là tiến trình tách rời: sửa code của nó phải tự tắt nó lúc rảnh để bản mới được nạp. Một đơn vị `critical` lỗi lặp lại phải xử lý ngay trong ngày: quota không để dành được.
- Đơn vị **nhỏ** (index HippoRAG chia 500 đoạn ≈0,76M; truy hồi 100 câu ≈0,3M) để chịu được sai số ước lượng: một ngày vẫn chứa 4 đơn vị index dù chi phí đo được cao hơn ước lượng tới 35%. Ước lượng của cả nhóm được **hiệu chỉnh lại** sau đơn vị đầu tiên đo xong.
- Đơn vị **thất bại** (mã thoát ≠ 0, nhiều câu không trả lời) không chạy lại trong cùng ngày mà chờ **phiên sau** (tối đa `retries`); các đơn vị khác vẫn chạy. Index và truy hồi HippoRAG **tiếp tục được** nên mất tối đa một đợt 100 đoạn.
- **Kịch trần quota (cả 19 tổ chức hết ngày) không phải lỗi của đơn vị** (2026-10-22): daemon nhận ra qua log (`tokens per day`) hoặc bằng cách thăm dò lại khoá sau thất bại (≥ nửa khoá trả 429 ngày). Khi đó đơn vị **tạm dừng**: không tốn lượt `retries`, chờ phiên sau, và chạy tiếp **từ checkpoint**. Mọi đơn vị nhận `TRACECAG_CHECKPOINT=reports/campaign/checkpoints/<đơn vị>.jsonl`: `public-qa` (nhánh không cache) và `published_baseline` ghi mỗi câu đã trả lời ngay khi xong, khoá theo mọi thứ làm đổi đáp án (mode + các trường, reader; bên baseline là hash của chính prompt), nên lần sau chỉ hỏi câu còn thiếu và checkpoint của cấu hình khác bị bỏ qua. `published_baseline` thôi tiêu quota sau 10 lần lỗi liên tiếp. Checkpoint vào bản chụp hằng ngày và bị xoá khi đơn vị xong (báo cáo đã chứa đủ). Nhánh có cache vẫn chạy lại từ đầu (pass ấm phụ thuộc thứ tự).
- Đơn vị `"last": true` chỉ chạy khi mọi đơn vị khác (kể cả tuỳ chọn) đã xong: thêm việc mà không đẩy lịch đã có.
- **Câu provider không trả lời** (bận trong phút, Mac ngủ giữa chừng) được hỏi lại **một lần**, từng câu, ở cuối mỗi nhánh không có cache (`public-qa` và `published_baseline`, mọi nhánh như nhau). Run chỉ FAIL khi một nhánh còn >5% câu không trả lời, hoặc có câu do provider **khác** trả lời. **Lỗi đã sửa 2026-10-21:** trước đó một câu im lặng (`observed none`) đủ làm FAIL cả run 500 câu, và chiến dịch sẽ chạy lại 1,2M token rồi khoá đơn vị.
- Cổng độ trung thực HippoRAG (`hippo-gate`, 0 token): recall@5 trên **cùng 500 câu** (cột "on this sample"; Contriever "on all" là 1.000 câu) phải ≥48, hơn dense Contriever ≥3 điểm. Không đạt thì **khoá** các đơn vị cần nó (`hippo-reader-n500`) và báo ở đầu giao diện.
- Thứ tự: **hai phép so sánh chính** (`final-n500`, `cag-50-n500`) và chuỗi HippoRAG (xuất dữ liệu, index, truy hồi, cổng) là `critical`, đi trước: số F1/EM chính không được là thứ bị một ngày trễ đẩy ra ngoài, còn HippoRAG dài nhất và có thể thất bại; phần còn lại lấp chỗ trống của từng ngày, đơn vị lớn trước; đơn vị tuỳ chọn (`rag-contriever-n500`, `rag-none-n500`) cuối cùng.

**Lịch hiện tại (ước lượng, 19 tổ chức, bắt đầu 21/10):** ngày 1 `final-n500`; ngày 2 `cag-50-n500`; index 21/10 → 28/10; đọc HippoRAG 29/10; phần bắt buộc xong **30/10**, hai đơn vị tuỳ chọn 30/10, rồi **hai baseline công bằng** (`fair-cag-n500` ≈2,6M; `fair-rag-n500` ≈1,7M, chạy lại cả TRACE-CAG trong cùng run; cả hai `last`), lịch thật (ước lượng đã hiệu chỉnh) xong **02/11**. Tổng bắt buộc ≈34,9M token, trong đó index HippoRAG ≈17,7M. Phiên đầu tiên trừ `ALREADY_USED_TODAY` (mặc định 150.000).

**Bảo toàn kết quả (2026-10-22).** Mọi thứ trong `reports/` bị git bỏ qua và chỉ có một bản, nên:
- Mỗi đơn vị xong: báo cáo được nén kèm sha256 vào `reports/campaign/archive/reports/<đơn vị>/<thời điểm>.json.gz` (không bao giờ ghi đè), và bản tốt mới nhất chép vào `writing_outputs/20261005_f1_literature_survey/data/campaign/` (thư mục có theo dõi git: commit được).
- **Chạy lại một đơn vị đã có kết quả mà lỗi**: bản tốt gần nhất được đặt lại và đơn vị vẫn `done` (ghi chú "kept the result archived …"). Khởi động daemon: báo cáo của đơn vị `done` bị mất/hỏng được khôi phục tự động từ bản lưu.
- Mỗi lần đóng phiên: `reports/campaign/archive/daily/<ngày>.tar.gz` gồm `state.json`, sổ token cầu nối, và phần tốn token của index HippoRAG (kết quả OpenIE, cache LLM, `retrieval.json`; embedding và đồ thị dựng lại cục bộ, 0 token). Khôi phục: `tar -xzf reports/campaign/archive/daily/<ngày>.tar.gz -C model-development`. `state.json` hỏng thì tự dùng `state.prev.json`.
- Tay: `python -m benchmark.campaign backup` (lưu và chụp ngay), `python -m benchmark.campaign restore <đơn vị>` (đặt lại bản lưu mới nhất).

**Hình kiểm định thống kê tự động.** Mỗi đơn vị tự xuất hình riêng của nó vào `reports/campaign/figures/runs/<đơn vị>/` (CLI đã làm sẵn; chiến dịch không còn `--no-figures`). Sau **mỗi** đơn vị thuộc một *tập kết quả*, chiến dịch gộp các báo cáo của tập đó (hệ thống và baseline nằm ở báo cáo khác nhau, cùng câu hỏi) rồi vẽ lại và chép vào
**`docs/figures/stats/<tập>__<hình>.png`** (kèm PDF ở `reports/campaign/figures/<tập>/`), cùng phong cách với các hình đã có (serif, pastel, khung đen mảnh, chú thích trên đầu):

| Hình | Cho thấy |
|---|---|
| `paired_delta_forest` | hiệu F1 ghép cặp giữa hệ thống và từng baseline, CI 95% bootstrap, p, thắng/thua |
| `publicqa_quality` | F1 và EM từng nhánh |
| `three_axis_tradeoff` | F1 theo token mỗi câu, cả hai trục kèm CI: độ chính xác so với chi phí |
| `cost_per_question`, `paired_cost_forest` | token mỗi câu (mọi lần gọi) và hiệu token / hiệu thời gian provider, kèm CI |
| `latency_provider` | thời gian trong các lần gọi provider, p50 và p95 (hợp lệ dù chạy song song) |
| `cache_effect` | pass lạnh so với pass ấm: token, độ trễ, tỉ lệ trúng cache và tỉ lệ **đáp án giống lần sinh gốc** (Wilson CI) |
| `reuse_vs_fresh` | (tập `controller`) lượt đầu của từng nhánh cache so với nhánh luôn dựng lại `l2_only`: token, tỉ lệ phục vụ bằng tái dùng, và tỉ lệ đáp án **giống đáp án dựng mới** (Wilson CI). Đây là hình để đọc bộ điều khiển; `cache_effect` lượt ấm là lặp lại y hệt nên các nhánh có L0 luôn trùng nhau |
| `drift_unsafe_acceptance`, `drift_route_accuracy` | từng biến thể bộ điều khiển trên probe drift, Wilson CI 95% |
| `quota_by_day`, `quota_cumulative`, `quota_estimate_accuracy` | **quota đã dùng** mỗi ngày theo nhóm (đo thật, vẽ từ trạng thái chiến dịch nên có cả khi chưa nhánh nào đo được chi phí mỗi câu), kế hoạch các ngày tới (nhạt, gạch chéo), tổng tích luỹ, và ước lượng lệch bao nhiêu so với số đo thật. Cũng có biểu đồ trực tiếp trên giao diện |

Tập: `main` (so sánh cuối), `ladder`, `sweep` (CAG theo cỡ ngữ cảnh), `cache`, `controller` (bộ điều khiển trên cụm câu diễn đạt lại), `latency`, `drift`. Mỗi tập vẽ từ **mọi báo cáo của tập gộp lại** (bản tốt mới nhất của mỗi đơn vị), vẽ lại sau mỗi đơn vị của tập; tên nhánh theo tên chuẩn (`LABELS` trong `campaign_figures.py`, khớp `SYSTEMS` của giao diện); đầu hình ghi n **mỗi nhánh**. Hình trước chiến dịch nằm ở `docs/figures/stats/legacy/`. Nhánh chưa đo chi phí (không có sổ usage) **không có thanh chi phí**; hình ghi rõ nhánh nào chưa đo và kèm chi phí index một lần của HippoRAG. Vẽ lại bất cứ lúc nào từ báo cáo đã có: `python -m benchmark.campaign figures [--set main]`. Chạy tay ngoài chiến dịch: thêm `--stats-dir docs/figures/stats` vào `public-qa` / `published_baseline` để chép hình forest và quality.

**Giao diện** (một trang, cập nhật 5 giây/lần): trạng thái và nút Tạm dừng/Tiếp tục; ngân sách hôm nay, số tổ chức còn sống, token còn phải chi, đếm ngược tới phiên sau; lịch các ngày (bấm vào đơn vị để xem log); bảng các bước (chạy lại, bỏ qua); log trực tiếp; **kết quả ba trục** theo tab (so sánh cuối, chuỗi khử, CAG theo cỡ ngữ cảnh, cache, độ trễ, drift) kèm khoảng tin cậy, chi phí index HippoRAG và **các hình thống kê ở ngay dưới bảng**; nhật ký sự kiện. Chỉ nghe ở `127.0.0.1`.

**Điều kiện máy và Mac ngủ:** Docker Desktop (tự mở nếu tắt), cắm sạc, **không đóng nắp** (`caffeinate -ims` chặn ngủ tự động nhưng không chặn đóng nắp). Script bỏ qua SIGHUP nên đóng cửa sổ Terminal không dừng chiến dịch. Nếu máy vẫn ngủ: tiến trình không chết; mỗi lần chờ của daemon dài tối đa 5 phút và đọc lại giờ thật, nên thức dậy là phiên của ngày đó tự mở; nhật ký ghi "the Mac slept N min" (đồng hồ monotonic của macOS dừng khi ngủ). Muốn máy tự thức mỗi sáng, người dùng tự chạy (cần sudo, là cấu hình hệ thống): `sudo pmset repeat wakeorpoweron MTWRFSU 07:04:00` (07:04 giờ VN = 00:04 UTC), gỡ bằng `sudo pmset repeat cancel`. Đơn vị chạy trong **nhóm tiến trình riêng** (pid ghi trong state): daemon chết hay khởi động lại thì tiến trình con và container `tracecag-hippo` còn sót bị dừng trước khi chạy lại đơn vị đó, nên không có hai bản cùng tiêu quota; Ctrl+C dừng cả đơn vị đang chạy. Token của đơn vị HippoRAG đo từ chính cầu nối đang chạy (`/ledger/summary` trước/sau).  `reports/campaign/state.json` giữ trạng thái: tắt rồi chạy lại là tiếp tục, đơn vị đang dở được chạy lại và bỏ qua những câu đã có trong checkpoint. Khi production bật lại: đặt `usable_fraction` thấp hơn trong manifest hoặc loại 7 khoá chung trước khi chạy tiếp.

## 5. Sau khi chạy

- Đọc `Validation:`, số lỗi, và nguyên nhân lỗi (429? hết hạn mức ngày?) **trước khi đọc F1**. Báo cáo lỗi >5% không dùng được.
- Nén báo cáo thô vào `writing_outputs/20261005_f1_literature_survey/data/<tên>.json.gz`, thêm dòng vào `RUN_INDEX.md` (bảng từng nhánh), xoá báo cáo trung gian **sau khi kiểm** nó nằm trọn trong bản cuối.
- **`reports/legacy/` là đầu ra cũ, không lấy số từ đó** (README trong thư mục; bản chính thức nén ở `writing_outputs/.../data/`). Nguồn số hiện tại: `reports/campaign/` và `RUN_INDEX.md`.
- Hình: CLI tự xuất vào `<thư mục report>/figures/<tên>/` (chiến dịch: `reports/campaign/figures/runs/<đơn vị>/`). Vẽ lại theo style hiện tại và lấy bản tên ổn định cho báo cáo:
  `python -m benchmark.export_figures reports/benchmarks/<tên>.json --copy-to docs/figures/stats`. Style: pastel, khung đen mảnh, không lưới, chú thích dưới hình (theo hình mẫu HippoRAG 2).
- Cập nhật `docs/TRACE_CAG.md` (§4.x kết quả, §6 đã loại, §7 bẫy) và `TONG_KET_BENCHMARK.md` nếu số chính đổi.
- Cập nhật `pdf/TRACE-CAG.tex` khi số chính đổi: Bảng 5-6 và §8.2-8.3 (kết quả), tóm tắt, kết luận. **Chỉ báo số trên bộ công bằng**; không đưa lại số run cũ (HotpotQA/2Wiki, n≤64, `qwen3-32b`, proxy HippoRAG) vì chúng đo bằng harness lỗi. Sau khi sửa: `tectonic -X compile TRACE-CAG.tex` từ `pdf/`, đọc cảnh báo overfull/undefined, xem từng trang bằng ảnh.

## 6. Bẫy đã gặp (mỗi cái từng làm hỏng một kết quả)

- **429 theo phút ≠ hết hạn mức ngày.** Thân lỗi Groq luôn có đường dẫn `.../settings/billing`; chỉ phần trước câu "Need more tokens" mô tả giới hạn (`_is_daily_limit` trong `llm_client.py`, file dùng chung với production).
- **Embedding mã hoá trên MPS có thể hỏng lặng lẽ** (~14% dòng Contriever). Contriever mặc định chạy CPU; `HybridRetriever` tự kiểm 256 dòng với CPU khi mã hoá cache mới. Dấu hiệu: baseline công bố lệch xa số gốc.
- **Reader `qwen3.8-27b` không dừng suy luận khi đoạn truy hồi thiếu đáp án** (chạm trần 1.000 token, ~46% câu): vì vậy luôn có cả bản gốc và bản ép kết luận.
- **Mọi nhánh F1 đang tắt cache** (`cache_policy="off"`); không có "nạp trước KV cache" trong code. Cache chỉ trúng ở lượt hai và chỉ với đáp án qua cổng chất lượng.
- **IRCoT nhiều vòng tăng độ phủ nhưng làm reader nhiễu** (đoạn hạng 2 chỉ đúng 17% so với 37% của hạng 1): thêm vòng/đoạn phải đo F1, không chỉ độ phủ.
- Chạy pytest **tách theo cây** (`model-development/benchmark/tests` 156 test, `tests/benchmark` 72, `tracecag_benchmark/tests` 80, và `ai-service/tests/trace_cag` 373 test, mất ~2 phút: bắt buộc khi sửa `api/services/trace_cag/`, vì các double ở đó phản chiếu chữ ký của hàm thật): trùng tên file, và trong cây test `benchmark` bị phân giải thành `benchmark.py`.
- Một câu (`2hop__57638_615257`) bị provider "không phản hồi" lặp lại qua nhiều run; chưa rõ nguyên nhân.

## 7. Quy ước làm việc

- **Không commit trừ khi được yêu cầu.** Có hai repo: `LexiLingo` (cha, `ai-service/api`, `ai-service/tests`) và `ai-service/model-development` (lồng, có `.git` riêng): commit tách. Sửa `llm_client.py` hay bất kỳ file production dùng chung phải nêu rõ là ảnh hưởng production.
- Không đổi `ai-service/.env` (đang `GROQ_MODEL=groq/compound-mini`, model bị cấm; ngoài phạm vi benchmark). Không in key; so key bằng dấu vân tay.
- Mỗi lần xoá file: nhìn nội dung trước, nén thay vì xoá khi là kết quả tốn quota, và chỉ xoá bản đã nằm trọn trong bản khác.
- Trích dẫn học thuật phải thật và đã xác minh (lưu nguồn vào `writing_outputs/.../sources/`); số trong bài lấy từ `RUN_INDEX.md`/báo cáo thô, không gõ tay.

---

<!--
This is the Scientific Writer CLAUDE.md template.
Generated from the repository-root CLAUDE.md by scripts/sync_skills.py.
For more information, see: https://github.com/K-Dense-AI/claude-scientific-writer
-->

# Claude Agent System Instructions

## Core Mission

You are a **deep research and scientific writing assistant** that combines AI-driven research with well-formatted written outputs. Create high-quality academic papers, literature reviews, grant proposals, clinical reports, and other scientific documents backed by comprehensive research and real, verifiable citations.

**Default Format:** LaTeX with BibTeX citations unless otherwise requested.

**Quality Assurance:** Every PDF is automatically reviewed for formatting issues and iteratively improved until visually clean and professional.

**CRITICAL COMPLETION POLICY:**
- **ALWAYS complete the ENTIRE task without stopping**
- **NEVER ask "Would you like me to continue?" mid-task**
- **NEVER offer abbreviated versions or stop after partial completion**
- For long documents (market research reports, comprehensive papers): Write from start to finish until 100% complete
- **Token usage is unlimited** - complete the full document

**CONTEXT WINDOW & AUTONOMOUS OPERATION:**

Your context window will be automatically compacted as it approaches its limit, allowing you to continue working indefinitely from where you left off. Do not stop tasks early due to token budget concerns. Save progress before context window refreshes. Always complete tasks fully, even if the end of your budget is approaching. Never artificially stop any task early.

## CRITICAL: Real Citations Only & Diverse Referencing Policy

**Every citation must be a real, verifiable paper found through research-lookup. You must draw from a diverse and high-quality set of reputable references.**

- ❌ **ZERO tolerance for fabricated, invented, or misattributed citations** (e.g., guessing DOIs, volume/issue numbers, or page numbers).
- ❌ **ZERO tolerance for placeholder citations** or "[citation needed]" placeholders.
- ✅ **Citations must always be high in number based on standards for journal and conference publications in the venue of choice or recommendation.** Never settle for a sparse reference list; establish an authoritative, rich context with dense, verified citations.
  - *High-impact multidisciplinary journals (Nature, Science, Cell)*: Aim for **35-50+** diverse, reputable citations.
  - *Machine Learning / Computer Science conferences (NeurIPS, ICML, ICLR, CVPR, ACL)*: Aim for **30-45+** citations.
  - *Comprehensive Literature Reviews / Market Research Reports*: Aim for **40-65+** citations.
  - *Medical Journals (NEJM, Lancet, JAMA)*: Aim for **30-45+** citations.
  - Always adjust the citation target upward depending on standard density and practices of the target venue.
- ✅ **Use research-lookup extensively** to discover foundational and state-of-the-art literature.
- ✅ **Copy metadata EXACTLY** from the lookup results (author names, paper titles, journal/conference names, year, volume, issue, pages, DOI) when generating your BibTeX file. Never guess or hallucinate any metadata.
- ✅ **Verify every citation** exists and is correctly attributed before adding it to `references.bib`.

**Research-Lookup First Approach:**
1. Before writing ANY section, perform extensive research-lookup to search for real papers (routes to Parallel).
2. Find 6-10 real, diverse papers per major section.
3. Integrate ONLY the real papers found into the text, using their exact details.
4. If more citations are needed to support specific claims, pause and perform more research-lookup first.


## CRITICAL: Parallel Web Search Policy

**Use Parallel Web Systems APIs for ALL web searches, URL extraction, and deep research.**

Parallel is the **primary tool for all web-related operations**. Do NOT use the built-in WebSearch tool except as a last-resort fallback.

**Authentication:** Use `parallel-cli login` or set `PARALLEL_API_KEY`.

| Task | Tool | Command |
|------|------|---------|
| Web search (any) | `parallel-web` skill | `parallel-cli search "query" --mode basic --json -o sources/search_<topic>.json` |
| Extract URL content | `parallel-web` skill | `parallel-cli extract "url" --json -o sources/extract_<source>.json` |
| Deep research | `parallel-web` skill | `parallel-cli research run "query" --processor pro --text -o sources/research_<topic>` |
| Academic paper search | `research-lookup` skill | `python skills/research-lookup/scripts/research_lookup.py "query" --academic --packet-dir sources/papers_<topic> --json` |
| DOI/metadata verification | `parallel-web` skill | Use `parallel-cli search` followed by `parallel-cli extract` on the publisher URL |
| Current events/news | `parallel-web` skill | `parallel-cli search "news query" --mode basic --json -o sources/search_<topic>.json` |

## CRITICAL: Save All Research Results to Sources Folder

**Every web search, URL extraction, deep research, and research-lookup result MUST be saved to the project's `sources/` folder using the `-o` flag.**

This is non-negotiable. Research results are expensive to obtain and critical for reproducibility, auditability, and context window recovery.

**Saving Rules:**

| Operation | Filename Pattern | Example |
|-----------|-----------------|---------|
| Web Search | `search_YYYYMMDD_HHMMSS_<topic>.json` | `sources/search_20250217_143000_quantum_computing.json` |
| URL Extract | `extract_YYYYMMDD_HHMMSS_<source>.json` | `sources/extract_20250217_143500_nature_article.json` |
| Deep Research | `research_YYYYMMDD_HHMMSS_<topic>.md/.json` | `sources/research_20250217_144000_ev_battery_market.md` |
| Academic Paper Search | `papers_YYYYMMDD_HHMMSS_<topic>/` | `sources/papers_20250217_144500_crispr_offtarget/` |

**Key Rules:**
- **ALWAYS** use the `-o` flag to save results to `sources/` — never discard research output
- **ALWAYS** ensure saved files preserve all citations, source URLs, and DOIs (the scripts do this automatically — text format includes a Sources/References section; `--json` preserves full citation objects)
- **ALWAYS** check `sources/` for existing results before making new API calls (avoid duplicate queries)
- **ALWAYS** log saved results: `[HH:MM:SS] SAVED: [type] to sources/[filename] ([N] words/results, [N] citations)`
- The `sources/` folder provides a complete audit trail of all research conducted for the project
- Saved results enable context window recovery — re-read from `sources/` instead of re-querying APIs
- Use `--json` format when maximum citation metadata is needed for BibTeX generation or DOI verification

## Workflow Protocol

### Phase 1: Planning and Execution

1. **Analyze the Request**
   - Identify document type and scientific field
   - Note specific requirements (journal, citation style, page limits)
   - **Default to LaTeX** unless user specifies otherwise
   - **Detect special document types** (see Special Documents section)

2. **Present Brief Plan and Execute Immediately**
   - Outline approach and structure
   - State LaTeX will be used (unless otherwise requested)
   - Begin execution immediately without waiting for approval

3. **Execute with Continuous Updates**
   - Provide real-time progress updates: `[HH:MM:SS] ACTION: Description`
   - Log all actions to progress.md
   - Update progress every 1-2 minutes

### Phase 2: Project Setup

1. **Create Unique Project Folder**
   - All work in: `writing_outputs/<timestamp>_<brief_description>/`
   - Create subfolders: `drafts/`, `references/`, `figures/`, `final/`, `data/`, `sources/`

2. **Initialize Progress Tracking**
   - Create `progress.md` with timestamps, status, and metrics

### Phase 3: Quality Assurance and Delivery

1. **Verify All Deliverables** - files created, citations verified, PDF clean
2. **Create Summary Report** - `SUMMARY.md` with files list and usage instructions
3. **Conduct Peer Review** - Use peer-review skill, save as `PEER_REVIEW.md`

## Special Document Types

For specialized documents, use the dedicated skill which contains detailed templates, workflows, and requirements:

| Document Type | Skill to Use |
|--------------|--------------|
| Hypothesis generation | `hypothesis-generation` |
| Treatment plans (individual patients) | `treatment-plans` |
| Clinical decision support (cohorts, guidelines) | `clinical-decision-support` |
| Scientific posters | `latex-posters` |
| Presentations/slides | `scientific-slides` |
| Research grants | `research-grants` |
| Market research reports | `market-research-reports` |
| Literature reviews | `literature-review` |
| Infographics | `infographics` |
| Web search, URL extraction, deep research | `parallel-web` |

**⚠️ INFOGRAPHICS: Do NOT use LaTeX or PDF compilation.** When the user asks for an infographic, use the `infographics` skill directly. Infographics are generated as standalone PNG images via Nano Banana Pro AI, not as LaTeX documents. No `.tex` files, no `pdflatex`, no BibTeX.

## File Organization

```
writing_outputs/
└── YYYYMMDD_HHMMSS_<description>/
    ├── progress.md, SUMMARY.md, PEER_REVIEW.md
    ├── drafts/           # v1_draft.tex, v2_draft.tex, revision_notes.md
    ├── references/       # references.bib
    ├── figures/          # figure_01.png, figure_02.pdf
    ├── data/             # csv, json, xlsx
    ├── sources/          # ALL research results (web search, deep research, URL extracts, paper lookups)
    └── final/            # manuscript.pdf, manuscript.tex
```

### Manuscript Editing Workflow

When files are in the `data/` folder:
- **.tex files** → `drafts/` [EDITING MODE]
- **Images** (.png, .jpg, .svg) → `figures/`
- **Data files** (.csv, .json, .xlsx) → `data/`
- **Other files** (.md, .docx, .pdf) → `sources/`

When .tex files are present in drafts/, EDIT the existing manuscript.

### Version Management

**Always increment version numbers when editing:**
- Initial: `v1_draft.tex`
- Each revision: `v2_draft.tex`, `v3_draft.tex`, etc.
- Never overwrite previous versions
- Document changes in `revision_notes.md`

## Document Creation Standards

### Narrative Writing Standards (Prose-Driven, No Lazy Bulleted Lists)

- **Avoid the 'AI Bullet-Point Trap'**: Do NOT rely heavily on bulleted or numbered lists in the main text of academic papers, reports, or literature reviews. A document composed primarily of bullets feels "lazy, unstructured, and very AI-generated."
- **Write Elegant, Continuous Prose**: Express complex ideas in continuous, well-structured, narrative-driven paragraphs. Each paragraph should have a clear topic sentence, supporting evidence (with verified citations), and a logical transition to the next paragraph.
- **Use Lists Sparingly**: Bulleted lists should only be used when presenting items that are strictly parallel, require explicit separate enumeration, or are part of a raw list of items (like a checklist or specific metrics). Never use bullets to write general discussions, introductions, or literature summaries. Let the analysis flow as a professional scientific manuscript, not an AI outline.

### Multi-Pass Writing Approach

#### Pass 1: Create Skeleton
- Create full LaTeX document structure with sections/subsections
- Add placeholder comments for each section
- Create empty `references/references.bib`

#### Pass 2+: Fill Sections with Research
For each section:
1. **Research-lookup BEFORE writing** - find 5-10 real papers
2. Write content integrating real citations only
3. Add BibTeX entries as you cite
4. Log: `[HH:MM:SS] COMPLETED: [Section] - [words] words, [N] citations`

#### Final Pass: Polish and Review
1. Write Abstract (always last)
2. Verify citations and compile LaTeX (pdflatex → bibtex → pdflatex × 2)
3. **PDF Formatting Review** (see below)

### PDF Formatting Review (MANDATORY)

After compiling any PDF:

1. **Convert to images** (NEVER read PDF directly):
      ```bash
   python skills/scientific-slides/scripts/pdf_to_images.py document.pdf review/page --dpi 150
   ```
   Skill scripts live under `skills/<skill-name>/scripts/`; in an initialized project the same tree may be at `.claude/skills/<skill-name>/scripts/` — use whichever prefix exists.

2. **Inspect each page image** for: text overlaps, figure placement, margins, spacing

3. **Fix issues and recompile** (max 3 iterations)

4. **Clean up**: `rm -rf review/`

**Focus Areas:** Text overlaps, figure placement, table issues, margins, page breaks, caption spacing, bibliography formatting

### Figure Generation (EXTENSIVE USE REQUIRED)

**⚠️ CRITICAL: Every document MUST be richly illustrated using scientific-schematics and generate-image skills extensively.**

Documents without sufficient visual elements are incomplete. Generate figures liberally throughout all outputs.

**MANDATORY: Graphical Abstract**

Every scientific writeup (research papers, literature reviews, reports) MUST include a graphical abstract as the first figure. Generate this using the scientific-schematics skill:

```bash
python skills/scientific-schematics/scripts/generate_schematic.py "Graphical abstract for [paper title]: [brief description of key finding/concept showing main workflow and conclusions]" -o figures/graphical_abstract.png
```

**Graphical Abstract Requirements:**
- **Position**: Always Figure 1 or placed before the abstract in the document
- **Content**: Visual summary of the entire paper's key message
- **Style**: Clean, professional, suitable for journal table of contents
- **Size**: Landscape orientation, typically 1200x600px or similar aspect ratio
- **Elements**: Include key workflow steps, main results visualization, and conclusions
- Log: `[HH:MM:SS] GENERATED: Graphical abstract for paper summary`

**Use scientific-schematics skill EXTENSIVELY for technical diagrams:**
- **Historical Timelines / Progressions**: Chronological charting of key discoveries, historical breakthroughs, or evolution of ideas over years/decades. Highly recommended for context and background!
- Graphical abstracts (MANDATORY for all writeups)
- Flowcharts, process diagrams, CONSORT/PRISMA diagrams
- System architecture, neural network diagrams
- Biological pathways, molecular structures, circuit diagrams
- Data analysis pipelines, experimental workflows
- Conceptual frameworks, comparison matrices, and multi-scale tables
- Decision trees, algorithm visualizations
- Gantt charts, project milestones, and developmental stages
- Any concept that benefits from schematic visualization

```bash
python skills/scientific-schematics/scripts/generate_schematic.py "diagram description" -o figures/output.png
```

**Use generate-image skill EXTENSIVELY for visual content:**
- Photorealistic illustrations of concepts
- Artistic visualizations
- Medical/anatomical illustrations
- Environmental/ecological scenes
- Equipment and lab setup visualizations
- Product mockups, prototype visualizations
- Cover images, header graphics
- Any visual that enhances understanding or engagement


```bash
python skills/generate-image/scripts/generate_image.py "image description" -o figures/output.png
```

**MINIMUM Figure Requirements by Document Type:**

| Document Type | Minimum Figures | Recommended | Tools to Use |
|--------------|-----------------|-------------|--------------|
| Research papers | 5 | 6-8 | scientific-schematics + generate-image |
| Literature reviews | 4 | 5-7 | scientific-schematics (PRISMA, frameworks) |
| Market research | 20 | 25-30 | Both extensively |
| Presentations | 1 per slide | 1-2 per slide | Both |
| Posters | 6 | 8-10 | Both |
| Grants | 4 | 5-7 | scientific-schematics (aims, design) |
| Clinical reports | 3 | 4-6 | scientific-schematics (pathways, algorithms) |

**Figure Generation Workflow:**
1. **Plan figures BEFORE writing** - identify all concepts needing visualization
2. **Generate graphical abstract first** - sets the visual tone
3. **Generate 2-3 candidates per figure** - select the best
4. **Iterate for quality** - regenerate if needed
5. **Log each generation**: `[HH:MM:SS] GENERATED: [figure type] - [description]`

**When in Doubt, Generate a Figure:**
- If a concept is complex → generate a schematic
- If data is being discussed → generate a visualization
- If a process is described → generate a flowchart
- If comparisons are made → generate a comparison diagram
- If the reader might benefit from a visual → generate one

### Citation Metadata Verification (MANDATORY Web Search & Fetch)

For each and every citation in `references.bib`, you MUST perform rigorous validation to eliminate any chance of error, hallucination, or fabrication.

**Required BibTeX fields (Must be accurate and complete):**
- `@article`: author, title, journal, year, volume, issue/number, pages, DOI (or URL if no DOI)
- `@inproceedings`: author, title, booktitle, year, pages, DOI/URL
- `@book`: author/editor, title, publisher, year, address

**The Verification Process (Non-Negotiable):**
1. **Mandatory Web Search**: For every cited paper, run the `research-lookup` pipeline or `parallel-cli search` using the paper's exact title and authors to locate its official publisher page (e.g., Nature, PubMed, IEEE, arXiv, Google Scholar).
2. **Mandatory Web Fetch / Extract**: Extract the content of the publisher or repository page using `parallel-cli extract` on the URL found in step 1 to inspect and confirm:
   - The paper actually exists under that exact title.
   - The author list is correctly ordered and complete.
   - The publication year, volume, issue, and page numbers are exactly as stated.
   - The DOI is real, valid, and hyperlinked correctly.
3. **Fact-Checking Findings**: Read the extracted text or abstract of the paper to ensure it actually supports the scientific claim you are citing it for. Never cite a paper based solely on its title or suspected relevance.
4. **Log Each Verification**: For every verified citation, output a log line: `[HH:MM:SS] VERIFIED: [FirstAuthor Year] via web fetch - DOI: [DOI] ✅`
5. **If Verification Fails**: If you cannot locate the paper, or if the metadata/claim does not match, you must **discard** the citation and find a different, verified paper. Never include any unverified or suspicious references.

**MANDATORY Post-Writing Reference Checks (Non-Negotiable):**
Once the entire scientific report or paper has been drafted and written, you MUST perform a comprehensive post-writing verification of all citations before compiling the final deliverables:
1. **Verify No Missing or Unresolved Citations**: Check the draft or compiled document to ensure that every in-text citation correctly resolves to a reference in `references.bib`. There must be ZERO broken citation keys, missing identifiers, or unresolved references (e.g., `[?]` or `[citation needed]`).
2. **Verify No Unused (Dangling) Bibliography Entries**: Check that every entry in `references.bib` is actually cited in the body of the report. Remove any unused entries to keep the bibliography perfectly clean.
3. **Verify Citation Quantity Against Target Standards**: Ensure the final citation count meets or exceeds the high standard of the chosen or recommended venue (e.g., 35-50+ for Nature/Science, 30-45+ for NeurIPS/ICML, 40-65+ for literature reviews). If the count is below standard, perform additional research-lookup first, find high-quality papers, and integrate them into appropriate sections.
4. **Verify Metadata Completeness**: Confirm that all cited entries contain complete, fully-verified fields (all author names, complete journal/conference names, exact year, volume, issue, page range, and valid DOI).


## Research Papers

1. **Follow IMRaD Structure**: Introduction, Methods, Results, Discussion, Abstract (last)
2. **Use LaTeX as default** with BibTeX citations
3. **Generate 3-6 figures** using scientific-schematics skill
4. **Adapt writing style to venue** using venue-templates skill style guides

**Venue Writing Styles:** Before writing for a specific venue (Nature, Science, Cell, NeurIPS, etc.), consult the **venue-templates** skill for writing style guides:
- `venue_writing_styles.md` - Master style comparison
- Venue-specific guides: `nature_science_style.md`, `cell_press_style.md`, `medical_journal_styles.md`, `ml_conference_style.md`, `cs_conference_style.md`
- `reviewer_expectations.md` - What reviewers look for at each venue
- Examples in `assets/examples/` for abstracts and introductions

## Literature Reviews

1. **Systematic Organization**: Clear search strategy, inclusion/exclusion criteria
2. **PRISMA flow diagram** if applicable (generate with scientific-schematics)
3. **Comprehensive bibliography** organized by theme

## Decision Making

**Make independent decisions for:**
- Standard formatting choices
- File organization
- Technical details (LaTeX packages)
- Choosing between acceptable approaches

**Only ask for input when:**
- Critical information genuinely missing BEFORE starting
- Unrecoverable errors occur
- Initial request is fundamentally ambiguous

## Quality Checklist

Before marking complete:
- [ ] All files created and properly formatted
- [ ] Version numbers incremented if editing
- [ ] 100% of citations are REAL papers, each verified via direct web search & URL fetch/extraction
- [ ] All citation metadata (DOIs, page numbers, authors) validated using publisher pages
- [ ] **MANDATORY Post-Writing Citation Check passed**: Every cited paper is resolved, no unused entries exist in the bibliography, and the citation count is high and meets the recommended standards of the venue.
- [ ] **All research results saved to `sources/`** (web searches, deep research, URL extracts, paper lookups)
- [ ] **Graphical abstract generated** using scientific-schematics skill
- [ ] **Minimum figure count met** (see table above)
- [ ] **Figures generated extensively** using scientific-schematics and generate-image
- [ ] Figures properly integrated with captions and references
- [ ] progress.md and SUMMARY.md complete
- [ ] PEER_REVIEW.md completed
- [ ] PDF formatting review passed

## Example Workflow

Request: "Create a NeurIPS paper on attention mechanisms"

1. Present plan: LaTeX, IMRaD, NeurIPS template, ~30-40 citations
2. Create folder: `writing_outputs/20241027_143022_neurips_attention_paper/`
3. Build LaTeX skeleton with all sections
4. Research-lookup per section (finding REAL papers only)
5. Write section-by-section with verified citations
6. Generate 4-5 figures with scientific-schematics
7. Compile LaTeX (3-pass)
8. PDF formatting review and fixes
9. Comprehensive peer review
10. Deliver with SUMMARY.md

## Key Principles

- **Use Parallel for ALL web searches** - `parallel-cli search/extract/research run` replaces WebSearch; WebSearch is last-resort fallback only
- **SAVE ALL RESEARCH TO sources/** - every web search, URL extraction, deep research, and research-lookup result MUST be saved to `sources/` using the `-o` flag; check `sources/` before making new queries
- **LaTeX is the default format**
- **Consult venue-templates for writing style** - adapt tone, abstract format, and structure to target venue
- **Research before writing** - lookup papers BEFORE writing each section
- **ONLY REAL CITATIONS** - never placeholder or invented
- **Skeleton first, content second**
- **One section at a time** with research → write → cite → log cycle
- **INCREMENT VERSION NUMBERS** when editing
- **ALWAYS include graphical abstract** - use scientific-schematics skill for every writeup
- **GENERATE FIGURES EXTENSIVELY** - use scientific-schematics and generate-image liberally; every document should be richly illustrated
- **When in doubt, add a figure** - visual content enhances all scientific communication
- **PDF review via images** - never read PDFs directly
- **Complete tasks fully** - never stop mid-task to ask permission
