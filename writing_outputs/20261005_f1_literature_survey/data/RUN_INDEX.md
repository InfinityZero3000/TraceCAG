# Chỉ mục kết quả run — f1_literature_survey/data

Lập ngày 2026-10-14 từ chính các file kết quả (`summaries[nhánh]`), không gõ tay. File thô đã nén vào
`runs.tar.gz` cùng thư mục: `tar -xzf runs.tar.gz` ngay tại đây thì các script (`sig.py`, `brevity.py`, …) chạy lại được.

## Đọc bảng này thế nào

- **Mọi dòng đều đo trên bộ `musique` cũ**: chỉ câu 2-hop, corpus 6.287 đoạn khử theo tiêu đề (đã xoá 23,9% đoạn gold).
  Số tuyệt đối **không dùng để báo**; chỉ so mức tăng **trong cùng một file**. Bộ công bằng hiện hành là
  `musique_hipporag` (11.655 đoạn); chỉ `fair_hippo200.json.gz` (cuối file) dùng nó.
- **Cùng tên nhánh ở hai file khác nhau không phải cùng cấu hình.** `rag_topk` ở `rerank200` (10/07) có F1 0,294 — đúng
  bằng F1 của `rag_topk_ircot` ở `ircot200` — vì lúc đó IRCoT bắn mà không được khai báo; từ `f1fix200` (10/09) nó được
  khai báo và `rag_topk` về 0,211. Đừng đặt hai file cạnh nhau theo tên nhánh.
- Nhánh có suy luận dao động ~0,02 giữa các run (`rag_topk_ircot_think_guess`: 0,401 ở `guess200`, 0,420 ở
  `budget200`/`cx200`). Vì vậy cột F1 trong TRACE_CAG.md §4.6 lấy từ run chứa bước đó và **không cộng thẳng** được;
  chỉ Δ trong cùng run mới đáng tin.
- `lỗi` là số câu provider không trả lời; câu lỗi tính 0 vào EM/F1 của bảng này, còn Δ ghép cặp trong
  `reporting/paired.py` bỏ các câu lỗi.

## Kết quả

| ngày | file | n | đoạn trong corpus | nhánh | EM | F1 | all-support@5 | lỗi |
|---|---|---:|---:|---|---:|---:|---:|---:|
| 2026-10-05 | fair100.json | 100 | — | `cag_longcontext` | 0.150 | 0.214 | 0.170 | 0 |
| 2026-10-05 | fair100.json | 100 | — | `rag_topk` | 0.100 | 0.177 | 0.160 | 0 |
| 2026-10-05 | fair100.json | 100 | — | `memory_ranker` | 0.140 | 0.216 | 0.210 | 0 |
| 2026-10-05 | fair100.json | 100 | — | `tracecag` | 0.140 | 0.214 | 0.230 | 5 |
| 2026-10-07 | conc1.json | 20 | 6287 | `rag_topk` | 0.150 | 0.283 | 0.200 | 3 |
| 2026-10-07 | conc7.json | 20 | 6287 | `rag_topk` | 0.150 | 0.323 | 0.200 | 2 |
| 2026-10-07 | rerank200.json | 200 | 6287 | `cag_longcontext` | 0.145 | 0.200 | 0.160 | 0 |
| 2026-10-07 | rerank200.json | 200 | 6287 | `rag_topk` | 0.235 | 0.294 | 0.145 | 0 |
| 2026-10-07 | rerank200.json | 200 | 6287 | `memory_ranker` | 0.230 | 0.289 | 0.175 | 0 |
| 2026-10-07 | rerank200.json | 200 | 6287 | `tracecag` | 0.170 | 0.239 | 0.160 | 26 |
| 2026-10-09 | f1fix200.json | 200 | 6287 | `rag_topk` | 0.135 | 0.211 | 0.235 | 0 |
| 2026-10-09 | f1fix200.json | 200 | 6287 | `rag_topk_norerank` | 0.105 | 0.177 | 0.170 | 0 |
| 2026-10-09 | f1fix200.json | 200 | 6287 | `memory_ranker` | 0.090 | 0.155 | 0.175 | 0 |
| 2026-10-09 | f1fix200.json | 200 | 6287 | `tracecag` | 0.105 | 0.167 | 0.200 | 0 |
| 2026-10-09 | ircot200.json | 200 | 6287 | `rag_topk` | 0.135 | 0.211 | 0.235 | 0 |
| 2026-10-09 | ircot200.json | 200 | 6287 | `rag_topk_ircot` | 0.225 | 0.294 | 0.235 | 0 |
| 2026-10-10 | think200b.json | 200 | 6287 | `rag_topk_ircot_think` | 0.275 | 0.360 | 0.235 | 0 |
| 2026-10-10 | window200.json | 200 | 6287 | `rag_topk_ircot` | 0.225 | 0.294 | 0.235 | 0 |
| 2026-10-10 | window200.json | 200 | 6287 | `rag_topk_w10_ircot` | 0.200 | 0.277 | 0.260 | 0 |
| 2026-10-10 | window200.json | 200 | 6287 | `rag_topk_w20_ircot` | 0.185 | 0.252 | 0.265 | 0 |
| 2026-10-12 | guess200.json | 200 | 6287 | `rag_topk_ircot_think` | 0.280 | 0.364 | 0.235 | 0 |
| 2026-10-12 | guess200.json | 200 | 6287 | `rag_topk_ircot_think_guess` | 0.285 | 0.401 | 0.205 | 1 |
| 2026-10-13 | budget200.json | 200 | 6287 | `rag_topk_ircot_think_guess` | 0.300 | 0.420 | 0.235 | 1 |
| 2026-10-13 | budget200.json | 200 | 6287 | `rag_topk_ircot_think_guess_b640` | 0.210 | 0.314 | 0.175 | 56 |
| 2026-10-13 | cx200.json | 200 | 6287 | `rag_topk_ircot_think_guess` | 0.300 | 0.420 | 0.235 | 1 |
| 2026-10-13 | cx200.json | 200 | 6287 | `rag_topk_ircot_think_guess_cx` | 0.455 | 0.571 | 0.235 | 1 |

## Run công bằng đầu tiên: `fair_hippo200.json.gz` (2026-10-14)

`musique_hipporag`, n=200 (seed 42), corpus 11.655 đoạn, `qwen/qwen3.8-27b`. Đọc bằng `gzip -dc`; phân tích đầy đủ ở
TRACE_CAG.md §4.7.

| nhánh | EM | F1 | all-support@5 | lỗi |
|---|---:|---:|---:|---:|
| `rag_topk` | 0.200 | 0.237 | 0.250 | 0 |
| `rag_topk_ircot_think_guess_cx` | 0.465 | 0.549 | 0.250 | 0 |
| `rag_topk_ircot_think_guess_cx_rb` | 0.315 | 0.361 | 0.185 | **74** (Groq bị vô hiệu nhầm sau một 429 theo phút) — nhánh không hợp lệ |

## Baseline công bố dựng lại: `published_baseline_all.json.gz` (2026-10-16)

HippoRAG 2 `StandardRAG` dưới ba kiểu truy hồi (Contriever mã hoá trên CPU, recall@5 46,6 = bài báo; retriever của ta; không truy hồi), cùng 200
câu và cùng reader; chi tiết ở TRACE_CAG.md §4.8. `observations[*].raw_response` giữ đáp án thô để kiểm tra việc cắt ở 1.000 token; `reused: true` đánh dấu
câu chép lại từ lần chạy đầu. Lần chạy đầu (embedding MPS hỏng ~14% dòng) đã bị thay thế và xoá.

| nhánh | EM | F1 | câu không tới `Answer:` | lỗi |
|---|---:|---:|---:|---:|
| `contriever` | 0.220 | 0.314 | 92 | 0 |
| `contriever_forced` | 0.305 | 0.412 | 0 | 0 |
| `ours` | 0.285 | 0.363 | 87 | 0 |
| `ours_forced` | 0.370 | 0.473 | 0 | 0 |
| `none` | 0.080 | 0.136 | 102 | 1 |
| `none_forced` | 0.125 | 0.200 | 0 | 1 |

## Chạy lại nhánh `_rb`: `fair_rb_rerun.json.gz` (2026-10-16)

Chạy lại cùng nhánh cx trong một run, sau khi sửa lỗi phân loại 429. Validation PASS, 0 lỗi.

| nhánh | EM | F1 | all-support@5 | lỗi |
|---|---:|---:|---:|---:|
| `rag_topk_ircot_think_guess_cx` | 0.465 | 0.549 | 0.250 | 0 |
| `rag_topk_ircot_think_guess_cx_rb` | 0.475 | 0.557 | 0.250 | 0 |

## Số vòng IRCoT: `ircot_rounds_n200.json.gz`, `ircot_rounds_n500.json.gz` (2026-10-18)

Bộ công bằng, cùng reader. **Chưa có sổ usage**: chi phí là `recorded_last_call`, không đặt cạnh số chi phí của chiến dịch. `run_validation` lưu trong file ghi FAIL theo quy tắc cũ
(một câu không phản hồi là đủ FAIL); theo quy tắc hiện tại (≤5% câu lỗi mỗi nhánh) thì hợp lệ như cột cuối. Đã được thay bởi `campaign/final-n500.json.gz` (cấu hình cuối, n=500, có sổ usage).

| run | nhánh | EM | F1 | lỗi | hiệu lực |
|---|---|---:|---:|---:|---|
| n200 | `rag_topk_ircot_think_guess_cx` | 0.465 | 0.549 | 0/200 | hợp lệ |
| n200 | `rag_topk_ircot_think_guess_cx_r2` | 0.490 | 0.580 | 2/200 | hợp lệ |
| n200 | `rag_topk_ircot_think_guess_cx_r3` | 0.480 | 0.570 | 1/200 | hợp lệ |
| n500 | `rag_topk_ircot_think_guess_cx` | 0.444 | 0.520 | 2/500 | hợp lệ |
| n500 | `rag_topk_ircot_think_guess_cx_r2` | 0.400 | 0.469 | 66/500 | **không hợp lệ** (hết hạn mức ngày ở đuôi run) |

## Kiểm tra cache: `cache_check_n40.json.gz` (2026-10-18)

`tracecag_cached`, 40 câu, lạnh rồi ấm: EM 0.150, F1 0.182 (pipeline đồ thị cũ, không IRCoT), 1/40 lỗi; lượt ấm trúng cache 12/40. Thăm dò chức năng, không phải số báo cáo.

## Chiến dịch tự động (từ 2026-10-21): `campaign/*.json.gz`

Bản tốt mới nhất của mỗi đơn vị, do `benchmark/campaign.py` tự chép sau khi đơn vị xong (bản đầy đủ có sha256 ở `reports/campaign/archive/`). Đây là **nguồn số hiện tại**; mọi report trong
`reports/legacy/` là đầu ra cũ, không dùng (xem `reports/legacy/README.md`).

Bộ công bằng `musique_hipporag`, reader `qwen/qwen3.8-27b`, mọi nhánh `cost=measured`, Validation PASS. Phân tích: `docs/TRACE_CAG.md` §4.11-4.12.

| đơn vị | nhánh | n | EM | F1 | token/câu | lỗi |
|---|---|---:|---:|---:|---:|---:|
| `final-n500` | `rag_topk` | 500 | 0.180 | 0.221 | 650 | 0 |
| `final-n500` | `rag_topk_ircot_think_guess_cx` (TRACE-CAG) | 500 | 0.442 | **0.522** | 2.006 | 2 |
| `cag-50-n500` | `cag_longcontext` | 500 | 0.206 | 0.217 | 3.912 | 0 |
| `rag-ours-n500` | `ours` (công thức HippoRAG 2, retriever ta) | 500 | 0.286 | 0.342 | 2.119 | 0 |
| `rag-ours-n500` | `ours_forced` (ép kết luận) | 500 | 0.356 | 0.457 | 3.253 | 0 |
| `ladder-n200` | `rag_topk` | 200 | 0.205 | 0.242 | 625 | 1 |
| `ladder-n200` | `+ ircot` | 200 | 0.255 | 0.297 | 1.309 | 1 |
| `ladder-n200` | `+ think` | 200 | 0.330 | 0.389 | 1.879 | 1 |
| `ladder-n200` | `+ guess` | 200 | 0.380 | 0.476 | 1.955 | 0 |
| `ladder-n200` | `+ cx` (TRACE-CAG) | 200 | 0.465 | 0.549 | 2.021 | 0 |
| `final-system-cache-n200` | `..._cx_cached` (lượt lạnh) | 200 | 0.460 | 0.546 | 2.006 | 3 |

Lượt ấm của `final-system-cache-n200`: 197/200 trúng L0, 39 so với 1.977 token/câu, p50 6 ms so với 1.588 ms.

## Chạy tay 2026-11-04 (ngoài daemon, cùng bản đóng băng `9ed46de1…`)

| ngày | file | n | nhánh | EM | F1 | token/câu | ghi chú |
|---|---|---:|---|---:|---:|---:|---|
| 2026-11-04 | fair-cag-n180.json.gz | 180 | `cag_longcontext_think_guess` | 0.406 | 0.504 | 6386 | 1 câu lỗi; tạm thời, `fair-cag-n500` thay thế |
| 2026-11-04 | fair-cag-n30-seq.json.gz | 30 | `cag_longcontext_think_guess` | 0.400 | 0.443 | 6793 | tuần tự, chỉ dùng cho độ trễ |
| 2026-11-04 | hippo-n30-seq.json.gz | 30 | `hipporag_forced` | 0.367 | 0.429 | 6180 | tuần tự, chỉ dùng cho độ trễ; token gồm truy hồi đã ghi sẵn |

## Trạng thái gold / report tính lại (2026-11-03)

- Web/API `Research readiness & reruns` là nguồn trạng thái; manifest là nguồn lịch máy đọc.
- Report `*-v3.json` là bản tính lại offline, giữ SHA-256 của report gốc và được ưu tiên khi đọc số. Không dùng recall@10 = 1,081 trong `cag-50-n500` gốc; đó là lỗi passage trùng.
- Chỉ bundle `reports/campaign/gold/bundle.json` sau `gold-readiness-gate` mới chốt bộ số cuối. Trước khi file này tồn tại, HippoRAG/fair CAG/fair RAG vẫn là dữ liệu chờ hoàn tất.
- Claude không tự chạy lại report có trạng thái `recompute`; chỉ các hàng `rerun` mới được gọi model. Conditional latency/final tự bỏ qua nếu bản v3 vượt strict validation.

## File không nằm trong bảng

`lab200.json` (đầu ra `benchmark/retrieval_lab.py`, truy hồi offline), `sweep_results.json` (quét reranker/từ vựng),
`hop_log_1791015215_500.jsonl` (log IRCoT 500 câu, đầu vào của `brevity.py` và `verifier_signal.py`), các file `.log`.


## Nhánh KG (W&I+LOCNESS), thăm dò, ngoài gold

Chưa đo (2026-11-07): `kg-diag-bridge-probe30` (30 câu lỗi dev), `kg-diag-bridge-dev` (500 câu lỗi + 200 câu sạch dev) và cổng `kg-bridge-gate` (docs/TRACE_CAG.md §5.7.8) chưa có số; tầng 1 trên train (báo cáo 2026-11-06, `reports/kg_offline_first/kg_offline/2026-11-06.json`) là kết quả âm đã công khai trong §5.7.8. Số nào chưa có thì không điền vào đây.

Câu hỏi kiến thức trên đồ thị (§5.7.12 cờ tắt; §5.7.14 sau khi sửa, `KG_CONTEXT_V2=true`), 2026-11-11, thăm dò (n < 500), Validation PASS, 0 lỗi:

| Đơn vị | File | Token | Kết quả chính (KG bật − tắt) |
|---|---|---|---|
| `kg-qa-halluc-n400` | `campaign/kg-qa-halluc-n400.json.gz` | 737.789 | không phát hiện hiệu ứng ở ba chỉ số (trước khi sửa) |
| `kg-qa-level-n400` | `campaign/kg-qa-level-n400.json.gz` | 740.868 | như trên |
| `kg-qa-halluc-fix-n400` | `campaign/kg-qa-halluc-fix-n400.json.gz` | 581.520 | sai nhãn CEFR 46,2% → 0,8% (n=130); đúng trong KG 41,7% → 73,3% (n=180); bịa 6,7% → 3,4%, không phát hiện (n=89) |
| `kg-qa-level-fix-n400` | `campaign/kg-qa-level-fix-n400.json.gz` | 585.256 | sai nhãn 47,8% → 0,6%; đúng trong KG 48,0% → 74,0%; chỉnh theo trình độ C1−A2 như nhánh tắt (+0,195 so với +0,200) |

Chữ "verdicts" trong hai file `.gz` của bản sửa là bản cũ (lỗi chiều, xem §5.7.14 và §7); đọc Δ và KTC.

## Lặp trên nửa rời của bộ 1.000 câu (chạy tay ngoài chiến dịch, 2026-11-07)

`fair-rag-n500-half2.json.gz` (sha256 `6dd87676dc357403216110af9601ca7f910793ca51ce35bc58599f27acc6b407`): cùng lệnh với `fair-rag-n500`, thêm `--offset 500`, tức các câu 501–1.000 của `load_public_qa(seed=42)`, rời hoàn toàn với mẫu 500 đầu (264/146/90 câu 2/3/4 bước). Validation PASS. Đây là lần chạy tay, không qua daemon, nên không nằm trong gold bundle.

| Nhánh | n | F1 [KTC 95%] | EM | token/câu |
|---|---|---|---|---|
| `rag_topk_think_guess` | 500 | 0,368 [0,330; 0,406] | 0,254 | 1.184 |
| `rag_topk_ircot_think_guess_cx` (TRACE-CAG, đường dựng lại) | 500 | 0,509 [0,470; 0,550] | 0,402 | 1.973 |

- Hiệu ghép cặp trên nửa sau: ΔF1 +0,143 [+0,110; +0,178], p < 0,0001, n = 493, token ×1,67. Nửa đầu (`fair-rag-n500`): +0,133 [+0,099; +0,168].
- Gộp 1.000 câu (988 cặp hợp lệ, bootstrap 10.000, seed 42, F1 chuẩn SQuAD): ΔF1 +0,138 [+0,114; +0,163], thắng/thua 205/47; F1 0,520 so với 0,381.
- Hai nhánh khác nhau đúng `enable_ircot` + `ircot_corpus` (NOT attributable cho từng trường riêng; quy được cho truy hồi nhiều bước như một khối).

## Số trong bài báo `pdf/TRACE-CAG.tex` (2026-11-30)

Mọi số của §7 bài báo (CI của EM và token, ΔEM + McNemar, Holm, d_z, cận dưới một phía, ΔF1 theo hop, F1/1k token) được tính lại offline từ các report gold ở trên bằng `../paper_figs/paper_stats.py` và lưu ở `../paper_figs/paper_numbers.json`; hình `f1_vs_tokens.png`, `forest.png` vẽ từ file đó (`make_paper_figs.py`). Không gõ tay số vào bài.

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
