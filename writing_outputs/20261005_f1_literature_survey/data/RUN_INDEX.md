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

## File không nằm trong bảng

`lab200.json` (đầu ra `benchmark/retrieval_lab.py`, truy hồi offline), `sweep_results.json` (quét reranker/từ vựng),
`hop_log_1791015215_500.jsonl` (log IRCoT 500 câu, đầu vào của `brevity.py` và `verifier_signal.py`), các file `.log`.
