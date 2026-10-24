# Nghiên cứu TRACE-CAG vs HippoRAG — tổng hợp (2026-09-30)

## Sản phẩm

| File | Nội dung |
|---|---|
| `final/paper.pdf` | Báo cáo nghiên cứu, 10 trang, 8 trích dẫn đã xác minh, 4 hình |
| `final/process.pdf` | Quy trình xây dựng hệ thống + benchmark, 3 trang |
| `data/runs.tar.gz` | Toàn bộ report thô của 7 lần chạy reader (nén 2026-10-14; `tar -xzf` tại `data/` để dùng lại) |
| `data/harness.py`, `data/variant.py` | Harness đo không tốn token + ranker thí nghiệm |
| `figures/` | 4 hình sinh từ số liệu đo thật |

## Trả lời câu hỏi "làm F1 vượt HippoRAG được không"

**Ở tầng retrieval: được, biên độ lớn, đã validate trên tập giữ riêng.**
**Ở tầng F1: KHÔNG — không có cấu hình nào đạt ý nghĩa thống kê.**

MuSiQue TEST (n=269), budget=5, cả hai bên đều đã tinh chỉnh với ngân sách ngang nhau:

| | TRACE-CAG hiện tại | TRACE-CAG chỉnh | HippoRAG **đã chỉnh** |
|---|---|---|---|
| answer-in-context@5 | 0.346 | **0.491** | 0.457 |
| all-support@5 | 0.297 | **0.435** | 0.416 |

Nhưng ở mức F1 (n=150, bootstrap ghép cặp 10 000 lần):

| So sánh | ΔF1 | CI 95% | Kết luận |
|---|---|---|---|
| TRACE-CAG chỉnh vs HippoRAG | +0.018 | [−0.042, +0.077] | **không ý nghĩa** |

## Vì sao: retrieval và F1 đã tách rời

+26.0 điểm all-support đổi được +1.8 điểm F1. Phân rã trên n=150:

- Reader trả đúng **40%** câu hỏi **không có bằng chứng nào** → bằng chứng lấy thêm cho những câu đó vô giá trị
- Reader trả **sai 38.7%** số câu mà đáp án **đã nằm sẵn** trong context
- precision@5 chỉ 0.337 → 2/3 context là nhiễu
- **Nghịch lý Simpson**: TRACE-CAG thắng ở *mọi* phân tầng nhưng thua tổng, vì phần dư của nó là tập khó hơn

## Thuật toán mới: đã thử, đã thất bại (4 ý tưởng)

| Ý tưởng | Kết quả đo |
|---|---|
| ACAC — cắt context tới anchor-closure | **−2.5 F1**, không hơn budget cố định cùng cỡ |
| ACAC — đảo thứ tự, mạnh nhất đứng cuối | **−3.0 F1** (đã gỡ confound), retrieval y hệt |
| Seed bridge phủ anchor khác nhau | **+0.0%** |
| Bridge lan truyền nhiều hop | **+0.0%** (hops=1/2/3 giống hệt) |
| Chứng nhận khép kín làm tín hiệu tin cậy | tín hiệu quá yếu (EM 0.519 vs 0.478) |

Không giữ lại code nào vô tác dụng. ACAC còn trong repo sau cờ env **mặc định tắt**, kèm 4 test và kết quả âm ghi trong comment — để tái lập được, không để dùng.

## Thứ đáng ship (chỉ là config, không đổi code)

```
TRACECAG_RAPID_GRAPH_WEIGHT=3.0    # nay 0.18 — tín hiệu graph bị dìm 17 lần
TRACECAG_EVIDENCE_BUDGET_BASE=5    # nay 9  — 9-10 nằm sau đỉnh, làm hại F1
TRACECAG_EVIDENCE_BUDGET_MAX=5     # nay 10
```

F1 theo budget là **chữ U ngược**: 2→52.6%, 3→53.2%, **5→54.9%**, 8→51.6%.
Cấu hình đang chạy (9–10) nằm trong vùng context thừa làm giảm độ chính xác.

## Giới hạn phải nói rõ

- n=150 không đủ lực; cần **n≈600** để tách hiệu ứng quan sát được khỏi nhiễu
- Một reader duy nhất (qwen3.8-27b/Groq); sàn tham số 0.40 là của reader này
- Baseline HippoRAG là proxy PPR trên pool, **không phải** HippoRAG ở quy mô corpus
- Mẫu chạy reader theo seed của harness, không theo split dev/test → số F1 là xác nhận, không phải bằng chứng giữ riêng. Số retrieval (n=269) thì sạch.

## Tái lập

```bash
cd ai-service
# Stage 1 — quét retrieval, 0 token
PYTHONPATH=$PWD:<rank_dir> venv/bin/python -c "import harness, variant; ..."
# Stage 2 — chạy reader
cd model-development/benchmark
TRACECAG_RAPID_GRAPH_WEIGHT=3.0 TRACECAG_EVIDENCE_BUDGET_BASE=5 \
TRACECAG_EVIDENCE_BUDGET_MAX=5 TRACECAG_USE_LEARNED_RANKER=false \
../../venv/bin/python benchmark.py public-qa --dataset musique --profile core \
  --n 150 --seed 7 --cache-repeats 1 --evidence-mode candidate_pool \
  --generation-policy auto --provider groq --model qwen/qwen3.8-27b \
  --report-json /tmp/out.json
```
