# TRACE-CAG — thuật toán, quy trình và phương thức đo

Tài liệu chuẩn duy nhất cho TRACE-CAG. Cập nhật 2026-10-18.

Thay thế 13 tài liệu cũ (sổ nghiên cứu F1 30/09 → 14/10, báo cáo benchmark tháng 6,
đánh giá nghiên cứu tháng 7) và `KIEN_TRUC_TRACECAG.pdf` cùng ba ảnh kiến trúc cũ — hai
trong số đó vẽ thành phần không có trong code (KV cache tính sẵn, community summary,
knowledge prefix). Ba hình ở đây sinh từ `docs/figures/make_tracecag_figures.py`;
sửa kiến trúc thì sửa script rồi chạy lại. Dữ liệu thô của các run nằm ở
`writing_outputs/20261005_f1_literature_survey/data/` (bảng từng run ở `RUN_INDEX.md`, file thô nén trong
`runs.tar.gz`), nguồn đã kiểm ở `…/sources/`.

Mọi con số trong tài liệu này đều **đo trên code hiện tại** hoặc **đọc trong bảng
kết quả gốc** của bài báo được trích. Số nào đo trên thiết lập cũ (đã biết là sai)
được ghi rõ là như vậy.

---

## 1. TRACE-CAG là gì, phạm vi, phương thức

### 1.0 Bài toán và mục tiêu

**Đầu vào:** một yêu cầu gồm câu hỏi và trạng thái người học (trình độ, hồ sơ, ý định, phiên bản chính sách/KG/bằng chứng), cùng một kho tri thức có thể lớn hơn ngữ cảnh.
**Đầu ra:** một câu trả lời, kèm quyết định (`reuse` / `patch` / `full`) và lý do của quyết định.
**Mục tiêu (ba trục, `CLAUDE.md` mục 0):** *chi phí* (token thật mỗi câu), *tốc độ* (độ trễ p50/p95, tỉ lệ trúng cache), *độ chính xác* (F1/EM; không tái dùng sai khi trạng thái đổi).
**Ràng buộc:** cùng reader khi so sánh; mỗi phép so khác đúng một field; hạn mức Groq 200k token/ngày/tổ chức (§5.4).

| Trục | Thước đo | Nguồn cải thiện | Tiêu chí kết luận (đặt trước) |
|---|---|---|---|
| Độ chính xác | F1, EM, F1 theo hop, recall@5 | đường dựng lại L2 (§4); cổng PCC | CI 95% của ΔF1 so với RAG chuẩn cùng reader **loại 0** trên ≥500 câu, báo cả bản gốc và bản ép kết luận |
| Chi phí | token thật mỗi câu (gồm lần gọi IRCoT); token tiết kiệm nhờ cache | tái dùng L0/L1; cửa sổ 5 đoạn | báo Δ token kèm CI trong cùng bảng với ΔF1. **Ngưỡng chưa chốt**, nên chỉ *báo*, chưa viết "đạt" |
| Tốc độ | p50/p95 đo tuần tự; tỉ lệ trúng; chi phí cổng | trúng L0/L1 bỏ lần gọi reader | như trên: báo Δ kèm CI, **ngưỡng chưa chốt** |
| An toàn tái dùng (điều kiện của hai trục trên) | unsafe acceptance, kèm CI | PCC, SCAR-L1, chứng chỉ | trên tập probe có nhãn, cận trên CI của unsafe acceptance; đáp án khi trúng cache giống lần sinh gốc |

Bằng chứng hiện có cho từng trục và chỗ còn thiếu nằm ở `CLAUDE.md` mục 0; các bước đo ở mục 4b của file đó.

### 1.1 Định nghĩa

**TRACE-CAG = Traceable Cache-Augmented Generation** (sinh văn bản tăng cường bằng bộ nhớ đệm có khả năng truy vết). "TRACE" là phần đầu viết hoa của "Traceable", không phải
viết tắt từng chữ cái. Đây là pipeline sinh câu trả lời của trợ giảng AI trong LexiLingo, xây bằng LangGraph (`api/services/trace_cag/`).

Một cache **truy vết được** khi mỗi câu trả lời cache mang một **chứng chỉ khả nhận** κ ghi: các chiều trạng thái bắt buộc (ý định, trình độ, epoch hồ sơ, phiên bản chính sách/KG, đích câu trả lời, và bằng chứng/nguồn khi có),
danh sách phụ thuộc kèm phiên bản, các slot được phép vá, hash phần sự kiện và hash nguồn. Nhờ vậy trả lời được ba câu hỏi bất cứ lúc nào: **vì sao** câu này được phục vụ, nó **phụ thuộc vào gì**,
và khi một phụ thuộc đổi thì phải **loại những gì**.

Trong tên, "cache-augmented" chỉ **cái được cache** (câu trả lời và gói bằng chứng, ở tầng ứng dụng), không phải **cách CAG cache** (KV của ngữ cảnh nạp sẵn). Quan hệ với CAG: §1.2 (hình so sánh luồng: `docs/figures/tracecag_4_cag_vs_tracecag.png`; hai việc và số đo: `tracecag_5_hai_viec.png`, cùng sinh bởi `docs/figures/make_tracecag_figures.py`).

### 1.2 Quan hệ với CAG: chung gì, khác gì (chốt 2026-10-25)

> **TRACE-CAG không phát triển từ cơ chế của CAG và không phải bản mở rộng của nó.** Nó là bộ điều khiển tái dùng câu trả lời có chứng nhận ở tầng ứng dụng, đặt trên một đường RAG
> (truy hồi lai + IRCoT). Điểm chung với CAG là tiền đề và mục tiêu (không tính lại điều đã tính), và tên gọi.

CAG (Chan et al., WWW'25 Companion, arXiv 2412.15605) nạp trước toàn bộ tri thức vào ngữ cảnh dài, cache trạng thái mô hình (KV) và **không truy hồi lúc hỏi**; hợp với tri thức nhỏ và không đổi.

**Chung (ở mức ý tưởng, không phải cơ chế):** (i) tiền đề *tái dùng là mặc định*, không lặp lại việc đã làm khi còn chứng minh được nó còn đúng; (ii) mục tiêu suy ra từ đó, giảm chi phí và độ trễ cho yêu cầu cùng một kho tri thức.
Cả hai cũng phải trả lời "khi nào kết quả đã lưu hết hiệu lực": CAG bằng cách tính lại cache, TRACE-CAG bằng chứng chỉ.

**Khác:**

| | CAG | TRACE-CAG |
|---|---|---|
| tri thức | nhỏ, tĩnh, nằm vừa ngữ cảnh | bất kỳ cỡ nào, truy hồi khi dựng lại (kho MuSiQue gộp ≈ 1,2M token) |
| nạp trước | cả kho, một lần, vào ngữ cảnh | **không nạp trước gì** |
| truy hồi lúc hỏi | không | mọi yêu cầu chưa chứng nhận được việc tái dùng; câu hỏi lần đầu **luôn** truy hồi |
| cache gì | KV của mô hình cho tri thức nạp sẵn | câu trả lời và gói bằng chứng, ở tầng ứng dụng (**không** có KV) |
| yêu cầu về nhà cung cấp | kiểm soát được trạng thái mô hình (tự host, hoặc API lộ KV cache) | API chat bất kỳ; prompt caching của nhà cung cấp là phần bổ trợ và **không hoạt động** trong các run (`cached_tokens` = 0 ở 15/15 báo cáo) |
| tri thức/trạng thái đổi | tính lại cache | kiểm chứng chỉ, loại đúng phần phụ thuộc, vá hoặc dựng lại |
| vì sao tin một lần trúng | ngữ cảnh chứa mọi thứ | cổng cứng PCC, rủi ro SCAR-L1, kiểm lại ảnh chụp phụ thuộc |
| **độ chính xác đến từ** | ngữ cảnh nạp sẵn | **đường dựng lại** (truy hồi lai, cross-encoder, cầu nối IRCoT, chính sách reader), không phụ thuộc cache |
| **tiết kiệm đến từ** | không truy hồi, không mã hoá lúc hỏi | bỏ qua cả pipeline khi trúng có chứng nhận; **không có** với câu hỏi lần đầu |

**Hệ quả cho cách đọc kết quả.** Hai việc của hệ thống đo riêng, không gộp: (1) mọi con số F1/EM chạy với **cache tắt** (`cache_policy="off"`), nên chúng đo một pipeline RAG và không nói gì về CAG hay cache;
nhãn của nhánh đó là "TRACE-CAG, đường dựng lại (cache tắt)"; (2) chi phí và tốc độ do bộ điều khiển cache mang lại, chỉ có ở tải lặp hoặc diễn đạt lại, và đo ở `final_system_cache` (lặp y hệt, cận trên) và `controller_ablation`
(diễn đạt lại, mức pilot). Câu hỏi lần đầu tốn **hơn** RAG chuẩn (3,1× token ở n=500, §4.11), không rẻ hơn. `cag_longcontext` đọc 50 đoạn đã truy hồi trong một ngữ cảnh: đó là baseline lai truy hồi mà bài CAG ghi là việc tương lai, **không phải CAG**.

**Cách viết.** Không viết "phát triển từ CAG", "CAG tiền nhiệm", "CAG có đồ thị / CAG mà…", "CAG, không phải RAG", "nguồn gốc ý tưởng: CAG". Viết "chung tiền đề với CAG, khác cơ chế", "hơn baseline `cag_longcontext`
(ngữ cảnh dài, không nạp KV)", "đường dựng lại là RAG; cache chặn đường đó khi chứng nhận được việc tái dùng".

### 1.3 Phạm vi

Một bộ điều khiển giải hai bài toán: **tái dùng dưới trôi trạng thái** (reuse / patch / full, có dấu vết) và **chất lượng dựng lại** (khi `full`, trả lời câu hỏi nhiều bước trên kho có thể lớn hơn ngữ cảnh).

| Tuyên bố (có bằng chứng) | Không tuyên bố |
|---|---|
| bộ điều khiển tái dùng có chứng nhận: PCC, SCAR-L1, chứng chỉ, vô hiệu hoá theo phụ thuộc, vá có hậu điều kiện | retriever, index hay KV-cache mới; kế thừa hay mở rộng cơ chế nạp sẵn/KV của CAG |
| đường dựng lại multi-hop, một bộ dữ liệu (MuSiQue 1.000 câu), một reader | kết quả HotpotQA / 2Wiki trên giao thức công bằng |
| hơn **hai baseline CAG và HippoRAG** cùng reader, cùng câu hỏi, cùng corpus (`CLAUDE.md` mục 1c); RAG chuẩn công bố dựng lại làm hiệu chuẩn (§4.8) | vượt số đã công bố (reader và thiết lập khác nhau); gọi `cag_longcontext` là CAG nạp KV |
| an toàn tái dùng trên probe có nhãn và L1 trên cụm diễn đạt lại (mức pilot, §3.8) | an toàn của L1 khi triển khai; ngưỡng học được |
| | hơn CAG có nạp sẵn KV (kho không vừa ngữ cảnh, API không có KV cache) |

### 1.4 Phương thức, một yêu cầu đi qua

1. **Cổng cache** (§3.1): L0 khoá chính xác → L1 gần-trúng: PCC (cổng cứng) → SCAR-L1 (rủi ro ρ) → kiểm lại ảnh chụp phụ thuộc. Kết quả `reuse` / `patch` / `full`.
2. `reuse`: trả câu cũ. `patch`: sửa hai slot khai báo sẵn, chỉ nhận nếu hash sự kiện và hash nguồn còn khớp chứng chỉ (§3.5); hỏng thì `full`.
3. `full`: truy hồi lai (BM25 + dense → RRF → cross-encoder → cửa sổ 5), một bước IRCoT cầu nối trên **toàn kho**, rồi reader (§4).
4. Câu trả lời qua cổng chất lượng thì ghi cache cùng chứng chỉ và các cạnh phụ thuộc ngược (§3.4).

Bản thảo: `pdf/TRACE-CAG.tex` mục 2 (cùng nội dung, kèm Algorithm 1) và mục 8 (kết quả).

Claim an toàn khi viết khoá luận:

> TRACE-CAG introduces an application-level reuse controller that organizes
> reusable grounded-generation artifacts by graph-local concept state and admits
> them through an explicit profile-state compatibility boundary, and records a
> certificate for every admission.

Claim **phải tránh**: *"TRACE-CAG is the first state-aware cache system."* — quá rộng,
dễ bị bác bởi các nghiên cứu semantic cache, context-aware cache, verified cache. Cũng tránh
*"hơn CAG ở mọi mặt"* (§1.3).

---

## 2. Quy trình — luồng graph

`graph.py` dựng `StateGraph(TraceCAGState)`:

```
input_node
   │
cache_gate_node ──── cache_hit ────────────────────────────► END
   │ process
kg_diagnose_node            (kg_expand ∥ diagnose, chạy song song bằng asyncio.gather)
   │ route_after_diagnosis
   ├──► ask_clarify_node ─────────────────────────────────► END
   ├──► vietnamese_node ──┐
   └──► retrieve_node ◄───┘
           │
       generate_node ─────────────────────────────────────► END
```

| node | việc | file |
|---|---|---|
| `cache_gate_node` | quyết định reuse / patch / full (§3.1) | `cache_utils.py` |
| `kg_diagnose_node` | mở rộng khái niệm trên KG (Kuzu) và chẩn đoán lỗi người học, song song | `nodes_v2.py` |
| `retrieve_node` | truy hồi lai có ngân sách, chấm điểm hợp nhất (§3.6) | `retrieve.py` |
| `generate_node` | sinh câu trả lời; tác vụ benchmark rẽ sang reader QA (§4) | `generate.py` |
| `ask_clarify_node` | hỏi lại khi ý định không rõ | `nodes_v2.py` |
| `vietnamese_node` | xử lý yêu cầu tiếng Việt rồi quay lại truy hồi | `nodes_v2.py` |

![Luồng xử lý một yêu cầu](figures/tracecag_1_luong_xu_ly.png)

Cache được **ghi trong `generate_node`** (`generate.py`, `qa_generation.py`), không phải
ở `END`.

---

## 3. Thuật toán

### 3.1 Cổng cache RAPID — quyết định ba nhánh

`cache_gate_node` (docstring: *RAPID Risk-Aware Cache Gate, paper Alg. 1*). Với rủi ro
tái dùng ρ ∈ [0, 1]:

| quyết định | điều kiện | hành động |
|---|---|---|
| **reuse** | ρ ≤ τ₀ **và** PCC hợp lệ | trả câu trả lời đã cache |
| **patch** | ρ ≤ τ₁ **và** PCC cho phép vá | vá phần chênh của câu trả lời cũ |
| **full** | còn lại | chạy toàn bộ pipeline |

τ₀ = `TRACECAG_PCC_TAU_REUSE` = **0,25**, τ₁ = `TRACECAG_PCC_TAU_PATCH` = **0,55**.

Ba lớp:

- **L0** — khoá chính xác `MD5(input chuẩn hoá ‖ trình độ [‖ phạm vi benchmark])`.
- **L1** — gần-trúng có chứng nhận trạng thái (SCAR-L1, §3.3), gom ứng viên theo
  bucket khái niệm.
- **L2** — không tái dùng, chạy pipeline đầy đủ.

Cổng dừng ngay ở `full` nếu cache tắt, nếu không đọc được epoch hồ sơ học viên, hoặc
không xác định được phạm vi người dùng — không bao giờ đoán.

![Cổng cache: L0 → PCC → SCAR-L1 → reuse / patch / full](figures/tracecag_2_cong_cache.png)

### 3.2 PCC — Profile Cache Compatibility (cổng cứng)

`tracecag_benchmark/tracecag/pcc.py`:

```
PCC(x, m) = S(x, m) ∧ A(x, m)
  S = IntentOK ∧ ProfileOK ∧ ConceptOK ∧ EpochOK
  A = VersionOK ∧ Fresh ∧ TargetOK ∧ EvidenceOK
```

Trả **False khi lệch bất kỳ chiều nào** — không chấm điểm mềm ở bước này. Các chiều
bắt buộc: `intent, level, profile_epoch, policy_version, kg_version, answer_target`.

### 3.3 SCAR-L1 — rủi ro tái dùng có chứng nhận trạng thái

`l1_state_cache.decide_l1_reuse`. Sau khi qua các ràng buộc cứng, rủi ro là tổng có
trọng số:

```
ρ = 0,20 · intent_drift
  + 0,30 · (1 − Jaccard(khái niệm))
  + 0,15 · (1 − Jaccard(quan hệ))
  + 0,20 · evidence_drift
  + 0,15 · max(age_ratio, version_drift)        (kẹp vào [0, 1])
```

- **reuse** nếu câu hỏi chuẩn hoá trùng khớp và ρ ≤ 0,25
- **patch** nếu ρ ≤ 0,55 (`state_compatible_near_hit`)
- **full** nếu khác, hoặc nếu Jaccard khái niệm < 0,50, hoặc ứng viên đã hết hạn

Chiều nào thiếu giá trị ở bất kỳ phía nào cũng đẩy về `full`. Phiên bản schema
chứng chỉ khác nhau cũng đẩy về `full`.

### 3.4 Chứng chỉ khả nhận và vô hiệu hoá có mục tiêu

- Mỗi câu trả lời cache mang một **chứng chỉ khả nhận** liệt kê các phụ thuộc của nó
  (`_build_admissibility_certificate`).
- Trước khi reuse, **kiểm lại ảnh chụp phụ thuộc** (`recheck_dependency_snapshot`):
  phụ thuộc nào đã đổi phiên bản thì loại.
- **Chỉ mục phụ thuộc ngược** (`invalidation.py`): đổi một phụ thuộc thì vô hiệu đúng
  các artifact trỏ vào nó, không xoá cả cache.
- **Phiên bản bucket** theo epoch hồ sơ: hồ sơ học viên đổi thì bucket cũ hết hiệu lực.

### 3.5 Vá câu trả lời

Vá **không viết lại nội dung**. `_patch_response` chỉ chạm hai slot khai báo sẵn:

1. đổi nhãn trình độ trong câu trả lời, `(A2)` → `(B1)`;
2. nối `(Also related: …)` với các khái niệm mới — chỉ khái niệm đồ thị (`concept:`,
   `intent:`), không bao giờ token từ vựng (`token:…` từng lọt ra và làm EM giảm một
   nửa lần đầu L1 phục vụ).

Hai cửa:

- `_patch_allowed`: chiều nào đổi (khái niệm, câu hỏi) cũng phải nằm trong
  `patchable_slots` của chứng chỉ.
- `_patch_postconditions_hold`: sau khi vá, hash **phần sự kiện** (câu trả lời bỏ hai
  slot trên) và hash **nguồn** (`item_id`, `title` của `retrieval_trace`) phải trùng
  với chứng chỉ. Vỡ thì chạy `full`.

### 3.6 Truy hồi ở luồng sản phẩm

`retrieve_node` (*Budgeted hybrid retrieval, paper Alg. 5*), hai giai đoạn: bằng chứng
cục bộ trên đồ thị (rẻ) rồi bằng chứng vector (có ngân sách). Điểm hợp nhất:

```
s = 0,5 · 1/(1 + độ_sâu_KG) + 0,3 · cos(MiniLM) + 0,2 · exp(−0,01 · Δlượt)
```

### 3.7 Mô hình sinh

Model lấy từ `GROQ_MODEL`. Benchmark ghim `qwen/qwen3.8-27b` trong
`model-development/.env`. Chat sản phẩm chạy `reasoning_effort: "none"` vì nhiều
caller parse JSON. Reader benchmark đặt giá trị riêng (§4.4) — `_throttled_post_json`
chỉ chèn `"none"` khi caller **không** tự đặt.

⚠ `ai-service/.env` (local) đang đặt `GROQ_MODEL=groq/compound-mini` — model mà
`LexiLingo/CLAUDE.md` cấm (agentic, stream ra `delta.reasoning`, từng làm sập chat
2026-08-19). Chưa sửa vì là cấu hình sản phẩm, nằm ngoài phạm vi benchmark.

### 3.8 Cache trong thực tế: kiểm chứng 2026-10-18

Không có "nạp trước KV cache" nào trong ai-service (không có `kv_cache`, `past_key_values`, `prefix_cache`; `cached_tokens` của nhà cung cấp bằng 0).
Cache của TRACE-CAG là **cache câu trả lời**: lượt đầu sinh và ghi, lượt sau mới trúng. Nhánh `cag_longcontext` là CAG theo nghĩa nhét cả danh sách
50 đoạn vào ngữ cảnh, không phải nạp KV. **Mọi nhánh F1 ở §4 đều tắt cache** (`cache_policy="off"`), nên số F1 không dính cache.

Đo trên `tracecag_cached`, 40 câu, hai lượt (`data/…` không lưu; chạy lại bằng `--modes tracecag_cached --cache-repeats 2`):

| | lượt 1 (cold) | lượt 2 (warm) |
|---|---|---|
| trúng cache | 0/40 | 12/40 (tầng L0, 30%) |
| đáp án so với lượt 1 | — | **giống hệt 40/40**, F1 như nhau (0,182) |
| tổng token | 24,2k | 17,7k (−27%) |

- **Đúng thiết kế**: không trúng nhầm giữa các câu khác nhau; câu trúng trả đúng đáp án cũ với 0 lần gọi.
- **Vì sao chỉ 30% trúng**: 27/28 câu trượt có đáp án lượt đầu là `unknown`. Cổng chất lượng của benchmark (`_is_low_quality_benchmark_answer`: rỗng,
  `unknown`, >32 từ, cụm từ chối, điểm hỗ trợ <0,12) **cố ý không tái dùng** chúng; cổng này không dùng đáp án đúng nên không rò rỉ, và chỉ áp dụng cho
  benchmark QA (`benchmark_task` multihop/retrieval). Câu trúng có F1 trung bình 0,608, câu trượt 0,0. Tỉ lệ trúng ở lượt hai vì thế đo **chất lượng
  đáp án**, không đo sức chứa của cache.
- Một câu (`2hop__57638_615257`) bị provider "không phản hồi" ở cả hai lượt và lặp lại qua nhiều run: chưa tìm nguyên nhân.

---

## 4. Cấu hình multi-hop QA hiện hành

Đây là đường mà benchmark đo. Mọi cơ chế dưới đây đều là **field khai báo** trong
`tracecag_bench/catalog.py::ModeSpec`, nên mỗi cái ablate được riêng.

![Đường multi-hop QA hiện hành](figures/tracecag_3_multihop_qa.png)

### 4.1 Truy hồi

```
corpus khử theo (tiêu đề, văn bản)
  → BM25 Okapi  ┐
  → MiniLM-L6   ┴─ RRF k=60 ─→ top-50 ─→ cross-encoder ms-marco-MiniLM-L-6-v2 ─→ shortlist 50
```

- **Corpus**: mỗi đoạn văn khác nhau là một đoạn, kể cả khi chung tiêu đề.
  `item_id` = tiêu đề viết thường nếu tiêu đề là duy nhất, thêm hậu tố `#k` nếu trùng.
- **RRF thay vì trộn tuyến tính**: một hằng số, không cần chỉnh theo dataset.
- **Rerank đúng 50**: đo rerank 25/50/100/200 — 50 tốt nhất, sâu hơn không tăng.

### 4.2 Ranker `flat` giữ nguyên thứ tự retriever

Ranker không chấm điểm lại cái retriever đã xếp. Ranker cũ dùng `max()` của 8 công
thức trùng từ và đã **kéo all-support@5 từ 0,270 xuống 0,165** — dưới cả fusion trần.
Truyền thứ tự bằng `retrieval_rank` (không truyền `retrieval_score`, vì logit
cross-encoder bị `_clip01` ở hạ nguồn kẹp về 0/1).

### 4.3 Cửa sổ 5 đoạn

Đã đo 5 / 10 / 20 / 50: đọc nhiều hơn thì **lấy được** thêm chứng cứ nhưng reader
**dùng kém đi** nhanh hơn. `window 20 − 5 = −0,041 F1, p = 0,014`.

### 4.4 Reader

- `reasoning_effort: "low"` — `"default"` là no-op y như `"none"` (5 token output,
  trường `reasoning` rỗng); `low/medium/high` mới bật suy luận (~89 token).
- `max_tokens = 320`: đây là **giữ chỗ** trên ngân sách OTPM 1.000 token/phút/key,
  không phải trần sử dụng (§5.4).
- **Không cho bỏ cuộc** (`allow_abstain=False`): không câu MuSiQue nào có đáp án
  "unknown", nên bỏ cuộc ăn đúng 0 điểm còn đoán thì ≥ 0.
- **Sàn dự phòng**: nếu suy luận tiêu hết ngân sách, Groq trả `content` rỗng và trace
  nằm ở `message.reasoning`; reader cảnh báo rồi trả lời lại câu đó **không** suy
  luận, ghi `reasoning_fallback` vào `models_used` của chính observation.

### 4.5 IRCoT — một vòng bắc cầu trên toàn corpus

1. LLM đọc ngữ cảnh, trích **thực thể cầu nối** cần tra tiếp.
2. Truy vấn **toàn corpus** chỉ bằng thực thể đó, lấy top-2 (hook
   `_BENCHMARK_CORPUS_SEARCH`, runtime đăng ký khi dựng retriever).
3. Bỏ đoạn reader đã có — so **theo văn bản**, không theo tiêu đề.
4. **Hợp đồng cầu nối** (`_ircot_bridge_contract`) loại đoạn không neo vào thực thể.

Vì sao từng chi tiết:

| chi tiết | số đo |
|---|---|
| tìm trên corpus thay vì trong shortlist | lấp mắt xích thiếu 33,8% → **57,4%**; F1 **+0,147**, p<0,0001 |
| truy vấn chỉ là thực thể | ghép thêm câu hỏi kéo top-1 về mắt xích đầu: 45,9% → 9,5% |
| giữ hợp đồng cầu nối | đoạn bị loại là gold 9,5%, đoạn được nhận 53,7% |

### 4.6 Hành trình F1 — mỗi bước quy được về một field

Đo trên bộ `musique` cũ (2-hop, corpus thiếu — xem §5.1), n=200, trong cùng run:

| bước | F1 | Δ | p |
|---|---|---|---|
| ranker lexical, không IRCoT | 0,211 | — | — |
| giữ thứ tự retriever *(vs graph / memory)* | — | +0,044 / +0,056 | 0,048 / 0,018 |
| + IRCoT | 0,294 | +0,083 | <0,0001 |
| + suy luận reader | 0,360 | +0,066 | 0,0002 |
| + không cho bỏ cuộc | 0,403 | +0,038 | 0,079 *(chưa chốt)* |
| + IRCoT trên toàn corpus | **0,574** | **+0,147** | **<0,0001** |

**Mức tăng giữa các bước đáng tin; con số tuyệt đối thì không** — bộ đo đó có lỗi ở
§5.1. F1 trên bộ công bằng ở §4.7.

Cột F1 lấy từ run chứa bước đó nên **không cộng thẳng** từ dòng này sang dòng khác (nhánh có suy luận
dao động ~0,02 giữa các run, vd. cùng một nhánh 0,401 ở `guess200` và 0,420 ở `budget200`); chỉ Δ trong cùng run mới đáng tin.
Cột F1 ở đây tính trên các câu **có trả lời**, nên lệch tối đa 0,003 so với `RUN_INDEX.md`, nơi câu lỗi tính 0
(0,403 = 0,401 × 200/199).

### 4.7 Kết quả đầu tiên trên bộ công bằng (2026-10-14)

`musique_hipporag`, 200 trong 1.000 câu (seed 42; 95 / 70 / 35 câu 2 / 3 / 4-hop), reader `qwen/qwen3.8-27b`,
cùng retriever. Report: `writing_outputs/20261005_f1_literature_survey/data/fair_hippo200.json.gz`;
ảnh: `reports/legacy/2026-10-14_to_10-18_fair-set-pre-campaign/figures/fair_hippo200/` (đầu ra trước chiến dịch, xem `reports/legacy/README.md`).

| nhánh | F1 (CI 95%) | EM | ghi chú |
|---|---|---|---|
| `rag_topk` (RAG top-5) | 0,237 (0,181–0,296) | 0,200 | baseline |
| `rag_topk_ircot_think_guess_cx` (hệ thống đầy đủ) | **0,549** (0,485–0,612) | 0,465 | Δ = **+0,312** (0,254–0,372), p<0,0001, thắng/thua 76/1 |
| `…_cx_rb` (suy luận ở bước cầu nối) | 0,361 | 0,315 | **không dùng được**: 74/200 câu không có phản hồi |

- **Δ +0,312 không quy được về một cơ chế**: bốn field khác nhau cùng lúc (IRCoT, suy luận, không bỏ cuộc,
  cầu nối trên corpus). Nó là mức tăng của cả hệ thống so với RAG thuần, không phải của một khối.
- **Theo hop** (`rag_topk` → đầy đủ): 2-hop 0,268 → 0,618; 3-hop 0,271 → 0,541; 4-hop 0,088 → 0,379.
- **Không phải kiến thức nội tại của reader**: trong 93 câu đúng EM, đáp án nằm ở cửa sổ 5 đoạn (65), ở đoạn cầu nối
  (24), hoặc ở cả hai nơi đều không (4, ~4%). Chỉ số `answer_in_context@5` (46,5%) không đếm đoạn cầu nối vì chúng
  không nằm trong `retrieval_trace`, nên F1 vượt trần đó là bình thường.
- **Nhánh `_rb` lần đầu hỏng do một lỗi phân loại 429, không phải do ý tưởng** (74/200 câu mất; log có 138 dòng
  `Skipping disabled provider=groq`: xem §7). **Chạy lại 2026-10-16 với bản sửa** (`data/fair_rb_rerun.json.gz`, Validation PASS, 0 lỗi),
  cùng nhánh cx trong một run: F1 **0,557 so với 0,549**, Δ **+0,008** (CI −0,006…+0,025), p=0,34, thắng/thua 3/1. Suy luận ở bước cầu nối
  **không có tác dụng đo được** và chậm hơn ~17% (96,8 s so với 82,8 s mỗi câu khi chạy đồng thời), nên không đáng giữ `ircot_reasoning="low"`.
  Nhánh cx tái hiện y hệt lần trước (0,549 / EM 0,465).
- R@5 62,6% trong report khớp theo **tiêu đề** (§5.2); số theo đoạn, trên 1.000 câu, là 0,578 (§4.10). Không đặt cạnh nhau.

**Chưa so được với số đã công bố.** HippoRAG 2 (48,6) dùng reader Llama-3.3-70B không suy luận, cho reader đúng 5 đoạn;
ở đây reader là qwen3.8-27b có suy luận và thấy thêm tối đa 2 đoạn cầu nối (183/200 câu được bổ sung đoạn cầu nối; 10 câu khác bị hợp đồng cầu nối từ chối), với n=200 nên
CI rộng ±0,06 và mép dưới (0,485) chạm 48,6. Con số 54,9 chỉ trùng ngẫu nhiên với F1 của HopRAG (GPT-4o, top-20): khác
reader, khác số đoạn. Để báo được: chạy đủ 1.000 câu (ước tính ~1,9 triệu token từ chi phí §5.4, hơn một ngày quota 7 org), kèm điều khiển
closed-book và dựng lại một baseline đã công bố bằng **cùng reader** (đã làm một phần: §4.8).

### 4.8 Baseline công bố dựng lại bằng cùng reader (2026-10-16)

Công thức: `StandardRAG` của HippoRAG 2 (bài báo, reader Llama-3.3-70B: F1 MuSiQue **31,3** với Contriever, **26,1** không truy hồi) —
top-5 đoạn, prompt hệ thống + một ví dụ mẫu + `Thought:`/`Answer:`, đáp án là `split('Answer:')[1]`. Nguồn đã xác minh:
`sources/research_20261014_hipporag2_standard_rag_recipe.json`. Mã: `benchmark/published_baseline.py` (prompt chép nguyên bản vào
`benchmark/published/`, ghim sha256). Report: `data/published_baseline_all.json.gz`. Cùng 200 câu, cùng reader `qwen3.8-27b` (reasoning
tắt, vì prompt tự có chuỗi suy luận), `max_tokens` 1.000. Ba kiểu truy hồi dưới cùng một prompt: Contriever (mã hoá trên CPU), retriever của
ta (`ours`), và không truy hồi (closed-book; công thức cho hàng "None" của bài báo không nằm trong mã đã đọc nên đây là suy luận).

| nhánh | F1 (CI 95%) | EM | 2 / 3 / 4-hop | thiếu `Answer:` |
|---|---|---|---|---|
| Contriever, công thức gốc | 0,314 (0,256–0,372) | 0,220 | 0,387 / 0,313 / 0,117 | 92 |
| Contriever + ép kết luận *(lệch công thức)* | 0,412 (0,351–0,472) | 0,305 | 0,467 / 0,420 / 0,243 | 0 |
| `ours`, công thức gốc | 0,363 (0,301–0,424) | 0,285 | 0,455 / 0,379 / 0,081 | 87 |
| `ours` + ép kết luận | 0,473 (0,409–0,535) | 0,370 | 0,512 / 0,499 / 0,315 | 0 |
| closed-book, công thức gốc | 0,135 (0,094–0,178) | 0,080 | 0,170 / 0,133 / 0,045 | 102 |
| closed-book + ép kết luận | 0,199 (0,151–0,249) | 0,125 | 0,181 / 0,253 / 0,136 | 0 |
| `rag_topk` của ta | 0,237 (0,181–0,296) | 0,200 | 0,268 / 0,271 / 0,088 | — |
| hệ thống đầy đủ | 0,549 (0,485–0,612) | 0,465 | 0,618 / 0,541 / 0,379 | — |

Một câu provider không trả lời tính là 0 (closed-book có 1 câu ở mỗi bản), như trong báo cáo gốc; điểm theo hop dùng cùng quy ước.

"Ép kết luận" = với câu chưa tới `Answer:`, thêm một lượt yêu cầu reader chốt đáp án; **không có trong công thức công bố**, nên mọi kết luận
dưới đây đều nêu cả hai cột.

Δ ghép cặp, cùng 200 câu (hai run khác nhau cho nhánh hệ thống đầy đủ; nhánh này tái hiện y hệt giữa hai lần chạy):

| so sánh | công thức gốc | ép kết luận |
|---|---|---|
| retriever của ta thay Contriever (`ours` − Contriever) | +0,049 (−0,016…+0,113), p=0,14 | +0,061 (−0,004…+0,126), p=0,063 |
| **cơ chế của hệ thống** (hệ thống đầy đủ − `ours`) | **+0,186** (0,122…0,252), p<0,0001 | **+0,076** (0,010…0,143), p=0,025 |
| hệ thống đầy đủ − Contriever | +0,235 (0,165…0,307), p<0,0001 | +0,138 (0,064…0,212), p=0,0006 |
| truy hồi nói chung (`ours` − closed-book) | +0,229 (0,163…0,295) | +0,275 (0,206…0,344) |
| `rag_topk` − `ours` (cùng retriever, khác prompt) | −0,125 (−0,188…−0,064) | −0,235 (−0,297…−0,175) |

- **Mức hơn thật của riêng các cơ chế của hệ thống** (IRCoT trên corpus + suy luận + không bỏ cuộc + prompt riêng), khi retriever đã cố định: **+0,076
  đến +0,186**, tuỳ cách xử lý câu mà reader không kết luận được. Mức "+0,312 so với `rag_topk`" ở §4.7 **không dùng được**: `rag_topk` kém
  `ours` 0,125–0,235 chỉ vì prompt của nó (cho phép bỏ cuộc, không có chuỗi suy luận hiển thị).
- **Retriever của ta chỉ hơn Contriever khoảng +0,05 đến +0,06**, chưa đủ chắc ở n=200 (CI chạm 0) dù hơn 11 điểm recall@5 (57,8 so với 46,6).
- **Reader không phải đang thuộc đáp án**: closed-book chỉ đạt 0,135–0,199 (bài báo 26,1 với Llama-3.3-70B); phần lớn mức tăng là do đoạn truy hồi.
- **Độ trung thực của retriever được xác nhận**: recall@5 của Contriever gốc trên CPU là **46,6** trên 1.000 câu, đúng bằng bài báo (§7 nói vì sao phải là CPU).
- **F1 0,314 của Contriever chỉ trùng số với 31,3 của bài báo, không xác nhận gì**: reader khác, và 46% câu không bao giờ tới `Answer:`.
- **Reader không dừng suy luận khi đoạn truy hồi thiếu đáp án**: 87–102 câu mỗi nhánh chạm trần 1.000 token khi còn đang tự tranh luận. Công thức gốc
  cho 2.048 token; trên Groq, 1.000 token đầu ra mỗi phút mỗi key là trần thực tế.
- **Dùng lại câu trả lời cũ**: 86/200 câu Contriever có top-5 trùng cả thứ tự với lần chạy trước nên được chép lại; hỏi lại 8 prompt đó, văn bản giống hệt 8/8.

### 4.9 Hệ thống đang thua ở đâu (2026-10-16)

Với 86 câu sai của hệ thống đầy đủ (F1 < 0,5, run `fair_hippo200`), kiểm xem chuỗi đáp án có nằm trong ngữ cảnh mà reader nhận được (cửa sổ 5 đoạn
cộng đoạn cầu nối) hay không. Đây là phép đo xấp xỉ theo chuỗi:

| | câu sai | đáp án **không có** trong ngữ cảnh (truy hồi thiếu) | đáp án **có** trong ngữ cảnh (reader sai) |
|---|---|---|---|
| 2-hop | 33 | 23 | 10 |
| 3-hop | 32 | 18 | 14 |
| 4-hop | 21 | 17 | 4 |
| **Tổng** | **86** | **58 (67%)** | **28 (33%)** |

Hai phần ba lỗi là thiếu bằng chứng, riêng 4-hop là 81%. **Hai hướng đã thử** (kết quả ở §4.10): đổi nhánh dense sang `bge-base`, và IRCoT nhiều vòng (`ircot_rounds`, CoRAG báo chuỗi 1 → 6 vòng cho +9,2 F1 ở thiết lập khác).

### 4.10 Xử lý thiếu bằng chứng (2026-10-18)

**Đổi nhánh dense sang `bge-base`: không đáng.** Passage-level, cả 1.000 câu, ghép cặp với cấu hình hiện tại (`retrieval_lab.py` + cache bge đã đối chiếu CPU):

| cấu hình | recall@5 | all-support@5 |
|---|---|---|
| dense MiniLM / dense bge-base | 48,6 / 55,6 | 13,8 / 20,2 |
| fusion MiniLM (hiện tại) / fusion bge-base / fusion cả hai dense | 49,0 / 51,7 / 53,3 | 14,4 / 17,3 / 18,1 |
| **rerank** MiniLM (hiện tại) / bge-base / cả hai dense | 57,8 / 58,4 / 58,1 | 23,3 / 23,9 / 23,6 |

Dense đơn lẻ tăng mạnh nhưng càng về sau càng mất: sau rerank chỉ còn recall@5 **+0,53** điểm (CI +0,06…+1,01) và all-support@5 **+0,60**
(CI −0,10…+1,40). Cross-encoder đã quyết định hạng nên retriever tầng một không phải đòn bẩy.

**IRCoT nhiều vòng** (trường `ircot_rounds`, mặc định 1; nhánh `…_cx_r2`, `…_cx_r3`; n=200, cùng một run, mỗi cặp chỉ khác đúng một field):

| số vòng | F1 | EM | 2 / 3 / 4-hop | đáp án có trong ngữ cảnh | F1 khi đáp án có trong ngữ cảnh |
|---|---|---|---|---|---|
| 1 | 0,549 | 0,465 | 0,618 / 0,541 / 0,379 | 67,5% | 0,759 |
| 2 | **0,580** | 0,490 | 0,667 / 0,546 / 0,445 | 74,2% | 0,742 |
| 3 | 0,570 | 0,480 | 0,645 / 0,525 / 0,473 | 76,9% | 0,708 |

- 1 → 2 vòng: **+0,033** (CI −0,002…+0,069, p=0,066, thắng/thua 16/9); 2 → 3 vòng: −0,007 (p=0,64). Trên n=500 (nhánh 2 vòng mất 66 câu cuối do hết hạn mức
  ngày, nên chỉ so được 432 cặp, mất ngẫu nhiên theo vị trí): +0,018 (CI −0,009…+0,045, p=0,20). **Chưa đủ chắc để đổi mặc định.**
- **Cơ chế đúng như giả thuyết**: độ phủ bằng chứng tăng (đáp án có trong ngữ cảnh 67,5% → 74,2% → 76,9%; 3-hop 70% → 81–83%; 4-hop 49% → 54–60%).
  **Nhưng reader bị nhiễu**: F1 trên những câu đã có đáp án trong ngữ cảnh giảm dần (0,759 → 0,742 → 0,708). Cả 5 câu đúng ở 1 vòng mà sai ở 2 vòng đều **còn đáp án trong
  ngữ cảnh** (không phải bị cắt mất).
- **Đoạn cầu nối nào là thừa**: tỉ lệ đoạn thêm vào là đoạn hỗ trợ thật theo (vòng, hạng): vòng 1 hạng 1 **37%**, hạng 2 **17%**; vòng 2 hạng 1 26%, hạng 2 12%; vòng 3
  chỉ 14% và 5%. Đoạn hạng 2 chính xác khoảng một nửa đoạn hạng 1.
- Bước tiếp đã xếp lịch: trường `ircot_bridge_k` (đoạn thêm mỗi hop, mặc định 2) với nhánh 2 vòng/1 đoạn và 3 vòng/1 đoạn, so với 2 vòng/2 đoạn trong cùng run
  (`profile ircot_bridge_k_ablation`, kết quả chưa có).
- **Bài học hạn mức**: `total_tokens` chỉ tính lần gọi reader; mỗi vòng IRCoT thêm một lần gọi suy luận không được ghi, nên chi phí thật của một run nhiều vòng gấp
  ~2 lần số ghi nhận. Chạy n=500 cho hai nhánh đã làm cạn hạn mức ngày của gần cả 19 tổ chức.

### 4.11 Chiến dịch n=500: ba trục, và vì sao baseline phải đọc cùng chính sách (2026-10-22)

Báo cáo: `reports/campaign/reports/final-n500.json`, `cag-50-n500.json`, `latency-system-n30.json`, `latency-baselines-n30.json`
(mọi nhánh `cost=measured`). Validation PASS; nhánh hệ thống 2 câu lỗi.

| nhánh (n=500, song song ×7) | F1 [CI 95%] | EM | token/câu | lần gọi/câu |
|---|---|---|---|---|
| TRACE-CAG (`rag_topk_ircot_think_guess_cx`) | **0,522** [0,481; 0,562] | 0,442 | 2.006 | 2,38 |
| CAG 50 đoạn (`cag_longcontext`) | 0,217 [0,182; 0,254] | 0,206 | 3.912 | 1,00 |
| RAG top-5 (`rag_topk`) | 0,221 [0,187; 0,255] | 0,180 | 650 | 1,04 |

F1 theo hop (TRACE-CAG / RAG / CAG): 2-hop 0,605 / 0,272 / 0,295; 3-hop 0,469 / 0,214 / 0,164; 4-hop 0,360 / 0,065 / 0,079.

**Mức +0,30 F1 so với CAG và RAG top-5 không dùng làm luận điểm được**: hai nhánh này được trả "unknown" và làm vậy ở **289/500 (58%)** và
**350/500 (70%)** câu, trong đó CAG có **200 câu** mang chuỗi đáp án ngay trong ngữ cảnh; chúng không suy luận (2 token đầu ra). 76% ΔF1 so với RAG
và hơn 100% ΔF1 so với CAG nằm ở các câu baseline bỏ cuộc. Trên 149 câu cả CAG và TRACE-CAG đều trả lời, CAG còn hơn TRACE-CAG (0,730 so với 0,699); trên 211
câu RAG có trả lời, TRACE-CAG vẫn hơn (0,694 so với 0,523). Từ đây hai nhánh đó chỉ là **tham khảo**; baseline chính và đối chứng đọc cùng chính
sách với hệ thống: `cag_longcontext_think_guess` và `rag_topk_think_guess` (đơn vị `fair-cag-n500`, `fair-rag-n500`; nhánh RAG khác hệ thống đúng
`enable_ircot` + `ircot_corpus`, khác CAG đúng `read_all`), cùng `ours_forced` và `hipporag_forced`. `fair-rag-n500` chạy lại cả TRACE-CAG trong
cùng run; `final-n500` khi đó là phép kiểm tái lập.

**Độ trễ chỉ đọc từ run tuần tự** (n=30, concurrency 1): provider p50 TRACE-CAG **1.319 ms** (p95 1.467), RAG top-5 243 ms, `ours_forced`
1.546 ms. Cùng TRACE-CAG đo song song ở n=500 cho p50 11.122 ms: phần chênh là hàng đợi phía Groq, không phải hệ thống. Cũng ở n=30,
TRACE-CAG tốn **2.103** token/câu so với **3.068** của `ours_forced` (đối chứng công thức HippoRAG 2, ép kết luận), F1 0,487 so với 0,462: rẻ
hơn, nhanh hơn, không kém hơn. n=30 không kết luận được gì (CI ±0,17); `rag-ours-n500` là số quyết định. Ở n=200, hiệu với `ours_forced` là
+0,076 [0,010; 0,143].

**Ngân sách suy luận cạn ở 41% câu**: 204/500 câu của TRACE-CAG dùng hết 320 token suy luận, nhận nội dung rỗng và trả lời lại không suy
luận (`reader_nothink`); F1 nhóm này 0,250 so với 0,714 ở nhóm suy luận xong (lẫn với độ khó: câu khó nghĩ lâu hơn). Mức 31% ghi trong
`catalog.py` là số cũ. Các nhánh công bằng dùng cùng ngân sách nên so sánh không lệch; nâng ngân sách (`..._b640`) là thay đổi cấu hình, ngoài
phạm vi đã chốt.

### 4.12 Bảng đóng góp từng khối, cache của hệ thống cuối, và phép so với đối chứng công thức (2026-10-25)

Báo cáo: `ladder-n200.json`, `final-system-cache-n200.json`, `rag-ours-n500.json` (Validation PASS cả ba; lỗi ≤1,5% mỗi nhánh; `cost=measured`).

| bước (n=200, mỗi bước khác bước trước đúng một field) | F1 [CI 95%] | EM | token/câu | ΔF1 so với bước trước [CI 95%] |
|---|---|---|---|---|
| RAG top-5 | 0,242 [0,186; 0,300] | 0,205 | 625 | — |
| + IRCoT | 0,297 [0,236; 0,357] | 0,255 | 1.309 | +0,055 [+0,012; +0,098] |
| + suy luận | 0,389 [0,325; 0,453] | 0,330 | 1.879 | +0,093 [+0,055; +0,134] |
| + không bỏ cuộc | 0,476 [0,413; 0,541] | 0,380 | 1.955 | +0,085 [+0,044; +0,128] |
| + cầu nối trên toàn corpus (TRACE-CAG) | **0,549** [0,485; 0,612] | 0,465 | 2.021 | +0,073 [+0,029; +0,120] |

Mọi bước đều có CI loại 0 ngay ở n=200. Chi phí tăng chủ yếu ở hai bước đầu (IRCoT +683, suy luận +570 token/câu); "không bỏ cuộc" và cầu nối chỉ +76 và +66
token cho +0,085 và +0,073 F1. **Cẩn trọng khi đọc**: "suy luận" và "không bỏ cuộc" là **chính sách của reader** (+0,178), chỉ IRCoT và cầu nối (+0,128) là truy hồi;
đây là lý do baseline phải đọc cùng chính sách (§4.11) và `fair-rag-n500` mới trả lời được "phương pháp đóng góp bao nhiêu khi chính sách bằng nhau". F1 theo hop (2/3/4):
RAG 0,278 / 0,271 / 0,088 → cuối 0,618 / 0,541 / 0,379; hop 4 hưởng lợi nhất từ "không bỏ cuộc" (0,165 → 0,360).

**Tái lập**: cùng 200 câu trong hai run khác nhau (ladder và `final-n500`), 197/200 đáp án giống hệt; F1 0,242/0,242 (RAG) và 0,549/0,551 (cuối). Số n=200 của run
14/10 (0,549 / EM 0,465) trùng đến chữ số thứ ba. **Nhưng 200 câu đầu dễ hơn trung bình**: 300 câu còn lại của mẫu n=500 cho F1 0,502, nên số n=200 cao hơn số n=500 (0,522)
khoảng 0,03; số báo cáo là n=500.

**Cache trên hệ thống cuối** (n=200, lượt lạnh rồi lượt ấm): lượt lạnh F1 0,546 [0,482; 0,610] so với 0,549 khi tắt cache; trên 197 câu cả hai cùng trả lời, ΔF1 +0,002
[0,000; +0,005], tức cache **không làm giảm độ chính xác** (3 câu lỗi của nhánh cache làm F1 tổng thấp hơn 0,003). Lượt ấm: **197/200 (98,5%) trúng L0**, đáp án giống lượt lạnh
197/197, **39 so với 1.976 token/câu (−98%; trung bình trên cả 200 câu, câu lỗi tính 0, nên thấp hơn 2.006 ở bảng)**, trễ p50 **6 ms so với 1.588 ms**. Đây là cận trên: lượt ấm lặp lại *y hệt* 100% câu hỏi; mức tiết kiệm thật tỉ lệ với tỉ lệ lặp.

**Phép so quyết định với đối chứng công thức** (n=500, cùng reader, cùng retriever của ta; đối chứng đọc theo công thức HippoRAG 2 và bị ép kết luận): TRACE-CAG F1 0,522
[0,481; 0,562] so với `ours_forced` 0,457 [0,417; 0,496]: **ΔF1 +0,066 [+0,022; +0,108], p=0,0016, n=498**, đồng thời **rẻ hơn 38%** (2.006 so với 3.253 token/câu, 2,38 so với 1,46
lần gọi). CI loại 0 ở n=500 nên đạt tiêu chí đặt trước; hiệu nhỏ (gần mức MDE 0,059 của n=500) và **NOT attributable** (khác nhiều field). So với `ours` nguyên công thức: +0,181
[+0,137; +0,225], token 0,95×.

---

## 5. Phương thức đo

### 5.1 Dataset

| tên | nội dung | dùng khi |
|---|---|---|
| **`musique_hipporag`** | **đúng 1.000 câu + corpus 11.655 đoạn của HippoRAG 2** (`osunlp/HippoRAG_2`, sha256 `98ed4e21…` / `73157a03…`), 518/316/166 câu 2/3/4-hop | **mọi con số báo ra ngoài** |
| `musique_mixed` | 500 câu ngẫu nhiên mọi hop | thử nhanh |
| `musique` | 500 câu, **chỉ 2-hop**, corpus 500 câu | chỉ để so với lịch sử |

Bộ `musique` cũ sai theo hai chiều ngược nhau: chỉ có câu 2-hop (thổi cao), và trước
2026-10-14 corpus khử theo tiêu đề đã **xoá 23,9% đoạn gold**, làm 46,8% câu hỏi
không thể trả lời bằng truy hồi (kéo thấp).

### 5.1b Kích thước mẫu và cách thống nhất (đo 2026-10-18)

**Quy tắc thống nhất.** Mọi con số báo ra ngoài lấy từ **một bộ** (`musique_hipporag`, 1.000 câu) và **một cách lấy mẫu**: `load_public_qa(seed=42)` xáo trộn rồi lấy n câu đầu, nên các mẫu **lồng nhau**
(200 câu ⊂ 500 câu ⊂ 1.000 câu; đã kiểm). Số ở các n khác nhau là các mẫu con của cùng một danh sách, nên so được về thành phần nhưng không so được về độ chắc chắn.

| bộ dữ liệu | số câu | corpus (đoạn duy nhất) | hop (2 / 3 / 4) | dùng cho | được báo ra ngoài? |
|---|---:|---:|---|---|---|
| **`musique_hipporag`** | **1.000** | **11.655** (bằng bài báo) | 518 / 316 / 166 | **mọi kết quả chính** | **có** |
| `musique_mixed` | 500 | 6.841 | 282 / 140 / 78 | thử nhanh nhiều hop | không |
| `musique` (cũ) | 500 | 7.029 (các run cũ ghi 6.287: khử theo tiêu đề) | 500 / 0 / 0 (**chỉ 2-hop**) | chỉ để so lịch sử | không: bộ lỗi |
| `hotpotqa` | 64 (validation) | 631 | — | pilot cũ | không: quá nhỏ, ngoài phạm vi |
| `2wikimultihopqa` | 64 (validation) | 555 | — | pilot cũ | không: quá nhỏ, ngoài phạm vi |
| `query_clusters` | 32 (8 cụm × 4 diễn đạt lại) | 80 | — | L1 / cache | pilot |
| `trace_driftbench` | train 10 / calibration 20 / test 20 cụm = 61 / 122 / 123 biến thể | — | — | an toàn tái dùng | pilot (nhãn `exploratory`) |
| `trace_driftbench_v2_240` | 12 cụm, 96 biến thể | — | — | mở rộng drift | chưa: nhãn chờ duyệt |
| `graphcag_drift_probes` | 48 | — | — | probe cũ | không |

**Bốn tầng cỡ mẫu**, và mỗi tầng được phép kết luận gì (độ rộng CI nửa-bên tính từ độ lệch chuẩn ghép cặp **đo được** ≈ 0,47 điểm F1 mỗi câu: 1,96·0,47/√n):

| tầng | n | hop 2/3/4 | CI ± của một hiệu ghép cặp | hiệu nhỏ nhất phát hiện được (công suất 80%) | được phép |
|---|---:|---|---:|---:|---|
| kiểm chức năng | ≤ 40 | — | > ±0,15 | > 0,22 | chỉ xem chạy được không, **không** kết luận |
| thăm dò | 100 | 44 / 35 / 21 | ±0,092 | 0,13 | chọn hướng, loại ý tưởng; không tuyên bố |
| xác nhận (đang dùng) | 200 | 95 / 70 / 35 | ±0,065 | 0,093 | nói "có hơn", **không** nói hơn bao nhiêu chính xác |
| **cuối (kế hoạch)** | **≥ 500** | 254 / 170 / 76 | **±0,041** | **0,059** | **số báo cáo cuối** |
| toàn bộ | 1.000 | 518 / 316 / 166 | ±0,029 | 0,042 | so với bài báo, chỉ số truy hồi |

Đọc bảng: các hiệu đang có ở n=200 là +0,186 và +0,076 (hệ thống hơn RAG chuẩn cùng retriever) và +0,049 / +0,061 (retriever của ta hơn Contriever). Ở n=500 hai hiệu đầu vẫn loại được 0 nếu giữ nguyên,
còn hiệu của retriever nằm sát ngưỡng phát hiện (0,059), nên **n=500 chưa chắc chốt được nó; n=1.000 thì được**. Số câu 4-hop ở n=200 chỉ 35 nên điểm theo hop rất rộng.

**Cái gì chạy ở n nào (đã dùng thực tế):**

| phép đo | n | ghi chú |
|---|---:|---|
| F1/EM mọi nhánh trong bảng chính, baseline công bố | 200 | nhánh hệ thống chạy hai lần, ra đúng số cũ |
| recall@5, all-support, thử embedder, so retriever | 1.000 | không tốn quota; **không đặt cạnh F1 ở n=200** |
| IRCoT nhiều vòng | 200 (và 500, không hợp lệ: 432 cặp) | n=500 hết hạn mức ngày giữa chừng |
| cache lặp lại (độ chính xác không đổi, token tiết kiệm) | 40 | hai lượt |
| L1 trên cụm diễn đạt lại | 32 | một lượt mỗi câu |
| drift (probe có nhãn) | 123 biến thể ở tập test | số liệu 2026-07-04, không lưu mẫu số |

### 5.2 Thước đo

Token-F1 và EM kiểu SQuAD như scorer chính thức MuSiQue: lowercase → bỏ dấu câu → bỏ
mạo từ → gộp khoảng trắng, **max trên đáp án + alias** (`metrics/text.py`). Alias đọc
từ `output.answer_aliases`.

Chỉ số truy hồi khớp gold **theo tiêu đề** ở trong benchmark. Với đoạn trùng tiêu đề
thì đây là xấp xỉ; khi cần chính xác, khớp theo (tiêu đề, văn bản) như
`benchmark/embedder_sweep.py`.

### 5.3 Quy tắc công bằng

1. **Mỗi phép so khác đúng một field** của `ModeSpec`. `fairness_report` in ra field
   nào khác nhau trong mọi report.
2. **So trong cùng một run.** Nhánh không suy luận là tất định (cùng cấu hình hai run
   → F1 lệch đúng 0,0000), nhưng nhánh có suy luận dao động ~0,02 giữa các run.
3. **Bootstrap ghép cặp**, 10.000 lần, đơn vị là câu hỏi, `seed=42`. Script phải dùng
   `token_f1` của chính benchmark, không cài lại.
4. **Cùng tập câu**: mọi script phải lấy mẫu qua `load_public_qa(seed=42)`, không
   đọc file theo thứ tự.
5. **Một field phải có tác dụng.** Test `test_ranker_field_has_effect.py` fail nếu ba
   ranker cho cùng thứ tự — dù vì field chết hay vì harness mù.

### 5.4 Giới hạn Groq — tính ngân sách trước khi chạy

| giới hạn | giá trị | thấy ở đâu |
|---|---|---|
| **TPD** | 200.000 token/ngày/org; 7 key = 7 org → ~1,4 M/ngày | chỉ trong body 429 |
| ITPM | 7.000 token vào/phút/key | body 429 |
| **OTPM** | **1.000 token ra/phút/key** | body 429 |
| header rate-limit | chỉ bucket theo phút (8.000) | `x-ratelimit-*` |

**Hạn mức này là của chung với production.** 7/7 key Groq trong `.env.production.secrets` cũng nằm trong
`model-development/.env` (so bằng dấu vân tay, 2026-10-16), và production không có nhà cung cấp thứ hai. Mỗi token benchmark
tiêu là token chat thật không còn: run 2026-10-07 đã chạm `Used 199630/200000`, và ngày làm run công bằng tiêu ~1,14M/1,4M.
Quy ước khi production chạy: một ngày benchmark không quá ~50% (≈0,7M) và không dùng 20% cuối. **Cập nhật 2026-10-16**:
production đang tắt, và `model-development/.env` có **19 key thuộc 19 tổ chức** (≈3,8M token/ngày; chỉ 7 key đầu trùng với
production). Khi production bật lại, nên loại 7 key chung khỏi benchmark. Hạn mức là theo **tổ chức**: đếm tổ chức (mã trong thân 429)
chứ đừng đếm key.

Reset TPD lúc 00:00 UTC. Chi phí đo được: nhánh cửa sổ 5 ≈ 775 token vào/câu, IRCoT
thêm ~800, cửa sổ 50 ≈ 3.796. Song song hoá sample (`TRACECAG_BENCHMARK_CONCURRENCY`)
đã chứng minh không đổi kết quả nhưng gần như không nhanh hơn, vì trần là token/ngày.

### 5.5 Lệnh chạy

```bash
cd ai-service/model-development
export PYTHONPATH=/Users/nguyenhuuthang/Documents/RepoGitHub/LexiLingo/ai-service

# F1, so trong cùng run
../venv/bin/python -m benchmark.tracecag_bench.cli public-qa \
  --dataset musique_hipporag --n 200 --seed 42 --cache-repeats 1 --evidence-mode corpus \
  --modes rag_topk rag_topk_ircot_think_guess_cx --report-json out.json

# truy hồi, không tốn quota
../venv/bin/python benchmark/retrieval_lab.py --n 200
../venv/bin/python benchmark/embedder_sweep.py --n 200 --models minilm bge-base

# test (chạy tách, hai cây đều có test_metrics.py)
cd .. && PYTHONPATH=$PWD venv/bin/python -m pytest model-development/benchmark/tests -q
PYTHONPATH=$PWD venv/bin/python -m pytest tests/benchmark -q
```

**Bảng ba trục (chi phí · tốc độ · độ chính xác).** Mỗi lần `public-qa` chạy xong, CLI in và lưu (khoá `three_axis` của báo cáo) bảng từ `reporting/three_axis.py`:
mỗi nhánh có F1/EM, token mỗi câu, số lần gọi provider mỗi câu, `provider_ms` p50/p95 và `wall_ms`; mỗi cặp so sánh có ΔF1, Δtoken (kèm tỉ lệ) và Δ`provider_ms`, đều kèm CI ghép cặp (cùng bootstrap 10.000 lần, `seed=42`).
Token lấy từ sổ usage của từng yêu cầu (`retrieval_meta.llm_usage`: reader, lần gọi IRCoT, lần gọi lại khi suy luận rỗng, lượt ép kết luận), nên **gồm cả các lần gọi mà `total_tokens` không ghi**. Cột `cost` nói số đó đáng tin đến đâu:
`measured` / `recorded_last_call` / `estimated` / `missing`; Δ chi phí chỉ tính khi cả hai nhánh là `measured`. `wall_ms` chỉ là độ trễ khi nhánh chạy từng câu một (`is_latency`); `provider_ms` (thời gian trong HTTP của provider, không gồm chờ throttle) đọc được dù chạy song song.
Xem hoặc gộp báo cáo đã lưu: `python -m benchmark.tracecag_bench.reporting.three_axis <report> [<report> ...]`. `benchmark/published_baseline.py` ghi cùng sổ cho ba baseline công bố.
Báo cáo trước 2026-10-18 không có sổ: cost của chúng là `recorded_last_call` hoặc `missing`.

Mỗi lần `public-qa` / `drift-safety` / `published_baseline` chạy xong, nó **tự xuất ảnh** vào
`<thư mục report>/figures/<tên report>/` (từ 2026-10-22; trước đó là thư mục chung `reports/benchmark_dashboard_assets/figures/`, và test đã từng ghi lẫn vào đó) (PNG + SVG + PDF, kèm
`manifest.json`): chất lượng, latency, token, chất lượng–chi phí, và
**`paired_delta_forest`** — ΔF1 ghép cặp của từng nhánh so với nhánh cha khai báo trong
`compare_to`, kèm CI 95% (bootstrap 10.000 lần, `seed=42`), p, thắng/thua và số cặp. Nhãn ghi
rõ field khác nhau; cặp khác nhiều field bị đánh dấu `NOT attributable`. Số liệu nằm
trong `figure_summary.metrics.paired_deltas` của report JSON, tính bởi
`benchmark/tracecag_bench/reporting/paired.py`. Dùng `--figures-dir` để đổi nơi ghi,
`--no-figures` để tắt. Xuất ảnh là best-effort: lỗi thì in `Figures: SKIPPED (...)`,
report vẫn được ghi và exit code không đổi.

**Bố cục `reports/` (từ 2026-10-22):** `campaign/` là đầu ra của chiến dịch (nguồn số hiện tại), `hipporag/` là dữ liệu và index HippoRAG,
`benchmarks/` để trống cho các lần chạy tay, `legacy/` chứa mọi đầu ra cũ (harness cũ 07–10/2026 và các run bộ công bằng trước chiến dịch,
không có sổ usage), kèm README và sha256. Không lấy số từ `legacy/`.

Hình thống kê cho báo cáo: mỗi lần chạy CLI tự xuất ảnh (style serif, màu pastel, khung đen mảnh, chú thích dưới hình, như hình mẫu của HippoRAG 2).
Vẽ lại từ một report đã lưu theo style hiện tại, kèm bản sao tên ổn định của hai hình thống kê (`paired_delta_forest`, `publicqa_quality`):
`python -m benchmark.export_figures reports/benchmarks/<report>.json --copy-to docs/figures/stats`. Hình của lần chạy không qua validation tự ghi
`run validation FAILED, not evidence` ở đầu hình.

### 5.6 Bản đồ code

| file | vai trò |
|---|---|
| `api/services/trace_cag/graph.py`, `edges.py` | dựng và định tuyến LangGraph |
| `api/services/trace_cag/cache_utils.py` | cổng RAPID, L0, chứng chỉ, vá |
| `api/services/trace_cag/l1_state_cache.py` | SCAR-L1 |
| `api/services/trace_cag/invalidation.py` | chỉ mục phụ thuộc ngược |
| `api/services/trace_cag/retrieve.py` | truy hồi sản phẩm, điểm hợp nhất |
| `api/services/trace_cag/benchmark/ranking.py` | ranker flat / graph / memory |
| `api/services/trace_cag/benchmark/qa_generation.py` | reader, IRCoT, sàn dự phòng |
| `api/services/trace_cag/llm_client.py` | throttle, xoay key, override suy luận |
| `model-development/benchmark/tracecag_bench/catalog.py` | `ModeSpec`, các nhánh, profile, dataset |
| `model-development/benchmark/tracecag_bench/corpus.py` | dựng corpus, BM25+dense+RRF+rerank |
| `model-development/benchmark/tracecag_bench/protocols/public_qa.py` | vòng chạy, abort guard, report |
| `model-development/tracecag_benchmark/tracecag/pcc.py` | định nghĩa PCC |

---

## 6. Đã thử và đã loại

| ý tưởng | kết quả | vì sao loại |
|---|---|---|
| cửa sổ 10 / 20 / 50 | F1 giảm; 20−5 = −0,041, p=0,014 | reader dùng kém đi nhanh hơn độ phủ tăng |
| reranker lớn hơn `bge-reranker-base` | kém MiniLM cả 3 chỉ số, chậm 5,4× | khác phân phối huấn luyện |
| shortlist sâu 100 / 200 | không tăng | cross-encoder là nút thắt, không phải shortlist |
| ngân sách suy luận 640 | F1 +0,0001, p=0,999; 56 lỗi OTPM | fallback là triệu chứng câu khó, không phải nguyên nhân |
| nới hợp đồng cầu nối | sẽ đổi 2 đoạn đúng lấy 19 đoạn sai | hợp đồng đang lọc đúng |
| E2G (bằng chứng → đáp án) | EM 46,9% → 39,1% (Run 23, n=64) | ép chuỗi suy luận sai |
| 2hop expansion | kém cross-encoder khi kết hợp | đắt gấp đôi, không cộng thêm |
| Ollama cho OpenIE | 113 s / prompt 52 token → ~197 giờ | không khả thi |
| `evidence_mode=candidate_pool` | all-support@10 = 1,000 | phát sẵn đáp án, không đo truy hồi |

Thử phía reader, 03–04/10, trên `candidate_pool` (n=269 test giữ riêng). Thiết lập đó
**phát sẵn đoạn gold**, nên chỉ cho biết **hướng**, không cho biết mức trên bộ công bằng:

| can thiệp | ΔF1 | kết luận |
|---|---|---|
| siết span câu trả lời | +0,015 | sửa 38 câu nhưng **làm hỏng 23** (`'17.037 square miles'` → `'17.037'`) |
| siết span + reader `gpt-oss-120b` | **+0,033** | tốt nhất — nhưng chỉ sửa lỗi **thừa/thiếu chữ** (13,6% → 8,6%); lỗi **sai dù có bằng chứng** không giảm (15,6% → 16,8%) |
| đọc từng đoạn cô lập | −0,007 | bỏ |
| cite-then-answer | −0,030 | bỏ |
| chọn giữa nhiều lần đọc | — | 25,6% câu khó cả 3 lần đọc giống hệt → bỏ phiếu vô ích ở đó |
| fine-tune reader | — | không khả thi với hạ tầng hiện có, và nhắm sai chỗ |

---

## 7. Bẫy đã gặp — ghi lại để không lặp

- **Baseline được phép bỏ cuộc thì ΔF1 đo chính sách, không đo phương pháp.** Ở n=500, `cag_longcontext` trả "unknown" 70% câu (200 câu có
  đáp án trong ngữ cảnh) và hệ thống "hơn" +0,305; trên câu nó có trả lời, nó còn hơn hệ thống. Baseline phải đọc cùng chính sách (§4.11).
- **Provider ms đo khi chạy song song không phải độ trễ**: hàng đợi phía Groq làm p50 phồng ~8× (1.319 → 11.122 ms).
- **Thiết kế cho thế giới có sẵn đáp án rồi lặng lẽ hỏng khi chuyển sang truy hồi
  thật.** Ba lần: ranker lexical, IRCoT tìm trong shortlist ("full distractor pool"),
  corpus khử theo tiêu đề. Docstring vẫn mô tả thế giới cũ.
- **Phép kiểm theo tiêu đề mù trước lỗi theo đoạn.** "396/396 gold có trong corpus"
  từng đúng theo tiêu đề và sai theo văn bản.
- **Log không gán được cho sample khi chạy song song** — ghi vào observation.
- **Đếm hậu quả thay vì nguyên nhân**: đếm truncation bằng `completion_tokens` ra 2/200,
  thực tế ~31%, vì sàn dự phòng ghi đè trường đó.
- **Độ trễ tăng không chứng minh suy luận chạy** — kiểm `completion_tokens`.
- **`max_tokens` là giữ chỗ trên OTPM**: 1024 bị từ chối thẳng, 768 tự chặn chính nó.
- **Một lỗi 429 theo phút không được tắt cả provider**: thân lỗi của Groq luôn có đường dẫn `/settings/billing` ở cuối,
  nên khớp `billing` trên toàn thân coi mọi lần chạm OTPM/ITPM là hết hạn mức ngày. Hậu quả: nhánh `_rb` mất 74/200 câu
  (§4.7), baseline `none` mất 131/200, và production chat sẽ báo "tạm thời không khả dụng" sau một cú chạm giới hạn phút.
  `run_validation` bắt được, nhưng ảnh tự xuất vẫn vẽ nhánh đó cho tới khi `reporting/paired.py` thêm cờ `UNRELIABLE`
  khi một nhánh có >5% câu không được trả lời.
- **Mã hoá embedding trên MPS có thể hỏng mà không báo lỗi**: vòng mã hoá Contriever tự viết, chạy trọn corpus, hỏng ~14%
  số dòng (cosine so với CPU xuống 0,12), mỗi lần một nhóm dòng khác nhau, trong khi mã hoá riêng chính các dòng đó vẫn đúng
  và lần mã hoá mất 1.983 s. Recall rơi xuống 42,1 so với **46,6 khi mã hoá trên CPU (đúng bằng con số công bố)**. Cache
  `all-MiniLM-L6-v2` và `bge-base-en-v1.5` (do sentence-transformers mã hoá) đã đối chiếu CPU: 0/11.655 dòng lệch. Cách
  nhận ra: số của một baseline công bố lệch xa con số gốc. Đã thêm kiểm tra 256 dòng với CPU trong `HybridRetriever`, và
  Contriever mặc định chạy CPU.
- **Harness có thể sai trước hệ thống**: sắp ranker theo `vec_sim` thay vì
  `fusion_score` làm ba ranker trông như một.
- **Một câu provider im lặng từng làm FAIL cả run** (kiểm 2026-10-21): `validate_run` coi `observed none` là vi phạm
  provider, nên run 500 câu có 2 câu im lặng (0,4%) bị FAIL và trả mã thoát 2. Nay câu im lặng là lỗi (tính 0, xét theo
  quy tắc ≤5% mỗi nhánh), chỉ câu do provider *khác* trả lời mới là vi phạm; câu im lặng được hỏi lại một lần ở cuối nhánh.
- **Mọi đơn vị index HippoRAG từng chỉ index 500 đoạn đầu** (`--limit 500` = `rows[:500]`): 23/24 đơn vị sẽ "xong" mà không
  thêm gì. Nay mỗi đơn vị có lát `--offset`, và truy hồi từ chối index thiếu đoạn.
- **Gói HippoRAG cache phản hồi LLM theo yêu cầu**: thử lại một đoạn OpenIE hỏng nhận lại đúng phản hồi hỏng đó. Adapter xoá
  phản hồi không đọc được trước khi thử lại.
- **Mốc công bố HippoRAG (Contriever) MuSiQue recall@5 là 52,1** (Bảng 2, arXiv 2405.14831); 51,9 là bản ColBERTv2.
- **Test từng ghi vào thư mục kết quả thật** (kiểm 2026-10-22): thư mục hình mặc định là chỗ chung `reports/benchmark_dashboard_assets/figures/`, nên test CLI drift
  ghi đè `figures/drift/`, và test chiến dịch không mô phỏng vẽ hình quota giả vào `docs/figures/stats/`. Nay hình mặc định nằm cạnh report, test dùng thư mục tạm,
  và cách kiểm là chạy test rồi tìm file mới ngoài `reports/campaign/`.
- **Chi phí của `published_baseline` từng bị đếm hai lần** trong chiến dịch: dòng `_forced` đã gồm lần gọi gốc, và dòng `hipporag` mang theo token truy hồi
  đã tính ở bước retrieve. `latency-baselines` ghi 418k cho 254k thật. Nay `tokens_in_report` đọc `by_role` (chỉ `force` cho dòng ép, bỏ `hipporag_*`).
- **Câu diễn đạt lại dùng chung `sample_id`** (`query_clusters`: 8 cụm × 4 câu): thống kê ghép cặp, gộp báo cáo và hình cache khoá theo `sample_id` nên
  chỉ giữ 8/32 câu, đúng câu đầu mỗi cụm, tức là giấu luôn phần tái dùng giữa các câu diễn đạt lại (lượt lạnh của L0/L1: 196 token/câu thật, hình cũ ghi 558).
  Nay khoá theo thứ tự xuất hiện (`reporting/paired.py: keyed`).
- **F1/EM giống hệt nhau giữa các nhánh bộ điều khiển là đúng, không phải lỗi** (kiểm 2026-10-24, `controller-clusters`, n=32): bộ điều khiển phải **không đổi đáp án** khi
  tái dùng, và mỗi cụm trong `query_clusters` có cả 4 cách diễn đạt cùng một đáp án chuẩn, nên F1/EM không phân biệt được nhánh nào (32/32 câu giống đáp án dựng mới).
  Thứ phân biệt là token, tỉ lệ phục vụ bằng tái dùng và an toàn khi drift: lượt đầu 558 token/câu (L2 only, exact cache, L0+L1 có chứng chỉ không vá) so với 196
  (L0+L1 không chứng chỉ, và TRACE-CAG: −65%, 21/32 câu phục vụ bằng L1). Hai cặp trùng nhau hoàn toàn trên tập này: `l0_l1_no_certificate` ≡ `tracecag_cached`
  (tập cụm không có câu không an toàn nên chứng chỉ không chặn gì) và `exact_cache` ≡ `l0_l1_certificate` (L1 không vá không nhận câu nào). Lượt ấm là lặp lại y hệt, nên
  mọi nhánh có L0 phục vụ như nhau (28/32, 75 token): đừng đọc sự trùng đó như bằng chứng. Hình dùng để đọc là `reuse_vs_fresh`; bằng chứng an toàn là bộ `drift`
  (unsafe acceptance: `l0_l1_no_certificate` 0,242 so với 0 ở ba nhánh còn lại).
- **Một câu trả lời OpenIE sai một chữ số Unicode đã chặn chuỗi HippoRAG hai ngày** (kiểm 2026-10-25): với đoạn "Fernando Tatís" mô hình trả JSON đúng cấu trúc nhưng
  viết `Tat\u00és` (thiếu một chữ số hex), gói bỏ cả câu trả lời, mà temperature 0 thì hỏi lại ra đúng byte đó, nên `hippo-index-08` lỗi ở mọi lần (24/10 và 25/10) và mọi
  đơn vị phụ thuộc đứng chờ. Cơ chế xoá cache hỏng (21/10) không giúp vì lỗi lặp lại sau khi xoá. Tần suất: 1 đoạn trên >3.500. Nay cầu nối kiểm câu trả lời OpenIE, hỏi lại tối đa
  2 lần ở temperature 0,6 (mọi lần đều tính phí và ghi sổ), và chỉ khi vẫn hỏng mới bỏ phần escape hỏng (`repaired`, đếm ở `invalid`/`repaired` trong sổ). Thử lại đúng đoạn đó:
  lần hỏi lại trả JSON sạch. Cầu nối là tiến trình tách rời, **sống sót qua khi daemon khởi động lại**: sửa code cầu nối phải tự tắt nó lúc rảnh để bản mới được nạp.
- **Bản sửa OpenIE đầu tiên (25/10) chỉ trị một trong hai nguyên nhân, và chuỗi HippoRAG kẹt thêm 3 ngày** (kiểm 2026-10-28): `hippo-index-08` lỗi tiếp ở một đoạn khác (`Florimond Claude, Comte de Mercy-Argenteau`, 1.613 ký tự, 31 thực thể).
  Lần này danh sách triple vượt cả trần 960 token (`finish=length` hai lần) và hàm sửa JSON của gói cắt ở **dấu phẩy cuối cùng, nằm trong tên riêng đang viết dở**, nên JSON vẫn hỏng; đủ 3 lần thử là đơn vị chuyển sang "Lỗi" cố định và 17 đơn vị phụ thuộc đứng chờ,
  trong khi quota các ngày 26–28/10 gần như không dùng. Cầu nối nay có một **thang cứu chữa** cho mọi câu trả lời OpenIE gói sẽ từ chối: (1) hỏi lại nóng, tối đa 2 lần; (2) bỏ escape hỏng (`repaired`); (3) giữ mọi phần tử đã hoàn chỉnh trước chỗ bị cắt (`salvaged`;
  triple chỉ cắt sau một triple trọn vẹn); (4) cuối cùng trả danh sách rỗng hợp lệ (`emptied`: đoạn vẫn được index bằng embedding, chỉ thiếu cạnh đồ thị) để **một đoạn không bao giờ chặn cả chiến dịch**. Mỗi mức đếm riêng trong sổ và trong `index_meta.json`:
  báo cáo số đoạn bị `salvaged`/`emptied` cùng chi phí index, vì chúng làm đồ thị thưa đi một chút. Bài học: sửa một ca cụ thể bằng cách tái hiện nó thì chưa đủ khi lỗi nằm ở lớp "định dạng đầu ra của LLM", hãy sửa cả lớp; và một đơn vị `critical` lỗi lặp lại là việc phải xử lý **ngay trong ngày**, vì quota không để dành được.
- **Số F1 ở n=200 cao hơn ở n=500**: cấu hình cuối 0,549 (n=200) và 0,520 / EM 0,444 (n=500, `ircot-rounds-n500-20261018`,
  2 câu lỗi). 200 câu đầu của mẫu lồng nhau dễ hơn trung bình; số báo cáo là số n=500.

---

## 8. Vị trí so với nghiên cứu công bố, và giới hạn hiện tại

Số F1 trên MuSiQue **không so được giữa các thiết lập khác nhau**:

| thiết lập | F1 tốt nhất đã kiểm | nguồn |
|---|---|---|
| đọc hiểu, phát sẵn 20 đoạn, reader huấn luyện | 69,2 | Beam Retrieval, NAACL 2024 |
| corpus gộp, top-5 *(như ta)* | 48,6 | HippoRAG 2, ICML 2025 |
| corpus gộp, top-20, GPT-4o | 54,9 | HopRAG, Findings ACL 2025 |

F1 0,7 ở thiết lập của ta sẽ cao hơn mọi số có phản biện; ở thiết lập đọc hiểu thì
đã có người đạt. Báo cáo nào cũng phải nói rõ thiết lập, dùng đủ 1.000 câu, chấm bằng
scorer chính thức, báo theo từng hop, và chỉ báo **mức tăng** so với baseline của
chính ta (reader khác nhau thì không so số tuyệt đối giữa các bài).

Giới hạn đo được trên bộ công bằng:

| | ta | NV-Embed-v2 | HippoRAG 2 |
|---|---|---|---|
| Recall@5 (hybrid + rerank) | 0,578 *(hai lần đo khác cho 0,562 và 0,539, chưa giải thích được)* | 0,697 | 0,747 |

- Câu **4-hop: 0/35** có đủ chuỗi chứng cứ trong cửa sổ — IRCoT chỉ làm một vòng.
- Dense đơn lẻ: MiniLM-L6 0,493, bge-base-en-v1.5 0,520 (cache đối chiếu CPU 2026-10-15: khớp). Các embedder lớn hơn OOM
  bộ nhớ MPS (trần 6,77 GB) ở batch 16 — cần batch nhỏ hơn.

Hướng tiếp theo, xếp theo bằng chứng: embedder mạnh hơn (HippoRAG 2: chỉ đổi embedder
đã cho +14,4 F1) → IRCoT nhiều vòng / phân rã câu hỏi (CoRAG: chuỗi 1 → 6 vòng cho
+9,2 F1) → đồ thị HippoRAG 2 (+2,9 F1, tốn ~1 ngày quota để dựng index).

Reader `openai/gpt-oss-120b` từng cho +0,033 F1 ở thiết lập cũ, nhưng **chưa đo lại**
trên bộ công bằng, và đổi reader làm mất khả năng so với mọi con số đã đo bằng
`qwen3.8-27b`.

---

## 9. Thuật ngữ, lý do nghiệp vụ, đọc report

### 9.1 Vì sao thiết kế như vậy

- **Cache theo trạng thái, không theo câu hỏi.** Cùng một câu "từ này nghĩa là gì?"
  phải trả lời khác nhau cho A1 và C1. Vì vậy `level` và `profile_epoch` nằm trong
  ràng buộc cứng: tái dùng xuyên trình độ là sai nghiệp vụ, không phải tối ưu.
- **`evidence_hash` là ràng buộc cứng.** Giáo trình cập nhật thì câu trả lời dựa trên
  đoạn văn cũ phải bị thu hồi, dù mọi chiều khác còn trùng.
- **Patch hẹp có chủ ý.** Sửa hai slot thì kiểm chứng được bằng hash; viết lại nội
  dung thì không, và sẽ cần gọi chính LLM mà cache đang tránh gọi.
- **Hỏi lại thay vì đoán** (`ask_clarify_node`): với người học, một câu trả lời sai mà
  tự tin hại hơn một câu hỏi ngược. Benchmark QA thì ngược lại — không cho bỏ cuộc
  (§4.4) — vì ở đó không có người để hỏi lại.
- **Đồ thị Kuzu không tham gia xếp hạng QA benchmark.** Khi có ứng viên benchmark,
  `retrieve.py` bỏ qua tầng truy hồi sản phẩm. Chữ "graph" trong ranker benchmark là
  đồ thị cầu nối dựng tại chỗ từ các đoạn, không phải Kuzu.

### 9.2 Đọc một report

| trường | nghĩa |
|---|---|
| `cache_layer` / `cache_decision` | tầng phục vụ (L0/L1/L2) và quyết định (reuse/patch/full) |
| `reuse_risk` | ρ của SCAR-L1 (§3.3) |
| `retrieval_meta.llm_usage` | mọi lần gọi provider của câu này: `calls`, token vào/ra/tổng, `http_ms`, `by_role` (`reader`, `ircot_reason`, `reader_nothink`, `force`) |
| `three_axis` (khoá của report) | bảng chi phí · tốc độ · độ chính xác theo nhánh và theo cặp (§5.5) |
| `retrieval_trace` | các đoạn đưa cho reader, theo thứ tự trình bày |
| `retrieved_count` | kích thước cửa sổ thật |
| `all_support_at_5` | tỷ lệ câu có **đủ** đoạn hỗ trợ trong top-5 |
| `answer_in_context_at_5` | chuỗi đáp án có trong cửa sổ — trần trên của F1 |
| `fairness` | field nào khác nhau giữa các nhánh, do `fairness_report` sinh (§5.3) |
| `route_coverage_gate` | chỉ ở giao thức drift: đã thấy đủ 4 loại route chưa |

Luôn xem `retrieved_count` trước khi tin một chỉ số @10: cửa sổ 5 đoạn thì
`precision_at_10` chia cho 5 — nó là P@cửa-sổ, không phải P@10.

### 9.3 Thuật ngữ

| tiếng Anh | tiếng Việt | nghĩa ở đây |
|---|---|---|
| retrieval / reader | truy hồi / bộ đọc | tìm đoạn liên quan / LLM đọc đoạn và trả lời |
| corpus | kho đoạn | mọi đoạn ứng viên của 1.000 câu, gộp chung (§5.1) |
| candidate pool | pool ứng viên | 10–20 đoạn phát sẵn cho mỗi câu — **không** dùng để báo số |
| shortlist / window | danh sách ngắn / cửa sổ | 50 đoạn sau rerank / 5 đoạn đưa cho reader |
| RRF | hợp nhất thứ hạng nghịch đảo | Σ 1/(60 + hạng) qua BM25 và dense |
| cross-encoder | bộ chấm cặp | chấm (câu hỏi, đoạn) cùng lúc, chính xác hơn dense |
| multi-hop / hop | nhiều bước / bước | câu cần ghép ≥ 2 sự kiện / một sự kiện trong chuỗi |
| bridge entity | thực thể cầu nối | thực thể nối bước 1 sang bước 2 |
| bridge contract | hợp đồng cầu nối | luật loại đoạn cầu nối không neo vào thực thể |
| IRCoT | truy hồi xen suy luận | suy luận → tra tiếp → đọc lại (ở đây: một vòng) |
| all-support@k | đủ chứng cứ@k | mọi đoạn hỗ trợ của câu đều vào top-k |
| recall@k | độ phủ@k | tỷ lệ đoạn hỗ trợ vào top-k |
| EM / token F1 | khớp tuyệt đối / F1 theo token | §5.2 |
| abstain | bỏ cuộc | trả "unknown" thay vì đoán |
| ablation | khử thành phần | đổi đúng một field để đo đóng góp của nó |
| reuse / patch / full | tái dùng / vá / dựng lại | §3.1 |
| PCC / SCAR-L1 | ràng buộc cứng / rủi ro tái dùng | §3.2 / §3.3 |
| admissibility certificate | chứng chỉ khả nhận | danh sách phụ thuộc cho phép tái dùng (§3.4) |
| profile epoch | kỷ nguyên hồ sơ | số tăng mỗi khi hồ sơ học viên đổi |
| state drift | trôi trạng thái | trạng thái đổi làm câu trả lời cũ hết hiệu lực |
