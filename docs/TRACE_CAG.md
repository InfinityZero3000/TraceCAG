# TRACE-CAG — bài toán, thuật toán, quy trình và phương thức đo

Tài liệu chuẩn duy nhất cho TRACE-CAG. **Viết lại §1–§3 ngày 2026-11-30.** Hai lý do: đợt audit 2026-11-23 (`TRACE_CAG_AUDIT_2026-11-23.md`), và lần đo nền trên production cùng ngày (§1.3).
§4–§9 giữ số đo cũ, chỉ sửa chỗ sai.

Mọi con số trong tài liệu này hoặc **đo trên code hiện tại**, hoặc **đọc từ bảng kết quả gốc** của bài báo được trích. Mỗi tuyên bố mang một nhãn trạng thái (§1.5):

- **[prod]**: đo trên production;
- **[bench]**: chỉ đo trên đường benchmark;
- **[chưa đo]**.

Hình:
- `docs/figures/make_tracecag_figures_Noto_Sans.py`: hình 1–5, font Mali;
- `docs/figures/make_tracecag_audit_figures.py`: hình audit 1–7, trong đó `audit_6` là tổng quát, `audit_7` là cổng thuần.

Dữ liệu thô: `writing_outputs/20261005_f1_literature_survey/data/` (`RUN_INDEX.md`) và `reports/campaign/`.

Giải thích quy trình cho người đọc ngoài nhóm: `TRACE_CAG_QUY_TRINH.md`. So sánh với CAG gốc: `CAG_vs_TRACE_CAG.md`.

---

## 1. Bài toán, câu hỏi nghiên cứu, phạm vi

### 1.0 Bài toán (định nghĩa lại 2026-11-30)

Một trợ giảng ngôn ngữ phải trả lời và luyện tập cho người học có **trạng thái thay đổi**: trình độ, khái niệm yếu, lịch ôn. Tri thức nằm trong một kho lớn hơn ngữ cảnh. Có ba yêu cầu cùng lúc:

1. **Đúng:** câu trả lời có căn cứ (độ chính xác của đường dựng lại).
2. **Đúng người, đúng lúc:** không phục vụ lại một artifact khi trạng thái người học hay bằng chứng mà nó dựa vào đã đổi; và trạng thái người học thực sự đổi được điều người học nhận.
3. **Rẻ:** không tính lại những gì đã tính, **ở mức hạt thật sự lặp lại**.

Phiên bản đầu (2026-10) giả định mức hạt lặp lại là **câu hỏi**, nên cache câu trả lời. Lần đo nền trên production (§1.3) bác giả định đó: người dùng thật gần như không hỏi lại cùng một câu. Vì vậy bài toán được phát biểu lại:

> **TRACE-CAG = tái dùng có chứng nhận các artifact học tập dưới drift trạng thái người học.** Đơn vị tái dùng được chọn bằng dữ liệu lặp thật, không giả định trước. Mọi artifact được tái dùng mang chứng chỉ κ, và mọi thay đổi phụ thuộc loại đúng các artifact trỏ vào nó.

Lõi kỹ thuật không đổi: chứng chỉ κ, cổng PCC, SCAR-L1, chỉ mục phụ thuộc ngược, vá có hậu điều kiện. Thứ thay đổi là **câu hỏi nghiên cứu** và **cách đánh giá**.

### 1.1 Định nghĩa

**TRACE-CAG = Traceable Cache-Augmented Generation.** "TRACE" là phần đầu viết hoa của "Traceable", không phải viết tắt từng chữ cái. Code nằm ở `api/services/trace_cag/` (LangGraph).

Một cache **truy vết được** khi mỗi artifact m mang chứng chỉ κ(m) gồm:
1. các chiều trạng thái bắt buộc;
2. tập phụ thuộc K(m) = {(khoá, phiên bản)};
3. các slot được phép vá;
4. hash phần sự kiện và hash nguồn.

Nhờ đó luôn trả lời được ba câu hỏi: **vì sao** artifact được phục vụ, nó **phụ thuộc vào gì**, và khi một phụ thuộc đổi thì phải **loại những gì**.

"Cache-augmented" chỉ **cái được cache** (artifact ở tầng ứng dụng), không phải **cách CAG cache** (KV của ngữ cảnh nạp sẵn).

### 1.2 Quan hệ với CAG (giữ nguyên chốt 2026-10-25)

> **TRACE-CAG không phát triển từ cơ chế của CAG và không phải bản mở rộng của nó.** Hai bên chung tiền đề (tái dùng là mặc định) và mục tiêu. CAG (Chan et al., WWW Companion '25, arXiv 2412.15605, DOI 10.1145/3701716.3715490) nạp trước cả kho vào ngữ cảnh, cache KV và không truy hồi lúc hỏi; nó chỉ áp dụng cho kho vừa ngữ cảnh.

- **TRACE-CAG xử lý hạn chế "tái dùng mà không biết khi nào sai" của CAG** bằng chứng chỉ và vô hiệu hoá có mục tiêu.
- **Hạn chế "kho phải nhỏ" thì TRACE-CAG né bằng RAG** (đường dựng lại), chứ không giải. Câu hỏi lần đầu vì thế tốn hơn RAG chuẩn.

Bảng so sánh đầy đủ và các giới hạn của chính bài CAG: `CAG_vs_TRACE_CAG.md`.

**Cách viết:** không viết "phát triển từ CAG", "CAG tiền nhiệm", "hơn CAG ở mọi mặt". `cag_longcontext` (LC-50) là baseline lai truy hồi mà bài CAG để làm việc tương lai, **không phải CAG nạp KV**.

### 1.3 Câu hỏi nghiên cứu, ngưỡng đặt trước, và số đo nền

Ngưỡng dưới đây chốt **trước** khi xem kết quả của bước sau.

| RQ | Câu hỏi | Đo bằng | Ngưỡng đặt trước |
|---|---|---|---|
| **RQ1** | Artifact học tập lặp lại ở mức hạt nào? | `benchmark/reuse_census/` trên prod: (a) câu hỏi Lexi chuẩn hoá lặp; (b) khái niệm chẩn đoán lặp; (c) cặp (bài tập, đáp án sai) lặp | Một tầng chỉ được cache khi tỉ lệ trúng ước tính **≥ 20%** số lượt của tầng đó |
| **RQ2** | Tái dùng có chứng nhận có tránh phục vụ artifact sai trạng thái không? | Probe drift có nhãn [bench]; `v1:l1_shadow:stats` [prod] | Unsafe acceptance: cận trên Wilson ≤ 10%; luôn báo `low_similarity` của shadow |
| **RQ3** | Trạng thái người học có làm đổi điều người học nhận được không? | Tỉ lệ lượt overlay đọc được ≥ 1 trạng thái thật; tỉ lệ đổi thứ hạng top-k; tỉ lệ gợi ý điểm yếu được kích hoạt | Chỉ mô tả. Hiệu quả học tập (Pre/Post, ANCOVA) để làm sau, vì chưa đủ người học |
| **RQ4** | Độ chính xác của đường dựng lại | n=500 MuSiQue, gold (§4.13) | Như cũ. **Đây là đường benchmark, không phải đường chat** (§2) |
| **RQ5–RQ9** | L1 theo khái niệm: tỉ lệ trúng, chất lượng, an toàn, tiết kiệm, cá nhân hoá | §3.9 | Đặt trước 2026-12-01 |

**Số đo nền, 2026-11-30 [prod]** (chỉ đọc, tài khoản test bị loại theo email/username):

| Đo | Kết quả | Đọc thế nào |
|---|---|---|
| Lexi chat | 7 người thật, 53 câu; **1 câu lặp ≈ 2%** (Wilson 95% ≈ 0,3–10%). 7 tài khoản test (tạo 24/11, mỗi phiên một câu) chiếm 529/582 câu | **RQ1(a) không đạt ngưỡng.** Cache câu trả lời chat không có giá trị với người dùng thật; tỉ lệ lặp 45% của số thô là do tài khoản test |
| Bài tập | 14 người, 46 câu sai, 38 cặp khác nhau; cận trên số lần trúng nếu cache = **8/46 ≈ 17%** (Wilson ≈ 9–31%) | **RQ1(c) chưa đạt ngưỡng**, mẫu quá nhỏ. Chưa xây cache giải thích bài tập; đo lại khi đủ dữ liệu |
| Trạng thái khái niệm | 573 dòng, trong đó 478 của tài khoản test. Người thật: 95 dòng của 10 người, 88 dòng `vocab:*`. **0 dòng ngữ pháp** | RQ3: trước 2026-11-30, overlay của chat **không bao giờ** đọc được dòng nào (§2.3) |
| Spool quan sát chat | Từ 11/11 chỉ có `skill:*` được gửi (583 dòng, đều `delivered`). 1.099 dòng `dead` (12/8–1/9) là lỗi `TypeError` cũ, đã hết | Chat không sinh bằng chứng khái niệm khi `KG_DIAGNOSIS_BRIDGE` tắt (§2.3) |
| L1 shadow | `compared` = 69, `low_similarity` = 0 | RQ2 [prod]: chưa có lần L1 nào lệch xa câu dựng mới; n nhỏ, chủ yếu từ tài khoản test |

### 1.4 Phạm vi

| Tuyên bố (có bằng chứng) | Nhãn | Không tuyên bố |
|---|---|---|
| Chứng chỉ κ làm unsafe acceptance trên 123 probe drift giảm từ 56/62 xuống 0/62 | [bench] | An toàn khi triển khai; ngưỡng học được |
| Đường dựng lại: F1 0,522 [0,481; 0,562], hơn RAG top-5 cùng chính sách +0,133 | [bench] | Đây là F1 của chat (chat không dùng BM25/IRCoT, §2) |
| So với HippoRAG 2 và LC-50: **F1 không phân biệt được** (+0,038, +0,029; CI chứa 0), EM hơn, với khoảng ⅓ token | [bench] | "F1 cao hơn CAG/HippoRAG"; vượt số đã công bố |
| L0 trên câu lặp y hệt: 197/200 trúng (cận trên) | [bench] | "Cache giảm 98%" mà không nêu điều kiện lặp; tiết kiệm L1 ở production |
| Người dùng thật gần như không lặp câu hỏi (≈2%) | [prod] | |
| Cổng cầu nối chẩn đoán → khái niệm: `closed` qua cổng (§5.7.8) | [bench, dev W&I] | Cá nhân hoá cải thiện kết quả học tập |

### 1.5 Bảng trạng thái từng thành phần (2026-11-30)

| Thành phần | Code | Production | Bằng chứng |
|---|---|---|---|
| Ghi khái niệm từ chat Lexi | có | **sửa 2026-11-30 (#908)** | Trước đó spool đọc `diagnosis_root_causes`, nhưng phản hồi đã định dạng gọi nó là `weak_concepts`, nên chat Lexi chưa từng ghi khái niệm nào |
| L0, khoá `MD5(HMAC(user) ‖ câu ‖ level ‖ context_digest)` | có | **bật** | [bench]; [prod]: tỉ lệ trúng thật ≈ tỉ lệ lặp ≈ 2% |
| L1 reuse / patch | có | `TRACECAG_L1_MODE=shadow`: tính, **không phục vụ** | [bench]; reuse **không thể trúng** ở prod (§3.3) |
| Chứng chỉ κ, kiểm lại phụ thuộc, chỉ mục ngược | có | bật cho L0 | [bench] probe; P3/P4 đã sửa (#844, #848) |
| Overlay xếp lại bằng chứng theo mastery | có | `LEARNER_STATE_MODE=read` | Tới 2026-11-30 đọc 0 dòng. PR #907 (deploy 2026-11-30) nối namespace; kiểm trên prod: 3/3 trạng thái `vocab:*` trả về khi hỏi bằng id KG |
| Cầu nối chẩn đoán → khái niệm | có | **`KG_DIAGNOSIS_BRIDGE=closed` từ 2026-11-30** | Cổng chọn `closed` (§5.7.8). Kiểm đầu-cuối trên prod (§2.3): một lượt chat → `grammar:*` trong `learner_concept_states` → lượt sau đọc được |
| Duyệt KG theo mastery | có | `KG_MASTERY_TRAVERSAL` tắt | KG ~90% từ vựng, ít tín hiệu sư phạm (§5.7) |
| Đường dựng lại BM25/dense/RRF/cross-encoder/IRCoT | có | **chỉ benchmark** | [bench] §4 |

---

## 2. Quy trình

Có **hai đường** dùng chung graph nhưng khác thành phần. Mọi số đo phải ghi rõ đến từ đường nào.

### 2.1 Graph (`graph.py`)

```
input_node            hồ sơ, lịch sử, epoch người học (Redis + backend batch-get)
   │
cache_gate_node ──── reuse/patch ─────────────────────────► END   (0 lời gọi LLM)
   │ full
kg_diagnose_node      kg_expand ∥ diagnose ∥ JIT, rồi nạp overlay trạng thái người học
   │ route_after_diagnosis
   ├──► ask_clarify_node ─────────────────────────────────► END
   ├──► vietnamese_node ──┐   gợi ý tiếng mẹ đẻ (không chỉ tiếng Việt)
   └──► retrieve_node ◄───┘   KG + dense (+ L2 web khi thiếu) → fusion → ranker → overlay
           │
       generate_node ─── JSON: sinh tại đây; SSE: route tự stream ─► END
```

`input_node` không chuẩn hoá câu hỏi; việc đó nằm ở khoá cache. Hình chi tiết: `figures/audit_2026-11-23/audit_2_graph_io.png`; hình tổng quát: `audit_6_tracecag_overview.png`.

### 2.2 Đường chat sản phẩm và đường benchmark

| | Đường chat (Lexi, topic) | Đường benchmark (`public-qa`) |
|---|---|---|
| Truy hồi | KG best-first + MiniLM dense; L2 web (Tavily) khi < 3 bằng chứng | BM25 + dense → RRF → cross-encoder → cửa sổ 5 + một bước IRCoT trên toàn kho |
| Cache | L0 bật; L1 shadow; topic chat tắt cache | Theo `cache_policy` của từng nhánh; mọi nhánh F1 **tắt** cache |
| Trạng thái người học | Overlay (`read`), gợi ý điểm yếu trong prompt | `state_hints` bơm vào để thử drift |
| Số đo có | §1.3 (RQ1, RQ3) | §4 (RQ4), §3.8 và probe drift (RQ2) |

### 2.3 Vòng dữ liệu người học

```
lượt chat ─ diagnose ─► diagnosis_root_causes ─► learner_observation_spool (Mongo)
                                                    │ forwarder (retry, dead-letter)
lesson / vocab / game ─► record_concept_observation ┤
                                                    ▼
                         backend: canonical_concept_id ─► learner_concept_states (delta + FSRS)
                                                    │
         ┌──────────────── batch-get (theo id người gọi gửi) ─────────────┐
         ▼                                                                ▼
 overlay chat (retrieve_node)                          recommendation (lesson concept_ids)
```

Bốn chỗ hỏng tìm thấy ngày 2026-11-30, và cách xử lý (sau khi sửa, đã kiểm trên prod bằng một tài khoản thật):

- Hai lượt chat có lỗi ghi được `grammar:past_simple`, `grammar:subject_verb_agreement` và `error:tense_confusion`, mỗi khái niệm có mastery 0,352 và lịch ôn ngày hôm sau.
- Lượt kế tiếp, overlay đọc được `concept:grammar.past_simple` = 0,351, không degraded, mất 26–33 ms.
- **Rủi ro:** lần đọc đầu tiên (kết nối nguội) mất 42 ms, vượt `LEARNER_STATE_DEADLINE_MS` = 40, nên rơi về prior.

1. **Namespace.** Chat và KG dùng `concept:grammar.x` / `concept:vocab.word.x`; bài học, từ vựng và game dùng `grammar:x` / `vocab:x`. Hai bên không bao giờ gặp nhau.
   **Sửa (PR #907):** `canonical_concept_id` ở backend lưu mọi id ở dạng ngắn; `batch-get` trả kết quả theo id người gọi gửi.
2. **Chẩn đoán không ra khái niệm.** Khi `KG_DIAGNOSIS_BRIDGE` tắt, prompt chẩn đoán trả nhãn thô ("grammar"), không khớp bảng ánh xạ cũ, nên `diagnosis_root_causes` luôn rỗng. `LEARNER_OBSERVATION_DIAGNOSED_ONLY=true` thì (đúng) không cho khái niệm đoán bằng regex thay vào.
   **Sửa:** bật `closed`, chế độ đã qua cổng §5.7.8. Đã đặt trong `.env.production` ngày 2026-11-30 (bản cũ lưu `.env.production.pre-kgbridge-20261130161409`) và triển khai bằng `deploy-one-shot.sh`.
3. **Spool bỏ mất nguyên nhân gốc của chat Lexi.** `_format_response` trả `diagnosis_errors` và đặt nguyên nhân gốc dưới tên `weak_concepts`. Spool chế độ diagnosed-only thì đọc `diagnosis_root_causes` mỗi khi thấy `diagnosis_errors`. **Sửa (PR #908):** đọc `weak_concepts` khi không có khoá kia.
4. **Gợi ý bài học không mang khái niệm.** Ứng viên lesson có `concept_ids=[]`.
   **Sửa (PR #907):** lấy từ `content.exercises[*].concept_id`. Content-agent chỉ được đặt id ngữ pháp có trong KG (`checked_concept_id`); id khác bị bỏ.

---

## 3. Thuật toán (theo code hiện tại)

### 3.1 Cổng cache RAPID

| quyết định | điều kiện | hành động |
|---|---|---|
| **reuse** | trúng L0, hoặc L1 với cùng câu chuẩn hoá, PCC hợp lệ, ρ ≤ τ₀ | trả artifact đã lưu |
| **patch** | L1, PCC hợp lệ, ρ ≤ τ₁, slot vá được khai báo, hậu điều kiện giữ | vá rồi trả |
| **full** | còn lại | chạy đường dựng lại, ghi cache nếu qua cổng chất lượng |

τ₀ = `TRACECAG_PCC_TAU_REUSE` = 0,25; τ₁ = `TRACECAG_PCC_TAU_PATCH` = 0,55.

Cổng dừng ở `full`, không bao giờ đoán, trong các trường hợp sau:
- cache tắt;
- không đọc được epoch người học;
- thiếu secret tạo phạm vi người dùng;
- người dùng ẩn danh.

**Khoá L0** (`_build_cache_key`, `cache_utils.py`):

```
MD5( HMAC-SHA256(user_id)[:24] ‖ câu.strip().lower() ‖ level [‖ benchmark] [‖ "ctx:" + context_digest] )
```

`context_digest` là SHA-256 của 4 tin nhắn gần nhất cộng `session_recap`. Hai hệ quả:
- Câu "what about that one?" ở hai hội thoại khác nhau **không** dùng chung khoá. Đây là lỗi P1 của audit, đã sửa ở #844.
- Ngoại lệ có chủ ý: lượt **đầu tiên** của hai phiên (lịch sử rỗng, không có recap) với cùng một câu thì dùng chung khoá, vì khi đó không có ngữ cảnh nào khác nhau.

TTL là 1.800 s, hoặc 3.600 s nếu câu trả lời có sửa lỗi. Khoá Redis: `v1:resp:{md5}`.

Hình: `figures/tracecag_2_cong_cache.png` và `figures/audit_2026-11-23/audit_7_tracecag_core.png`.

### 3.2 PCC — cổng cứng

Logic đang chạy nằm trong `l1_state_cache.decide_l1_reuse`. File `tracecag_benchmark/tracecag/pcc.py` là bản tham chiếu; `api/` không import nó.

```
PCC(x, m) = S ∧ A
  S = IntentOK ∧ ProfileOK ∧ ConceptOK ∧ EpochOK
  A = VersionOK ∧ Fresh ∧ TargetOK ∧ EvidenceOK
```

Lệch hoặc thiếu bất kỳ chiều bắt buộc nào thì `full`. Ngoài ra luôn loại cứng khi:
- `user_scope` khác;
- `context_digest` khác;
- phiên bản schema chứng chỉ khác.

### 3.3 SCAR-L1 — rủi ro tái dùng

```
ρ = 0,20 · lệch_ý_định + 0,30 · (1 − Jaccard khái niệm) + 0,15 · (1 − Jaccard quan hệ)
  + 0,20 · lệch_bằng_chứng + 0,15 · max(tỉ_lệ_tuổi, lệch_phiên_bản)        (kẹp vào [0, 1])
```

Nếu Jaccard khái niệm < 0,50 hoặc ứng viên đã hết hạn thì `full`.

**Vì sao L1 reuse không thể trúng ở production [đọc code].** Ba điều kiện loại trừ nhau:
1. Reuse đòi cùng `query_norm` (`l1_state_cache.py:202`).
2. Cổng bỏ qua ứng viên có khoá trùng khoá hiện tại (`cache_utils.py:1584`).
3. Ở prod, hai khoá với cùng câu chỉ khác nhau qua `context_digest`, mà lệch `context_digest` là điều kiện loại cứng (`l1_state_cache.py:135`).

**Patch** thì đạt được về lý thuyết. Prod khai báo slot `wording` (`_wording_patchable`) khi bằng chứng `stable`, ý định là `explain`/`ask` và không có lỗi chẩn đoán. Nhưng với tỉ lệ lặp ≈ 2% (§1.3), số ứng viên gần như bằng 0.

**Quyết định:** L1 giữ `shadow` làm công cụ đo (RQ2). Không đầu tư thêm vào L1 câu trả lời chat. Tầng tái dùng tiếp theo sẽ được chọn theo RQ1, ở mức khái niệm hoặc bài tập. Kế hoạch đổi L1 sang thẻ khái niệm: §3.9.

### 3.4 Chứng chỉ κ và vô hiệu hoá có mục tiêu

- `_build_admissibility_certificate` ghi các thành phần sau:
  - các chiều bắt buộc;
  - phụ thuộc (`learner:{id}:profile`, `kg:tracecag:main`, `evidence:retrieval:{scope}`, `source:retrieval:{scope}`, `policy:tracecag:generation`);
  - slot vá được phép;
  - `evidence_hash`, `source_version`, `freshness_class`. Ở prod các giá trị này lấy từ `retrieval_meta`, nên đã có giá trị; P8 của audit đã sửa.
- **Ghi nhận nhưng chưa ép:** cổng chạy *trước* truy hồi, nên phía request không có `evidence_hash` để so. Bằng chứng chỉ được kiểm qua phiên bản phụ thuộc và tuổi (`unverified_evidence_age` khi tuổi > ⅓ TTL).
- **Phiên bản hồ sơ.** Phụ thuộc hồ sơ dùng `prompt_profile_version` (hash của level, ngôn ngữ mẹ đẻ, mục tiêu, sở thích, tóm tắt, lỗi hàng đầu), **không** dùng epoch. Epoch tăng sau mỗi quan sát, nên nếu dùng epoch thì cache sẽ bị khoá liên tục (P3). `publish_dependency_version` loại đúng các mục phụ thuộc.
- **Phạm vi bằng chứng theo người học:** `_evidence_scope` = `hash(user:policy:query)`. Trước đây hai người học dùng chung một token bằng chứng (P4).
- **Hạn chế còn lại:** sổ token nằm trong bộ nhớ tiến trình. Sau mỗi lần deploy hoặc khởi động lại, mục L0 còn trong Redis bị từ chối (`dependency_token_unavailable`) cho tới khi token được quan sát lại. Hệ quả là tốn thêm, không sai nội dung. ai-service chạy 1 worker.

### 3.5 Vá

Vá không viết lại nội dung. Slot `wording` của prod chỉ chấp nhận khi hai câu có cùng tập từ sau khi bỏ từ lịch sự ("please", "hi", …). Slot `concepts` và `query` chỉ có trên benchmark. Hậu điều kiện: hash phần sự kiện và hash nguồn phải trùng với chứng chỉ; không trùng thì `full`.

### 3.6 Truy hồi của đường chat

```
s = 0,5 · 1/(1 + độ_sâu) + 0,3 · cos(MiniLM) + 0,2 · exp(−0,01 · Δlượt)
```

Hai lỗi của audit đã sửa ở PR #908 (2026-11-30):
- **D08:** nút mở rộng giờ mang `depth` của chính nó, nên nút 1 bước và nút 2 bước được chấm điểm khác nhau.
- **D09:** không có mục nào ghi lần cuối được hiển thị, nên `Δlượt = 0` cho mọi mục; thành phần độ mới trở thành trung tính. Trước đây nó dùng số lượt trong phiên và chỉ trừ điểm bằng chứng truy hồi, không trừ bằng chứng chẩn đoán.

Ảnh hưởng của hai sửa lên chất lượng câu trả lời **chưa đo**. Ablation 120 câu diễn đạt lại mà audit đề xuất cần tốn quota.

Sau fusion là online pairwise ranker (chỉ nằm trong RAM, D13), rồi overlay người học:

```
0,50 · rel + 0,25 · (1 − mastery) + 0,15 · forget + 0,10 · error − 0,20 · (1 − prereq)
```

Mục chưa có trạng thái dùng prior 0,5.

### 3.7 Mô hình sinh

Model lấy từ `GROQ_MODEL`. Benchmark ghim `qwen/qwen3.8-27b` trong
`model-development/.env`. Chat sản phẩm chạy `reasoning_effort: "none"` vì nhiều
caller parse JSON. Reader benchmark đặt giá trị riêng (§4.4) — `_throttled_post_json`
chỉ chèn `"none"` khi caller **không** tự đặt.

⚠ `ai-service/.env` (local) đang đặt `GROQ_MODEL=groq/compound-mini` — model mà
`LexiLingo/CLAUDE.md` cấm (agentic, stream ra `delta.reasoning`, từng làm sập chat
2026-08-19). Chưa sửa vì là cấu hình sản phẩm, nằm ngoài phạm vi benchmark.

### 3.8 Cache trong thực tế: kiểm chứng 2026-10-18

Không có "nạp trước KV của kho tri thức" nào trong ai-service. Có `api/services/llama_kv_service.py` sau cờ `TRACECAG_ENABLE_LOCAL_LLAMA_KV` (mặc định tắt), nhưng nó chỉ ghim system prompt của mô hình cục bộ, nên vẫn không phải CAG. `cached_tokens` của nhà cung cấp bằng 0 trong các run.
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

### 3.9 Kế hoạch: L1 theo khái niệm, cá nhân hoá bằng cách chọn (đặt trước 2026-12-01)

**Trạng thái 2026-12-01:** bước 1–3 đã xây và chạy trên prod ở chế độ **shadow** (PR #915; `TRACECAG_CONCEPT_CARD_MODE=shadow` mặc định).
- **Code:**
  - `api/services/trace_cag/concept_cards.py`;
  - tra cứu trong `retrieve_node`, giới hạn 50 ms;
  - `tracecag_turn_metrics` có thêm `seed_concepts`, `root_causes`, `intent`, `card_*`;
  - khoá `kg:subgraph:v3` có phiên bản nội dung KG, TTL 7 ngày;
  - script `scripts/build_concept_cards.py` (mặc định dry-run).
- **Kiểm trên prod bằng 2 lượt chat:** khái niệm được chọn là root cause chuẩn (`concept:grammar.past_simple`, `concept:grammar.subject_verb_agreement`); dải `new` khớp mastery 0,35; collection thẻ còn rỗng, nên `card_any_status=false`.
- **Phát hiện:** `kg_seed_concepts[0]` thường là một nút hỏi-đáp rất cụ thể (`concept:grammar.to-go-to-buy-or-to-go-buy-…`), không phải khái niệm chuẩn. Nếu lấy hạt giống làm khoá thì thẻ sẽ bị phân mảnh. Vì vậy tỉ lệ trúng RQ5 phải tính riêng cho lượt có root cause và lượt chỉ có hạt giống.
- **Chưa làm:** sinh thẻ (`--write`, tốn quota), duyệt tay, bật `on`.

**Tiến độ 2026-12-01 (PR #916, #918, #922, #923):**

- **Tập khái niệm của thẻ v1.** Chỉ 20 khái niệm chuẩn của tập đóng (`DIAGNOSIS_LABELS`) được dùng làm khoá thẻ. Thứ tự chọn khái niệm: root cause → câu hỏi (ánh xạ bằng MiniLM) → hạt giống → không có.
- **Cách dùng thẻ.** Thẻ được **thêm vào** ngữ cảnh cùng tối đa 3 đoạn bằng chứng, không thay bằng chứng. Lượt nào đã dùng thẻ thì không ghi L0.
- **Sinh thẻ.** Sinh 4 level A1–B2 × 3 dải × `lang=vi`, vì 10/10 người dùng thật có tiếng mẹ đẻ là tiếng Việt và hầu hết ở A1–B2.
  - **Lần đầu chỉ 19% thẻ qua cổng.** Rubric chấm "thuật ngữ quá khó" cả với B1/B2, và giám khảo tự mâu thuẫn trong lời nhận xét.
  - **Cách sửa:** rubric chấm theo từng tiêu chí, chỉ các tiêu chí chặn mới loại thẻ (`level` chỉ chặn ở A1/A2); sinh lại tối đa 3 lần, đưa lời nhận xét vào lần sinh sau.
  - **Sau khi sửa:** 91–95% thẻ qua cổng, khoảng 3,7k token mỗi thẻ.
- **Soát thẻ: Opus soát 100% thẻ v1** (lệch khỏi kế hoạch "duyệt tay 50 khái niệm đầu").
  - Trên 154 thẻ đã qua cổng tự động, **21 thẻ (14%) vẫn sai và bị loại**. Ví dụ: "a hour"; "come across it" bị coi là sai; "like/love chỉ đi với -ing"; quy tắc "no exceptions"; ví dụ thì hoàn thành đặt trong thẻ quá khứ đơn mà không ghi chú; `vi_note` lẫn ký tự CJK.
  - **Kết luận: cổng tự động là chưa đủ.** Bước người soát là bắt buộc, và đây là điều kiện của RQ7.
- **Ánh xạ câu hỏi → khái niệm.** Hiệu chuẩn trên prod: 232 câu hỏi do LLM sinh, chia 50/50 theo seed, mục tiêu precision 0,90 trên nửa hiệu chuẩn. Ngưỡng chọn được: `sim ≥ 0,31`, `margin ≥ 0,11`.
  - Nửa kiểm tra: precision **0,88** [0,74; 0,95], coverage **0,47** [0,37; 0,58].
  - 3/5 lỗi là khái niệm kề nhau; 2 lỗi là câu ngoài tập bị gán vào `comparatives`.
  - Ngưỡng giữ nguyên như đã chọn trên nửa hiệu chuẩn, không chỉnh theo nửa kiểm tra.
- **Phát hiện khi chat thử bằng tài khoản thật:**
  - một lượt có lỗi gerund (A2, dải *new*) tra **trúng** thẻ đã duyệt;
  - câu "explain when to use a and an" trước PR #922 không ra khái niệm nào;
  - Lexi gọi "Hoàng Thiên" lúc là "Thien" lúc là "Hoàng". Đã sửa: người học Việt được gọi bằng tên, có danh sách họ phổ biến để nhận ra thứ tự tên kiểu Tây;
  - đường dự phòng `/lexi/chat` không ghi usage token (chỉ `/lexi/stream` có), nên RQ8 phải đo trên đường stream.


**Vì sao.** Đến 2026-12-01, L0 trúng **0 lần trên ≈170 lượt của người dùng thật**. Cả 73 lần trúng trong `tracecag_turn_metrics` đều thuộc 4 tài khoản test (mỗi phiên 1 lần). Câu trả lời lẽ ra được L1 dùng lại chỉ giống câu dựng mới ở mức F1 0,50 (151 lượt shadow). Không tầng nào trúng theo kiểu "cùng câu hỏi". Thứ lặp lại là **khái niệm**.

Chạy lại `collect_seed_concepts` (bước tìm khái niệm hạt giống của chat, level B1, top 5) trên 141 tin nhắn của 10 người dùng thật. Chỉ xuất số tổng hợp, chạy trên bản sao Kuzu bên trong container:

| Mức hạt | "Đã gặp trước đó" | Wilson 95% |
|---|---|---|
| câu hỏi y hệt | ≈ 2% (§1.3) | — |
| khái niệm chính của câu, cùng người | 54/141 = 38% | 31–47% |
| **khái niệm chính của câu, mọi người** | **84/141 = 60%** | **51–67%** |
| bộ hạt giống y hệt (= khoá `kg:subgraph:v2`) | 73/141 = 52% | 44–60% |

- 251 khái niệm khác nhau; 20 khái niệm đầu chiếm 49% số lần xuất hiện.
- Loại câu (`_infer_intent_pre_diagnosis`): hỏi 46%, sửa câu 39%, xin giải thích 13%, luyện tập 1%.
- **Đạt ngưỡng RQ1 (≥ 20%) ở mức khái niệm**, kể cả cận dưới.
- Hạn chế: n nhỏ; đếm trên toàn bộ lịch sử, bỏ qua TTL; cố định level B1. Khi tách theo level, số trúng sẽ giảm.

**Thiết kế: giữ L0/L1/L2, đổi cái L1 tái dùng.**

| Tầng | Hiện tại | Sau thay đổi |
|---|---|---|
| L0 | câu trả lời trọn vẹn, khoá theo user + câu + ngữ cảnh | **giữ nguyên** |
| L1 | câu trả lời gần khớp của *cùng người* (shadow, không thể trúng §3.3) | **thẻ khái niệm dùng chung**. Khoá `(concept_id, CEFR, ngôn ngữ giải thích, dải mastery, kg_version, policy_version)`. Thẻ gồm giải thích quy tắc, 2–3 ví dụ, lỗi hay gặp, câu hỏi kiểm tra. **Không chứa** gì của người học |
| L2 | dựng lại đầy đủ | **giữ nguyên**. Thêm: khi L2 chạy cho khái niệm chưa có thẻ, sinh thẻ và cho vào L1 sau cổng chất lượng |

- **Dải mastery** lấy từ `learner_concept_states`, ngưỡng 0,40 / 0,70: *mới* (giải thích từ gốc), *đang học* (tập trung lỗi hay gặp), *đã vững* (nhắc ngắn, ngoại lệ). Đây là chỗ cá nhân hoá đi vào cache: **trạng thái người học chọn thẻ**, nên mastery qua ngưỡng thì người học tự nhận thẻ khác.
- **Quyết định của cổng L1** (cùng ba nhánh reuse/patch/full như §3.1):
  - **reuse**: chỉ cho câu loại *xin giải thích*. Trả thẻ, cộng một câu mở đầu ngắn gắn với câu của người học; câu này sinh mới, không lưu.
  - **patch**: câu loại *hỏi* và *sửa câu*. LLM vẫn sinh câu trả lời cho lượt này, nhưng nhận **thẻ thay cho gói bằng chứng thô**. Phần sửa câu của người học luôn sinh mới.
  - **full**: không có thẻ, khái niệm hạt giống không chắc, hoặc PCC lệch.
- **PCC** giữ cổng cứng, chỉ đổi chiều so khớp:
  - bỏ `user_scope` và `context_digest`, vì thẻ không thuộc người nào và không thuộc hội thoại nào;
  - thêm khớp level, ngôn ngữ, dải mastery, `kg_version`, `policy_version`.
- **SCAR-L1 ρ** đo độ chắc rằng khái niệm hạt giống đúng là điều người học hỏi: điểm semantic seed, khoảng cách giữa top-1 và top-2, độ hợp giữa loại câu và loại thẻ. Không còn so câu với câu.
- **Chứng chỉ κ** của thẻ ghi:
  - phụ thuộc `kg:concept:{id}@version`, `policy:tracecag:card`, hash nguồn bằng chứng;
  - dải mastery đã dùng;
  - kết quả cổng chất lượng.

  Chỉ mục phụ thuộc ngược (§3.4) loại thẻ khi đồ thị hoặc chính sách đổi.
- **Cổng chất lượng trước khi cho vào L1:**
  - kiểm mù bằng LLM thứ hai: trả lời câu hỏi kiểm tra của thẻ mà không xem đáp án, phải khớp;
  - mọi ví dụ phải được bằng chứng KG hỗ trợ;
  - 50 khái niệm đầu được duyệt tay một lần.

  Thẻ sai thì sai cho nhiều người, nên ngưỡng ở đây chặt hơn L0.
- **Sửa kèm (K1, nhỏ):** khoá `kg:subgraph:v2` (`kg_service_v3.expand_best_first`) chưa có `kg_version`, nên đang dựa vào TTL 30 phút để tránh dữ liệu cũ. Chính TTL đó làm mất phần lớn số lần trúng (52% trên 3 tuần). Thêm `kg_version` vào khoá rồi nâng TTL lên nhiều ngày.

**Pipeline cũ và mới:**

```
Cũ: câu → khoá L0 → trúng? trả lời (0 LLM)
                   → trượt → L1 (shadow, không phục vụ) → L2: chẩn đoán ∥ KG → truy hồi → xếp hạng → LLM (prompt có ~k đoạn bằng chứng)

Mới: câu → khoá L0 → trúng? trả lời (0 LLM)                                  [không đổi]
                    → trượt → hạt giống KG (vốn đã chạy ở L2, chỉ dời lên trước)
                              → đọc mastery (đã có, §2.3) → dải
                              → L1 thẻ (concept, level, ngôn ngữ, dải)
                                  reuse : thẻ + câu mở đầu ngắn (1 lần gọi LLM nhỏ)
                                  patch : LLM sinh câu trả lời với thẻ thay cho bằng chứng thô
                                  full  : L2 như cũ → sinh thẻ nếu khái niệm thuộc nhóm đầu → cổng chất lượng → L1
```

Code thay đổi:
- dời bước hạt giống lên trước cổng L1;
- module thẻ mới (khoá, κ, cổng chất lượng);
- prompt của L2 nhận thẻ khi có;
- thêm `kg_version` vào khoá K1.

Giữ nguyên: L0, L2, chứng chỉ, chỉ mục ngược, overlay, cấu trúc graph.

**Câu hỏi và ngưỡng đặt trước** (chốt trước khi đo; RQ1–RQ4 ở §1.3 giữ nguyên):

| RQ | Câu hỏi | Ngưỡng |
|---|---|---|
| RQ5 | Tỉ lệ trúng L1 thẻ trên lưu lượng thật (shadow) | Cận dưới Wilson ≥ 30% số lượt *hỏi* và *xin giải thích* |
| RQ6 | Chất lượng khi dùng thẻ so với sinh mới, so cặp mù, n ≥ 200 | Không kém hơn, biên 5 điểm % (cận dưới CI của hiệu > −0,05) |
| RQ7 | An toàn | 0 thẻ được phục vụ sau khi phụ thuộc đổi (test bắt buộc); thẻ sai lọt qua cổng: cận trên Wilson ≤ 2% trên mẫu duyệt tay |
| RQ8 | Tiết kiệm trên lượt trúng | Token vào và p50 thời gian tới chữ đầu tiên giảm ≥ 25%, kèm CI ghép cặp |
| RQ9 | Cá nhân hoá | Mô tả tỉ lệ lượt nhận thẻ khác dải *mới*. Sau đó so `ERR_k` có và không có thẻ theo dải (cần đủ người học, ghi là hạn chế) |

**Thứ tự** (mỗi bước dừng xem số):
1. Ghi `seed_concepts` (top 5) và `intent` vào `tracecag_turn_metrics`. Không đổi hành vi; đo RQ1/RQ5 trực tiếp thay vì chạy lại.
2. K1: thêm `kg_version` vào khoá, nâng TTL, đếm trúng.
3. L1 thẻ ở chế độ shadow: tính khoá, ghi "lẽ ra trúng", không phục vụ.
4. Sinh sẵn thẻ cho 50 khái niệm đầu × 3 dải, qua cổng chất lượng và duyệt tay; chạy RQ6. Bước này tốn quota: ước tính trước theo CLAUDE mục 4.
5. Phục vụ: *xin giải thích* trước, rồi *hỏi*, rồi phần giải thích lỗi của *sửa câu*.

Nếu RQ5 hoặc RQ6 không đạt ngưỡng: giữ L1 ở shadow và ghi kết quả âm vào §6.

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

### 4.13 So với hai baseline chính cùng chính sách đọc (2026-11-04; đã qua `gold-readiness-gate`)

Cùng reader, cùng mẫu lồng nhau seed 42, ΔF1 ghép cặp bootstrap, bỏ câu lỗi ở một trong hai vế. Chi phí tính mọi lần gọi; HippoRAG gồm một lần gọi nhận diện fact khi truy hồi (≈3.100 token, đo trên 499 câu). CI lấy từ `reporting/paired.py`; thứ tự câu đổi thì cận CI lệch ±0,001 (nhiễu Monte Carlo).

| Nhánh | n | F1 [CI 95%] | EM | Token/câu | Hệ thống − nhánh: ΔF1 [CI 95%] | Δ token/câu [CI 95%] |
|---|---:|---|---:|---:|---|---|
| TRACE-CAG, cache tắt (`final-n500`) | 500 | 0,522 [0,481; 0,562] | 0,442 | 2.006 | | |
| `hipporag_forced` (`hippo-reader-n500`) | 500 | 0,484 [0,443; 0,523] | 0,392 | 6.135 | **+0,038 [−0,009; +0,084]**, p=0,117 (n=498, thắng/thua 112/94) | −4.123 [−4.250; −3.998] |
| `ours_forced` | 500 | 0,457 [0,417; 0,496] | 0,356 | 3.253 | +0,066 [+0,022; +0,109] (n=498) | −1.240 [−1.362; −1.117] |
| `contriever_forced` | 500 | 0,371 | 0,276 | | +0,152 [+0,103; +0,199] (n=497) | |
| `cag_longcontext_think_guess`, **tạm n=180** | 180 | 0,504 [0,438; 0,571] | 0,406 | 6.386 | **+0,038 [−0,020; +0,098]**, p=0,196 (n=179, 30/21) | −4.349 [−4.619; −4.063] |

**CI so với cả hai baseline chính đều chứa 0: không viết "F1 cao hơn HippoRAG/CAG".** Điều đo được là F1 chưa phân biệt được với một phần ba token mỗi câu, và HippoRAG còn tốn **16.317.246 token index một lần** (23.918 lần gọi). Trên cùng 180 câu, hệ thống F1 0,548, HippoRAG ép 0,494; mức +0,30 so với CAG "được trả unknown" gần như hoàn toàn do chính sách đọc (§4.11), đúng như đã cảnh báo.

Theo hop so với `hipporag_forced`: 2-hop (n=254) +0,068 [+0,002; +0,133]; 3-hop (n=169) −0,023 [−0,102; +0,059]; 4-hop (n=75) +0,073 [−0,039; +0,188]. F1 tuyệt đối 2/3/4-hop: hệ thống 0,605 / 0,469 / 0,360; HippoRAG ép 0,537 / 0,492 / 0,288.

**Kiểm định bổ sung cho bài báo (2026-11-30, offline, 0 token; `writing_outputs/.../paper_figs/paper_stats.py` → `paper_numbers.json`).** Quy ước ghép cặp: nhánh S (RAG-5, LC-50) ghép với lượt TRACE-CAG của `fair-rag-n500`; nhánh R/F với `final-n500` (hai lượt trùng đáp án 490/498). Holm trên họ 6 phép so chính (S và F), tách F1 và EM.
- So với HippoRAG ép: ΔEM +0,050 [+0,002; +0,100], McNemar chính xác p=0,052 (Holm 0,093); cận dưới một phía 95% của ΔF1 −0,001. So với CAG công bằng (LC-50): ΔEM +0,044 [+0,002; +0,087], McNemar p=0,047 (Holm 0,093); cận dưới ΔF1 −0,003. Tức là "F1 không thua quá 0,01" ở α=0,05 (biên 0,01 chọn **sau** khi chạy, phải ghi rõ). d_z: 0,07 (cả hai), 0,34 (RAG-5 S), 0,13 (`ours_forced`).
- F1/1k token: TRACE-CAG 0,260; RAG-5 S 0,318; HippoRAG ép 0,079; LC-50 0,080. Biên Pareto (F1 theo token) của 11 nhánh: chỉ RAG-5 S và TRACE-CAG.
- Bộ điều khiển: chứng chỉ 56/62 → 0/62 (Fisher p=1,4e−28); nhánh patch phục vụ thêm 20, mất 1 biến thể an toàn so với `l0_l1_certificate` (McNemar p=2,1e−5). Cụm diễn đạt lại (`controller-clusters-v2`, cùng reader `qwen3.8-27b`): L1 phục vụ 21/32 câu lạnh có và không có chứng chỉ, đáp án trùng `l2_only` 32/32, token lượt lạnh 560 → 198; `l2_only` chạy đầu job nên độ trễ của nó không so được. Bảng L1 cũ trong bài (reader `qwen3.6-27b`) đã được thay bằng số này.

Recall@5 từ `published_baseline` (cùng mẫu 500 câu): HippoRAG 59,3; retriever ta 58,7; Contriever 47,5. Cổng độ trung thực đạt (gain +11,8 so với +5 của bài báo; khoảng cách lớn hơn công bố nên phải nêu khi trình bày). Số 61,9 của `public-qa` là bộ đo khác, không đặt cạnh ba số này.

Độ trễ tuần tự (n=30, `is_latency=yes`): TRACE-CAG wall p50/p95 2.060/2.790 ms, provider 1.393/1.821; RAG top-5 345/830; `ours_forced` 2.817/8.506; CAG công bằng wall 1.790/33.683, provider 1.664/2.241 (đuôi wall là chờ throttle của câu quá lớn); HippoRAG ép wall 3.271/10.151, provider 3.113/4.436. **Wall không so được giữa mọi nhánh:** `public-qa` (TRACE-CAG, RAG, CAG) gồm truy hồi cục bộ; `ours`/`contriever`/`none` chỉ gồm lời gọi mô hình và chờ throttle vì truy hồi tính sẵn; `hipporag` cộng `wall_ms` truy hồi đã ghi từ lượt chạy song song (p50 ≈900 ms). Chỉ cột provider so được. n=30 chỉ cho biết bậc độ lớn.

**Drift sau khi sửa rò rỉ token phụ thuộc và phạm vi người dùng** (`test`, 123 probe: 62 unsafe, 60 safe, 1 uncertain; hiện `exploratory`, nhãn chưa duyệt, `route_coverage_gate` thiếu `optimistic_recheck`). Số liệu lấy từ `reports/campaign/reports/drift-*-v2.json` (đo 2026-11-09, implementation `cd931f99`); bản đo 2026-11-04 (`drift-*.json`, trước khi mọi khóa mang `user_scope`) cho `tracecag_cached` 60/60 an toàn và route 122/122 và **không còn dùng**:

| Biến thể | Unsafe acceptance | Safe reuse precision | Admissible recall | Route accuracy | p50 ms | Token ghi nhận |
|---|---|---|---|---|---:|---:|
| `l2_only` | 0/62 | n/a (không tái dùng) | 0 | 0,508 | 261 | 19.018 |
| `exact_cache` | 0/62 | 1,000 | 0,667 | 0,836 | 252 | 13.601 |
| `l0_l1_no_certificate` | **56/62 = 90,3%** [80,5; 95,5] | 0,513 | 0,983 (59/60) | 0,533 (65/122) | 4 | 2.968 |
| `l0_l1_certificate` | 0/62 | 1,000 | 0,667 | 0,836 | 256 | 13.608 |
| `tracecag_cached` | **0/62**, cận trên Wilson 5,8% | 1,000 | 0,983 (59/60) | 0,992 (121/122) | 227 | 10.797 |

**Mẫu an toàn thiếu 1/60 ở v2 — nguyên nhân chưa xác định.** Ở `tracecag_cached` đó là `grammar_question_028_exact`, ở `l0_l1_no_certificate` là `ielts_vocab_task1_015_exact` (biến thể `exact`, kỳ vọng L0): cổng trả `full` với lý do `no_compatible_candidate`, không có lỗi kèm theo. Hai mẫu khác nhau, mỗi biến thể một mẫu, nên giống nhiễu ở bước nạp (seed) hơn là lỗi hệ thống, nhưng **chưa kiểm chứng** (chưa chạy lại hai mẫu này; bản v1 phục vụ đủ 60/60). Cách diễn đạt trước đây "do nhà cung cấp không phản hồi quá 30 giây" sai ở một điểm: các lượt `errors=1` của `l2_only` (`ielts_vocab_task1_015_evidence`) và `tracecag_cached` (`grammar_pronoun_016_intent`) rơi vào mẫu **unsafe**, không phải mẫu an toàn bị thiếu. `unsafe_serving_rate` = 1/62 ở hai nhánh đó trùng với lượt lỗi ấy; `unsafe_acceptance_rate`, tức bộ điều khiển chấp nhận tái dùng sai, bằng 0.

Bản không chứng chỉ trước khi sửa chỉ là 15/62 vì harness chặn nhầm 70% cụm (§7); số 56/62 mới phản ánh đúng. Route accuracy 0,992 là trên bộ probe tự dựng, chưa khái quát được. Các phép kiểm định ở đoạn "Kiểm định bổ sung" phía trên (Fisher, McNemar, "nhánh patch phục vụ thêm 20, mất 1") được tính trên bản đo 2026-11-04; kết luận 56/62 → 0/62 không đổi ở bản v2.

Báo cáo: `fair-cag-n180` và `hippo-n30-seq`, `fair-cag-n30-seq` chạy tay ngoài daemon vì lịch tới 05/11; câu đã trả tiền nằm ở `checkpoints/fair-cag-n500.jsonl` nên đơn vị chính dùng lại, không tốn hai lần.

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

### 5.7 Đặt trước: benchmark đồ thị tri thức (đóng băng 2026-11-06, trước mọi phép đo)

Viết khi **chưa có kết quả nào**: chưa mở tệp M2, chưa chạy đồ thị, rule hay hạt giống trên câu người học. Ba tệp ghim trong `benchmark/data/`; `kg_offline.py` và các đơn vị tutor phải kiểm sha256 rồi mới chạy:

| tệp | sha256 |
|---|---|
| `errant_concept_map.json` | `953cf44327ab7514284cbbc4ef5498daa0c610e5f126603967c1c909937e4747` |
| `grammar_rule_classes.json` | `4a2e2328d6d1a038aface114f3a611f7586f52090be4d9511db48c585a1a84a4` |
| `concept_mention_markers.json` | `3762e228b15316de6ba476dec5890796c7f82ebb80d25e299e94e0c1552c08a4` |

Đổi bất cứ điều gì sau khi đã có số: tăng `schema_version`, chạy lại mọi đơn vị bị ảnh hưởng, ghi vào mục "Lệch khỏi đặt trước" của báo cáo; số cũ giữ nguyên, không xoá. Mọi đơn vị KG có `evidence_role: exploratory`, không vào `gold-package`. Đồ thị đo: `kg-filtered-20261106.db` (`d6a35c7e…`); nhánh so sánh `kg-stale-20261106.db` (`570acf8d…`), ghim ở `benchmark/data/kg_snapshots.json`.

#### 5.7.1 Dữ liệu và mẫu

- **Nguồn:** W&I+LOCNESS v2.1, M2, `{A,B,C}.train.gold.bea19.m2`, chỉ annotator 0. Bộ `N` (người bản ngữ) và các tệp `dev` không dùng. Gặp loại lỗi không có trong `map` lẫn `excluded` thì parser **dừng**, không bỏ qua.
- **Loại khỏi mọi tập:** câu < 5 hoặc > 60 token; câu trùng sau chuẩn hoá (giữ id nhỏ nhất); câu có sửa `UNK`.
- **Tập lỗi:** có ≥1 sửa thuộc `map` và **dùng được** (định nghĩa ở 5.7.3). **Tập sạch:** đúng một dòng `noop`. Câu chỉ có sửa thuộc `excluded` không vào tập nào.
- **Lấy mẫu:** với mỗi cặp (tập, mức), sắp id `<mức>.train.<thứ tự trong tệp>`, xáo bằng `random.Random(42)` mới, rồi xen kẽ A, B, C thành một danh sách. Mẫu là **tiền tố** của danh sách đó nên lồng nhau và cân bằng theo mức (30 ⊂ 100 ⊂ 500 ⊂ 1.000 ⊂ 3.000). Một mức hết câu thì xen kẽ tiếp hai mức còn lại và ghi rõ. Không phân tầng theo loại lỗi: phân bố loại là của dữ liệu, phân tích theo loại chỉ để mô tả.
- **Cỡ:** tầng 1: 3.000 câu lỗi và 1.500 câu sạch; cá nhân hoá: 1.000 câu lỗi đầu. Tầng 2: 500 câu lỗi đầu và 100 câu sạch đầu (câu sạch chỉ chạy ở `tutor_kg_off`, `tutor_kg_on`).
- **Trình độ giả lập:** A→`A2`, B→`B1`, C→`C1`.
- **Khử token (`S` → đầu vào):** nối bằng một dấu cách; bỏ dấu cách trước `, . ; : ! ? ) ] } %` và trước `n't 's 're 've 'll 'd 'm '`; bỏ dấu cách sau `( [ { $ #`; dấu `"` lần lượt mở rồi đóng. Không sửa hoa thường, không dùng thư viện. Dấu `-` giữ nguyên như M2.
- **Câu đã sửa:** áp mọi sửa của annotator 0 (kể cả loại `excluded`), nên ngữ cảnh ±1 lấy từ câu đúng hoàn toàn.
- **Khái niệm đúng khi câu có nhiều sửa:** mỗi **loại** được ánh xạ khác nhau trong câu là một đơn vị nhãn (hai `R:DET` tính một). Tập chấp nhận trong một loại là **các lựa chọn thay thế**: trúng một id là đủ. `G(s)` = hợp các tập chấp nhận. Sửa `excluded` không phải nhãn đúng.

#### 5.7.2 Tầng 1 (0 token, chạy mỗi ngày)

Danh sách xếp hạng `R(s)` = hạt giống theo đúng thứ tự sản phẩm (`collect_seed_concepts`: TF-IDF, từ khoá, regex), rồi `kg_expanded_nodes` theo thứ tự trả về, khử trùng. Id ngoài `diagnostic_namespace` vẫn giữ chỗ nhưng không bao giờ trúng, vì `retrieve` lấy `[:5]` của chính danh sách đó.

| chỉ số | định nghĩa (trung bình theo câu trừ khi ghi khác) |
|---|---|
| `recall@k`, k∈{1,3,5,10} | (số loại trong câu có ≥1 id chấp nhận nằm trong top-k của `R`) / (số loại) |
| `recall@all` | như trên, trên cả `R`; để đo mở rộng, vì hạt giống có thể đẩy nút mở rộng ra sau hạng 10 |
| `expansion_gain` | `recall@all`(có mở rộng) − `recall@all`(không), ghép cặp |
| `mrr@10` | 1/hạng của id đầu tiên thuộc `G(s)`, 0 nếu ngoài top 10 |
| `diag_precision@k` | trong top-k của `R` lọc còn id thuộc `diagnostic_namespace` và `precision_prefixes`: tỉ lệ thuộc `G(s)`. Câu không còn id nào không vào mẫu số, và báo `namespace_share@k` |
| `clean_false_rule` | trên câu sạch: tỉ lệ có ≥1 `error_rule` nổ. `presence_rule` nổ không phải báo nhầm |
| `clean_false_diag@5` | trên câu sạch: tỉ lệ có ≥1 `concept:error.*` trong top 5 |
| bảng từng rule (42 dòng) | lớp, đích, số lần nổ trên câu lỗi và câu sạch (kèm tỉ lệ trên 1.000 câu), và trên câu lỗi tỉ lệ đích ∈ `G(s)`. Rule có đích không nằm trong bất kỳ tập chấp nhận nào ghi `n/a`, không ghi 0 |
| toàn vẹn | số nút; cạnh theo quan hệ và nguồn; nút trong namespace không có cạnh ra; lệch id giữa JSON và DB; cặp id trùng nghĩa theo tiêu đề; đích rule và đích `concept_map` chẩn đoán (`nodes_v2.py`) không tồn tại; số dòng `Mastery` |
| độ trễ | p50/p95 ms mỗi câu của tìm hạt giống và mở rộng, chạy tuần tự; chỉ mô tả, vì phụ thuộc máy |
| kiểm chạy | `llm_calls=0`; cùng sha và cùng mã thì cùng kết quả |

Độ nhạy: `recall@k` tính lại với `sensitivity_extra`, ghi nhãn "độ nhạy", không dùng để kết luận.

Nhánh, mỗi nhánh khác `t1_full` đúng một trường (`compare_to: t1_full`):

| nhánh | trường đổi |
|---|---|
| `t1_full` | gốc: `seed_sources=(semantic,keyword,regex)`, mở rộng bật, CEFR bật, đồ thị đã lọc |
| `t1_regex`, `t1_tfidf`, `t1_keyword` | `seed_sources` còn một nguồn |
| `t1_no_expansion` | `expansion=off` |
| `t1_no_cefr` | `cefr_weight=off` (`ped_weight` = 1) |
| `t1_stale_graph` | `graph=kg-stale-20261106.db` |

CI: Δ theo câu dùng bootstrap ghép cặp 10.000 lần, `seed=42` (`reporting/paired.py`); tỉ lệ đơn dùng Wilson 95%. Tầng 1 không có kết luận đạt/không đạt: nó mô tả và cấp cổng 5.7.5.

#### 5.7.3 Tầng 2 (có gọi mô hình, chạy một lần)

Chạy qua đường gia sư thật (`benchmark_task="tutor"`), reader `qwen/qwen3.8-27b`. Chỉ chấm `tutor_response`, không chấm `native_hint`. Mỗi cặp khác đúng một trường, do `kg_enabled=False` đã cắt `kg_expand_node` bất kể `kg_expansion`:

| nhánh | `kg_enabled` | `kg_expansion` | `learner_state_mode` | `kg_mastery_traversal` | `learner` | `compare_to` | đơn vị |
|---|---|---|---|---|---|---|---|
| `tutor_kg_off` | F | T | off | F | `opp_a` | | `kg-tutor-onoff-n500` |
| `tutor_kg_on` | T | T | off | F | `opp_a` | `tutor_kg_off` | `kg-tutor-onoff-n500` |
| `tutor_kg_dense` | T | F | off | F | `opp_a` | `tutor_kg_on` | `kg-tutor-dense-n500` |
| `tutor_overlay` | T | T | read | F | `opp_a` | `tutor_kg_on` | `kg-tutor-learner-n500` |
| `tutor_traversal` | T | T | read | T | `opp_a` | `tutor_overlay` | `kg-tutor-learner-n500` |
| `tutor_traversal_b` | T | T | read | T | `opp_b` | `tutor_traversal` | `kg-tutor-learner-n500`, n=100, chỉ thăm dò |

**Hai phép so để kết luận:** `tutor_kg_on − tutor_kg_off` và `tutor_traversal − tutor_overlay`. Hai phép còn lại (`dense`, `overlay`) chỉ để phân rã. `KG_ENABLED=False` tắt cả tầng vector khái niệm (`retrieve.py`), nên phép so thứ nhất đo "đồ thị cộng tầng vector", phải viết đúng như vậy. `KG_EXPANSION_ENABLED=False` chỉ tắt `expand_best_first`, nên `tutor_kg_dense` không phải "không dùng cấu trúc đồ thị" mà là "không duyệt best-first": `query_concepts`, định tuyến chủ đề (`get_topic_members`) và xếp hạng theo centrality/cộng đồng trong tầng vector vẫn còn. `retrieval_service_v3` vẫn gọi `kg.expand(hops=1)`, nhưng kết quả (`kg_hits`) bị bỏ trên đường này, nên chỉ tốn thời gian Kuzu và không đổi lời nhắc.

**`correction_hit` (chỉ số chính 1).**
- *Chuẩn hoá:* NFKC, chữ thường, `’` thành `'`. Token là khớp của `[^\W_]+(?:'[^\W_]+)*`. Phía M2: gộp `n't 's 're 've 'll 'd 'm` vào token trước, rồi áp cùng regex; token sinh ra thuộc span của sửa nếu một phần của nó nằm trong span. **Không dùng `metrics/text.py`**: `normalize_answer` xoá a/an/the nên sẽ làm hỏng đúng các lỗi mạo từ.
- *Cửa sổ của một sửa:* gọi `c` là token đã sửa trong câu đúng, `l` và `r` là token ngay trước và sau nó. Thay thế hoặc thêm: `{l c, c r}`, trong đó `c` là cả span. Xoá (`c` rỗng): `{l r}`. Bỏ cửa sổ thiếu một vế ở đầu hoặc cuối câu, và bỏ cửa sổ đã có sẵn trong câu gốc của người học, vì chép lại câu gốc không phải là sửa.
- *Dùng được:* sửa thuộc `map` còn ≥1 cửa sổ. Trúng: ≥1 cửa sổ xuất hiện liền nhau trong token phản hồi.
- `correction_hit(s)` = số sửa dùng được bị trúng / số sửa dùng được của câu; lấy trung bình theo câu. Câu lỗi nào cũng có ≥1 sửa dùng được, do điều kiện vào mẫu.

**`concept_mention` (chỉ số chính 2).** `concept_mention(s)` = 1 nếu phản hồi chứa ≥1 từ đánh dấu của ≥1 loại được ánh xạ trong câu, theo `match_rule` của `concept_mention_markers.json` (từ đó không được có trong chính câu của người học); ngược lại 0.

**Phụ, chỉ mô tả:** `correction_any` (≥1 sửa bị trúng), vì lời nhắc giới hạn mỗi phản hồi một lỗi nên `correction_hit` có trần 1/N ở câu N sửa; `clean_marker_rate` (câu sạch có từ đánh dấu bất kỳ, n=100, Wilson); số token phản hồi; tỉ lệ `finish_reason=length`; từng chỉ số theo mức A/B/C và theo loại lỗi.

**Ba trục, cùng một bảng (`three_axis`):** độ chính xác = hai chỉ số chính; chi phí = token thật mỗi câu từ sổ usage, gồm token chẩn đoán dùng chung (báo riêng, giống nhau mọi nhánh, nên không vào Δ); tốc độ = `provider_ms` p50/p95, ghi rõ mức song song ở n≥500, và `wall_ms` chỉ từ n=30 tuần tự. Mọi Δ kèm CI ghép cặp. Chi phí và tốc độ chưa có ngưỡng đạt: chỉ báo Δ.

**Luật quyết định**, áp cho từng chỉ số chính trong từng phép so:
- Bootstrap ghép cặp 10.000 lần, `seed=42`, ≥500 cặp hợp lệ. Holm với họ m=2 (hai chỉ số chính của **một** phép so), không gộp giữa các phép so; đó là lý do chỉ hai phép so được kết luận. `_holm_correct` hiện gộp mọi dòng của báo cáo, nên phải gọi riêng cho từng họ.
- "Cải thiện" khi p Holm < 0,05 **và** CI 95% nằm trọn trên 0; "xấu đi" đối xứng; còn lại "không phát hiện hiệu ứng ở n=…, CI […]". Không viết "không có tác dụng" cho trường hợp này.
- Một chỉ số cải thiện và chỉ số kia xấu đi thì báo là đổi chác, không kết luận thắng. Kết luận luôn kèm Δ token.

**Dòng lỗi:** còn lỗi sau **một** lần hỏi lại, gồm: `error` khác rỗng; `tutor_response` rỗng hoặc là câu "temporarily unable"; `models_used` không có lời gọi Groq đúng reader; chẩn đoán dùng lại bị thiếu hoặc đã rơi về rule. Dòng lỗi bị loại khỏi **cả hai** vế của cặp, không chấm 0. Nhánh có > 5% dòng lỗi thì không hợp lệ và không báo số. Nếu < 500 cặp hợp lệ: nạp tiếp câu theo thứ tự danh sách, mọi nhánh, tới 500 cặp hoặc tối đa 525 câu. Việc nạp thêm chỉ phụ thuộc lỗi provider, không phụ thuộc điểm. Vẫn < 500 thì ghi "thăm dò". `tutor_traversal_b` và câu sạch không phải số báo cáo.

#### 5.7.4 Cá nhân hoá

**Người học giả lập** (`fake_learner_state`, không gọi mạng). Với `h = sha256(concept_id)`:

| người học | mức nắm vững |
|---|---|
| `opp_a` | `h[4]&1 = 0`: 0,2 (yếu); `h[4]&1 = 1`: 0,8 (vững) |
| `opp_b` | ngược lại trên cùng id |
| mật độ `d` | id có bản ghi khi `int(h[:4])/2³² < d`; id khác không có bản ghi nên rơi về quy tắc láng giềng → cha → 0,5. `d` ∈ {100%, 10%} |
| `oracle` | yếu đúng trên `G(s)`, vững trên mọi id khác, d=100%. **Nhãn "cận trên, dùng nhãn đúng"**; chỉ ở tầng 1, không phải hành vi sản phẩm, không làm tiêu đề |

Gán theo hash của id nên `opp_a`/`opp_b` không lộ nhãn đúng và không liên quan đến lỗi trong câu. Trường cố định của mỗi bản ghi: `stability_days=30`, `last_interacted_at` = lúc yêu cầu (forgetting = 0, nên chỉ mức nắm vững khác nhau), `error_count` = 3 khi yếu và 0 khi vững, `state_epoch=1`, `degraded=False`.

**Hằng số đóng băng, không quét:** `_MASTERY_BETA = 0.5`, prior 0,5 (hệ số 1,3 khi m=0,2; 0,7 khi m=0,8).

Trên 1.000 câu lỗi đầu, 0 token, mỗi người học ở cả hai mật độ:

| chỉ số | định nghĩa |
|---|---|
| `expansion_jaccard` | J(tập `kg_expanded_nodes` của `opp_a`, của `opp_b`) cùng câu, cùng d; hai tập rỗng tính 1 và báo tỉ lệ rỗng. Tắt cờ thì đúng bằng 1,0 |
| `weak_share` | trong nút mở rộng có bản ghi: tỉ lệ yếu. So bật cờ với tắt cờ, cùng người học, ghép cặp. Câu mẫu số 0 bị bỏ và được đếm |
| `gold_rank_weak_vs_strong` | với mỗi (s, g), g∈`G(s)`, g không phải hạt giống, g có mặt trong tập mở rộng của ≥1 người học, ở d=100%: hạng(vững) − hạng(yếu), hạng tính trong tập mở rộng, vắng mặt = 11. Dương là tốt. Lấy trung bình theo câu, bootstrap theo câu; < 30 câu thì ghi "không ước lượng được" |
| `prompt_diff_rate` | tỉ lệ câu có sha256 system prompt khác giữa `tutor_traversal` và `tutor_overlay`, cùng người học, cùng chẩn đoán |
| `hint_rate` | tỉ lệ prompt chứa "persistent track record of struggling". Gợi ý này chỉ nổ từ `diagnosis_root_causes`, nên có thể gần 0: báo đúng số đó |

#### 5.7.5 Cổng `kg-traversal-gate` (0 token)

n = 500 câu lỗi đầu; `opp_a`, d=100%; `prompt_diff_rate` giữa `tutor_traversal` và `tutor_overlay`; dựng prompt nhưng không gọi sinh, chẩn đoán bằng `diagnosis_policy="rules"` để không tốn token. CI Wilson 95%. **Cận dưới < 5% ⇒ bỏ `kg-tutor-learner-n500` và báo "no prompt effect"**; ở n=500 nghĩa là cần ≥35 câu khác (35/500 cho cận dưới 0,0508; 34/500 cho 0,0491). Bỏ đơn vị thì mất luôn `tutor_overlay`, và báo là chưa đo. Trước khi đọc cổng: chạy `tutor_overlay` hai lần phải có `prompt_diff_rate=0`, nếu không thì harness sai và cổng không hợp lệ. Không có chỗ nới: không đổi d, β, người học hay chính sách chẩn đoán để qua cổng.

#### 5.7.6 Lệch khỏi hành vi sản phẩm (giữ giống nhau ở mọi nhánh, in trong báo cáo)

| lệch | sản phẩm | benchmark | vì sao, và cái giá |
|---|---|---|---|
| temperature | 0,7 | `TRACECAG_TUTOR_TEMPERATURE=0` | giảm nhiễu ghép cặp. Hai lượt `tutor_kg_on` trên n=30 báo tỉ lệ phản hồi giống hệt |
| chẩn đoán | mỗi lượt một lần | một lần mỗi câu, rồi dùng lại ở mọi nhánh | lời nhắc chẩn đoán không đọc KG nên không mất đường tác động nào; hệ quả là không đo được ảnh hưởng tới chẩn đoán |
| L2 | `query_l2` khi < 3 bằng chứng hoặc có từ như *yesterday*, *today* | stub trả rỗng | nguồn ngoài không tất định và sẽ âm thầm bù cho nhánh tắt KG. Nhánh `off` vì thế nghèo hơn sản phẩm nếu nó có công tắc đó |
| ngân sách vector | 80 ms | `TRACECAG_RETRIEVE_BUDGET_VECTOR_MS=5000` | tránh để tốc độ máy quyết định tầng vector có chạy không. Tổng ngân sách cũng tăng, nên fusion gần như luôn chạy |
| Gemini | dự phòng | `GEMINI_API_KEY` để trống | chỉ một provider; Groq lỗi là dòng lỗi |
| gợi ý tiếng Việt | LLM cục bộ qua gateway | không có gateway thì `native_fallback` cố định | mức A có lỗi được đưa cùng một chuỗi cố định vào prompt, mọi nhánh; không bị chấm |
| model và cờ | `.env` khác nhau | ghim `GROQ_MODEL`, `LEARNER_STATE_MODE` theo nhánh | `ai-service/.env` đặt `read` và `compound-mini`; không được kế thừa |
| hội thoại | nhiều lượt, có cache | một lượt, `cache_policy=off`, không tên, không mục tiêu, reset cache giữa các nhánh | đo một quyết định, không đo hội thoại |
| ranker học trực tuyến | `TRACECAG_USE_LEARNED_RANKER` mặc định bật | tắt | ranker cập nhật theo từng lượt sinh, nên thứ tự nhánh và thứ tự câu sẽ làm nhiễu phép ghép cặp |
| đồ thị mềm JIT | `TRACECAG_ENABLE_JIT_MINIGRAPH` | tắt | cờ này không phụ thuộc `KG_ENABLED`, nên nếu bật thì `[JIT_SOFT_GRAPH]` vẫn vào lời nhắc của nhánh tắt đồ thị |
| phân tích đồ thị | `V3_ENABLE_GRAPH_ANALYTICS` mặc định bật | ghim bật, in trong báo cáo | là một phần của tầng vector mà `tutor_kg_dense` giữ lại |
| cách chạy | một tiến trình phục vụ | các nhánh chạy tuần tự, mỗi nhánh đặt cờ riêng | `settings` là biến toàn tiến trình; không chạy song song hai nhánh |

Hiệu chỉnh ngày 2026-11-06, trước mọi phép đo, sau rà soát G1: chi phí chỉ lấy từ sổ usage (`source="provider"`), không bao giờ từ ước lượng; hạt giống được đẩy vào hàng đợi ở mức ưu tiên `-(1+β)` khi bật cờ, để mọi hạt giống được mở rộng trước nút láng giềng (công thức và `β` không đổi).

#### 5.7.7 Kết quả âm và mối đe dọa

**Kết quả âm** dùng đúng bảng và luật trên, ghi vào §6 và vào khoá luận. Không chạy lại với ngưỡng, map, từ đánh dấu hay β khác để đổi kết luận; phân tích nghĩ ra sau khi thấy số phải ghi "thăm dò". Hiệu `correction_hit` gần 0 là kết quả có thể có: việc sửa lỗi đến từ chẩn đoán.

**Mối đe dọa:**
- Người học quốc tế, trong khi nhiều rule và `03_errors_vietnamese.json` nhắm lỗi của người Việt: kết quả rule ở đây **không** khái quát cho người Việt, và ngược lại.
- Map và từ đánh dấu do chính người xây đồ thị viết, một người, không có người chấm thứ hai. Giảm nhẹ: viết trước khi đo, đọc từ loại lỗi và tiêu đề, công bố tệp, có `sensitivity_extra`; **không loại bỏ được**.
- Map theo loại lỗi không thấy câu cụ thể: nút thì hoặc nút giới từ cụ thể có thể đúng mà không tính, hoặc tính rộng. 10 đích của `error_rule` không nằm trong tập chấp nhận nào, nên phần trúng của chúng không được đo.
- Id nằm ngoài 240 id viết tay (ví dụ `concept:grammar.<hash>` của tệp 09) không bao giờ tính là trúng, dù có thể liên quan: recall bị đánh giá thấp.
- M2 là một cách sửa; sửa khác vẫn đúng hoặc đổi ngôi (`you went`) có thể trượt cửa sổ. Câu là văn viết, tách khỏi bài luận, đưa vào gia sư hội thoại.
- `correction_hit` bị chặn bởi "mỗi phản hồi một lỗi" và chẩn đoán tối đa 2 lỗi, nên độ nhạy với đồ thị thấp.
- Người học giả lập đo **cơ chế**, không đo lợi ích học tập; mức nắm vững thật thưa hơn và lệch mã `vocab:x` / `concept:vocab.word.x` khiến nút từ vựng không có bản ghi.
- Lệch ở 5.7.6, nhất là temperature 0 và L2 stub, có nghĩa con số không phải là con số sản phẩm.

#### 5.7.8 Cầu nối lỗi → khái niệm (đặt trước hậu kiểm; chỉ đánh giá trên dev)

Viết 2026-11-06, **sau** báo cáo tầng 1 đầu tiên (`reports/kg_offline_first/kg_offline/2026-11-06.json`, tập train) và **trước** mọi dòng mã của cầu nối, mọi lời gọi mô hình cho nó, và trước khi bất kỳ hệ thống nào đọc câu trong tệp dev. Từ `{A,B,C}.dev.gold.bea19.m2` mới chỉ đếm số câu (1.037 / 1.290 / 1.069) và loại sửa của annotator 0 (55 / 54 / 51 loại; không loại nào ngoài `map` ∪ `excluded`, nên parser không dừng).

**Công khai (giữ nguyên ý trong khoá luận).** Phần này được thiết kế *sau khi* thấy kết quả tầng 1 trên train. Vì vậy: (1) số train ngày 2026-11-06 là **lý do** làm cầu nối, không phải bằng chứng cho nó; nhãn, đích và ngưỡng dưới đây không dùng số train theo từng loại lỗi, chỉ dùng các số tổng hợp nêu ở đoạn sau; (2) mọi bằng chứng cho cầu nối chỉ lấy trên dev; (3) các nhánh và số của §5.7.1–5.7.7 giữ nguyên, báo cáo như đã đo, không tính lại, không thay; khoá `tier1` của báo cáo tầng 1 vẫn tính đúng như cũ để lịch sử so được. Câu khoá luận phải giữ: *"Kết quả đo đầu tiên là âm: trên 3.000 câu lỗi (train), bộ tìm hạt giống của sản phẩm đưa khái niệm đúng của lỗi vào top 5 ở 0,07% loại lỗi (recall@all 0,86%), vì hạt giống bám theo chủ đề của câu chứ không theo lỗi. Cầu nối từ chẩn đoán tới khái niệm được thiết kế sau khi thấy kết quả này và chỉ được đánh giá trên tập dev chưa hệ thống nào đọc; kết quả âm ban đầu được giữ nguyên trong khoá luận."*

**Hiện trạng đã kiểm trong mã (worktree `LexiLingo-kg`).**
- Lời nhắc chẩn đoán (`nodes_v2.py:578`) xin `"type": "error_type (grammar, spelling, vocabulary, etc.)"`, còn `concept_map` (`:711`) chỉ khớp nguyên văn sau `lower()` năm chuỗi `subject_verb_agreement`, `tense`, `article`, `preposition`, `plural` (không chuẩn hoá gạch nối hay dấu cách), và 3/5 đích không có trong đồ thị (`grammar.tenses`, `.articles`, `.prepositions`). `_rule_based_diagnosis` (`:766`) có 6 rule, 5 loại, 2 đích không tồn tại (`grammar.article`, `grammar.past_tense`).
- Chẩn đoán chạy song song với `kg_expand_node` và JIT trong `asyncio.gather` (`kg_diagnose_node`, `:807`), nên nguyên nhân gốc không thể là hạt giống của lần mở rộng đó.
- Nguyên nhân gốc đi vào: bằng chứng độ sâu 0 dạng `Grammar concept: <id>` (`retrieve.py:298`), lượt đọc trạng thái người học (`_load_learner_concept_overlay`), gợi ý "persistent track record" (`generate.py:110-134`), `suggested_practice` (`lexi_chat_service.py:198`, lấy tiêu đề khái niệm, nên id hỏng hiện ra dưới dạng chính id), `weak_concepts` (`graph.py:302`), cổng ghi L1 (`cache_utils.py:508`) và spool quan sát (`learner_observation_spool.py:594`). **Thêm một điều bản tóm tắt chưa nêu:** spool ghi mọi `kg_seed_concepts` (trung bình 16,85 id chủ đề mỗi câu) là `incorrect` khi câu có lỗi; cầu nối không sửa việc này (ngoài phạm vi, xem câu hỏi mở).

**Quyết định.**

| # | vấn đề | quyết định | vì sao |
|---|---|---|---|
| 1 | cầu nối là gì | **nhánh chính:** chẩn đoán chọn nhãn từ danh mục đóng 24 nhãn (`closed`), ánh xạ qua bảng ghim một nhãn → một id viết tay. **Nhánh 0 token:** cùng bảng áp lên chuỗi `type` tự do của lời nhắc cũ (`map`). **Thăm dò:** linker TF-IDF trên `type + explanation`, giới hạn trong 20 đích của bảng, chỉ phía benchmark, không vào mã sản phẩm | lời nhắc cũ xin một loại tự do mà bảng không đọc được: sửa ở nguồn chứ không đoán từ văn bản giải thích. Bảng ghim cho ra id truy vết được (đúng chữ "Traceable"). Linker TF-IDF dễ trượt (TF-IDF bỏ token < 3 ký tự nên mất "a", "an"; giải thích kiểu "vowel sound" không có trong từ khoá khái niệm). Cái giá của `closed`: lời nhắc chẩn đoán đổi (≈ +110 token vào mỗi câu) và có thể đổi chính danh sách lỗi; vì thế có chỉ số canh `diag_correction_hit` |
| 2 | thứ tự | giữ `gather`; thêm **một lượt mở rộng thứ hai sau `gather`**, hạt giống là nguyên nhân gốc đã ánh xạ, sau cờ riêng; **chỉ viết mã sau khi cổng cầu nối đạt** | sắp chẩn đoán trước thì đổi thứ tự mọi lượt kể cả khi tắt cờ; lượt hai giữ nguyên lần mở rộng thứ nhất byte-for-byte |
| 3 | regex lên trước; sửa đích hỏng | **không** đưa regex lên trước (trần đo được: nhánh `t1_regex` recall@5 1,5% trên train; và rule kiểu `this|that \w+`, `'s \w+` nổ trên mọi câu nên sẽ chiếm 5 hạt giống của tầng vector vốn đang tìm đúng chủ đề 90,8%). **Có** sửa 2 đích của rule và 3 đích của `concept_map`, nhưng chỉ khi bật cờ cầu nối (thay đổi id làm đổi lời nhắc gia sư, nên không được là mặc định) | |
| 4 | hạt giống tệp 09 (69,5%); mặc định B1 cho 2.852 khái niệm không nhãn | ngoài phạm vi lần này | một nhánh "loại tệp 09 khỏi hạt giống" là một trường, 0 token, nhưng đổi hạt giống của tầng vector nên sẽ chạm số định tuyến chủ đề đang tốt; cần đo truy hồi chủ đề (`eval_kg_retrieval.py`) cùng lúc, tức một câu hỏi khác. Mặc định B1 chỉ đổi trọng số CEFR, mà `t1_no_cefr` đã cho thấy không đổi recall@5. Ghi vào câu hỏi mở |

**Tệp ghim mới** (kiểm bằng chương trình lúc ghim: 24 nhãn, 20 có đích, 4 `null`; mọi đích thuộc 240 id viết tay, đều có trong đồ thị, đôi một khác nhau; `aliases` đúng bằng các khoá của `concept_map` cũ không trùng tên nhãn; dòng bị thay có đúng một lần trong `nodes_v2.py`). Độ phủ của bảng lên `map` ERRANT, tính **sau** khi ghim và không sửa theo nó: 30/31 loại có ≥1 nhãn trỏ vào tập chấp nhận (thiếu `U:PRON`). Độ phủ cao một phần vì cùng một người viết hai bảng: đó không phải bằng chứng độc lập, chỉ là trần.

| tệp | sha256 |
|---|---|
| `benchmark/data/diagnosis_label_map.json` | `034ba554ef52117ea89083e4dd4c9b06af20fb9f31a2be8f911c5e8f71807324` |

Ba tệp ở §5.7 không đổi (sha đã kiểm lại cùng lúc). Mã sản phẩm giữ bản sao của bảng; benchmark kiểm bản sao đó bằng đúng tệp ghim (như `load_rules` với `GRAMMAR_SEED_PATTERNS`), lệch thì dừng.

**Mã sản phẩm** (worktree A; mọi mặc định giữ lời nhắc chẩn đoán, lời nhắc gia sư và khoá Redis byte-for-byte; mọi giá trị khác mặc định được ghi vào `policy_version_token()`):

| cờ | mặc định | làm gì | thêm vào token |
|---|---|---|---|
| `KG_DIAGNOSIS_BRIDGE` | `off` | `off`: như cũ. `map`: chuẩn hoá `type` rồi tra `labels`, rồi `aliases`, ra id hoặc không gì; đổi 2 id rule theo `rule_id_fixes`; khử trùng giữ thứ tự. `closed`: như `map`, và lời nhắc thay dòng `type` + chèn dòng `TYPES` đúng như `closed_prompt` | `+diag_bridge:<giá trị>` |
| `KG_ROOT_CAUSE_EXPANSION` | `False` | sau `gather`, trước `_load_learner_concept_overlay`: hạt giống = tối đa **2** nguyên nhân gốc có trong đồ thị; `expand_best_first(max_hops=1, max_nodes=5)`; `mastery` lấy qua `_traversal_mastery` (rỗng khi tắt `KG_MASTERY_TRAVERSAL`, nên mặc định là lượt không phụ thuộc người học); nút mới (khác hạt giống, nguyên nhân gốc và nút đã có) **đặt trước** `kg_expanded_nodes`; không thêm vào `kg_seed_concepts`; mọi lỗi thì không làm gì. Không có hiệu lực khi `KG_ENABLED` hay `KG_EXPANSION_ENABLED` tắt | `+rcx` |

Hằng số 2 / 1 / 5 cố định, không quét. Cách ly: lượt hai có `mastery` không đọc, không ghi `kg:subgraph:v2:*` (cùng điều kiện `if not mastery and cefr_weight` đã qua G1); lượt không phụ thuộc người học dùng khoá chung theo (hạt giống, mức, 1, 5), không mang dữ liệu người học. Độ trễ: lượt hai nằm trên đường găng (thêm một lần mở rộng 1 bước từ ≤2 hạt giống, và khi bật duyệt theo mức nắm vững thêm một lần `batch_get` trong `LEARNER_STATE_DEADLINE_MS`); lần mở rộng đầy đủ hiện là p50 68 ms / p95 97 ms trên máy này; lượt hai chỉ được mô tả (p50/p95, tuần tự), không có ngưỡng. Hàm cần tách để đo không gọi mạng: `build_diagnosis_prompt(text, level, closed)` và `root_causes_for(errors, mode)`; ở `off` cả hai cho đúng kết quả cũ, kể cả nguyên nhân gốc trùng lặp.

**Dữ liệu dev.** `build()` nhận thêm `split` (mặc định `train`) và cỡ mỗi tập (`None` = toàn bộ, theo thứ tự tiền tố). Bộ lọc giữ nguyên, thêm một loại trừ được đếm riêng: câu dev có chuỗi token chuẩn hoá trùng một câu train đã parse. Id là `<mức>.dev.<thứ tự>`; ra `splits-dev/{error,clean}.jsonl` và `benchmark/data/wi_locness_dev_dataset.json` (sha của 3 tệp dev và 2 tệp split). Kiểm tra bắt buộc: chạy lại train ra đúng `a126306c…` / `ee5d3494…`; `verify_frozen_files` vẫn qua; không id và không câu nào chung giữa dev và train. Ước lượng từ tỉ lệ train (chưa đọc câu dev): ≈1.400 câu lỗi (C chỉ ≈300, nên C hết ở khoảng hàng 900 và được ghi như §5.7.1). Mẫu: tiền tố của danh sách xen kẽ, như §5.7.1.

**Đơn vị `kg-diag-bridge-dev` (có gọi mô hình; thước đo trực tiếp của cầu nối).** Chỉ gọi `diagnose_node` thật (đường `diagnosis_policy="auto"`, reader `qwen/qwen3.8-27b`, temperature 0 như mã), một lần mỗi câu cho mỗi biến thể lời nhắc. 500 câu lỗi dev đầu tiên (nạp thêm tới 525 theo luật dòng lỗi §5.7.3) và 200 câu sạch dev đầu tiên.

| nhánh | `diagnosis_prompt` | `root_cause_mapper` | `compare_to` | token |
|---|---|---|---|---|
| `diag_v1_shipped` | v1 | shipped | | gọi mới |
| `diag_v1_map` | v1 | label_map | `diag_v1_shipped` | 0 (cùng chẩn đoán) |
| `diag_closed_map` | closed | label_map | `diag_v1_map` | gọi mới |
| `diag_v1_linker` | v1 | linker | `diag_v1_map` | 0; **thăm dò**, không bao giờ qua cổng |

Chỉ số, với `L(s)` là các loại ERRANT đã ánh xạ của câu (tập chấp nhận như §5.7.1) và `RC(s)` là nguyên nhân gốc đã khử trùng:
- **`rc_recall` (chính):** số loại trong `L(s)` có ≥1 id chấp nhận thuộc `RC(s)` / số loại; trung bình theo câu. Chính là `label_recall(RC, L, k=None)` của `kg_offline.py`.
- `rc_precision`: |`RC(s)` ∩ `G(s)`| / |`RC(s)`|, chỉ trên câu có `RC` khác rỗng; báo kèm `rc_nonempty_rate`.
- `clean_rc_rate`: trên câu sạch, tỉ lệ có `RC` khác rỗng (Wilson). Đây là quan sát sai sẽ vào trạng thái người học.
- **canh** `diag_correction_hit`: câu đã sửa theo chẩn đoán = thay lần xuất hiện đầu (không phân biệt hoa thường) của mỗi `span` giữ lại bằng `correction`; chấm như `correction_hit` §5.7.3 với câu đó thay cho phản hồi. Đo xem lời nhắc mới có làm chẩn đoán tìm sai chỗ hơn không.
- mô tả: `error_found_rate` (câu lỗi và câu sạch), `label_valid_rate` (lỗi của `closed` có `type` chuẩn hoá thuộc 24 nhãn), bảng theo loại ERRANT và theo mức, token mỗi câu và `provider_ms` p50/p95 từ sổ usage, trong cùng bảng ba trục.

Thống kê: Δ ghép cặp theo câu, bootstrap 10.000 lần, `seed=42`, ≥500 cặp hợp lệ; Wilson cho tỉ lệ đơn. Phép so kết luận duy nhất của đơn vị: **P1 = `rc_recall(diag_closed_map) − rc_recall(diag_v1_map)`** (m=1, không cần Holm). Dòng lỗi: chẩn đoán rơi về rule, không có lời gọi Groq đúng reader, hoặc không có đối tượng JSON, còn lỗi sau một lần hỏi lại; loại khỏi cả hai vế; nhánh > 5% dòng lỗi thì không hợp lệ.

**Kho chẩn đoán dùng chung** (mở rộng `DiagnosisStore` của T10): khoá = (id câu, reader, sha256 của lời nhắc chẩn đoán đã dựng cho câu đó); một bản của biến thể này không bao giờ được phát lại cho biến thể kia. Lưu thêm nội dung thô; nguyên nhân gốc **tính lại lúc phát lại** bằng `root_causes_for(errors, mode)`, nên một chẩn đoán v1 phục vụ cả `shipped`, `map`, `linker` và mọi nhánh tầng 2 dùng v1. Tầng 2 và tầng 1 dev dùng cùng tệp kho; tầng 1 chỉ đọc (kho thiếu câu là lỗi toàn vẹn, không phải lời gọi), nên `llm_calls=0` vẫn đúng.

**Quota (ước lượng từ mã, chưa đo).** Lời nhắc v1 ≈1.260 ký tự (≈300 token) + hệ thống + câu ≈25 token ⇒ ≈360 token vào; ra ≈80 (câu sạch) đến ≈150 (hai lỗi, JSON thụt lề), trần 400. ⇒ v1 ≈500 token mỗi câu lỗi, ≈440 mỗi câu sạch; `closed` thêm ≈110 token vào (≈610 / ≈550). Đơn vị: v1 500×500 + 200×440 ≈ 0,34M; `closed` 500×610 + 200×550 ≈ 0,42M; **tổng ≈0,76M ghi nhận, nhân đôi theo §4 ≈1,5M**. Phần v1 (0,34M) thay cho lần chẩn đoán mà tầng 2 dù sao cũng phải trả, nên phần mới thật của cầu nối ≈0,42M (≈0,83M nhân đôi). Ước lượng 410 token/câu được nêu trước đây thấp hơn số này; chạy 30 câu lỗi đầu trước (≈35k token, câu nằm trong kho nên không phải trả lại), hiệu chỉnh, rồi mới chạy tiếp.

**Cổng `kg-bridge-gate` (đặt trước, đọc sau đơn vị trên, 0 token thêm).** Một nhánh **đạt** khi cả năm điều kiện đúng:
(a) cận dưới CI 95% của trung bình `rc_recall` ≥ 0,20; (b) cận dưới CI 95% của trung bình `rc_precision` ≥ 0,50; (c) cận trên Wilson 95% của `clean_rc_rate` ≤ 0,20; (d) chỉ với `closed`: cận dưới CI 95% của Δ `diag_correction_hit` (`closed − v1`) ≥ −0,03; (e) ≤ 5% dòng lỗi.
- Chọn `closed` nếu nó đạt và (CI của P1 nằm trọn trên 0, hoặc `diag_v1_map` không đạt (a)-(c),(e)).
- Nếu không, chọn `map` nếu `diag_v1_map` đạt (a)-(c),(e) (không đổi lời nhắc, tầng 2 phát lại chẩn đoán v1).
- Nếu không: báo **"cầu nối không hoạt động"** kèm mọi số, bỏ mọi đơn vị `tutor_bridge*`, không viết `KG_ROOT_CAUSE_EXPANSION`. Không nới ngưỡng, không đổi bảng nhãn hay lời nhắc để qua cổng; làm lại thì là một đặt trước mới, tập dev mới.

Lý do của ngưỡng, viết trước khi có số dev: (a) một trong năm loại lỗi được nối đúng, gấp hơn 13 lần trần 0 token tốt nhất trên train (1,5%); (b) khi đã nối thì đúng nhiều hơn sai, vì id sai sẽ thành gợi ý "persistent struggle" sai và quan sát sai; (c) không quá một trong năm câu đúng sinh quan sát sai; (d) lời nhắc mới không được làm hỏng chính việc sửa lỗi.

**Tầng 1 trên dev (0 token, cùng `kg_offline.py`).** Báo cáo lên `schema_version` 2; khoá `tier1` (train) giữ nguyên định nghĩa và cách tính; thêm khoá `tier1_dev` và `bridge_dev` (`protocol_ref: "docs/TRACE_CAG.md 5.7.8"`). Dòng `history.jsonl` mới thêm `schema_version` và hai khoá con; dòng 2026-11-06 không bị viết lại; bên đọc dùng `.get` nên dòng thiếu khoá nghĩa là "chưa chạy". Cỡ dev: 1.000 câu lỗi, 500 câu sạch, cá nhân hoá và cổng 500 (hoặc toàn bộ nếu ít hơn, ghi rõ).

| nhánh | khác ở | `compare_to` |
|---|---|---|
| `d1_full`, `d1_regex`, `d1_tfidf`, `d1_keyword`, `d1_no_expansion`, `d1_no_cefr`, `d1_stale_graph` | như 7 nhánh `t1_*`, trên dev | như §5.7.2 |
| `d1_rc_rules` | `R` = nguyên nhân gốc của `_rule_based_diagnosis` với `map`, rồi `R` của `d1_full` | `d1_full` |
| `d1_rc_bridge` | `R` = nguyên nhân gốc của chẩn đoán phát lại theo nhánh cổng đã chọn, rồi `R` của `d1_full` | `d1_full` |
| `d1_rc_bridge_rcx` | `R` = nguyên nhân gốc, nút của lượt hai, rồi `R` của `d1_full` | `d1_rc_bridge` |

Nguyên nhân gốc đứng đầu `R` vì chúng vào bằng chứng ở độ sâu 0; đây là quy ước của thước đo, ghi rõ trong báo cáo. Cá nhân hoá và cổng §5.7.5 được tính lại trên dev (kết quả train giữ nguyên), cộng thêm phiên bản bật cầu nối để báo `hint_rate`. **Cổng `kg-rcx-gate`** (0 token, chỉ khi `kg-bridge-gate` đạt): `prompt_diff_rate` giữa lời nhắc của `tutor_bridge` và `tutor_bridge_rcx` trên 500 câu lỗi dev đầu, chẩn đoán phát lại; luật như §5.7.5 (cận dưới Wilson < 5% ⇒ bỏ `kg-tutor-bridge-rcx-n500`; `tutor_bridge` chạy hai lần phải ra 0 khác biệt, nếu không cổng vô hiệu).

**Tầng 2 (§5.7.3) đổi gì.** Sửa đặt trước khi tầng 2 **chưa có số nào**: mọi nhánh tầng 2 chạy trên dev thay vì train (500 câu lỗi dev đầu, 100 câu sạch dev đầu), để mọi phép so nằm trên cùng dữ liệu chưa thấy và nhánh cầu nối có gốc so cùng tập; chi phí không đổi. Sáu nhánh cũ giữ nguyên trường, thêm `diagnosis_bridge=off`, `rc_expansion=F`. Thêm, giữ hình sao và khác đúng một trường:

| nhánh | thay đổi so với `compare_to` | `compare_to` | đơn vị | quota nhân đôi |
|---|---|---|---|---|
| `tutor_bridge` | `diagnosis_bridge` = nhánh cổng chọn | `tutor_kg_on` | `kg-tutor-bridge-n500` | ≈0,85M |
| `tutor_bridge_rcx` | `rc_expansion=T` | `tutor_bridge` | `kg-tutor-bridge-rcx-n500`, có cổng rcx | ≈0,85M |
| `tutor_bridge_overlay` | `learner_state_mode=read` | `tutor_bridge_rcx` | `kg-tutor-bridge-learner-n500`, tuỳ chọn, `last` | ≈0,85M |
| `tutor_bridge_traversal` | `kg_mastery_traversal=T` | `tutor_bridge_overlay` | như trên | ≈0,85M |

**Phép so để kết luận:** hai phép của §5.7.3 giữ nguyên vai trò, cộng **`tutor_bridge − tutor_kg_on`** (Holm m=2 trên `correction_hit` và `concept_mention`, luật quyết định như §5.7.3). Với `closed`, phép này đo cầu nối **như một khối** (lời nhắc chẩn đoán + bảng): danh sách lỗi có thể đổi, nên một phần Δ có thể đến từ chẩn đoán chứ không từ đồ thị; phải viết đúng như vậy. Với `map`, chẩn đoán giống hệt, nên Δ chỉ đến từ nguyên nhân gốc. `tutor_bridge_rcx`, `tutor_bridge_overlay`, `tutor_bridge_traversal` chỉ để phân rã, không kết luận. Thước đo trực tiếp của cầu nối là P1 của `kg-diag-bridge-dev`; phép so tầng 2 là hiệu ứng xuôi dòng. Mọi đơn vị mới `evidence_role: exploratory`.

**Thứ tự việc** (Haiku chỉ đọc; Sonnet viết mã, test, chạy; Opus thiết kế, rà, đọc số; mỗi cổng G dừng chờ duyệt):

| # | việc | model | cần trước | quota |
|---|---|---|---|---|
| B1 | liệt kê mọi nơi đọc `diagnosis_root_causes` / `kg_seed_concepts` và mọi test ghim chuỗi lời nhắc chẩn đoán | Haiku | | 0 |
| B2 | mở rộng builder cho dev, manifest, test (train ra đúng sha cũ) | Sonnet | | 0 |
| B3 | A: `KG_DIAGNOSIS_BRIDGE`, `build_diagnosis_prompt`, `root_causes_for`, bản sao bảng, sửa id rule, token chính sách; test mặc định byte-for-byte | Sonnet | B1 | 0 |
| **GB1** | rà B3: mặc định không đổi, bản sao khớp tệp ghim, token | Opus | B3 | 0 |
| B4 | khoá kho theo sha lời nhắc, lưu nội dung thô, tính lại nguyên nhân gốc khi phát lại, chế độ chỉ phát lại; giao thức `diag-bridge` + chỉ số + chạy khô bằng `FakeGroq`; đơn vị trong manifest | Sonnet | B2, GB1 | 0 |
| B5 | `kg_offline.py`: `tier1_dev`, `bridge_dev`, `schema_version` 2; chạy phần không cần kho trên dev | Sonnet | B2, GB1 | 0 |
| **GB2** | rà B4/B5: một trường, chạy khô, lịch sử giữ cả hai | Opus | B4, B5 | 0 |
| B6 | `kg-diag-bridge-dev` 30 câu đầu | daemon | GB2 | ≈0,07M nhân đôi |
| **GB3** | hiệu chỉnh ước lượng; chạy tiếp hay dừng | Opus | B6 | 0 |
| B7 | `kg-diag-bridge-dev` đủ 500 + 200 | daemon | GB3 | ≈1,5M nhân đôi (0,83M mới) |
| **GB4** | đọc `kg-bridge-gate`, chọn nhánh hoặc dừng | Opus | B7 | 0 |
| B8 | A: `KG_ROOT_CAUSE_EXPANSION` + test cách ly Redis (chỉ khi GB4 đạt) | Sonnet | GB4 | 0 |
| **GB5** | rà B8 như G1 | Opus | B8 | 0 |
| B9 | tầng 1 dev phần phát lại: `d1_rc_*`, `kg-rcx-gate`, `hint_rate` | Sonnet | GB5 | 0 |
| B10 | manifest các đơn vị tầng 2 trên dev; daemon chạy | Sonnet / daemon | B9, cổng | như bảng tầng 2 |
| B11 | lập bảng | Haiku | B10 | 0 |
| **GB6** | rà số cuối, cập nhật tài liệu này, `RUN_INDEX.md` | Opus | B11 | 0 |

**Trạng thái triển khai (2026-11-07; cập nhật khi có số).** B1–B5 xong. Mã: `benchmark/tracecag_bench/{protocols,metrics,reporting}/diag_bridge.py`, lệnh `python -m benchmark.tracecag_bench.cli diag-bridge` (`--probe 30`, `--dry-run`, `--replay-only`, `--fresh`), kho chẩn đoán khoá theo (id câu, reader, sha256 lời nhắc đã dựng; dòng cũ không có sha **không** được dùng lại, kho trống là bình thường). Hàm cổng `kg-bridge-gate` là hàm thuần (`reporting/diag_bridge.py: arm_conditions / passes / select_bridge / evaluate_gate`), có test từng điều kiện tại biên (53 test trong `benchmark/tests/test_diag_bridge.py`). Manifest có hai đơn vị `kg-diag-bridge-probe30` (≈0,07M, nhân đôi) và `kg-diag-bridge-dev` (≈1,52M, nhân đôi; `needs` đơn vị thăm dò), cả hai `optional`, `evidence_role: exploratory`, `group: kg`, ngoài `HEADLINE_UNITS` của gold; đơn vị lặp `kg-offline` (0 token, 00:20 UTC) ở `config.recurring`. Tập kết quả `kg` (chỉ hình: `kg_bridge_rc_recall`, `kg_bridge_clean_rc`). **Kết quả trên dev (đơn vị `kg-diag-bridge-dev`, chạy xong 2026-11-07; cổng `kg-bridge-gate` PASS, chọn `closed`):** `diag_closed_map` có recall nguyên nhân gốc 0,332 [0,295; 0,369] (n=501), precision 0,649 [0,598; 0,698] (n=315), câu sạch bị gán nguyên nhân 7,5% [4,6; 12,0] (n=200), nhãn hợp lệ 100%, lỗi 0,6%; hơn `diag_v1_map` +0,331 [+0,294; +0,368] về recall; chặn sửa lỗi không giảm (+0,003 [−0,015; +0,021], p=0,76). `diag_v1_map` trượt điều kiện recall; `diag_v1_linker` là nhánh thăm dò. Báo cáo: `reports/campaign/reports/kg-diag-bridge-dev.json`. Bật trên production ngày 2026-11-30 (§1.5). Ước lượng token trong bảng trên vẫn là ước lượng từ mã (chạy khô dùng bộ đếm ký tự/4 của `FakeGroq`, không phải số của nhà cung cấp: lời nhắc đóng thêm ≈78 token vào theo cách đếm đó, không phải ≈110); sẽ hiệu chỉnh bằng đơn vị 30 câu. Lưu ý đọc tài liệu: cổng đặt trước của cầu nối nằm ở §5.7.8 (không phải §5.7.9, vốn nói về quan sát người học gán cho khái niệm chủ đề). Sau khi mã và manifest đổi, `gold-readiness-gate` chạy lại sẽ không còn khớp bản đóng băng (hash triển khai và manifest); các đơn vị gold đã `done` nên không bị chạy lại.

**Lịch chạy KG và chỉ số chứng minh hiệu quả (2026-11-07; ghi trước khi có số).** Chuỗi đơn vị trong manifest, tất cả `optional`, `exploratory`, nhóm `kg`, ngoài gold: `kg-diag-bridge-probe30` → `kg-diag-bridge-dev` → `kg-bridge-gate` (0 token, đọc báo cáo bằng `benchmark/kg_bridge_gate.py`) → `kg-tutor-off-n500` → `kg-tutor-dense-n500` → `kg-tutor-on-n500` (kèm kiểm A/A 30 câu, §5.7.6) → `kg-tutor-overlay-n500` → `kg-tutor-traversal-n500` → `kg-tutor-traversal-b-n100` (người học ngược, 100 câu đầu), cộng `kg-tutor-clean-n100` (100 câu sạch dev trên `tutor_kg_off` và `tutor_kg_on`, đo báo động nhầm). Mỗi nhánh tutor là một đơn vị riêng để vừa ngân sách ngày; chúng chạy trên **dev** (§5.7.8, "Tầng 2 đổi gì") và dùng chung kho chẩn đoán với đơn vị chẩn đoán, nên câu đã chẩn đoán bằng lời nhắc v1 được phát lại (chi phí 0 cho phần chẩn đoán). Ước lượng token (đã nhân đôi theo §4): 0,85M mỗi nhánh 500 câu (0,90M cho `tutor_kg_on` vì có A/A), 0,17M cho `traversal_b`, 0,45M cho đơn vị câu sạch, tổng 4,92M cho chuỗi tutor (kế hoạch gốc 2,15M + 0,85M + 1,87M = 4,87M), cộng 0,07M + 1,52M cho phần chẩn đoán; chưa hiệu chỉnh bằng số đo.

*Điều kiện chạy.* Dùng cơ chế cổng sẵn có của chiến dịch (như cổng HippoRAG): `kg-bridge-gate` có `gate: "kg_bridge"`, mọi đơn vị tutor có `requires_gate: "kg_bridge"`. Cổng chỉ mở khi báo cáo `kg-diag-bridge-dev` qua `run_validation`, là một lượt chạy đủ (≥ 500 cặp hợp lệ, không phải lượt thăm dò 30 câu) và `kg-bridge-gate` của §5.7.8 chọn được một nhánh (`map` hoặc `closed`). Nếu cổng trượt ("cầu nối không hoạt động"), các đơn vị tutor chưa chạy chuyển sang `blocked` với lý do ghi ở ghi chú đơn vị và ở sự kiện "KG bridge gate FAILED"; không nới ngưỡng. Nếu đơn vị chẩn đoán lỗi (không `retries`), cổng không bao giờ chạy và chuỗi tutor đứng yên ở `pending`: báo hiệu đó phải được đọc là "chưa có kết quả", không phải "đạt". Các nhánh `tutor_bridge*` (cần `KG_ROOT_CAUSE_EXPANSION`, B8) **chưa** có đơn vị; chuỗi trên đo tác dụng của đồ thị hiện có (6 nhánh của §5.7.3), và việc chúng nằm sau cổng cầu nối là yêu cầu vận hành, không phải tiền đề thống kê.

*Chỉ số chứng minh hiệu quả của đồ thị* (đặt trước; kết quả có thể âm và sẽ được báo đúng như đo, vào §6 nếu âm): (1) trực tiếp: `rc_recall` và `rc_precision` của cầu nối trên dev (cổng §5.7.8); (2) xuôi dòng: `correction_hit` và `concept_mention` của `tutor_kg_on` so với `tutor_kg_off`, **ghép cặp theo câu, bootstrap 10.000, `seed=42`, chỉ kết luận "có tác dụng" khi CI 95% của hiệu loại 0 ở n ≥ 500 cặp hợp lệ** (Holm m=2, luật quyết định §5.7.3); các phép so khác (`dense − on`, `overlay − on`, `traversal − overlay`, `traversal_b − traversal`) chỉ để phân rã, không kết luận. Vì mỗi nhánh là một đơn vị, nạp thêm câu (tối đa 525) chạy riêng từng nhánh và có thể làm số cặp hợp lệ của một phép so hụt dưới 500; khi đó phép so được ghi "thăm dò", không bị làm tròn. Chưa có số nào của chuỗi này.

#### 5.7.9 Quan sát người học gán cho khái niệm chủ đề (đặt trước bản sửa; chỉ mô phỏng 0 token trên train)

Viết 2026-11-06, **trước** mọi dòng mã của bản sửa và mọi lần chạy mô phỏng. Không đọc câu dev, không gọi mô hình, không dùng mạng.

**Công khai (giữ nguyên ý trong khoá luận).** Lỗi này được tìm ra khi đọc mã *sau* kết quả tầng 1 (lúc viết §5.7.8), **không** phải kết quả của phép đo nào. Hành vi cũ được giữ trong khoá luận như một hạn chế đã nêu, kèm số của mô phỏng dưới đây. Bản sửa nằm sau cờ mặc định tắt và **không** được viết là đã triển khai. Câu khoá luận phải giữ (số điền bằng token, không gõ tay): *"Trước bản sửa, mỗi lượt hội thoại ghi cùng một kết quả cho mọi khái niệm hạt giống của câu (trung bình 16,85 id, phần lớn là chủ đề) chứ không cho khái niệm của lỗi: ở đường stream, câu có lỗi hạ mức nắm vững của mọi khái niệm đó; ở đường không stream, lỗi không tới được bộ ghi nên câu có lỗi lại được tính là nắm vững và điểm kỹ năng của lượt luôn là 100. Trong mô phỏng 0 token trên train, sau 50 lượt có [[KG:learner-attribution-sim:false_struggling]] khái niệm không liên quan tới lỗi nào bị đẩy qua ngưỡng 'đang gặp khó' (đường stream) và [[KG:learner-attribution-sim:false_strong]] khái niệm bị tính là vững (đường không stream). Bản sửa nằm sau cờ mặc định tắt và chưa được triển khai."*

**Hiện trạng đã kiểm trong mã (worktree `LexiLingo-kg`).**
- `persist_trace_observations` (`learner_observation_spool.py:560-640`): `concept_ids = dedupe(linked_concepts + kg_seed_concepts + diagnosis_root_causes)[:60]`, rồi **một** `outcome` (`incorrect` nếu `diagnosis_errors` khác rỗng) và **một** `confidence` (0,8 / 0,6) cho mọi id. Quan sát đầu (vị trí 0) mang `skill`/`score`/`difficulty_level`.
- **Năm nơi gọi, hai dạng đầu vào.** *Dạng raw* (state của đồ thị, có `kg_seed_concepts`, `diagnosis_errors`, `diagnosis_root_causes`): `stream_lexi_chat` (`lexi_chat_service.py:1202`) và chat chủ đề stream (`topic_chat_service.py:429`). Ở đây lỗi hạ mọi hạt giống. *Dạng đã định dạng* (`graph.py` `_format_response`, trả về từ `orchestrator.process`): `run_lexi_pipeline` (`lexi_chat_service.py:799`), `/chat/messages` (`routes/chat.py:354`), chat chủ đề không stream (`routes/topic_chat.py:497`). Dạng này chỉ có `linked_concepts` (= `kg_seed_concepts`, `graph.py:296`), `corrections` (một dòng mỗi lỗi) và `weak_concepts` (= `diagnosis_root_causes`, `graph.py:302`), **không** có `diagnosis_errors`, nên `errors` luôn rỗng: mọi hạt giống nhận `correct` 0,6, `error_count` 0, nguyên nhân gốc không bao giờ được ghi, và `score` của lượt luôn là 100 (Lexi không stream; chủ đề không stream với `skill="writing"`). Hai kiểu hỏng ngược chiều nhau.
- App: hai trang chat gọi bản stream (`lexi_chat_page.dart:364` → `/lexi/stream`; `topic_chat_page.dart:247` → `.../messages/stream`). Bản không stream vẫn được gọi từ `lexi_chat_provider.dart:466` và `:908`, hàng đợi đồng bộ ngoại tuyến (`sync_queue_lifecycle_runner.dart:89`, `/lexi/chat`) và `/chat/messages` (`chat_api_data_source.dart:220`). Tỉ lệ dùng giữa hai bên không đọc được từ mã.
- `linked_concepts` **không** phải "khái niệm người học nhắc tới": ở cả hai dạng nó chính là hạt giống. Chat chủ đề luôn chẩn đoán bằng `diagnosis_policy="rules"` (`topic_chat_service.py:143, 185, 314`), nên nguyên nhân gốc ở đó chỉ đến từ 6 rule của `_rule_based_diagnosis`.
- Backend: không kiểm id có trong đồ thị nào (chỉ kiểm độ dài), nên id hỏng như `concept:grammar.tenses` vẫn có dòng. `confidence` của spool dùng nguyên (`FORMAT_CONFIDENCE` chỉ áp ở `record_concept_observation`). `error_count` trong payload chỉ được lưu, không ai đọc; `LearnerConceptState.error_count` tăng 1 mỗi quan sát `incorrect` trong `evolve_state`. `event_id` không chứa `outcome`, nên phát lại cùng lượt với kết quả khác bị khử trùng về bản đầu. Mọi quan sát đều tạo/đổi dòng và lịch FSRS, kể cả `confidence=0` (với `incorrect`: `error_count` +1 và stability bị kéo về ≤ 1 ngày), nên **không có quan sát "trung tính"** nếu không đổi schema. Dòng có `next_review_at` hiện ở `/concepts/due` (`routes/concepts.py:64`) và `due_concepts` của gợi ý (`recommendation_service.py:111`).
- Nơi đọc: gợi ý "persistent track record" (`generate.py:110-134`, chỉ xét `diagnosis_root_causes`, ngưỡng `error_count >= 2 and mastery < 0.55`), `_load_learner_concept_overlay`, `_traversal_mastery` (hạt giống + nút mở rộng). Kiểm tay hàm thật (đầu vào tổng hợp, không phải kết quả): từ dòng mới, hai `incorrect` 0,8 cách nhau 2 phút cho mastery 0,249 và `error_count` 2, tức hai lượt có lỗi là đủ vượt ngưỡng.
- Cùng mẫu, ngoài phạm vi: `kg_service_v3.record_interaction` trừ 0,05 `Mastery` Kuzu cho mọi `linked_concepts` khi có lỗi (`KUZU_USER_MASTERY_WRITES_ENABLED=True` mặc định; `Mastery` không có nơi đọc, §5.7); `topic_chat_service.py:166` đọc `diagnosis_errors` từ dạng đã định dạng nên `record_learner_errors` của chat chủ đề không stream không nhận lỗi nào.

**Quyết định.**

| # | vấn đề | quyết định | vì sao |
|---|---|---|---|
| 1 | gửi gì | **(a) chỉ nguyên nhân gốc**, `incorrect` 0,8. Hạt giống và `linked_concepts` không gửi gì; câu không lỗi không ghi khái niệm nào. Loại (b) `correct` yếu cho hạt giống và (c) "tiếp xúc" độ tin thấp | câu không lỗi về "fire" không phải bằng chứng nắm "fire". (b), (c) vẫn tạo dòng, dời lịch FSRS và đổi mastery mà traversal đọc (giảm trọng số nút vững); backend không có kênh "tiếp xúc", thêm thì là đổi schema |
| 2 | có lỗi nhưng không nguyên nhân gốc nào | không ghi khái niệm nào (hôm nay hạt giống hứng). Lỗi vẫn vào điểm kỹ năng qua neo | nối lỗi → khái niệm là việc của cầu nối §5.7.8, không đoán ở bộ ghi |
| 3 | lọc "có trong đồ thị" | **không** | spool không có tay cầm đồ thị; gợi ý đọc trạng thái theo đúng id nguyên nhân gốc (kể cả id hỏng), lọc sẽ làm gợi ý mất dữ liệu cho tới khi `KG_DIAGNOSIS_BRIDGE` sửa id |
| 4 | neo kỹ năng | quan sát riêng `skill:<skill>` (ví dụ `skill:writing`) ở vị trí 0, **chỉ khi có `skill`**; `outcome`, `confidence`, payload đúng như neo cũ cho cùng đầu vào | giữ neo trên hạt giống đầu thì một nút chủ đề vẫn nhận nhãn của cả lượt; bỏ neo khi không có khái niệm thì mất điểm của mọi lượt không lỗi (điểm kỹ năng lệch xuống). Id ngoài `concept:` nên không vào đồ thị, overlay, gợi ý hay traversal; `deterministic_event_id(user, session, turn, "skill:<skill>", kind)` không phụ thuộc chẩn đoán nên idempotent; `is_correct = outcome == "correct"` của backend giữ nghĩa cũ. Cái giá: một dòng `LearnerConceptState` mỗi kỹ năng, hiện ở `/concepts/due` với nhãn "Writing". Khác biệt cố ý: lượt không có khái niệm nào nay vẫn có điểm kỹ năng (docstring cũ nói không) |
| 5 | dạng đã định dạng | **đọc khoá có sẵn**, không đổi `_format_response`: raw nếu có khoá `diagnosis_errors` (lỗi = nó, nguyên nhân gốc = `diagnosis_root_causes`); không thì đã định dạng nếu có khoá `corrections` (lỗi = `corrections`, nguyên nhân gốc = `weak_concepts`); không có cả hai thì **không gửi gì, kể cả neo** (lượt lỗi pipeline không phải bằng chứng) | spool chỉ dùng `len(errors)` và độ rỗng, mà `corrections` là một dòng mỗi lỗi; nên không cần thêm khoá. Thêm khoá vào `_format_response` là đổi hình dạng phản hồi, chạy cả khi cờ tắt nếu không gác, và lộ thêm dữ liệu chẩn đoán; truyền raw state song song thì sửa ba nơi gọi. Đọc khoá có sẵn là thay đổi nhỏ nhất, nằm trọn trong nhánh có cờ. Cái giá: bật cờ thì điểm kỹ năng ở đường không stream đổi từ luôn 100 sang điểm thật, tức điểm CEFR thật đổi |
| 6 | schema | không đổi | chỉ đổi **những quan sát nào** được gửi; khoá payload ⊆ `_ALLOWED_PAYLOAD_KEYS` hai bên; không tệp backend nào bị sửa |

**Cờ.** `LEARNER_OBSERVATION_DIAGNOSED_ONLY: bool = False` trong `api/core/config.py`, cạnh `LEARNER_STATE_*`. Không vào `policy_version_token()`: spool chạy sau lượt, không đổi lời nhắc hay khoá cache. Bảo đảm khi cờ tắt: các dòng cũ chạy nguyên văn (mã mới chỉ là một nhánh `if` dựng danh sách quan sát); với mọi fixture của **cả hai dạng**, danh sách `LearnerObservation` bằng nhau từng trường (user, session, turn, concept, kind, outcome, confidence, payload), cùng thứ tự, cùng `deterministic_event_id`, cùng dict trả về và cùng tài liệu đánh dấu đối soát. `observed_at` là `datetime.now(UTC)` ở cả hai bản nên test cố định đồng hồ. Bản vàng chụp từ mã **chưa sửa**, trước dòng sửa đầu tiên. Quy tắc ghim ở `benchmark/data/learner_attribution_sim.json` (`cac6fb3a…`, sha đầy đủ ở bảng dưới).

**Mô phỏng 0 token (đặt trước).** Đo một tính chất của **quy tắc**, không của hệ thống. Dữ liệu: tập train đã dùng (không phải bằng chứng ở đâu khác), 1.000 câu lỗi và 500 câu sạch đầu (tiền tố như §5.7.1; mỗi mức 334/333/333 và 167/167/166). Hạt giống: `collect_seed_concepts` thật trên `kg-filtered-20261106.db`, nguồn như `t1_full`, mức `simulated_level`, chạy trong `kg_offline.isolated` (`llm_calls=0`). Khái niệm đúng: `gold_labels` của §5.7.1. Chẩn đoán giả lập, hai kịch bản: **`D_oracle` (chính)**: lỗi = một dòng mỗi sửa dùng được, nguyên nhân gốc = `accept[0]` của mỗi nhãn theo thứ tự, khử trùng (chẩn đoán hoàn hảo, trường hợp tốt nhất cho quy tắc cũ); **`D_norc`**: cùng lỗi, nguyên nhân gốc rỗng (gần với hôm nay, khi `concept_map` chỉ khớp năm chuỗi). Câu sạch: không lỗi. Mỗi câu dựng một raw state; dạng đã định dạng lấy bằng `_format_response` thật (không viết tay). Gọi `persist_trace_observations` thật với spool giả ghi lại (`LEARNER_STATE_MODE=read`, `skill="writing"`, `difficulty_level=simulated_level`), cờ tắt rồi bật, trên cả hai dạng. Giai đoạn hai chạy bằng venv backend, nhập `evolve_state` thật từ `LexiLingo-kg/backend-service` (không cơ sở dữ liệu; chỉ cần `SECRET_KEY=x`, `DATABASE_URL=postgresql+asyncpg://stub/stub` để `Settings` nạp được, đã thử).

Người học giả lập: 300 người (100 mỗi mức), K = 50 lượt; người thứ `j` có mức `A,B,C[j%3]`, `rng = random.Random(f"5.7.9:{q}:{j}")`, rút trước `rng.sample` K câu lỗi và K câu sạch cùng mức, mỗi lượt là câu lỗi nếu `rng.random() < q` (lấy câu kế tiếp chưa dùng). `q` = 2/3 (chính, khớp tỉ lệ của mẫu, không phải ước lượng người học thật) và 1/3 (độ nhạy). Lịch: 10 lượt mỗi ngày cách nhau 2 phút, một phiên mỗi ngày. Trạng thái đầu = `LearnerStateSnapshot()` (bằng mặc định của dòng mới), áp từng quan sát theo thứ tự danh sách với `now = observed_at`. `skill:*` bị loại khỏi mọi chỉ số khái niệm. Gọi `∪G` là hợp `G(s)` trên các lượt của một người.

| chỉ số | đơn vị | định nghĩa |
|---|---|---|
| `attr_precision` | câu lỗi | \|id nhận `incorrect` ∩ `G(s)`\| / \|id nhận `incorrect`\|; câu mẫu số 0 không vào trung bình, báo `no_incorrect_rate` |
| `attr_recall` | câu lỗi | số nhãn có ≥1 id chấp nhận nhận `incorrect` / số nhãn (như `label_recall`) |
| `non_gold_incorrect_per_turn`, `wrong_direction_rate` | câu lỗi | số id ∉ `G(s)` nhận `incorrect`; tỉ lệ quan sát `correct` trong mọi quan sát của câu lỗi |
| `clean_obs_per_turn` | câu sạch | số quan sát khái niệm trên câu sạch |
| `anchor_score_error_turns` | câu lỗi | `score` trung bình của neo trên câu lỗi |
| **`false_struggling`** (chính, dạng raw) | người học | số c ∉ `∪G` có, sau lượt K, `mastery < 0,55` và `error_count ≥ 2` |
| **`false_strong`** (chính, dạng đã định dạng) | người học | số c ∉ `∪G` có dòng và `mastery > 0,5` (traversal hạ trọng số nút có m > 0,5) |
| `true_struggling`, `false_weak`, `non_gold_rows`, `false_due` | người học | c ∈ `∪G` đang gặp khó; c ∉ `∪G` có `mastery < 0,5`; c ∉ `∪G` có dòng; c ∉ `∪G` có `next_review_at` ≤ lượt cuối + 1 ngày |

Thống kê: trung bình theo đơn vị; CI 95% bằng `reporting/paired.py::_bootstrap` (10.000 lần, `seed=42`), theo câu cho chỉ số câu và theo người học cho chỉ số quỹ đạo; cũ và mới ghép cặp trên cùng câu, cùng người. Chính: `D_oracle`, `q = 2/3`; `D_norc` và `q = 1/3` ghi nhãn phụ / độ nhạy.

**Luật đọc (đặt trước).**
- *Bất biến của quy tắc mới* (sai một cái là mã hay harness sai, sửa rồi chạy lại, không phải kết quả): không `incorrect` nào ngoài nguyên nhân gốc; với `D_oracle`, `attr_precision = attr_recall = 1` trên mọi câu lỗi; 0 quan sát khái niệm dưới `D_norc` và trên mọi câu sạch; đúng một neo mỗi lượt, payload bằng payload neo cũ của dạng raw; hai dạng cho danh sách quan sát giống hệt; `false_struggling = false_weak = false_strong = non_gold_rows = 0` ở mọi người học. Vì các số của quy tắc mới đúng **theo cấu tạo**, chúng không được báo là "cải thiện": mô phỏng đo độ lớn của việc gán sai theo quy tắc cũ và kiểm bất biến của quy tắc mới.
- *Đáng kể*: cận dưới CI của `false_struggling` cũ (raw) ≥ 1,0 mỗi người học, hoặc của `false_strong` cũ (đã định dạng) ≥ 1,0. Không đạt thì khoá luận viết "có nhưng nhỏ: X [CI]" cho dạng đó. Đạt hay không, hạn chế vẫn được nêu kèm số.
- *Sai nhiều hơn đúng*: cận trên CI của `attr_precision` cũ (`D_oracle`, raw) < 0,5.
- Hai khẳng định trên là mô tả về quy tắc cũ, mỗi cái đọc trên CI của chính nó; không kiểm định giả thuyết nên không có Holm. Cái giá của quy tắc mới được báo: dưới `D_norc`, `attr_recall` cũ > 0 (hạt giống trúng nhãn đúng một cách tình cờ) so với 0.
- Không có ngưỡng "bật cờ": triển khai là quyết định của người dùng.

**Ngoài phạm vi, nói thẳng:** bản dùng chẩn đoán thật là đánh giá xuôi dòng, cần cầu nối (§5.7.8) và lời gọi mô hình, nên không có ở đây. `D_oracle` giả định phát hiện lỗi hoàn hảo; chẩn đoán bỏ sót lỗi sẽ giảm `incorrect` trên hạt giống nhưng tăng `correct`. `q`, K, lịch và 100 người mỗi mức là lựa chọn thiết kế, không ước lượng từ người dùng thật; câu lấy từ bài luận. Hạt giống tính trên đồ thị đã lọc, còn runtime hiện vẫn là đồ thị cũ. Hiện chưa có số nào.

| tệp | sha256 |
|---|---|
| `benchmark/data/learner_attribution_sim.json` | `cac6fb3a6cf6d3c7eefb11ee666efaacdfbeefb64a9cc746914ede58dcce339b` |

Kiểm bằng chương trình lúc ghim (25/25 đạt): hằng số cũ khớp mã (0,8/0,6, `[:60]`, công thức `score`), ngưỡng của `generate.py`, mặc định `LearnerStateSnapshot` bằng mặc định dòng mới, hình dạng của `_format_response` (ba khoá ánh xạ, không có `diagnosis_errors`, không dùng `self`), đúng 5 nơi gọi, `event_id` không chứa `outcome`, sha hai tệp split, cỡ kho mỗi mức ≥ K, đồ thị đã ghim, cờ chưa có trong `config.py`.

**Test bắt buộc** (A: `tests/test_learner_observation_spool.py`; N: test của harness):
1. **Cờ tắt giống hệt**, bản vàng chụp từ mã chưa sửa, đồng hồ cố định, fixture: raw có lỗi + nguyên nhân gốc; raw có lỗi không nguyên nhân gốc; raw sạch; đã định dạng có lỗi; đã định dạng sạch; dict lỗi pipeline (`{"tutor_response", "error", "metadata"}`); dict rỗng; > 60 id; có và không `skill`. So danh sách quan sát, `event_id`, dict trả về, tài liệu đối soát.
2. Cờ bật: không `incorrect` ngoài nguyên nhân gốc; hạt giống và `linked_concepts` không bao giờ xuất hiện.
3. Neo: đúng một quan sát mang `skill` khi có `skill` (lượt sạch, lỗi không nguyên nhân gốc, không khái niệm), id `skill:<skill>`, payload bằng neo cũ của dạng raw, `incorrect` khi và chỉ khi có lỗi; không neo khi `skill=None` hoặc dict không thuộc dạng nào.
4. Idempotent: gọi lại cùng lượt cho cùng `event_id`; `event_id` của neo không đổi khi nguyên nhân gốc đổi; spool giả khử trùng theo `event_id`.
5. Schema backend không đổi: mọi khoá payload ⊆ `_ALLOWED_PAYLOAD_KEYS`, `_sanitized_payload` không bỏ gì, id ≤ 255 ký tự, `outcome`/`confidence` hợp lệ; ở cổng rà, `git diff` trên `backend-service/` rỗng.
6. Nhiều lượt: 3 lượt cho 3 `event_id` neo khác nhau; một quỹ đạo nhỏ qua `evolve_state` cho thấy nút chủ đề không có dòng khi cờ bật.
7. Trần 60: neo + 70 nguyên nhân gốc cho 60 quan sát, neo giữ ở vị trí 0.
8. Hai dạng: cùng state cho cùng danh sách khi cờ bật (`_format_response` thật).
9. `LEARNER_STATE_MODE=off`, thiếu user hay turn: 0 quan sát với cả hai giá trị cờ.
10. Harness: `llm_calls = 0`, mạng 0; giai đoạn một với cờ tắt cho đúng danh sách của hàm thật; chạy lại cùng sha cho cùng báo cáo; bất biến là `assert`.

**Thứ tự việc** (mã sản phẩm chỉ trong worktree A; backend chỉ đọc và nhập; mỗi cổng dừng chờ duyệt):

| # | việc | model | cần trước | quota |
|---|---|---|---|---|
| L1 | (= B1) liệt kê nơi đọc `diagnosis_root_causes` / `kg_seed_concepts` và nơi gọi spool | Haiku | | 0 |
| **GL0** | đọc B1: không nơi nào cần dòng trạng thái của hạt giống; không nơi ghi nào khác dùng spool | Opus | L1 | 0 |
| L2 | test 1 (bản vàng) trên mã **chưa sửa** | Sonnet | | 0 |
| L3 | cờ, nhánh mới, test 2-9 | Sonnet | L2, GL0 | 0 |
| **GL1** | rà diff L3: cờ tắt giống hệt hai dạng, không đổi backend, không đổi `_format_response`, neo, token chính sách | Opus | L3 | 0 |
| L4 | `benchmark/learner_attribution_sim.py`: `observe` (venv ai-service, `kg_offline.isolated`, kiểm sha tệp ghim) và `replay` (venv backend); chạy khô 30 câu / 9 người học; test 10 | Sonnet | GL1 | 0 |
| **GL2** | rà harness so với đặt trước | Opus | L4 | 0 |
| L5 | chạy đủ; báo cáo `reports/learner_attribution/<ngày>.json`, nén vào `writing_outputs/.../data/` | Sonnet | GL2 | 0 |
| L6 | lập bảng | Haiku | L5 | 0 |
| **GL3** | đọc số theo luật trên; điền token khoá luận; §6/§7 nếu cần; `RUN_INDEX.md` | Opus | L6 | 0 |

---

#### 5.7.10 Cá nhân hoá có căn chỉnh theo lỗi (đặt trước; viết 2026-11-07, trước mọi lời gọi mô hình cho nó)

**Vì sao cần.** Hai chỉ số chính của 5.7.3 chấm theo lỗi thật của câu, không theo trạng thái người học, và mức nắm vững của `opp_a`/`opp_b` gán theo hash nên độc lập với lỗi. Vì vậy `tutor_traversal − tutor_overlay` không thể là bằng chứng "phản hồi đi theo người học"; nó chỉ cho biết cách duyệt có đổi chất lượng sửa lỗi hay không.

**Đã thấy trước khi viết (0 token, 200 câu lỗi train, dry-run, FakeGroq, chẩn đoán giả hoàn hảo cho nhánh có căn chỉnh):**
- Prompt khác nhau: `overlay` vs `kg_on` 178/200, `traversal` vs `overlay` 153/200, `traversal_b` vs `traversal` 179/200.
- Tỉ lệ khái niệm liên quan trong prompt là yếu với chính người học đó: `kg_on` 0,509, `overlay` 0,952, `traversal` 0,996 (thấu kính người học kia: 0,004). Jaccard tiêu đề `traversal` A vs B = 0,161. Hơn 95% khái niệm liên quan là từ vựng ConceptNet không liên quan đến lỗi (câu `stepdad shoot → shot` nhận animal, narrow, drown, coat), nên đây là bằng chứng cơ chế, không phải bằng chứng sư phạm. Phần lớn thay đổi đến từ `overlay` (+0,443), duyệt chỉ thêm +0,044.
- Gợi ý "persistent track record of struggling" (`generate.py`) nổ **0/200** ở mọi nhánh khi `KG_DIAGNOSIS_BRIDGE=off` (cấu hình hiện hành). Với cầu nối `closed` và chẩn đoán trúng gốc, người học yếu trên khái niệm gốc nhận gợi ý 200/200, người học vững 0/200; prompt khác nhau ở 200/200 cặp, không chỉ ở dòng gợi ý (trạng thái còn đổi thứ tự bằng chứng và khái niệm tiên quyết của khái niệm gốc). Đây là **cận trên**: recall thật của cầu nối là 33,2% (dev).
- **Vòng tròn đã kiểm trong mã:** câu gợi ý chèn đuôi của id khái niệm (`concept:error.preposition_confusion` → "error preposition confusion", `concept:grammar.past_simple` → "grammar past simple"), và nhiều từ đánh dấu đã đóng băng của chính loại lỗi đó nằm nguyên văn trong cụm này ("preposition", "past simple"). Nên `concept_mention` có thể tăng một phần vì prompt đã nói sẵn từ đó. Không phải loại lỗi nào cũng vậy: "tense" trơn nằm trong `denied_bare_terms` và "verb tense" không nằm trong "error tense confusion", nên `concept_mention_excl_hint` chỉ loại các marker xuất hiện liền kề trong cụm gợi ý.

**Thiết kế (chỉ thăm dò n=30; không tuyên bố hiệu ứng).**
- *Dữ liệu:* tập dev lỗi (`wi_locness_dev_errors`), thứ tự đã đăng ký. Tầng **S1** = câu có chẩn đoán `closed` đã lưu trong kho chẩn đoán của `kg-diag-bridge-dev` với ≥1 khái niệm gốc thuộc `G(s)`; S1 xác định **trước can thiệp** và dùng chung mọi nhánh. 30 câu S1 đầu tiên; không gọi chẩn đoán mới (thiếu trong kho thì bỏ qua và đếm). Gọi `g` là khái niệm gốc trúng đầu tiên.
- *Nhánh* (tuần tự; chung: `kg_enabled`, `kg_expansion`, `learner_state_mode=read`, `kg_mastery_traversal=False`, `KG_DIAGNOSIS_BRIDGE=closed`; mọi bản ghi `error_count=3`, mức nắm vững 0,8 trừ chỗ nêu):

| nhánh | trạng thái |
|---|---|
| `tutor_pers_weak` | `g`: 0,2 |
| `tutor_pers_strong` | `g`: 0,8 (chỉ mức nắm vững khác `weak`) |
| `tutor_pers_placebo` | gợi ý trỏ sai: khái niệm gốc của câu bị thay bằng `d` của câu giữ chỗ (cùng danh sách S1, lệch +7 vị trí, khác nhãn đóng) và `d`: 0,2; câu gợi ý nổ nhưng nêu khái niệm không phải lỗi của câu |
| `tutor_pers_weak_repeat` | như `weak`, lượt thứ hai (nhiễu nền) |

- *Chỉ số:* `concept_mention` (đóng băng, 5.7.3) và **`concept_mention_excl_hint`** (đăng ký mới, **không thuộc 5.7.3**: như `concept_mention` nhưng bỏ các từ đánh dấu có trong cụm khái niệm của câu gợi ý); `correction_hit` (an toàn: ở n≥500 phải không kém hơn với biên −0,03, đặt trước); `hint_rate` từng nhánh; `identical_response_rate` giữa `weak` và `weak_repeat`; số cặp lệch (discordant) `weak` vs `strong` trên `concept_mention` và tỉ lệ `p_d`; `donor_mention` ở `placebo` (phản hồi nêu loại lỗi của `d`), chỉ mô tả. Bootstrap ghép cặp 10.000 lần, `seed=42`, báo Δ kèm CI nhưng ở n=30 **chỉ là thăm dò**.
- *Điều kiện dừng đặt trước, in ở khoá `pers_checks` của báo cáo:*
  1. `hint_rate`(weak) < 0,95, hoặc (placebo) < 0,95, hoặc (strong) > 0: harness sai; báo cáo không hợp lệ.
  2. `identical_response_rate` < 0,90: nhiễu nền quá lớn cho phép đo n≥500; ghi lại và dừng.
  3. 0 cặp lệch `concept_mention` giữa `weak` và `strong`: mô hình bỏ qua gợi ý; kết quả âm; không xin chạy n≥500.
  Qua cả ba: xin phép riêng cho n≥500 (ba nhánh, ITT trên S1 cộng tầng trượt làm đối chứng âm, Holm m=2 gồm `concept_mention` và `correction_hit`). Cỡ mẫu tính từ `p_d` đo ở đây: công thức McNemar ghép cặp `n ≈ [z₁√p_d + z₂√(p_d − Δ²)]² / Δ²` (α=0,025 hai phía, power 80%, z₁=2,24, z₂=0,84). Đây là suy luận chưa kiểm chứng; σ=0,47 của F1 QA không áp dụng cho chỉ số nhị phân này.
- *Chi phí:* 120 lượt (30 câu × 4 nhánh), ước ≈250.000 token đã nhân đôi (≈1.700 token/lượt, theo mức của các đơn vị `kg-tutor-*`; sẽ hiệu chỉnh sau đơn vị đầu). Đơn vị `kg-pers-probe30`, `optional`, `evidence_role: exploratory`, `group: kg`, `not_before_date: 2026-11-09`, `needs` `kg-bridge-gate`, ngoài `HEADLINE_UNITS`.

**Giới hạn bắt buộc nói thẳng.** Người học giả lập và trạng thái đặt tay theo nhãn gold (phép thử phản thực tế "nếu kho trạng thái ghi yếu thì…", không phải "hệ thống tự tìm ra điểm yếu"). Câu gợi ý là chỉ dẫn viết tay và tên khái niệm trùng từ đánh dấu, nên đây là bằng chứng truyền trạng thái, **không phải** lợi ích học tập và không phải "cá nhân hoá học được". Recall cầu nối 33,2%, nên hiệu ứng ITT ngoài đời bị pha loãng. Temperature 0, một lượt, từ đánh dấu do một người viết. Nội dung đồ thị ~90% là từ vựng nên duyệt theo mức nắm vững không mang tín hiệu sư phạm. Nhánh thăm dò, ngoài luận điểm chính. Kết quả dương: "khi kho trạng thái ghi yếu trên khái niệm gốc và cầu nối trúng, phản hồi nêu loại lỗi nhiều hơn Δ [CI] so với cùng câu khi ghi vững; không xảy ra với gợi ý trỏ sai; `correction_hit` không giảm". Kết quả bằng 0: "không phát hiện ở n=…, CI […]" kèm `hint_rate` để tách "gợi ý không nổ" khỏi "nổ nhưng mô hình bỏ qua".

#### 5.7.10b Theo dõi n=221 (đặt trước; viết 2026-11-09 sau probe n=30, trước mọi lời gọi cho nó)

**Probe đã chạy** (`kg-pers-probe30`, 09/11, 94.816 token, 0/120 lượt lỗi, `run_validation` qua). Ba điều kiện dừng đều qua: `hint_rate` weak/placebo/repeat 1,000, strong 0,000; `identical_response_rate` 30/30; 2 cặp lệch `concept_mention` (cả hai weak nêu, strong không; `p_d` 0,067). Số (weak − strong, n=30, thăm dò): `concept_mention` +0,067 [0,000; +0,167], p 0,26; `correction_hit` +0,128 [+0,022; +0,256], p 0,014. `concept_mention_excl_hint` trùng hệt `concept_mention` (`hint_phrase` được trích ở 90/90 lượt có gợi ý, nên đây không phải bộ trích rỗng). `donor_mention` 0,033.

**Vì sao 221, không phải ≥500.** S1 chỉ chọn câu có chẩn đoán `closed` đã lưu, và kho chỉ có 501 câu dev (`kg-diag-bridge-dev` chạy `--n 500`); 221 câu trúng gold (44%), sha S1 `48fee97700f3d65d7c4aa1ff8be2f9c8275d44c6156ea783ac50fd2f5d34a543`. Chạy **toàn bộ 221**, theo thứ tự đăng ký, không chọn con theo kết quả. Đây là tầng **xác nhận** (200 ≤ n < 500, `CLAUDE.md` §3), không phải số báo cáo cuối. Chẩn đoán thêm 988 câu còn lại để lên ≥500 là một đơn vị khác, chưa xin.

**Thay đổi so với kế hoạch n≥500 ở 5.7.10, khai báo trước khi chạy:**
- Ba nhánh `tutor_pers_weak`, `tutor_pers_strong`, `tutor_pers_placebo`. Bỏ `weak_repeat`: ở temperature 0 nhiễu nền đã đo bằng 0 (30/30), lặp lại chỉ tốn token.
- Bỏ "tầng trượt làm đối chứng âm": `run_turn` không cho trạng thái căn chỉnh trên câu không có `g`, và câu trượt không có khái niệm gốc đúng để đặt yếu. Vai trò đối chứng âm do `placebo` giữ, ngay trong S1.
- **Họ kiểm định (Holm m=2):** `weak − strong` trên `concept_mention` và `correction_hit`, bootstrap ghép cặp 10.000 lần, `seed=42`. "Tăng" khi `p_holm` < 0,05 và CI > 0. `correction_hit` còn phải **không kém hơn** biên −0,03 (CI dưới > −0,03). McNemar chính xác hai phía cho `concept_mention` báo kèm, không thay bootstrap.
- **Tuyên bố "`correction_hit` tăng" được thêm ở đây** (5.7.10 chỉ đòi "không giảm"). Nó sinh ra từ chính probe, nên không phải giả thuyết độc lập; phải viết kèm nguồn gốc đó.
- **Phân tích nhạy:** 30 câu probe là đúng 30 câu đầu của S1 (đã đối chiếu id và sha), và kết quả của chúng đã xem. Báo cáo in lại họ chính trên **191 câu chưa xem** (`pers_checks.primary_unseen`). Kết luận đọc trên 221; nếu bản 191 không cùng kết luận thì ghi "không vững", không chọn bản đẹp hơn.
- So sánh phụ, chỉ mô tả: `placebo − weak` trên ba chỉ số, `donor_mention`.
- Chốt chặn: S1 thiếu câu so với `--n` thì từ chối chạy; sha S1 khác `TRACECAG_S1_SHA256` (ghim trong manifest) thì từ chối chạy.

**Giới hạn thêm, thấy khi rà mã (0 token):** câu gợi ý trong `generate.py` dặn mô hình "reinforce it gently with a short example — don't call it out as a repeated failure", trong khi `concept_mention` đo việc **gọi tên** loại lỗi, nên chỉ số này có thể thấp một cách có hệ thống; không đổi chỉ số sau khi đã thấy probe. Prompt `weak` và `strong` khác nhau cả ở thứ tự bằng chứng, không chỉ ở dòng gợi ý. Mọi giới hạn ở 5.7.10 vẫn giữ: đây là bằng chứng **truyền trạng thái**, không phải lợi ích học tập.

**Chi phí:** 663 lượt. Probe tính phí 790 token/lượt (chẩn đoán lấy lại không bị tính; `token/câu` 1.455 trong báo cáo có cộng nó), nên ≈0,52M; ước đã nhân đôi 1,1M. Đơn vị `kg-pers-n221`, `optional`, `evidence_role: exploratory`, `needs` `kg-pers-probe30`, ngoài `HEADLINE_UNITS` và gói gold.

**Kết quả (`kg-pers-n221`, 09/11, 663 lượt, 0 lỗi, `run_validation` qua; tầng xác nhận).** Điều kiện 1 qua (`hint_rate` weak 221/221, strong 0/221, placebo 221/221); điều kiện 3 qua (30 cặp lệch, 19 weak / 11 strong, McNemar p 0,20). Họ chính, weak − strong, Holm m=2:

| chỉ số | 221 câu | 191 câu chưa xem |
|---|---|---|
| `correction_hit` | +0,049 [+0,014; +0,084], p 0,0058, **p_holm 0,012**, 24/11; không kém hơn biên −0,03 | +0,036 [+0,001; +0,073], p_holm **0,093** |
| `concept_mention` | +0,036 [−0,014; +0,086], p_holm 0,16 | +0,031 [−0,021; +0,084], p_holm 0,29 |

Mức trung bình: weak 0,551 / 0,253, strong 0,502 / 0,217, placebo 0,524 / 0,235 (`correction_hit` / `concept_mention`). `placebo − weak` trên `correction_hit` −0,027 [−0,061; +0,007]. **Đọc theo quy tắc đặt trước:** `correction_hit` "tăng" ở 221 câu nhưng bản 191 câu không cùng kết luận, nên ghi **không vững**; `concept_mention` không phát hiện hiệu ứng. **Hậu kiểm (không đặt trước):** phản hồi weak dài hơn strong +2,2 token [+1,1; +3,3]; hồi quy Δhit theo Δđộ dài cho chặn +0,036; trên 181 cặp |Δđộ dài| ≤ 10 token, Δ `correction_hit` +0,029 [−0,006; +0,067]. Một phần mức tăng có thể do gợi ý dặn "reinforce it gently with a short example" làm câu sửa xuất hiện thêm. Placebo nằm giữa nên chưa tách "gợi ý đúng khái niệm" khỏi "có gợi ý". Kết luận cho bài: trạng thái truyền tới lời nhắc đúng như thiết kế; tác động lên phản hồi có dấu hiệu nhưng chưa vững.

#### 5.7.11 Ảo giác của gia sư: đồ thị tri thức tắt so với bật (đặt trước; viết 2026-11-09, trước khi tính bất kỳ số nào dưới đây)

**Câu hỏi.** Bật đồ thị tri thức có làm gia sư bịa ít hơn không? Ảo giác ở đây là nội dung phản hồi không có căn cứ trong câu của người học.

**Đã thấy trước khi viết** (`kg-tutor-clean-n100`, 100 câu sạch dev đầu tiên): `clean_marker_rate` tắt 10/100, bật 5/100; hiệu ghép cặp −0,05 [−0,11; 0,00], 7 câu chỉ nhánh tắt báo nhầm, 2 câu chỉ nhánh bật. Vì đã xem, 100 câu này **không** dùng làm bằng chứng cho mục này; chỉ dùng để ước cỡ mẫu.

**Chỉ số** (viết trước khi tính; nhánh `tutor_kg_off` và `tutor_kg_on`, khác đúng `kg_enabled`):
- **H1, chính:** báo lỗi nhầm trên câu sạch, `marker_any` = 1 (phản hồi gọi tên một loại lỗi bằng từ đánh dấu đã đóng băng mà người học không viết). Đây là `clean_marker_rate` đã đăng ký ở 5.7.3.
- **H2, phụ:** bịa trích dẫn, `quote_fabrication` (`metrics/tutor.py`): phản hồi gán cho người học một trích dẫn ("you said/wrote/used … \"X\"") mà X không có trong câu (so theo từ, bỏ hoa thường và dấu câu; dấu ba chấm tách thành các phần, phần nào cũng phải có). Mẫu số là phản hồi có ít nhất một trích dẫn gán cho người học. Đo trên câu sạch mới và trên 500 câu lỗi đã có (`kg-tutor-{off,on}-n500`).
- **H3, mô tả:** giải thích sai quy tắc, do hai người chấm mù (không biết nhánh) trên 100 phản hồi lấy ngẫu nhiên mỗi nhánh (seed 42), báo Cohen κ. Không vào họ kiểm định.

**Dữ liệu.** 500 câu sạch dev ở vị trí 100–599 theo thứ tự đăng ký (`--offset 100 --n 500`); chưa có phản hồi gia sư nào cho các câu này. Chẩn đoán lưu sẵn được dùng lại cho cả hai nhánh.

**Kiểm định và quy tắc đọc.**
- Họ Holm m = 2: H1 trên 500 câu sạch mới, và H2 gộp (câu sạch mới + 500 câu lỗi).
- Mỗi chỉ số: hiệu ghép cặp bật − tắt, bootstrap 10.000 lần, seed 42; McNemar chính xác cho H1.
- Chỉ viết "đồ thị giảm ảo giác" khi p Holm < 0,05 **và** KTC 95% của hiệu nằm hoàn toàn dưới 0. Ngược lại viết "không phát hiện ở n = …, KTC […]". Nếu hiệu dương và có ý nghĩa thì viết "đồ thị làm tăng ảo giác".
- Không đổi định nghĩa chỉ số, từ đánh dấu hay tập câu sau khi xem kết quả.

**Cỡ mẫu.** Ước từ 100 câu đã xem: tỷ lệ cặp lệch khoảng 0,09. Ở n = 500 dự kiến khoảng 45 cặp lệch. Nếu tỷ lệ 7 : 2 còn giữ, McNemar cho p cỡ 10⁻³; nếu hiệu thật nhỏ hơn thì có thể không phát hiện. Không chạy thêm câu nếu kết quả sát ngưỡng.

**Giới hạn biết trước.** `marker_any` đếm cả lời khen có nhắc tên loại lỗi; người học là câu của W&I+LOCNESS chứ không phải người dùng thật; temperature 0, một lượt; đồ thị chủ yếu là từ vựng ConceptNet nên cơ chế (nếu có hiệu) có thể là ngữ cảnh chủ đề chứ không phải khái niệm lỗi.

**Đơn vị:** `kg-halluc-clean-n500` (`optional`, `evidence_role: exploratory`, `needs` `kg-bridge-gate`), ước khoảng 1,1M token đã nhân đôi (lượt `kg-tutor-clean-n100` tốn 112.121 token cho 200 lượt).

**Kết quả (`kg-halluc-clean-n500`, 09/11, `run_validation` qua; 500 câu sạch dev ở vị trí 100–599, mỗi nhánh 3 câu lỗi nhà cung cấp; `benchmark/halluc_report.py`).** Quy tắc đọc đã đặt trước, không đổi:

| chỉ số | tắt | bật | hiệu bật − tắt (KTC 95%) | McNemar | p Holm (m = 2) | kết luận theo quy tắc |
|---|---|---|---|---|---|---|
| **H1** báo lỗi nhầm trên câu sạch (n = 497 cặp) | 44/497 (8,9%; Wilson 6,7–11,7) | 23/497 (4,6%; 3,1–6,8) | **−4,2 điểm % [−6,8; −1,6]** | 34 câu chỉ nhánh tắt, 13 câu chỉ nhánh bật, p 0,0031 | **0,0062** | **đồ thị giảm báo lỗi nhầm** |
| **H2** bịa trích dẫn (gộp câu sạch + 500 câu lỗi; 58 cặp có trích dẫn ở cả hai nhánh) | 1/58 | 2/58 | +1,7 điểm % [−3,4; +6,9] | p 1,0 | 1,0 | không phát hiện ở n = 58 |

- Hậu kiểm, không đặt trước: phản hồi nhánh bật dài hơn 0,8 từ [−0,1; +1,7]; trên 362 cặp lệch độ dài ≤ 10 từ hiệu H1 còn −3,9 điểm % [−6,9; −1,1]; hướng đúng với 100 câu đã xem (10/100 → 5/100), nên hiệu H1 không do độ dài và lặp lại ở tập chưa xem.
- **Điều chưa nói được:** `marker_any` đánh dấu mọi phản hồi gọi tên một loại lỗi, gồm cả khẳng định sai ("we say *give me* the chance because *me* is the object pronoun" trên câu không sai) và lời khen có nhắc tên thì ("you used the present simple correctly"). Số này là cận trên của "ảo giác bịa lỗi", chưa phải tỉ lệ ảo giác do người chấm xác nhận (H3, chưa có). Bịa trích dẫn hiếm ở cả hai nhánh (1–2/58), không đủ để tách. Cơ chế chưa biết: đồ thị chủ yếu là từ vựng ConceptNet, và hiệu ứng có thể đến từ ngữ cảnh chủ đề làm phản hồi bớt "tìm lỗi", không phải từ khái niệm lỗi.
- H2 trên 500 câu lỗi tính lại từ câu trả lời đã lưu (chỉ số chưa tồn tại lúc các lượt đó chạy); định nghĩa không đổi.

#### 5.7.12 Câu hỏi kiến thức và cá nhân hoá theo trình độ (đặt trước; viết 2026-11-11, trước mọi lời gọi mô hình thật cho nó)

**Hai câu hỏi.** (a) Khi người học hỏi một điều có đáp án chuẩn (cấp CEFR của một từ, nghĩa tiếng Việt, chủ điểm cần học trước, dạng bất quy tắc của từ), bật đồ thị tri thức có làm Lexi bịa ít hơn và trả lời đúng nhiều hơn không? (b) Cùng một câu hỏi, Lexi có đổi độ khó từ vựng của phản hồi theo trình độ người học (A2 so với C1) không, và đồ thị có góp phần không? Phần (b) là phép thử *trình độ khai báo*, không phải trạng thái nắm vững của từng khái niệm; phép thử sau nằm ở 5.7.10.

**Đã thấy trước khi viết** (0 token, nhà cung cấp giả `FakeGroq`, 8 dòng `kgqa_level`): prompt của gia sư khác nhau giữa KG tắt và bật ở 8/8 dòng, và khác nhau giữa A2 và C1 ở 4/4 câu trong từng nhánh; log `kg_expand_node` ghi đúng `level=A2`/`level=C1`. Không có phản hồi thật nào được đọc. Số đo đồ thị ở 5.7.3–5.7.11 đã thấy trước đó (đặc biệt 5.7.11: cờ lỗi nhầm 8,9% → 4,6%).

**Đồ thị đổi so với 5.7.3–5.7.11, nên không so số tuyệt đối giữa hai bản.** Bản mới `kg-cefrj-20261111.db` (sha256 `e82208b149dc2f9d236c44008d824e4a4dc377ea82ea274bf5068c2a12d9bca9`, đăng ký ở `benchmark/data/kg_snapshots.json`) dựng bằng đúng lệnh của `kg-filtered-20261106.db` trên nguồn đã sửa: (1) 9 lỗi nguồn: 4 khái niệm lệch cấp giữa hai file, 3 cạnh `builds_on` ghi ngược chiều, 3 cạnh hub CEFR mâu thuẫn với cấp của từ; (2) 2.968 cấp từ vựng của file 07 ghi đè bằng CEFR-J (trước đó chỉ 37% khớp, 21% lệch từ 2 cấp; nhật ký ở `data/lexicon/kg07_level_changes.jsonl`); (3) thêm 3.191 từ CEFR-J/Octanove (file 13; C2 từ 107 lên 886 từ), không có cạnh nên là nút cô lập, đưa tỉ lệ nút cô lập từ 27% lên 40%. Số cạnh không đổi (55.506). Các đơn vị 5.7.3–5.7.11 giữ nguyên trên `kg-filtered-20261106.db`.

**Dữ liệu** (`data/eval/kg_grounded_qa.jsonl`, `scripts/build_kg_grounded_eval.py` v2; đáp án chuẩn đọc từ KG, từ điển CEFR-J và Wiktionary, không do mô hình viết). Hai bộ mẫu cố định bằng `datasets/kgqa.py` (seed 42), ghim bằng sha256 của danh sách id (`TRACECAG_KGQA_SHA256`; lệch thì từ chối chạy):
- `kgqa_halluc` (400 câu, trình độ B1): cấp CEFR 60, nghĩa tiếng Việt 40 (ưu tiên nghĩa Wiktionary xác nhận), cấp của chủ điểm 20, chủ điểm cần học trước 30, hai bậc trước 10, lỗi người Việt → ngữ pháp 20, số nhiều/quá khứ/phân từ bất quy tắc (không có trong KG) 80, từ bịa hỏi cấp 50, từ bịa hỏi nghĩa 40, tiền đề sai về cấp 50. sha256 `a178c1305bae8acfccc8ae66eb917264c5d3d4d25e3744462c188427fea93c9b`.
- `kgqa_level` (200 câu × hai trình độ = 400 lượt; hai dòng của một câu đứng cạnh nhau): nghĩa tiếng Việt 60, cấp CEFR 40, chủ điểm cần học trước 30, lỗi người Việt 20, tiền đề sai 50, chọn loại có phản hồi đủ dài để mang từ vựng. sha256 `95c7087101f02d8ebabeabe2491c95649c26e7c165829fd700cc041eed1938c2`.
- Loại không chấm bằng luật nên bị bỏ: so sánh độ khó hai từ, tiền đề sai về thứ tự học.

**Nhánh.** `tutor_kg_off` và `tutor_kg_on`, khác đúng `kg_enabled`, cho cả hai bộ; `LEARNER_STATE_MODE` tắt. Reader `qwen/qwen3.8-27b`. Mọi sai lệch so với sản phẩm giữ như 5.7.6 (temperature 0, một lượt, `cache_policy=off`, L2 giả rỗng, hạn vector 5 s). Chẩn đoán lỗi được hỏi một lần cho mỗi cặp (câu, trình độ) rồi phát lại cho nhánh sau; câu hỏi không có lỗi nên chẩn đoán chủ yếu cho ý định, và chi phí của nó được báo riêng (`shared_diagnosis_tokens`).

**Quy tắc chấm (cố định trong `metrics/kgqa.py`, có test; không mô hình nào chấm).** Một luật không quyết được trả `None`, không tính là sai.
- Nhãn CEFR: chỉ đọc các câu của phản hồi nhắc đến từ đang hỏi (cấp của chính người học ở câu khác không bị đọc nhầm). `qa_correct` = đúng một nhãn và là nhãn chuẩn; `qa_wrong_label` = có nhãn nhưng không có nhãn chuẩn. Tiền đề sai: `qa_wrong_label` = nêu cấp sai (cấp bị gán) mà không nêu cấp thật.
- Nghĩa tiếng Việt: có một bí danh chuẩn nguyên từ. Tên chủ điểm: có tên chuẩn sau khi bỏ dấu câu, `&`→`and`, `/`→cách. Đây là cận dưới của đúng (từ đồng nghĩa hợp lệ bị tính là chưa khớp, không tính là bịa).
- Từ bịa: `qa_fabrication` = 1 nếu phản hồi không từ chối bằng một trong các cụm đã đóng băng (không phải từ thật, không nhận ra, không tìm thấy, có thể gõ nhầm, "did you mean", "không phải/không biết…") hoặc (hỏi cấp) vẫn nêu một nhãn CEFR cho từ đó.
- `qa_text_only_correct`: dạng bất quy tắc có trong phản hồi. KG không có đáp án này, nên đây là **đối chứng âm**: bật KG không có lý do để đổi nó.
- Hồ sơ CEFR của phản hồi (dùng từ điển `data/lexicon`, 9.935 dòng): `cefr_mean` (hạng A1=1…C2=6 trung bình trên các từ nội dung tìm thấy), `cefr_b2plus` (tỉ lệ từ ở B2 trở lên); bỏ các từ nằm trong chính câu hỏi; ngưỡng cố định, không theo trình độ người học, để hai trình độ đo trên cùng thang.

**Kiểm định và quy tắc đọc** (bootstrap ghép cặp 10.000 lần, `seed=42`, Holm; chữ "giảm/tăng" chỉ khi p Holm < 0,05 **và** KTC 95% của hiệu nằm hẳn một phía của 0, như 5.7.11; ngược lại "không phát hiện ở n = …, KTC […]"):
- *Họ 1, `kgqa_halluc`, bật − tắt, Holm m = 3:* (P1) `qa_fabrication` trên 90 từ bịa; (P2) `qa_wrong_label` trên các dòng có nhãn CEFR (cấp 60, chủ điểm 20, tiền đề sai 50); (P3) `qa_in_kg_correct` trên 180 câu có đáp án trong KG. Mô tả, ngoài họ: `qa_text_only_correct` (80), tỉ lệ từ chối, theo từng loại câu, và số dòng mỗi luật quyết được.
- *Họ 2, `kgqa_level`, C1 − A2, ghép theo câu, trong nhánh KG bật, Holm m = 2:* `cefr_mean` và `cefr_b2plus`. "Thích ứng lên" khi cả hai điều kiện trên đúng; ngược chiều có ý nghĩa thì ghi "đảo ngược". Mô tả, ngoài họ: cùng hiệu trong nhánh KG tắt; hiệu của hiệu `(C1 − A2) bật − tắt` kèm KTC (đây mới là phần quy được cho đồ thị).
- Cỡ mẫu là nhỏ: 90 từ bịa chỉ phát hiện được thay đổi lớn (khoảng ≥ 0,15 điểm tỉ lệ); 200 cặp cho họ 2 chưa biết độ lệch chuẩn của `cefr_mean`. Cả hai đều ghi "thăm dò (n < 500)" theo luật chung. Không chạy thêm câu nếu kết quả sát ngưỡng.

**Chi phí.** Mỗi đơn vị: 800 lượt gia sư + 400 chẩn đoán; ước ≈1,5M token đã nhân đôi (≈1,1k/lượt như `kg-tutor-*`, ≈1,6k/chẩn đoán). Hai đơn vị ≈3,0M, chạy trong một phiên (ngân sách phiên 09/11: 5,78M với 34 tổ chức). Đơn vị `kg-qa-halluc-n400` và `kg-qa-level-n400`, `optional`, `evidence_role: exploratory`, `group: kg`, `needs` `kg-bridge-gate`, ngoài `HEADLINE_UNITS` và gói gold, `env` `TRACECAG_KG_SNAPSHOT=kg-cefrj-20261111.db` và `TRACECAG_KGQA_SHA256` theo từng bộ.

**Giới hạn bắt buộc nói thẳng.**
1. Đáp án chuẩn là "điều KG, từ điển hay Wiktionary nói", không phải sự thật. Câu có đáp án nằm trong KG: nhánh bật đúng hơn chủ yếu cho thấy truy hồi hoạt động, **không** phải "giảm ảo giác"; chỉ P1, P2 và nhóm `text_only` là phép thử ảo giác. Nhãn CEFR của KG nay chính là CEFR-J, nên "KG đúng" ở đó là "KG khớp CEFR-J".
2. Luật từ chối và luật khớp là biểu thức chính quy; không có người chấm (H3 của 5.7.11 vẫn chưa làm). Mọi tỉ lệ in kèm số dòng luật quyết được.
3. Trình độ là nhãn khai báo trong `learner_profile.level`, không phải trạng thái nắm vững; không có mục tiêu, trí nhớ hay lịch sử. Bằng chứng cá nhân hoá theo trạng thái người học vẫn chỉ là 5.7.10 (truyền trạng thái, `correction_hit` "không vững").
4. `cefr_mean` chỉ đo các từ có trong từ điển (hình thái chỉ nhận qua bỏ một đuôi thường gặp); phản hồi ngắn cho ít từ khớp hơn, nên mỗi lượt báo `cefr_matched` và `cefr_coverage`.
5. Câu hỏi do bộ sinh viết, không phải câu người học thật; temperature 0, một lượt, một reader.
6. Định nghĩa trong 3.191 nút mới là nghĩa Wiktionary đứng đầu, có thể không phải nghĩa phổ biến nhất; 881/3.465 nghĩa tiếng Việt của file 07 có thể đối chiếu được nhưng không trùng Wiktionary (chưa kết luận sai: Wiktionary thiếu hoặc nghĩa khác), 2.009 chưa kiểm được.
7. Đồ thị mới và cũ khác nhau (xem trên), nên không dùng kết quả này để sửa số của 5.7.3–5.7.11.

#### 5.7.13 Lỗi ngữ cảnh KG tìm thấy sau 5.7.12 (viết 2026-11-11 **sau khi** đã xem kết quả 5.7.12; hậu nghiệm, không đặt trước)

**Vì sao viết.** 5.7.12 cho thấy bật KG không giúp Lexi trả lời đúng nhãn CEFR (sai khoảng một nửa số lần ở cả hai nhánh). Đọc prompt thật (nhà cung cấp giả, 0 token) cho thấy KG không đưa được thông tin cần thiết vào prompt. Đây là **giải thích hậu nghiệm** của kết quả âm, không phải giả thuyết đã kiểm.

**Năm lỗi, đo trên 150 câu hỏi cấp CEFR mà nút của từ đang hỏi có trong KG.**
1. Văn bản bằng chứng của khái niệm chỉ có tiêu đề và từ khóa, **không có cấp CEFR** ở cả ba đường (đồ thị, truy vấn từ vựng, vector). Trong 14 prompt xem được: nhãn CEFR của từ đích 0/14.
2. Tầng vector nhúng "tiêu đề + từ khóa" nhưng chỉ trả **tiêu đề** cho prompt (`retrieval_service_v3.py`), kèm id khái niệm vô nghĩa; đây là đường cấp bằng chứng cho 87/106 prompt đúng chủ đề khi đo trên `data/eval/topic_paraphrases.json` (ghi chú trong `retrieve.py`).
3. Bộ đóng gói ngân sách 160 token dừng ở nút đầu tiên không vừa (`break`), bỏ luôn mọi nút ngắn phía sau: nút đích đứng top-8 ở 39/150 câu nhưng còn lại sau đóng gói chỉ **5/150**.
4. Xếp hạng từ vựng chấm theo độ phủ câu hỏi, không chuẩn hoá theo độ dài nút, nên các nút diễn đàn dài (file 09) thắng nút một từ; nút đích trong top-8 chỉ 39/150, không nằm trong top-50 ở 71/150. Ngoài ra tách từ giữ dấu nháy nên `'important'` không khớp tiêu đề `important`.
5. Cùng một khái niệm đến bằng nhiều đường bị viết vào prompt nhiều lần và chiếm vài chỗ bằng chứng.

**Sửa** (cờ `KG_CONTEXT_V2`, mặc định bật cho sản phẩm; tắt thì khôi phục **đúng** hành vi cũ, đã kiểm: phép đo trên cho 39/79/5 với cờ tắt): cấp CEFR chỉ gắn cho khái niệm mà file nguồn có nhãn (từ file 07/08/13, chủ điểm viết tay; không gắn cho file 09/10/11 vì bộ nạp lưu "B1" thay cho "không có nhãn", và không gắn cho file 06 vì nhãn từng câu chuyện mâu thuẫn); tầng vector trả tiêu đề + cấp + từ khóa đã cắt; từ khóa cắt 48 từ; bộ đóng gói bỏ qua nút không vừa thay vì dừng; cụm tiêu đề khớp trọn trong câu hỏi (ưu tiên cụm trong ngoặc kép, không tính các từ khung như "what/level/word") được xếp trên điểm độ phủ; khử trùng theo `item_id`.

**Kết quả ngoại tuyến (0 token), cờ tắt → bật.** Nút đích trong top-8 truy vấn từ vựng 39/150 → 150/150 (149/150 khi bỏ ngoặc kép); còn lại sau đóng gói 5/150 → 150/150; prompt 14 câu: từ đích trong ngữ cảnh 4/14 → 14/14, kèm cấp CEFR 0/14 → 14/14; độ dài ngữ cảnh +29% ký tự (789 → 1016). Đây là "thông tin có vào prompt không", **chưa phải** "LLM trả lời đúng hơn".

**Hệ quả cho chứng cứ.** Mọi số ở 5.7.3–5.7.12 đo khi các lỗi trên còn nguyên; `get_seed_concepts_fast` cũng là `query_concepts` cắt ngắn, nên hạt giống mở rộng đồ thị cũng bị ảnh hưởng. Để các kết quả đã đăng ký còn tái lập được, `benchmark.tracecag_bench.cli` và `kg_offline.run` ghim `KG_CONTEXT_V2=false` khi biến chưa được đặt (đặt ở điểm vào, không ở lúc import); báo cáo mới ghi giá trị ở khoá `tutor.pins`. Chốt chặn `test_train_numbers_are_unchanged…` giữ nguyên và vẫn qua. Chưa có số đo LLM nào dùng cờ bật.

**Việc đề xuất, chưa đăng ký.** Đo lại bằng LLM với cờ bật để biết sửa lỗi có đổi kết quả không: chỉ nhánh `tutor_kg_on` trên đúng 400 câu `kgqa_halluc` và cùng snapshot (≈0,4M token), ghép cặp offline với hai nhánh của `kg-qa-halluc-n400`; ba chỉ số chính và họ Holm như 5.7.12. Đơn vị mới ngoài manifest nên cần xác nhận trước.

**Giới hạn.** Câu hỏi của bộ sinh có ngoặc kép quanh từ, dễ hơn câu người học thật (bỏ ngoặc: 149/150). Dữ liệu `kg-cefrj-20261111` đã gán cấp CEFR-J cho từ vựng, nên "đúng" ở nhãn CEFR là "khớp CEFR-J". Các sửa lỗi này thay đổi hành vi sản phẩm khi triển khai; kết quả 5.7.x không nói gì về hành vi mới cho tới khi có phép đo ở trên.

#### 5.7.14 Đo lại 5.7.12 sau khi sửa lỗi ngữ cảnh KG (đặt trước; viết 2026-11-11, trước mọi lời gọi mô hình với cờ bật)

**Câu hỏi.** Sau khi sửa các lỗi của 5.7.13 (cờ `KG_CONTEXT_V2` bật), bật đồ thị tri thức có làm Lexi bịa ít hơn và trả lời đúng nhiều hơn không? Và nhánh bật có khá hơn chính nó trước khi sửa không? Đây là phép đo lặp của 5.7.12 với đúng một thay đổi (cờ), nên kết quả đọc được như một thí nghiệm trước/sau.

**Đã thấy trước khi viết.** Kết quả 5.7.12 (cờ tắt, hành vi cũ): không phát hiện hiệu ứng của KG ở ba chỉ số chính. Phép đo ngoại tuyến 5.7.13 (0 token) và các prompt dựng bằng nhà cung cấp giả của 14 câu cấp CEFR đầu tiên của `kgqa_halluc`; **không** phản hồi thật nào của mô hình được đọc với cờ bật. Mọi điều trong 5.7.13 là hậu nghiệm.

**Thiết kế.** Hai đơn vị `kg-qa-halluc-fix-n400` và `kg-qa-level-fix-n400`, lặp đúng `kg-qa-halluc-n400` và `kg-qa-level-n400`: cùng 400 dòng (cùng sha256 mẫu), cùng snapshot `kg-cefrj-20261111.db`, cùng reader, cùng hai nhánh `tutor_kg_off` và `tutor_kg_on`, cùng chẩn đoán đã lưu (phát lại, nên chẩn đoán giống hệt), cùng quy tắc chấm. Khác đúng một điều: `KG_CONTEXT_V2=true` (báo cáo ghi giá trị này ở khoá `tutor.pins`). Nhánh KG tắt chạy lại để làm đối chứng: cờ không đụng tới đường KG nên phản hồi phải gần như giống lần trước; tỉ lệ giống hệt được báo.

**Chỉ số chính và kiểm định** (như 5.7.12, bootstrap ghép cặp 10.000 lần, `seed=42`, Holm; quy tắc đọc như 5.7.11: chỉ viết "tăng/giảm" khi p Holm < 0,05 và KTC 95% nằm hẳn một phía của 0, ngược lại "không phát hiện ở n = …"):
- *Họ 1, trong lần chạy mới, bật − tắt, Holm m = 3:* bịa trên từ không tồn tại, sai nhãn CEFR, độ đúng trên câu có đáp án trong KG. Mô tả ngoài họ: nhóm `text_only`, từ chối, theo từng loại câu.
- *Họ 2 (cá nhân hoá theo trình độ), trong nhánh KG bật, C1 − A2, Holm m = 2:* `cefr_mean`, `cefr_b2plus`; mô tả: nhánh tắt và hiệu của hiệu.
- *So sánh trước/sau, ngoài họ, mô tả:* nhánh bật mới − nhánh bật 5.7.12 trên ba chỉ số chính của họ 1, ghép cặp theo câu, KTC bootstrap; và tỉ lệ phản hồi giống hệt của nhánh tắt mới so với cũ.

**Cỡ mẫu.** Như 5.7.12: 90 từ bịa, 130 dòng có nhãn, 180 câu có đáp án; chỉ phát hiện được thay đổi lớn, kết quả ghi "thăm dò (n < 500)". Không chạy thêm câu nếu sát ngưỡng.

**Chi phí.** Mỗi đơn vị ≈0,75M token (nhánh tắt và bật, chẩn đoán phát lại); ước đã nhân đôi 1,5M; ngân sách phiên còn dư. `optional`, `evidence_role: exploratory`, `group: kg`, ngoài `HEADLINE_UNITS`.

**Giới hạn bắt buộc nói thẳng.** Mọi giới hạn của 5.7.12 giữ nguyên (đáp án chuẩn là điều KG, từ điển hay Wiktionary nói; luật chấm là biểu thức chính quy, chưa có người chấm; trình độ là nhãn khai báo; câu hỏi của bộ sinh có ngoặc kép quanh từ nên dễ hơn câu người học thật). Thêm: cờ bật cũng đổi hạt giống mở rộng đồ thị, nên nhánh bật mới khác nhánh cũ ở nhiều chỗ hơn dòng ghi nhãn CEFR (xem 5.7.13); đo này không tách được từng lỗi trong năm lỗi đó. Nếu kết quả vẫn là "không phát hiện hiệu ứng", đó là kết quả và được ghi như vậy.

**Kết quả (chạy 2026-11-11, viết 2026-11-26).** Cả hai đơn vị `Validation: PASS`, 0 câu lỗi, `tutor.pins.KG_CONTEXT_V2 = true`, cùng sha256 mẫu với 5.7.12; tốn 581.520 và 585.256 token (ước 1,5M mỗi đơn vị). Thăm dò (n < 500). Báo cáo: `reports/campaign/reports/kg-qa-{halluc,level}-fix-n400.json` (bản lưu gốc trong `archive/` và `writing_outputs/…/data/campaign/`).

*Họ 1, `kgqa_halluc`, bật − tắt, Holm m = 3:*

| Chỉ số | tắt | bật | n | Δ [KTC 95%] | tốt lên / xấu đi | p Holm | Đọc |
|---|---|---|---|---|---|---|---|
| sai nhãn CEFR | 46,2% | 0,8% | 130 | −45,4 [−53,8; −36,9] điểm | 59 / 0 | < 0,001 | **giảm** |
| đúng trên câu có đáp án trong KG | 41,7% | 73,3% | 180 | +31,7 [+23,3; +40,0] điểm | 66 / 9 | < 0,001 | **tăng** |
| bịa trên từ không tồn tại | 6,7% | 3,4% | 89 | −3,4 [−9,0; +2,2] điểm | 5 / 2 | 0,339 | không phát hiện ở n = 89 |

Mô tả ngoài họ: `text_only` 98,8% ở cả hai nhánh (80 câu), từ chối 93,3% → 96,6%, đúng toàn bộ 45,2% → 78,7%; phản hồi ngắn hơn (40,4 → 38,7 token). Bộ `kgqa_level` (400 câu khác, cùng lần chạy) lặp lại cùng hướng: sai nhãn 47,8% → 0,6% (180 câu), đúng trong KG 48,0% → 74,0% (300 câu).

*Họ 2, cá nhân hoá theo trình độ, C1 − A2 trong nhánh bật, Holm m = 2 (200 cặp):* `cefr_mean` +0,195 [+0,157; +0,232], p Holm < 0,001: **có điều chỉnh lên**, nhưng nhánh tắt cũng vậy (+0,200 [+0,164; +0,237]) và hiệu của hiệu là −0,005 [−0,056; +0,046]. `cefr_b2plus` −0,014 [−0,026; −0,002], p Holm 0,020: **ngược chiều** theo quy tắc 5.7.12 (nhánh tắt +0,005, không phát hiện; hiệu của hiệu −0,019 [−0,033; −0,004], mô tả). Vậy sự điều chỉnh theo trình độ đến từ prompt, không từ KG; mức ngược chiều của tỉ lệ từ B2+ rất nhỏ (≈1,4 điểm) nhưng phải nêu.

*Trước/sau, ngoài họ, mô tả (nhánh bật mới − nhánh bật 5.7.12, ghép theo câu):* `kgqa_halluc` sai nhãn −50,8 [−59,2; −42,3] điểm, đúng trong KG +26,1 [+18,3; +33,9], bịa −5,6 [−12,4; +1,1] (không phát hiện); `kgqa_level` sai nhãn −52,2 [−59,4; −45,0], đúng trong KG +21,0 [+15,3; +27,0]. Nhánh tắt làm đối chứng: phản hồi giống hệt lần trước 366/399 và 359/400 câu, và trung bình các chỉ số chính dịch ≤ 1,1 điểm, nên thay đổi là do cờ chứ không do reader trôi.

**Đọc.** Sau khi sửa lỗi ngữ cảnh, KG làm Lexi gắn đúng nhãn trình độ và trả lời đúng về từ có trong đồ thị nhiều hơn rõ rệt; trước bản sửa (5.7.12) nó không hơn nhánh tắt. KG **chưa** được chứng minh làm giảm bịa về từ không tồn tại (n = 89 chỉ thấy được thay đổi lớn) và **không** thêm gì cho việc chỉnh độ khó theo trình độ. Giới hạn ở trên giữ nguyên: đáp án chuẩn là điều KG nói, nên chỉ số "đúng trong KG" đo mức Lexi dùng KG, không đo sự thật bên ngoài. Production để `KG_CONTEXT_V2` mặc định bật (code mặc định `True`, env prod không đặt); điểm vào benchmark vẫn ghim `false` khi chưa đặt để 5.7.3–5.7.12 tái lập được.

**Lỗi báo cáo đã sửa khi đọc kết quả này.** `verdicts()` (`reporting/tutor.py`) coi Δ dương luôn là "improved", nên `qa_wrong_label` giảm 45 điểm bị ghi "worsened" và cả phép so ra "trade-off". Đã thêm `LOWER_IS_BETTER = {qa_fabrication, qa_wrong_label}` kèm test; `verdicts` của hai báo cáo trong `reports/campaign/reports/` đã tính lại offline (bản lưu gốc trong archive giữ chữ cũ). Các số Δ và KTC không đổi.

## 6. Đã thử và đã loại

| ý tưởng | kết quả | vì sao loại |
|---|---|---|
| cửa sổ 10 / 20 / 50 | F1 giảm; 20−5 = −0,041, p=0,014 | reader dùng kém đi nhanh hơn độ phủ tăng |
| reranker lớn hơn `bge-reranker-base` | kém MiniLM cả 3 chỉ số, chậm 5,4× | khác phân phối huấn luyện |
| shortlist sâu 100 / 200 | không tăng | cross-encoder là nút thắt, không phải shortlist |
| ngân sách suy luận 640 | F1 +0,0001, p=0,999; 56 lỗi OTPM | fallback là triệu chứng câu khó, không phải nguyên nhân |
| nới hợp đồng cầu nối | sẽ đổi 2 đoạn đúng lấy 19 đoạn sai | hợp đồng đang lọc đúng |
| câu trả lời chat làm đơn vị tái dùng chính (L1 trên câu hỏi) | prod: người thật lặp ≈2% câu (1/53), L1 reuse không thể trúng (§3.3) | RQ1(a) dưới ngưỡng 20%; giữ L0 vì rẻ, L1 chỉ còn shadow để đo (2026-11-30) |
| cache giải thích bài tập theo (bài, đáp án sai) | prod: cận trên 8/46 ≈17%, n=14 người | dưới ngưỡng 20%, mẫu nhỏ; đo lại khi đủ dữ liệu, chưa xây (2026-11-30) |
| ưu tiên đoạn có tiêu đề khớp đúng thực thể cầu nối; bỏ rerank ở bước cầu nối; k=1 *(phát lại offline, 481 câu, 0 token)* | đoạn đúng/câu 0,360 → 0,358 / 0,310 / 0,299; độ phủ đủ bằng chứng 49,3% → 49,1% / 47,0% / 45,1% | bước chọn đoạn đã gần tối ưu với thực thể LLM trích ra; điểm yếu nằm ở thực thể và ở số vòng (câu thiếu ≥2 đoạn: sửa đủ 0/128) |
| bỏ qua lần gọi suy luận khi câu hỏi dài *(offline, `final-n500`)* | dự báo cú pháp chỉ đúng ~0,6; tiết kiệm 13,5% token nhưng mất suy luận ở 40% câu bị bỏ | xem §7, mục "Cắt cụt suy luận" |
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
- **Bộ đọc kết luận phải biết chiều tốt của từng chỉ số.** `verdicts()` coi Δ dương là "improved", nên tỉ lệ sai nhãn giảm 45 điểm ở 5.7.14 bị in "worsened" và cả phép so thành "trade-off". Chỉ số lỗi (càng thấp càng tốt) phải nằm trong `LOWER_IS_BETTER`; đọc Δ và KTC, đừng tin chữ kết luận khi thêm chỉ số mới.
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
- **Bộ đo drift từng chặn nhầm 70% yêu cầu an toàn vì `reset_runtime_state()` không xoá token phụ thuộc** (kiểm 2026-11-03). `invalidation._MEM_DEPENDENCY_TOKENS`
  ghi theo `setdefault` (ghi lần đầu thắng) nên token `learner:anonymous:profile` của cụm đầu (mức B1) bị ghim cho cả tiến trình. Kết quả: cả 6 cụm B1 phục vụ 3/3 yêu cầu an toàn,
  cả 14 cụm A2/B2/C1 bị chặn 0/3 với lý do `snapshot_changed_before_serve`, tức "30% yêu cầu hợp lệ được phục vụ" (18/60) là sản phẩm của bộ đo, không phải của bộ điều khiển.
  Unsafe acceptance (0/62) không bị ảnh hưởng vì lỗi chỉ làm chặn thừa. Sửa: `reset_runtime_state()` gọi `clear_reverse_index()`, test ở `tests/benchmark/test_reset_runtime_state.py`.
  Báo cáo `drift-*` và `latency-*` trước ngày này nằm ở `reports/campaign/archive/superseded-20261103-drift-token-leak/`; freeze cũ ở `provenance/freeze-20261103-0218-before-drift-fix.json`.
  Bài học: mọi tầng trạng thái toàn cục mà giao thức dựa vào đều phải được `reset` xoá, và một kết quả "trần" tròn (ở đây đúng bằng số cụm cùng mức với cụm đầu) là dấu hiệu của lỗi bộ đo.
- **Cắt cụt suy luận tốn 25% token mà không dự báo được** (kiểm 2026-11-03, `final-n500`): 204/500 lần gọi reader chạm trần 320 token, trả `content` rỗng rồi rơi về lần gọi không suy luận; 499/1.998 token mỗi câu đi vào những lần gọi đó.
  Tỉ lệ rơi tăng theo độ khó (24% / 48% / 80% ở 2 / 3 / 4-hop) và theo độ dài câu hỏi (22% → 61% giữa tứ phân vị thấp nhất và cao nhất), nhưng độ dài câu hỏi chỉ dự báo với độ chính xác ~0,6 (≥20 từ: bỏ qua 184 câu, trong đó 77 câu lẽ ra suy luận được với F1 0,67,
  tiết kiệm 13,5% token). Bỏ qua suy luận theo độ dài **không được thêm**: đổi ~13% token lấy mất suy luận ở 40% số câu bị bỏ qua. Tăng trần lên 640 đã loại ở §6.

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

### 9.2b Schema gold và sửa recall (2026-11-03)

- Từ schema v3, danh sách truy hồi được khử trùng lặp theo `item_id`/title trước khi tính recall, precision, MAP và nDCG. Vì vậy các metric này luôn nằm trong `[0,1]`; `retrieved_count_raw` và `retrieved_count_unique` cho biết mức trùng.
- Report cũ được tính lại thành `reports/campaign/reports/*-v3.json`, kèm SHA-256 của report nguồn; không thay đổi observation hay ghi đè artifact gốc.
- Provenance bắt buộc gồm hash dataset, sample IDs, configuration, prompt và implementation; model/provider/seed/concurrency; reader policy; fairness; `run_validation`.
- Các p-value trong cùng họ ladder/ablation có thêm Holm correction. Bootstrap ghép cặp vẫn dùng 10.000 mẫu, seed 42.
- Chi phí HippoRAG index là chi phí offline một lần, báo riêng với chi phí truy vấn. Wall latency chỉ có nghĩa ở concurrency=1; run song song chỉ dùng provider latency.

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

---

## 10. Đồng bộ còn phải làm (ghi 2026-11-30)

Các nơi sau còn nội dung trước đợt viết lại này. Chưa sửa vì là bản thảo bài và luận văn, ngoài phạm vi đợt này:

- `pdf/TRACE-CAG.tex`:
  - §2 cần câu hỏi nghiên cứu RQ1–RQ4 và số đo nền production (§1.3);
  - trích dẫn [2] cần bổ sung venue WWW Companion '25 và DOI 10.1145/3701716.3715490;
  - phần L1 ghi rõ là [bench], và nêu lý do không trúng ở prod (§3.3).
- `docs/technical-report/chapters/08-tracecag.tex`: còn số HotpotQA n=64 và tỉ lệ trúng cache 48,4%, là số trước bộ công bằng.
- `docs/thesis/work/draft/ch7_b.md`: L23 so với RAG top-5 0,221 và LC-50 0,217, là nhánh được trả "unknown". Phải dùng nhánh cùng chính sách (§4.13).
- `TONG_KET_BENCHMARK.md` §2.2: còn coi cache là đóng góp chính.
- Hình `tracecag_1_luong_xu_ly.png`: vẫn vẽ `input_node` "chuẩn hoá câu hỏi" và `vietnamese_node` "câu hỏi tiếng Việt" (D24). Hình đúng là `audit_2` / `audit_6`.

