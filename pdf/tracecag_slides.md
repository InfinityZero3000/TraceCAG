# TRACE-CAG: State-Certified Graph-Scoped Cache Reuse for Grounded Generation under State Drift

> **Nguyen Huu Thang** — Ho Chi Minh City University of Industry and Trade (HUIT)

---

## Slide 1 — Vấn đề: Cache Reuse Under State Drift

### Tại sao cache truyền thống không đủ cho grounded generation?

Các hệ thống cache hiện tại (exact cache, semantic cache) chỉ xét **text similarity** để quyết định reuse.
Nhưng trong các ứng dụng có trạng thái — tutoring, legal QA, finance, workflow agent —
một cache hit có thể **nhanh mà vẫn sai**.

| Loại drift | Ví dụ cụ thể | Hậu quả nếu reuse |
|---|---|---|
| **Profile drift** | Người dùng lên CEFR B2 → C1 | Trả lời sai level |
| **Evidence drift** | KG version cũ, policy đã thay đổi | Nội dung lỗi thời |
| **Intent drift** | "Correct" → "Explain" (khác hành động) | Sai loại phản hồi |
| **Relation drift** | Cùng entity, khác relation path | Sai cấu trúc trả lời |

**Baseline thất bại:** Semantic cache và exact cache đều đạt **32.3% unsafe acceptance** trên TRACE-DriftBench.

**Mục tiêu hệ thống:**

$$\max \; \text{AdmRecall} \quad \text{s.t.} \quad \text{UnsafeAccept} \leq \varepsilon$$

> Tối đa hoá *safe coverage* (admissible recall) trong khi ràng buộc tỉ lệ chấp nhận artifact không an toàn dưới ngưỡng ε.

---

## Slide 2 — Lý thuyết: Problem Formulation

### Biểu diễn hình thức: Request-State Tuple & Reusable Artifact

#### Request-State Tuple — mỗi request không chỉ là text

$$x_D = \langle q,\; a,\; u,\; C_D,\; g_D,\; s_D,\; v_D,\; t \rangle$$

| Ký hiệu | Ý nghĩa | Ví dụ (Tutoring) |
|---|---|---|
| `q` | Normalized query | "How do I use present perfect?" |
| `a` | Action intent | correct / explain / practice |
| `u` | Profile constraint | CEFR B2, mastered: past simple |
| `C_D` | Domain concept set | {present_perfect, aspect, tense} |
| `g_D` | Graph region | Vùng grammar graph liên quan |
| `s_D` | Session/task state | Lesson 5, error history |
| `v_D` | Evidence & policy version | KG v3.1, policy v2 |
| `t` | Request time | timestamp |

#### Reusable Artifact — những gì hệ thống có thể tái sử dụng

$$m = \langle T,\; S,\; B,\; I,\; F,\; z,\; h,\; \tau \rangle$$

- **T** — response template &nbsp;|&nbsp; **S** — patchable slots
- **B** — evidence bundle &nbsp;|&nbsp; **z** — compatibility certificate
- **F** — creation fingerprint &nbsp;|&nbsp; **τ** — creation time

#### Ba hành động của controller

$$a(x_D) \in \{\; \text{L0 (exact reuse)},\; \text{L1 (near-hit reuse/patch)},\; \text{L2 (reconstruct)} \;\}$$

---

## Slide 3 — Kiến trúc: 3-Tier Hierarchical Reuse

### TRACE-CAG Architecture — Memory-first controller với conservative abstention

```
User Request (q + active state)
        │
        ▼
┌──────────────────────┐     ┌──────────────────┐     ┌─────────────────────┐
│   Normalize          │◄────│  Profile / Policy │     │   Drift Monitor     │
│   + read versions    │     │  epoch store      │     │   adaptive τ_t      │
└──────────┬───────────┘     └──────────────────┘     └──────────┬──────────┘
           ▼                                                      │
┌──────────────────────┐     ┌──────────────────┐                │
│  Tiered Fingerprint  │◄────│  Domain KG       │                │
│  F_cheap(x)          │     │  concept buckets │                │
└──────────┬───────────┘     └──────────────────┘                │
           ▼                                                      │
┌──────────────────────┐                                         │
│  Routing Budget Check│                                         │
│  c_route ≤ η·c_L2    │                                         │
└──────────┬───────────┘                                         │
           ▼                                                      │
┌──────────────────────────────────────────────────────────────────────────┐
│                    PCC / SCAR   ◄────────────────────────────────────────┘
│                    State-certified admissibility gate (orange)            │
└────────┬────────────────────────┬────────────────────────┬───────────────┘
         ▼                        ▼                         ▼
  ┌─────────────┐      ┌──────────────────┐      ┌──────────────────────┐
  │  L0         │      │  L1              │      │  L2                  │
  │  Exact Cache│      │  Graph-Local     │      │  Grounded Rebuild    │
  │  (fast)     │      │  Cells (bounded) │      │  (slow, always safe) │
  └──────┬──────┘      └────────┬─────────┘      └──────────┬───────────┘
         │                      │                            │ ▲
         │                      │                            │ │ promotion
         └──────────────────────┴────────────────────────────┘
                                ▼
                         Final Response
```

**Nguyên tắc thiết kế:**

- **L0** — narrow by design: chỉ exact/normalized repeat mới được reuse
- **L1** — cost-bounded: chỉ tìm trong graph bucket, routing overhead < η × cost(L2)
- **L2** — correctness backstop: luôn đúng, luôn chậm, là lưới an toàn cuối cùng
- **Promotion:** L2 mới promote artifact lên L1 nếu kết quả grounded + graph region ổn định

---

## Slide 4 — PCC Certificate & SCAR-L1

### Hai cơ chế cốt lõi: admissibility gate + risk-scored routing

---

### PCC — Profile Cache Compatibility (Hard Gate)

PCC là **hard admissibility relation** — nếu false → reject ngay, không soft scoring:

$$\text{PCC}(x, m) = S(x, m) \;\wedge\; A(x, m)$$

$$S = \text{IntentOK} \wedge \text{ProfileOK} \wedge \text{ConceptOK} \wedge \text{EpochOK}$$

$$A = \text{VersionOK} \wedge \text{Fresh} \wedge \text{TargetOK} \wedge \text{EvidenceOK}$$

> **Ví dụ:** Cùng câu hỏi "explain present perfect", nhưng user vừa lên CEFR C1 → `ProfileOK = false` → reject, không reuse câu trả lời B2 cũ.

**Lý do dùng hard gate thay vì soft score:**
- False negative (reject safe artifact) → tốn thêm latency
- False positive (accept unsafe artifact) → trả nội dung sai cho user
- Asymmetric cost: **an toàn quan trọng hơn tốc độ**

---

### SCAR-L1 — Slot-Certified Artifact Routing

Sau khi PCC pass, SCAR tính **drift risk vector**:

$$\delta(x, m) = \langle \delta_C,\; \delta_E,\; \delta_R,\; \delta_A,\; \delta_T \rangle$$

| Thành phần | Ý nghĩa |
|---|---|
| δ_C | Concept drift |
| δ_E | Entity-overlap loss |
| δ_R | Relation-path drift |
| δ_A | Fingerprint ambiguity |
| δ_T | Age risk |

**Risk scalar:** $\rho_\theta = \theta_C\delta_C + \theta_E\delta_E + \theta_R\delta_R + \theta_A\delta_A + \theta_T\delta_T$

**Decision rule:**

$$\text{SCAR} = \begin{cases} \text{reuse} & \rho_\theta \leq \tau_r \\ \text{patch} & \tau_r < \rho_\theta \leq \tau_p \;\wedge\; \text{PatchOK}(x, m) \\ \text{full} & \text{otherwise} \end{cases}$$

**Patch bị giới hạn nghiêm ngặt:**

| Level | Được phép |
|---|---|
| P0 | Formatting patches |
| P1 | Slot replacement trong declared slots |
| P2 | Template re-rendering từ certified slots |
| ❌ | Semantic rewriting tự do → phải route L2 |

---

## Slide 5 — TRACE Gate: Flow Hoạt Động Chi Tiết

### Algorithm TRACE Gate — từng bước quyết định routing

```
Input:  request x,  caches C0 (exact cache), C1 (graph-local cells)
Output: route ∈ { L0, L1, L2 }

─────────────────────────────────────────────────────
STEP 1 — L0 Exact Check
─────────────────────────────────────────────────────
  e0 ← C0.get(ExactKey(x))
  if e0 ≠ ∅  and  PCC(x, e0):
      return (L0, e0)              ◄─ reuse trực tiếp, ~0ms

─────────────────────────────────────────────────────
STEP 2 — Routing Budget Validation
─────────────────────────────────────────────────────
  compute F_cheap(x)  and  c_route(x)
  if c_route(x) > η × c_L2(x):
      return (L2, ∅)               ◄─ fingerprint quá đắt, rebuild luôn

─────────────────────────────────────────────────────
STEP 3 — L1 Graph-Scoped Search
─────────────────────────────────────────────────────
  b  ← GraphBucket(F_cheap(x))           ← map concept → graph region
  A  ← { e ∈ C1[b]  |  PCC(x, e) }      ← lọc bằng PCC (hard gate)
  if A = ∅:
      return (L2, ∅)

─────────────────────────────────────────────────────
STEP 4 — Risk-Cost Selection
─────────────────────────────────────────────────────
  e* ← argmin_{e ∈ A}  J_reuse(x, e)
       where  J_reuse = c_route + c_reuse + λ·ρ_θ

  if J_reuse(x, e*) ≤ c_L2(x):
      return (L1, SCAR(x, e*))     ◄─ reuse hoặc patch

  return (L2, ∅)                   ◄─ không đủ lợi ích latency
```

**Mọi rejection đều traceable:**

| Lý do reject | Nguyên nhân |
|---|---|
| Hard compatibility failure | PCC(x, e) = false |
| Excessive risk | ρ_θ > τ_p |
| Insufficient latency benefit | J_reuse > c_L2 |
| Fingerprint too expensive | c_route > η·c_L2 |

**Adaptive threshold dưới distribution drift:**

$$D_t = \text{Dist}(P_{\text{cal}}(F),\; P_t(F))$$

$$D_t > \kappa \;\Rightarrow\; \text{SafeMode}_t = 1 \;\Rightarrow\; \tau_{r,t} = \gamma_r \tau_r^*,\quad \tau_{p,t} = \gamma_p \tau_p^* \quad (0 < \gamma < 1)$$

Khi vào safe mode: co ngưỡng + ngừng promote lên L1 cho đến khi traffic về calibrated regime.

---

## Slide 6 — Kết quả & Tổng kết

### TRACE-DriftBench Results — phương pháp duy nhất đạt 100% trên cả ba chỉ số

**Setup:** 20 held-out test clusters, 122 variants, τ_r = 0.07, τ_p = 0.40, ε = 0.01

| Method | Safe Prec. | Adm. Recall | Unsafe Accept ↓ | Patch Rate | Route Acc. | Latency (ms) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| L2 only | 0% | 0% | 0% | 0% | 50.8% | 2500 |
| Exact cache only | 66.7% | 66.7% | 32.3% | 0% | 67.2% | 1271 |
| Semantic cache | 66.7% | 66.7% | 32.3% | 0% | 34.4% | 1273 |
| TRACE-CAG w/o PCC | 73.2% | 100% | 35.5% | 100% | 49.2% | 824 |
| TRACE-CAG w/o SCAR | 100% | 100% | 0% | 0% | 50.8% | 1273 |
| **Full TRACE-CAG** | **100%** | **100%** | **0%** | **100%** | **100%** | **1272** |

**Routing cost breakdown (L1 overhead):**

| Component | Mean (ms) | P95 (ms) |
|---|:---:|:---:|
| Normalization | 0.08 | 0.15 |
| Intent extraction | 0.12 | 0.22 |
| Concept extraction | 0.10 | 0.18 |
| Graph bucket lookup | 0.35 | 0.60 |
| PCC validation | 0.28 | 0.45 |
| SCAR scoring | 0.18 | 0.32 |
| **Total L1 routing** | **1.20** | **1.92** |
| L2 reconstruction | 2500.0 | 4200.0 |

---

### Ba takeaway chính

**1. PCC là hard gate bắt buộc**
Bỏ PCC → unsafe acceptance tăng từ 0% lên **35.5%**.
Không có PCC, graph scope cũng không đủ để ngăn reuse artifact sai trạng thái.

**2. Graph-scoped L1 phục hồi coverage mà exact cache bỏ sót**
Exact cache chỉ đạt 66.7% AdmRecall.
Graph bucket routing thu hồi **100%** bằng cách bắt đúng paraphrase variants và surface drift
trong khi vẫn reject toàn bộ unsafe state-drifted variants.

**3. SCAR phân biệt reuse vs patch — không có SCAR, patch rate = 0%**
Bỏ SCAR → paraphrase queries bị misroute sang direct reuse thay vì L1 patch.
SCAR là module duy nhất cho phép hệ thống tận dụng patchable variants một cách an toàn,
với L1 routing overhead chỉ **1.2 ms mean** (< 0.05% of L2 cost = 2500 ms).

---

### Tóm tắt đóng góp

> **TRACE-CAG chuyển bài toán cache admissibility từ "similarity match" sang "state certificate"** —
> đảm bảo reuse đúng, nhanh, và safe dưới mọi dạng state drift (intent, profile, evidence, relation, epoch).
>
> Là phương pháp duy nhất đạt đồng thời: **100% Safe Precision + 100% Admissible Recall + 0% Unsafe Acceptance**,
> với tổng L1 routing overhead 1.2 ms — thoả mãn routing-budget constraint η = 0.5.
