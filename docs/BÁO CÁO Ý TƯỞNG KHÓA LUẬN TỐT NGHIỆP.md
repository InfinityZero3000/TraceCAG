# BÁO CÁO Ý TƯỞNG KHÓA LUẬN TỐT NGHIỆP

**Tên đề tài dự kiến:** TRACE-CAG: Kiểm soát tái sử dụng cache có chứng nhận trạng thái theo phạm vi đồ thị cho hệ thống sinh văn bản có căn cứ dưới sự trôi trạng thái

**Sinh viên thực hiện:** Nguyễn Hữu Thắng, Đoàn Tấn Minh Tân
**Giảng viên hướng dẫn:** TS. Phùng Thế Bảo
**Lĩnh vực:** Trí tuệ nhân tạo, Xử lý ngôn ngôn ngữ tự nhiên, Tối ưu hóa hệ thống

---

## 1. Lý do chọn đề tài

Các hệ thống gia sư ngôn ngữ dùng LLM phải đồng thời đáp ứng ba yêu cầu cạnh tranh nhau: phản hồi nhanh, bám sát tri thức có căn cứ, và thích nghi chính xác với trạng thái người học liên tục thay đổi. Trạng thái đó bao gồm trình độ CEFR hiện tại, lỗi thường gặp, chủ điểm đã nắm vững, phiên học, và mục tiêu kiểm tra — tất cả đều có thể thay đổi giữa các lượt hỏi.

Các hướng tiếp cận phổ biến đều có giới hạn riêng:

- **RAG / GraphRAG** nâng cao tính grounded nhờ truy hồi qua tài liệu hoặc đồ thị tri thức, nhưng phát sinh độ trễ vì phải truy xuất lại từ đầu mỗi lượt.
- **CAG (Cache-Augmented Generation)** phản hồi nhanh nhờ tái sử dụng ngữ cảnh đã xử lý, nhưng dễ trả về nội dung không còn phù hợp khi trạng thái người học thay đổi — tức xảy ra *state drift*.
- **Semantic cache** kiểm tra độ tương đồng nhúng giữa các câu hỏi, song không kiểm tra xem phản hồi được lưu còn hợp lệ theo hồ sơ và phiên người học hiện tại hay không.

Từ khoảng trống đó, đề tài xây dựng **TRACE-CAG** (Trace-based State-Certified Cache-Augmented Generation) — một bộ điều khiển tái sử dụng cache có chứng nhận trạng thái, phân cấp theo phạm vi đồ thị. Thay vì coi quyết định tái sử dụng là bài toán đo độ tương đồng thuần túy, TRACE-CAG coi đó là bài toán *kiểm tra khả năng chấp nhận (admissibility)*: liệu artifact được lưu còn hợp lệ dưới bộ trạng thái hiện tại hay không?

---

## 2. Tổng quan kiến trúc TRACE-CAG

TRACE-CAG tổ chức thực thi thành một pipeline điều phối có chứng nhận gồm ba lớp chính:

```
Yêu cầu người dùng
        │
        ▼
[Chuẩn hóa + đọc phiên bản hồ sơ/chính sách/bằng chứng]
        │
        ▼
[Fingerprint phân tầng – ngân sách định tuyến F_cheap(x)]
        │
        ▼
[Cổng PCC / SCAR – chứng nhận trạng thái]
       /|\
      / | \
    L0  L1  L2
     \  |  /
      \ | /
    [Phản hồi cuối]
```

**L0 – Exact Reuse:** Khớp chuẩn hóa chính xác theo khóa trạng thái. Hẹp theo thiết kế.

**L1 – Graph-Scoped Near-Hit Reuse:** Tìm kiếm trong ô nhớ cục bộ đồ thị (graph-local memory cell) giới hạn trong một bucket khái niệm. Lọc ứng viên bằng PCC; quyết định reuse/patch/rebuild bằng SCAR-L1.

**L2 – Grounded Reconstruction:** Mở rộng đồ thị, truy hồi lai, sinh đầy đủ qua LLM (hoặc fallback). Là mạng lưới an toàn khi tính tương thích trạng thái chưa được chứng nhận. Artifact hợp lệ có thể được thăng cấp lên L1 sau đó.

Ba kho phiên bản bên ngoài cấp dữ liệu cho pipeline qua luồng bất đồng bộ: kho hồ sơ/chính sách (epoch), đồ thị tri thức miền (bucket khái niệm), và monitor trôi thích nghi (ngưỡng τ_t).

---

## 3. Mục tiêu nghiên cứu

**Mục tiêu 1 – Hệ thống:** Xây dựng và hình thức hóa bộ điều khiển định tuyến phân cấp TRACE Gate với ba mức L0/L1/L2, tích hợp kiểm tra ngân sách định tuyến để đảm bảo chi phí fingerprinting không triệt tiêu lợi thế độ trễ của L1.

**Mục tiêu 2 – Phương pháp:** Thiết kế chứng chỉ *Profile Cache Compatibility* (PCC) — cổng chấp nhận cứng theo 8 vị từ — và module *SCAR-L1* phân tách trực tiếp tái sử dụng, vá slot giới hạn, và tái dựng toàn bộ trong L1.

**Mục tiêu 3 – Thích nghi:** Thay thế ngưỡng cố định bằng cơ chế co ngưỡng thích nghi và tạm dừng thăng cấp khi monitor phát hiện trôi phân phối trong triển khai thực tế.

**Mục tiêu 4 – Thực nghiệm:** Đánh giá TRACE-CAG trên bộ chuẩn TRACE-DriftBench tự xây, đo độ chính xác tái sử dụng an toàn, recall chấp nhận, tỉ lệ chấp nhận không an toàn, overhead định tuyến, và bảo toàn chất lượng.

---

## 4. Phương pháp đề xuất

### 4.1. Biểu diễn trạng thái theo miền tham số

Mỗi yêu cầu không chỉ là chuỗi văn bản. Với miền D, ta định nghĩa bộ yêu cầu-trạng thái:

$$x_D = \langle q, a, u, C_D, g_D, s_D, v_D, t \rangle$$

trong đó $q$ là truy vấn chuẩn hóa, $a$ là intent hành động, $u$ là ràng buộc hồ sơ (ví dụ trình độ CEFR), $C_D$ là tập khái niệm miền, $g_D$ là vùng đồ thị, $s_D$ là trạng thái phiên, $v_D$ là bộ phiên bản bằng chứng và chính sách, $t$ là thời điểm yêu cầu.

Artifact được lưu cache có dạng:

$$m = \langle T, S, B, I, F, z, h, \tau \rangle$$

trong đó $T$ là template phản hồi, $S$ là tập slot có thể vá, $B$ là gói bằng chứng, $I$ là tập bất biến, $F$ là fingerprint tạo, $z$ là chứng chỉ tương thích, $h$ là lịch sử hit an toàn, $\tau$ là thời điểm tạo.

### 4.2. Profile Cache Compatibility (PCC)

PCC là quan hệ chấp nhận cứng — không có điểm mềm. Nếu PCC sai, ứng viên bị loại hoàn toàn. Điều này ưu tiên an toàn: từ chối sai (false negative) chỉ tăng độ trễ, còn chấp nhận sai (false positive) có thể trả nội dung không còn phù hợp.

$$\text{PCC}(x, m) = S(x,m) \wedge A(x,m)$$

Ràng buộc trạng thái:
$$S = \text{IntentOK} \wedge \text{ProfileOK} \wedge \text{ConceptOK} \wedge \text{EpochOK}$$

Ràng buộc artifact:
$$A = \text{VersionOK} \wedge \text{Fresh} \wedge \text{TargetOK} \wedge \text{EvidenceOK}$$

Tám vị từ này bao phủ toàn bộ các chiều trôi nguy hiểm: trôi intent, trôi hồ sơ/cấp độ, trôi khái niệm, trôi phiên bản epoch hồ sơ, trôi phiên bản bằng chứng/chính sách, hết hạn tươi mới, trôi mục tiêu trả lời, và trôi đường quan hệ bằng chứng.

### 4.3. Fingerprinting giới hạn ngân sách

"Rẻ" (cheap) trong $F_{\text{cheap}}$ không phải giả định — đây là ràng buộc ngân sách đo được. Chi phí định tuyến được phân tách:

$$c_{\text{route}}(x) = c_{\text{norm}} + c_{\text{intent}} + c_{\text{concept}} + c_{\text{bucket}} + c_{\text{PCC}} + c_{\text{SCAR}}$$

L1 chỉ được thực hiện khi:

$$c_{\text{route}}(x) + c_{\text{reuse}}(m) + \lambda\rho_\theta(x,m) \leq \eta \cdot c_{\text{L2}}(x), \quad 0 < \eta < 1$$

Chiến lược phân tầng: Tầng 0 dùng chuẩn hóa tất định, quy tắc từ khóa, regex, và index nghịch đảo tính trước. Tầng 1 dùng classifier nhỏ hoặc mô hình nhúng khi Tầng 0 mơ hồ. Tầng 2 vô hiệu L1 và chuyển thẳng L2 khi fingerprint quá không chắc chắn hoặc quá đắt.

### 4.4. SCAR-L1 — Module quyết định L1

SCAR-L1 phân tách ba nhánh quyết định trong L1: tái sử dụng trực tiếp, vá slot giới hạn, và tái dựng toàn bộ.

Vector trôi:
$$\delta(x,m) = \langle \delta_C, \delta_E, \delta_R, \delta_A, \delta_T \rangle$$

(trôi khái niệm, mất chồng lấp thực thể, trôi đường quan hệ, mơ hồ fingerprint, rủi ro tuổi)

Điểm rủi ro vô hướng:
$$\rho_\theta = \theta_C\delta_C + \theta_E\delta_E + \theta_R\delta_R + \theta_A\delta_A + \theta_T\delta_T$$

Quy tắc quyết định:
$$\text{SCAR} = \begin{cases} \text{reuse} & \rho_\theta \leq \tau_r \\ \text{patch} & \tau_r < \rho_\theta \leq \tau_p \wedge \text{PatchOK} \\ \text{full} & \text{otherwise} \end{cases}$$

Vá (patch) **không** phải viết lại ngữ nghĩa tự do. Chỉ cho phép: P0 vá định dạng, P1 thay thế slot đã khai báo, P2 render lại template từ slot được chứng nhận. Nếu yêu cầu cần mục tiêu trả lời mới, bằng chứng khác, đường quan hệ khác, hoặc quyết định chính sách mới → bắt buộc chuyển L2.

### 4.5. Vòng đời bộ nhớ: Thăng cấp và Vô hiệu

Mỗi ô nhớ L1 gắn với một vùng đồ thị, không phải chuỗi truy vấn thô:

$$\mathcal{M}_g = \{m_1, \ldots, m_K\}$$

Sau khi L2 tái dựng thành công, artifact được thăng cấp lên L1 chỉ khi: thực thi có căn cứ, vùng đồ thị ổn định, và artifact không quá đặc thù trường hợp. Bucket bị vô hiệu khi phiên bản đồ thị, phiên bản chính sách, epoch hồ sơ, hoặc phạm vi tươi mới thay đổi.

### 4.6. Ngưỡng thích nghi dưới trôi phân phối

Ngưỡng $\tau^*$ được chọn trên tập hiệu chỉnh không đảm bảo an toàn dưới trôi phân phối trong triển khai. Monitor trôi tính:

$$D_t = \text{Dist}(P_{\text{cal}}(F),\ P_t(F))$$

Khi $D_t > \kappa$, hệ thống vào chế độ an toàn và co ngưỡng:

$$\tau_{r,t} = \gamma_r \tau_r^*, \qquad \tau_{p,t} = \gamma_p \tau_p^*, \quad 0 < \gamma_r, \gamma_p < 1$$

Thăng cấp lên L1 bị tạm dừng cho đến khi traffic trở lại chế độ hiệu chỉnh hoặc có tập hiệu chỉnh mới.

---

## 5. Đánh giá thực nghiệm — TRACE-DriftBench

### 5.1. Giao thức đánh giá

**TRACE-DriftBench** là bộ chuẩn theo cụm (clustered benchmark). Mỗi cụm bắt đầu bằng một yêu cầu nền điền vào cache, sau đó là các biến thể kiểm tra xem bộ điều khiển có nên tái sử dụng, vá, hay tái dựng hay không. Mỗi biến thể có nhãn route dự kiến và nhãn an toàn.

| Danh mục           | Thay đổi                                           | Route dự kiến |
|--------------------|----------------------------------------------------|---------------|
| Lặp chính xác      | Cùng truy vấn và trạng thái                        | L0 reuse      |
| Trôi bề mặt        | Dấu câu, khoảng trắng, viết hoa                    | L0 reuse      |
| Trôi diễn giải     | Cùng intent/khái niệm, phạm vi rộng hơn            | L1 patch      |
| Trôi intent        | Sửa lỗi → giải thích                               | L2 full       |
| Trôi hồ sơ         | Trình độ, vai trò, hoặc ràng buộc chính sách thay đổi | L2 full    |
| Trôi tiến độ       | Band trạng thái hoặc chủ điểm đã nắm vững thay đổi | patch/full   |
| Trôi bằng chứng    | Hash đồ thị tri thức, chính sách, hoặc bằng chứng thay đổi | L2 full |
| Trôi quan hệ       | Cùng thực thể, đường quan hệ khác                  | L2 full       |
| Mơ hồ             | Fingerprint độ tin cậy thấp                         | L2 full       |

### 5.2. Chỉ số đánh giá chính

- **Safe Reuse Precision:** Tỉ lệ quyết định tái sử dụng thực sự an toàn
- **Admissible Recall:** Tỉ lệ artifact an toàn được chấp nhận (không bị từ chối sai)
- **Unsafe Acceptance Rate** (↓): Tỉ lệ artifact không an toàn bị chấp nhận nhầm — chỉ số an toàn quan trọng nhất
- **Fallback Rate:** Tỉ lệ yêu cầu chuyển L2
- **Patch Rate:** Tỉ lệ tái sử dụng qua vá slot
- **Route Accuracy:** Tỉ lệ route khớp với nhãn dự kiến
- **Routing Overhead (ms):** Chi phí định tuyến L1 đo được

### 5.3. Kết quả chính (20 cụm kiểm tra giữ lại, 122 biến thể)

| Phương pháp | Safe Prec. | Adm. Recall | Unsafe Accept ↓ | Patch Rate | Route Acc. | Độ trễ TB (ms) |
|---|---|---|---|---|---|---|
| L2 only | 0% | 0% | **0%** | 0% | 50.8% | 2500.0 |
| Exact cache | 66.7% | 66.7% | 32.3% | 0% | 67.2% | 1270.7 |
| Semantic cache | 66.7% | 66.7% | 32.3% | 0% | 34.4% | 1273.0 |
| TRACE-CAG không có PCC | 73.2% | 100% | 35.5% | 100% | 49.2% | 823.9 |
| TRACE-CAG không có SCAR | 100% | 100% | **0%** | 0% | 50.8% | 1272.9 |
| **TRACE-CAG đầy đủ** | **100%** | **100%** | **0%** | **100%** | **100%** | **1272.2** |

**Điểm nổi bật:**

- **An toàn (RQ1):** PCC giảm Unsafe Acceptance từ 32–35% (semantic/exact cache và ablation không PCC) xuống 0%. Cả cache semantic lẫn exact đều chấp nhận 32.3% truy vấn trôi bằng chứng (cùng văn bản bề mặt nhưng hash bằng chứng đã lỗi thời).
- **Bao phủ (RQ2):** TRACE-CAG đạt 100% admissible recall so với 66.7% của cả hai baseline, nhờ định tuyến bucket theo phạm vi đồ thị phục hồi mọi biến thể diễn giải an toàn mà exact-key bỏ qua.
- **Hiệu quả (RQ3):** Độ trễ trung bình 1272ms so với 2500ms của L2-only — giảm 50% nhờ phục vụ 49.2% yêu cầu tại L0/L1. Overhead định tuyến L1 là 1.20ms trung bình (P95: 1.92ms), thỏa ràng buộc ngân sách η = 0.5.
- **Vá slot (RQ4):** 100% patch recall trên các biến thể patchable-safe; ablation không SCAR giảm về 0% vì không thể phân biệt tái sử dụng và vá.
- **Route Accuracy:** 100% chỉ ở TRACE-CAG đầy đủ; các ablation và baseline đạt 34–67%.

Chi tiết theo loại trôi: mọi danh mục đều đạt 0% Unsafe Acceptance với TRACE-CAG đầy đủ.

---

## 6. Phạm vi nghiên cứu

Đề tài tập trung vào tác vụ gia sư tiếng Anh trong hệ thống LexiLingo — đặc biệt sửa lỗi ngữ pháp, gợi ý diễn đạt, giải thích lỗi, và phản hồi theo trình độ CEFR. Lược đồ trạng thái miền tham số, cho phép áp dụng sang các miền khác (trợ lý pháp lý, phân tích tài chính, agent workflow) mà không thay đổi kiến trúc cốt lõi.

**Phạm vi kỹ thuật bao gồm:**
- Bộ điều khiển TRACE Gate (L0/L1/L2) và thuật toán định tuyến phân cấp
- Chứng chỉ PCC với 8 vị từ và kiểm tra cứng
- Module SCAR-L1 với vector trôi δ, điểm rủi ro ρ, và engine vá slot được chứng nhận
- Fingerprinting phân tầng giới hạn ngân sách
- Vòng đời ô nhớ L1: thăng cấp, vô hiệu, trim theo hỗ trợ và lịch sử hit an toàn
- Monitor trôi thích nghi và cơ chế co ngưỡng an toàn

**Đề tài không bao gồm:** Huấn luyện mô hình nền LLM mới, tái sử dụng runtime KV/prefix cache ở cấp GPU (có thể tích hợp như extension tương lai).

---

## 7. Tính khả thi

Hệ thống thực nghiệm TRACE-CAG đã được xây dựng với các thành phần: LangGraph pipeline, cache gate, parallel KG expansion, hybrid retrieval, và fallback mechanism. Tập TRACE-DriftBench gồm 20 cụm kiểm tra (122 biến thể) đã có kết quả baseline và ablation đầy đủ.

Phần nghiên cứu còn lại tập trung vào: chuẩn hóa và tài liệu hóa công thức PCC và SCAR, xây dựng monitor trôi thích nghi, phân tích chi tiết các trường hợp biên, và mở rộng sang miền thứ hai để kiểm tra tính tổng quát của lược đồ tham số.

Chi phí tính toán được kiểm soát tốt: định tuyến L1 overhead 1.2ms, cho phép thực nghiệm hiệu quả trên môi trường cục bộ và cloud sẵn có của dự án.

---

## 8. Kế hoạch thực hiện dự kiến

**Tuần 1–3:** Khảo sát các hướng caching trong hệ thống LLM (CAG, semantic cache, vCache, ContextCache, TVCACHE); phân tích state drift trong gia sư tiếng Anh; xác định các chiều trôi cần đưa vào PCC.

**Tuần 4–5:** Xây dựng baseline không có bộ điều khiển rủi ro (L2-only, exact cache, semantic cache) làm mốc so sánh; thiết lập pipeline đo lường chỉ số.

**Tuần 6–8:** Hình thức hóa lược đồ trạng thái $x_D$ và artifact $m$; hoàn thiện 8 vị từ PCC; thiết kế vector trôi δ và điểm rủi ro ρ cho SCAR-L1; định nghĩa TRACE-DriftBench với các danh mục và nhãn.

**Tuần 9–11:** Tích hợp đầy đủ TRACE Gate (L0/L1/L2), SCAR-L1, engine vá slot được chứng nhận, và vòng đời ô nhớ L1 vào runtime thực tế; kiểm tra ngân sách fingerprinting.

**Tuần 12–13:** Đánh giá thực nghiệm trên TRACE-DriftBench; đo routing overhead (bảng phân tách theo thành phần); thực nghiệm trôi phân phối với co ngưỡng thích nghi; phân tích ablation (không PCC, không phạm vi đồ thị, không SCAR).

**Tuần 14–15:** Hoàn thiện báo cáo khóa luận, tổng hợp kết quả, chuẩn bị bảo vệ.

---

## 9. Đóng góp dự kiến

**Đóng góp 1 — Hình thức hóa tái sử dụng dưới trôi trạng thái:** Định nghĩa bộ yêu cầu-trạng thái $x_D$ và artifact $m$ theo miền tham số; phân biệt rõ tái sử dụng an toàn, tái sử dụng không an toàn, tái sử dụng có thể vá, và tái dựng.

**Đóng góp 2 — Chứng chỉ PCC:** Cổng chấp nhận cứng theo 8 vị từ bao phủ toàn bộ chiều trôi nguy hiểm, biến quyết định cache từ heuristic khóa hoặc điểm tương đồng thành chứng nhận trạng thái tường minh.

**Đóng góp 3 — Fingerprinting giới hạn ngân sách và SCAR-L1:** Phân tách rõ chi phí fingerprinting theo thành phần; engine vá slot được chứng nhận (không viết lại ngữ nghĩa) tăng admissible recall mà không vi phạm ngân sách an toàn.

**Đóng góp 4 — Ngưỡng thích nghi dưới trôi phân phối:** Thay thế ngưỡng cố định bằng co ngưỡng và tạm dừng thăng cấp khi monitor phát hiện dịch chuyển phân phối; TRACE-CAG không yêu cầu phân phối traffic không đổi.

**Đóng góp 5 — TRACE-DriftBench và kết quả thực nghiệm:** Giao thức đánh giá theo cụm với nhãn route và an toàn; TRACE-CAG đầy đủ đạt 100% safe reuse precision, 100% admissible recall, 0% unsafe acceptance, và 100% route accuracy đồng thời — là phương pháp duy nhất đạt cả bốn chỉ số — với overhead định tuyến L1 chỉ 1.2ms trung bình.

---

## 10. Kết luận

TRACE-CAG giải quyết mâu thuẫn giữa độ trễ và tính chính xác cho hệ thống giáo dục dùng LLM bằng cách coi tái sử dụng cache là bài toán kiểm tra khả năng chấp nhận có chứng nhận, không phải bài toán đo tương đồng. PCC và SCAR-L1 cùng nhau đảm bảo không có artifact không an toàn nào được chấp nhận, trong khi định tuyến theo phạm vi đồ thị phục hồi toàn bộ surface an toàn mà exact cache bỏ qua. Ngưỡng thích nghi và monitor trôi đảm bảo hành vi an toàn không chỉ trên tập hiệu chỉnh mà cả trong triển khai thực tế. Đây là hướng nghiên cứu hệ thống (systems-oriented) giàu tính khả thi và ứng dụng thực tiễn cao trong cả lĩnh vực gia sư ngôn ngữ lẫn các hệ thống sinh văn bản có căn cứ tổng quát hơn.
