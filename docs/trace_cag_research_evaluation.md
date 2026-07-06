# ĐÁNH GIÁ NGHIÊN CỨU TRACE-CAG

## 1. Kết luận tổng quan

TRACE-CAG là một nghiên cứu có ý tưởng tốt, đặt đúng một vấn đề thực tế và có cấu trúc kiến trúc tương đối rõ ràng. Điểm nổi bật nhất của nghiên cứu là chuyển trọng tâm từ câu hỏi truyền thống của RAG — “cần truy xuất bằng chứng nào?” — sang một câu hỏi khác:

> “Một artifact đã được tạo trước đó có còn phù hợp và an toàn để tái sử dụng trong trạng thái hiện tại hay không?”

Nghiên cứu đề xuất kiến trúc phân tầng gồm:

- **L0 – Exact reuse:** tái sử dụng khi truy vấn và trạng thái tương ứng gần như trùng khớp.
- **L1 – Concept-state near-hit reuse:** tái sử dụng gần đúng dựa trên intent, concept, graph neighborhood và profile state.
- **L2 – Graph-grounded reconstruction:** xây dựng lại câu trả lời từ bằng chứng khi không thể tái sử dụng an toàn.

Nhìn chung, nghiên cứu:

- có tính mới ở cấp độ **framework, system design và problem formulation**;
- có khả năng ứng dụng tốt trong trợ giảng cá nhân hóa, chatbot có trạng thái, agent và hệ thống adaptive generation;
- nhưng bằng chứng thực nghiệm hiện tại chưa đủ mạnh để xác nhận đầy đủ đóng góp cốt lõi;
- đặc biệt, thành phần L1 và PCC — phần được xem là trung tâm của nghiên cứu — chưa được đánh giá trên một benchmark đủ phù hợp.

Đánh giá tổng quát:

| Hạng mục | Đánh giá |
|---|---:|
| Problem formulation | 8/10 |
| Ý tưởng kiến trúc | 7.5/10 |
| Tính mới thuật toán | 5.5/10 |
| Tính mới hệ thống | 7/10 |
| Formalization | 7/10 |
| Thực nghiệm | 5/10 |
| Baseline | 4.5/10 |
| Reproducibility | 6/10 |
| Khả năng ứng dụng | 8/10 |
| Mức độ hoàn thiện tổng thể | 6.5/10 |

---

## 2. Điểm mạnh của nghiên cứu

### 2.1. Bài toán có giá trị thực tế

State drift là một vấn đề thực tế trong các hệ thống sinh nội dung có trạng thái. Hai truy vấn có thể giống nhau về mặt từ ngữ nhưng yêu cầu đầu ra khác nhau nếu:

- intent của người dùng thay đổi;
- trình độ hoặc profile thay đổi;
- trạng thái bài học thay đổi;
- policy hoặc dữ liệu đã được cập nhật;
- artifact cũ hết hạn hoặc được tạo từ phiên bản hệ thống trước đó.

TRACE-CAG không chỉ dùng semantic similarity để quyết định cache hit, mà xây dựng một ranh giới hợp lệ rõ ràng trước khi reuse.

Điểm này đặc biệt phù hợp với:

- hệ thống học tập cá nhân hóa;
- trợ giảng ngoại ngữ;
- chatbot có session memory;
- agent sử dụng tool;
- hệ thống có policy hoặc dữ liệu thay đổi theo thời gian;
- hệ thống cần kiểm soát cache staleness.

### 2.2. Kiến trúc L0–L1–L2 hợp lý

Cấu trúc ba tầng tương đối trực quan:

- L0 tối ưu cho truy vấn lặp lại hoàn toàn;
- L1 khai thác các near-hit có khả năng tái sử dụng;
- L2 là correctness backstop khi state đã thay đổi hoặc không đủ bằng chứng để reuse.

So với cache nhị phân thông thường, TRACE-CAG bổ sung một vùng trung gian giữa exact hit và full reconstruction. Đây là điểm hợp lý cả về mặt hệ thống lẫn nghiên cứu.

### 2.3. Có ranh giới reuse rõ ràng

PCC kiểm tra các yếu tố như:

- intent consistency;
- concept consistency;
- level compatibility;
- freshness;
- profile epoch;
- version compatibility.

Điểm mạnh ở đây là cache hit không còn chỉ là một phép so khớp chuỗi hoặc embedding, mà là một quyết định về tính hợp lệ của artifact trong trạng thái hiện tại.

### 2.4. Có formalization tương đối tốt

Nghiên cứu không dừng ở mô tả kiến trúc mà đưa ra:

- hard compatibility constraints;
- soft drift vector;
- reuse risk;
- expected-loss decision;
- unsafe-acceptance budget;
- threshold calibration;
- promotion policy;
- invalidation policy;
- fallback rule.

Điều này giúp nghiên cứu có nền tảng học thuật rõ hơn và tránh bị xem như một pipeline triển khai đơn thuần.

### 2.5. Có tư duy an toàn bất đối xứng

Nghiên cứu ưu tiên:

> false negative tốt hơn false positive.

Nghĩa là:

- từ chối reuse nhầm chỉ làm tăng latency;
- chấp nhận reuse sai có thể trả về nội dung stale, sai policy hoặc không phù hợp profile.

Đây là một lựa chọn hợp lý đối với các hệ thống cá nhân hóa hoặc grounded generation.

### 2.6. Có cơ chế lifecycle cho cache

Nghiên cứu đề cập đến:

- promotion;
- versioning;
- invalidation;
- TTL;
- graph version;
- policy version;
- profile epoch;
- reliability history.

Đây là điểm mạnh vì nhiều nghiên cứu cache chỉ tập trung lookup nhưng chưa xử lý rõ vòng đời của artifact khi hệ thống thay đổi.

### 2.7. Minh bạch về giới hạn

Nghiên cứu đã chủ động thừa nhận:

- L1 chưa được kích hoạt trong benchmark public QA;
- public QA chỉ là transfer stress test;
- proxy baseline không phải reproduction chính thức;
- PCC drift benchmark chưa hoàn chỉnh;
- kết quả vẫn mang tính preliminary.

Sự minh bạch này giúp paper đáng tin hơn, dù đồng thời cũng bộc lộ phần thực nghiệm còn thiếu.

### 2.8. Có quá trình audit benchmark

Tác giả đã phát hiện và sửa:

- mode-routing branch không hoạt động;
- context-construction làm mất gold evidence;
- evidence budget của rapid mode bị thiếu;
- lỗi tương tự xuất hiện trên nhiều dataset.

Việc audit này cho thấy tác giả có kiểm tra hệ thống, thay vì chỉ báo cáo kết quả cuối mà không điều tra nguyên nhân.

---

## 3. Tính mới của nghiên cứu

### 3.1. Kết luận về tính mới

TRACE-CAG **có tính mới**, nhưng tính mới chủ yếu thuộc nhóm:

- system novelty;
- framework novelty;
- problem formulation novelty;
- architectural integration novelty.

Nghiên cứu chưa thể hiện một thuật toán nền tảng hoàn toàn mới ở mức độc lập với các thành phần đã có.

### 3.2. Điểm mới đáng bảo vệ nhất

Điểm mới mạnh nhất là tổ hợp:

> Graph-local reusable artifacts + profile/state compatibility gate + calibrated fallback giữa exact reuse, near-hit reuse và full reconstruction.

Cụ thể:

1. Graph không chỉ được dùng cho retrieval.
2. Graph còn được dùng để tổ chức vùng tái sử dụng.
3. Artifact được gắn với concept-state neighborhood.
4. PCC quyết định artifact có còn hợp lệ không.
5. TRACE Gate quyết định dừng ở L0, thử L1 hay chuyển sang L2.
6. Fallback được formalize như một quyết định expected loss.

### 3.3. Điểm mới không nằm ở từng thành phần riêng lẻ

Các ý tưởng sau đã xuất hiện trong các hướng nghiên cứu khác:

- semantic cache;
- verified cache;
- context-aware cache;
- state validation;
- cache invalidation;
- graph retrieval;
- graph memory;
- selective retrieval;
- IRCoT;
- evidence verification;
- threshold calibration.

Vì vậy, không nên tuyên bố rằng tất cả các cơ chế này đều do TRACE-CAG phát minh.

Tính mới nên được mô tả là:

> TRACE-CAG kết hợp graph-local memory organization với state-compatible admissibility và một routing policy phân tầng để kiểm soát reuse trong grounded generation dưới state drift.

### 3.4. Claim nên dùng

Một claim an toàn:

> TRACE-CAG introduces an application-level reuse controller that organizes reusable grounded-generation artifacts by graph-local concept state and admits them through an explicit profile-state compatibility boundary.

### 3.5. Claim nên tránh

Không nên viết:

> TRACE-CAG is the first state-aware cache system.

Claim này quá rộng và dễ bị phản biện bởi các nghiên cứu semantic cache, context-aware cache, verified cache và stateful tool cache.

---

## 4. Vấn đề cốt lõi của nghiên cứu

### 4.1. Đóng góp chính chưa được thực nghiệm đầy đủ

Đây là hạn chế nghiêm trọng nhất.

L1 được mô tả là phần kiến trúc chính của TRACE-CAG, nhưng trong benchmark public QA:

- L1 hit rate bằng 0%;
- các truy vấn độc lập và không tạo topic cluster;
- gains về cache chủ yếu đến từ L0 exact reuse;
- PCC chưa được đánh giá đầy đủ trong workload có drift thực tế.

Do đó, kết quả giảm latency từ khoảng vài giây xuống vài mili giây mới chỉ chứng minh:

> exact cache nhanh hơn chạy lại toàn bộ LLM pipeline.

Điều này đúng nhưng không phải đóng góp mới mạnh.

Reviewer có thể đặt câu hỏi:

> Nếu L1 và PCC là đóng góp trung tâm, tại sao thí nghiệm chính không đánh giá được L1?

### 4.2. Khoảng cách giữa claim và benchmark

Motivation chính của paper là:

- learner state;
- CEFR level;
- progress;
- intent;
- tutoring policy;
- profile drift.

Nhưng benchmark chính lại là:

- HotpotQA;
- 2WikiMultihopQA;
- MuSiQue.

Các dataset này phù hợp để đánh giá multi-hop QA, retrieval và answer generation, nhưng không trực tiếp đánh giá:

- level compatibility;
- progress state;
- profile evolution;
- pedagogical policy;
- personalized response reuse;
- state-aware invalidation.

Vì vậy có một khoảng cách rõ giữa:

- bài toán được tuyên bố;
- hệ thống được thiết kế;
- dữ liệu được dùng để đánh giá.

### 4.3. Drift-probe pilot quá nhỏ

Drift probe hiện tại có quy mô nhỏ và mang tính kiểm soát.

Các rủi ro:

- số mẫu quá ít;
- threshold có thể được tune sát với chính probe;
- rule và test case có thể đồng thiết kế;
- không có unseen test set độc lập;
- không có confidence interval;
- không có human-written paraphrase;
- không có cross-domain evaluation.

Claim “zero incorrect reuse” cần được viết lại thành:

> Không quan sát thấy incorrect reuse trên tập pilot hiện tại.

Không nên diễn giải như một bảo đảm an toàn tổng quát.

---

## 5. Hạn chế về baseline

### 5.1. Proxy baseline không phải reproduction chính thức

GraphRAG proxy và HippoRAG proxy sử dụng cùng benchmark harness và chỉ thay đổi ranker hoặc mode.

Điều này có ích cho relative ablation, nhưng không đủ để kết luận:

> TRACE-CAG vượt qua HippoRAG hoặc GraphRAG nói chung.

Cách viết phù hợp hơn:

> TRACE-CAG outperformed the HippoRAG-style proxy under the matched benchmark harness.

### 5.2. Baseline chưa trực tiếp kiểm tra claim về reuse

Claim chính của TRACE-CAG liên quan đến state-compatible reuse, nhưng baseline chủ yếu thiên về retrieval.

Nên bổ sung:

1. Exact cache only.
2. Embedding semantic cache.
3. Semantic cache với fixed threshold.
4. Semantic cache với calibrated threshold.
5. Context-aware cache.
6. Profile-concatenated embedding cache.
7. Graph-bucket cache không có PCC.
8. PCC không dùng graph.
9. Full TRACE-CAG.
10. Always reconstruct.
11. Oracle routing.

Các baseline này phù hợp với contribution của nghiên cứu hơn GraphRAG hoặc HippoRAG đơn thuần.

---

## 6. Thiếu ablation cốt lõi

TRACE-CAG có nhiều thành phần:

- graph bucket;
- concept-state fingerprint;
- PCC hard gate;
- risk score;
- freshness;
- profile epoch;
- reliability history;
- SCAR-L1;
- patch action;
- evidence hash;
- Selective IRCoT;
- bridge contract.

Hiện chưa có ablation đầy đủ để xác định đóng góp của từng thành phần.

Các câu hỏi cần trả lời:

- Không dùng graph bucket thì unsafe reuse thay đổi thế nào?
- Chỉ dùng embedding similarity thì sao?
- Bỏ intent constraint có tăng false hit không?
- Bỏ level constraint có tạo lỗi personalized response không?
- Bỏ freshness và profile epoch có làm tăng stale reuse không?
- Hard gate quan trọng hơn soft risk hay ngược lại?
- Patch thực sự tốt hơn full reconstruction bao nhiêu?
- L1 overhead là bao nhiêu?
- Khi knowledge graph thiếu hoặc nhiễu, hiệu quả giảm thế nào?

### Ablation nên thực hiện

| Variant | Mục tiêu |
|---|---|
| Exact cache | Đo lợi ích L0 |
| Semantic cache | So sánh với near-hit cơ bản |
| Graph bucket only | Đo giá trị graph organization |
| PCC only | Đo giá trị state gate |
| Graph + PCC | Đo tương tác giữa hai thành phần |
| Full TRACE-CAG | Đánh giá hệ thống đầy đủ |
| Full minus freshness | Đo stale reuse |
| Full minus level | Đo level leakage |
| Full minus intent | Đo action-policy mismatch |
| Full minus profile epoch | Đo ảnh hưởng profile drift |

---

## 7. Hạn chế về kiểm định thống kê

Các benchmark có quy mô nhỏ. Với n = 64:

- một câu đúng hoặc sai đã làm EM thay đổi khoảng 1.56 điểm phần trăm;
- chênh lệch nhỏ có thể chỉ đến từ một hoặc hai mẫu;
- không đủ cơ sở để tuyên bố hệ thống vượt baseline nếu không có kiểm định.

Nên bổ sung:

- paired bootstrap cho EM và F1;
- McNemar test cho exact match;
- bootstrap confidence interval cho latency;
- nhiều random seeds;
- repeated runs;
- mean ± standard deviation;
- significance markers trong bảng kết quả.

Cách viết claim phù hợp:

> TRACE-CAG achieved slightly higher point estimates under the corrected benchmark, but statistical significance was not established.

---

## 8. Hạn chế về reproducibility và benchmark reliability

Việc tìm thấy nhiều lỗi harness làm giảm độ tin cậy của các kết quả trước đó.

Reviewer có thể hỏi:

- kết quả nào chạy trước fix?
- kết quả nào chạy sau fix?
- bảng nào dùng commit nào?
- dataset sample có thay đổi không?
- prompt có thay đổi không?
- model, temperature, seed có cố định không?
- run nào được chọn để báo cáo?

Nên bổ sung một bảng:

| Run ID | Commit | Dataset | Sample | Seed | Model | Prompt version | Bug status | Validity |
|---|---|---|---:|---:|---|---|---|---|
| Run A | ... | HotpotQA | 20 | 42 | ... | v1 | context bug | invalid |
| Run B | ... | HotpotQA | 64 | 42 | ... | v2 | fixed | valid |
| Run C | ... | 2Wiki | 64 | 42 | ... | v2 | fixed | valid |

Nên chuyển lịch sử audit chi tiết sang appendix. Phần main paper chỉ giữ kết quả cuối cùng đã được xác nhận.

---

## 9. Paper đang có scope quá rộng

Nghiên cứu hiện kết hợp hai hướng lớn.

### Hướng 1: State-compatible cache reuse

Bao gồm:

- L0;
- L1;
- L2;
- PCC;
- TRACE Gate;
- SCAR-L1;
- state drift;
- promotion;
- invalidation;
- profile-aware reuse.

### Hướng 2: Evidence-path reasoning

Bao gồm:

- Selective IRCoT;
- bridge entity;
- re-retrieval;
- evidence contract;
- prover;
- contradiction handling;
- corrective retrieval.

Hai hướng có liên quan, nhưng nếu cùng được trình bày như đóng góp chính, paper dễ bị phân tán.

### Cách xử lý hợp lý

#### Phương án A: Tập trung paper vào reuse

Giữ trọng tâm:

- L0/L1/L2;
- PCC;
- SCAR-L1;
- drift benchmark;
- graph-local memory;
- safe reuse evaluation.

Selective IRCoT chỉ nên được mô tả như một enhancement của L2.

#### Phương án B: Tách thành hai nghiên cứu

- **Bài 1:** TRACE-CAG — state-compatible graph-local reuse.
- **Bài 2:** TraceCAG-Prover — evidence-path contracts for multi-hop QA.

Phương án tách bài sẽ tạo central claim rõ ràng hơn.

---

## 10. Các vấn đề trong formalization

### 10.1. Cost function chưa được operationalize rõ

Nghiên cứu định nghĩa:

\[
J_{\text{reuse}} = c_{\text{reuse}} + \lambda \rho \leq c_{L2}
\]

Nhưng cần làm rõ:

- \(c_{\text{reuse}}\) là latency, token cost, monetary cost hay utility loss?
- \(c_{L2}\) được ước lượng trước khi chạy bằng cách nào?
- \(\lambda\) được chọn dựa trên dữ liệu nào?
- các đại lượng có cùng đơn vị hay không?
- rủi ro của câu trả lời sai được quy đổi sang cost như thế nào?
- công thức này có được dùng trực tiếp trong code hay chỉ là diễn giải lý thuyết?

Nếu implementation thực tế chỉ dùng threshold cố định thì cần nói rõ:

> expected-loss formulation motivates the routing rule, while the current implementation uses calibrated fixed thresholds.

### 10.2. Weight của risk score có vẻ heuristic

Các trọng số như:

- intent: 0.30;
- concept: 0.25;
- entity: 0.20;
- relation: 0.15;
- age: 0.10;

cần được giải thích.

Nên ghi rõ một trong các trường hợp:

- expert-selected heuristic;
- grid search;
- learned logistic regression;
- calibration trên development set;
- Bayesian optimization.

Nếu không có quá trình học, không nên dùng từ “learned” hoặc “optimized”.

### 10.3. Complexity của L1 không hẳn là O(1)

Bucket lookup có thể là O(1), nhưng tổng cost còn có:

- fingerprint extraction;
- graph neighborhood mapping;
- candidate filtering;
- candidate ranking;
- patch validation.

Nên viết:

\[
O(1 + |B|d)
\]

trong đó:

- \(|B|\) là số candidate trong bucket;
- \(d\) là số feature;
- bucket được giới hạn nên chi phí gần hằng số trong triển khai.

### 10.4. Complexity của LLM nên mô tả thận trọng

Không nên chỉ ghi đơn giản LLM inference là \(O(nd^2)\), vì inference còn phụ thuộc:

- prefill;
- decoding;
- attention;
- number of layers;
- KV cache;
- architecture;
- context length;
- output length.

Có thể bỏ công thức này nếu không phải đóng góp chính.

---

## 11. Claim cần giảm mức độ

### Claim quá mạnh

> TRACE-CAG beats HippoRAG.

### Claim phù hợp hơn

> TRACE-CAG outperformed the HippoRAG-style proxy under the matched corrected benchmark harness.

---

### Claim quá mạnh

> SCAR-L1 achieved zero incorrect reuse.

### Claim phù hợp hơn

> No incorrect reuse was observed in the 48-probe pilot.

---

### Claim quá mạnh

> TRACE-CAG is safe under state drift.

### Claim phù hợp hơn

> The pilot results provide preliminary evidence that the proposed gate can reject selected unsafe drift cases.

---

### Claim quá mạnh

> TRACE-CAG has the highest cache-hit rate.

### Claim phù hợp hơn

> TRACE-CAG achieved the highest measured L0 exact-hit rate under the repeated cold/warm benchmark protocol.

---

## 12. Các thí nghiệm nên bổ sung

### 12.1. Clustered L1 benchmark

Mỗi concept nên có nhiều biến thể:

- exact repeat;
- normalized repeat;
- punctuation drift;
- casing drift;
- whitespace drift;
- paraphrase;
- entity replacement;
- relation shift;
- intent shift;
- level shift;
- progress shift;
- answer-target shift;
- freshness drift;
- policy version drift;
- profile epoch drift;
- contradictory evidence.

Metric:

- safe reuse precision;
- admissible recall;
- unsafe acceptance rate;
- patch precision;
- patch recall;
- fallback rate;
- L1 hit rate;
- latency;
- token cost;
- cost-quality trade-off.

### 12.2. Semantic cache comparison

So sánh:

1. Exact cache.
2. Embedding semantic cache.
3. Context-aware semantic cache.
4. Graph bucket only.
5. PCC only.
6. Graph bucket + PCC.
7. Full TRACE-CAG.

Đây là thí nghiệm quan trọng nhất để chứng minh graph và PCC thực sự cần thiết.

### 12.3. PCC component ablation

Bỏ lần lượt:

- intent;
- level;
- concept overlap;
- entity overlap;
- relation compatibility;
- freshness;
- profile epoch;
- evidence hash;
- reliability history.

Đo unsafe acceptance tăng bao nhiêu.

### 12.4. Calibration generalization

Thiết kế:

- calibration trên synthetic drift;
- test trên human-written drift;
- calibration trên tutoring;
- test trên another domain;
- calibration trên một model;
- test trên model khác.

Mục tiêu là kiểm tra threshold có generalize hay không.

### 12.5. Natural tutoring session simulation

Mô phỏng một chuỗi:

1. người học ở A2 hỏi giải thích;
2. làm bài;
3. mắc lỗi;
4. nhận feedback;
5. cải thiện;
6. chuyển sang B1;
7. hỏi lại concept cũ;
8. policy hoặc lesson state thay đổi.

Benchmark này phù hợp trực tiếp với motivation của paper.

### 12.6. Human-written drift benchmark

Nên mời người dùng hoặc annotator tạo:

- paraphrase an toàn;
- biến thể có intent shift;
- biến thể có answer-target shift;
- biến thể ambiguous;
- biến thể có state conflict.

Điều này tránh việc benchmark quá sát với rule được thiết kế.

### 12.7. Robustness với graph noise

Thử:

- xóa node;
- xóa edge;
- thêm edge sai;
- concept mapping sai;
- neighborhood bị quá rộng;
- neighborhood bị quá hẹp.

Đo:

- L1 precision;
- fallback rate;
- answer quality;
- unsafe acceptance.

### 12.8. Cost-quality Pareto analysis

Vẽ hoặc báo cáo:

- latency;
- token cost;
- monetary cost;
- safe reuse coverage;
- unsafe acceptance;
- answer quality.

Mục tiêu là chứng minh TRACE-CAG tạo trade-off tốt hơn baseline.

---

## 13. Cấu trúc paper nên chỉnh lại

Một cấu trúc hợp lý hơn:

### 1. Introduction

- vấn đề reuse dưới state drift;
- khoảng trống của exact cache và semantic cache;
- central claim;
- 3–4 contribution chính.

### 2. Related Work

- CAG và prompt/KV caching;
- semantic và context-aware cache;
- stateful cache;
- graph retrieval và graph memory;
- adaptive generation.

### 3. Problem Formulation

- request state;
- artifact state;
- safe reuse;
- unsafe reuse;
- decision space L0/L1/L2.

### 4. TRACE-CAG Method

- graph-local memory;
- fingerprint;
- PCC;
- TRACE Gate;
- promotion;
- invalidation;
- patch.

### 5. Experimental Setup

- clustered benchmark;
- drift benchmark;
- public QA auxiliary benchmark;
- baselines;
- metrics;
- statistics.

### 6. Results

- L1 safe reuse;
- drift safety;
- latency;
- ablation;
- public QA transfer.

### 7. Analysis

- failure cases;
- graph noise;
- calibration;
- cost-quality trade-off.

### 8. Limitations

- cold start;
- KG dependence;
- threshold generalization;
- benchmark size;
- domain dependence.

### 9. Conclusion

- claim ở mức vừa phải;
- nêu rõ preliminary hoặc validated scope.

---

## 14. Nên rút gọn contribution

Hiện paper có quá nhiều contribution. Nên rút còn 3 hoặc 4 contribution rõ nhất.

Ví dụ:

1. **Problem formulation:** formalize safe artifact reuse under profile and task-state drift.
2. **Method:** propose a hierarchical L0/L1/L2 reuse controller with graph-local memory and PCC.
3. **Calibration:** define a risk-aware fallback boundary under an unsafe-acceptance budget.
4. **Evaluation:** introduce a clustered drift benchmark and show the safe reuse–latency trade-off.

Selective IRCoT-Prover nên chuyển thành:

- secondary enhancement;
- appendix;
- hoặc paper riêng.

---

## 15. Hướng chỉnh sửa ưu tiên

### Mức ưu tiên 1 — bắt buộc

1. Xây benchmark thực sự kích hoạt L1.
2. Bổ sung semantic cache baseline.
3. Tách calibration và test set.
4. Bổ sung PCC ablation.
5. Giảm mức độ claim.
6. Báo cáo confidence interval và significance.
7. Làm rõ proxy baseline.
8. Làm rõ kết quả nào hợp lệ sau bug fix.

### Mức ưu tiên 2 — nên làm

1. Bổ sung human-written drift.
2. Kiểm tra graph noise.
3. Báo cáo L1 overhead.
4. Báo cáo cost-quality Pareto.
5. Rút gọn phần benchmark audit.
6. Tập trung paper vào reuse hoặc tách Prover.

### Mức ưu tiên 3 — nâng chất lượng paper

1. Public dataset hoặc benchmark artifact.
2. Reproducibility checklist.
3. Commit hash cho từng run.
4. Failure case analysis.
5. Cross-domain test.
6. Cross-model test.
7. Longitudinal user-session simulation.

---

## 16. Đánh giá theo góc nhìn reviewer

### Điểm có thể giúp paper được nhận

- bài toán có giá trị thực tế;
- positioning khá rõ;
- kiến trúc dễ hiểu;
- có formalization;
- có lifecycle semantics;
- có audit và minh bạch;
- phù hợp với adaptive generation;
- code hoặc artifact có thể tăng reproducibility.

### Điểm có thể khiến paper bị từ chối

- contribution chính chưa được đánh giá trực tiếp;
- L1 hit rate bằng 0 trong benchmark chính;
- benchmark không khớp với motivation;
- drift probe quá nhỏ;
- baseline không đủ phù hợp;
- proxy không phải reproduction độc lập;
- thiếu significance test;
- nhiều bug harness làm kết quả khó theo dõi;
- scope quá rộng;
- một số claim mạnh hơn bằng chứng;
- nhiều cơ chế nhưng thiếu ablation.

### Khả năng đánh giá

Ở trạng thái hiện tại:

> Ý tưởng có thể đạt weak accept, nhưng toàn paper có nguy cơ weak reject vì empirical validation chưa đủ mạnh cho central claim.

Sau khi bổ sung clustered L1 benchmark, semantic cache baselines, PCC ablation và kiểm định thống kê:

> Paper có thể trở thành một system paper tương đối thuyết phục về safe state-compatible reuse.

---

## 17. Kết luận cuối cùng

TRACE-CAG không phải là một nghiên cứu thiếu tính mới. Nghiên cứu có một hướng đóng góp hợp lý:

> tổ chức reusable artifacts bằng graph-local concept state, sau đó kiểm soát reuse bằng profile-state compatibility và calibrated fallback.

Tuy nhiên, ở phiên bản hiện tại, nghiên cứu vẫn giống:

> một framework mới có bằng chứng thực nghiệm sơ bộ,

hơn là:

> một phương pháp mới đã được xác nhận đầy đủ.

Điểm cần sửa quan trọng nhất là làm cho phần thực nghiệm bám sát central claim. Cụ thể:

- benchmark phải tạo được L1 near-hit;
- phải đo safe reuse dưới state drift;
- phải so sánh với semantic cache;
- phải ablate PCC;
- phải tách calibration và test;
- phải báo cáo uncertainty và significance;
- phải giảm mức độ claim;
- phải làm rõ giới hạn của proxy baseline.

Sau khi hoàn thiện các phần này, TRACE-CAG có thể được định vị rõ hơn như một framework cho:

- state-compatible reuse;
- graph-local reusable memory;
- adaptive grounded generation;
- personalized AI systems dưới state drift.
