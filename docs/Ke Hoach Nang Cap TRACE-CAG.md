# **KẾ HOẠCH NÂNG CẤP VÀ THỰC THI THỰC NGHIỆM TRACE-CAG**

Tài liệu này hướng dẫn chi tiết các bước chuyển đổi nghiên cứu **TRACE-CAG** từ một bài báo tập trung vào khung kiến trúc (Framework-heavy) thành một bài báo nghiên cứu hệ thống thực nghiệm mạnh mẽ (Strong Empirical System Paper). Mục tiêu là giúp công trình của bạn có đủ sức nặng khoa học để cạnh tranh trực tiếp với các bài báo hàng đầu như HippoRAG, GraphRAG, LightRAG hay vCache tại các hội nghị AI lớn (ACL, EMNLP, NeurIPS, KDD).

## **1\. KIẾN THIẾT LẠI DATASET TIÊU CHUẨN (BENCHMARKING)**

Việc sử dụng tập dữ liệu tự chế đóng (TRACE-DriftBench) thường khiến Reviewer nghi ngờ về tính khách quan. Chúng ta sẽ đưa **TRACE-CAG** vào "đấu trường" bằng cách chuyển đổi các bộ dữ liệu công khai nổi tiếng và chủ động cấy (inject) các yếu tố **State Drift**.

### **1.1. Lựa chọn tập dữ liệu tiêu chuẩn quốc tế**

Chúng ta sẽ chọn hai bộ dữ liệu đa bước (Multi-hop Reasoning) kinh điển vì bản chất của chúng dựa trên các kết nối đồ thị văn bản:

1. **HotpotQA (Validation Set):** Phù hợp để mô phỏng drift tri thức theo thực thể và quan hệ địa phương.  
2. **MuSiQue (Validation Set):** Chứa các chuỗi lập luận phức tạp hơn, rất thích hợp để kiểm thử khả năng định tuyến vùng đồ thị ![][image1] (Graph-local memory cells).

### **1.2. Quy trình cấy State Drift tự động (Drift Perturbation Protocol)**

Bạn sẽ viết một mã nguồn Python để tự động biến đổi (mutate) các mẫu dữ liệu gốc từ HotpotQA/MuSiQue thành các biến thể đại diện cho các mức độ Drift khác nhau:

\[Mẫu gốc HotpotQA/MuSiQue\]  
           │  
           ├───\> (Không biến đổi) ───────────────\> \[Control Set\] (Kỳ vọng: L0/L1 Hit)  
           │  
           ├───\> (Dùng LLM Paraphrase) ──────────\> \[Paraphrase Drift Set\] (Kỳ vọng: L1 Patch)  
           │  
           ├───\> (Sửa đổi giá trị tri thức/KG) ──\> \[Evidence Drift Set\] (Kỳ vọng: L2 Rebuild)  
           │  
           └───\> (Thay đổi vai trò/CEFR Level) ──\> \[Profile Drift Set\] (Kỳ vọng: L2 Rebuild)

* **Control Set (No Drift):** Giữ nguyên câu hỏi và văn bản gốc. (Kỳ vọng: L0/L1 reuse trực tiếp).  
* **Paraphrase Drift Set:** Sử dụng LLM viết lại câu hỏi gốc nhưng giữ nguyên thực thể và quan hệ đích. (Kỳ vọng: Vượt qua PCC, đi vào luồng SCAR-L1 Patch/Reuse).  
* **Evidence Drift Set (Tri thức lỗi thời):** Sửa đổi trực tiếp một thông tin thực tế trong văn bản bổ trợ (ví dụ: Thay đổi năm sinh của một nhân vật hoặc thay đổi kết quả trận đấu) và tăng chỉ số phiên bản đồ thị (![][image2]). (Kỳ vọng: Cổng PCC phát hiện lệch mã hash phiên bản đồ thị EvidenceOK \= False ![][image3] Bắt buộc nhảy xuống L2 Reconstruction).  
* **Profile Drift Set (Lệch vai trò/ngữ cảnh):** Chèn thêm thuộc tính điều kiện người dùng ![][image4] (ví dụ: Đổi vai trò từ *Kỹ sư* sang *Học sinh* hoặc đổi mức độ CEFR yêu cầu giải thích). (Kỳ vọng: Cổng PCC phát hiện ProfileOK \= False ![][image3] Lập tức từ chối cache).

## **2\. HỆ THỐNG CHỈ SỐ ĐO LƯỜNG CHUẨN MỰC (METRICS)**

Để bài báo có tính thuyết phục cao, bạn cần báo cáo các nhóm chỉ số rõ ràng và sòng phẳng:

### **2.1. Nhóm chỉ số An toàn & Định tuyến (Safety & Routing Metrics)**

* **Unsafe Acceptance Rate (UAR) ![][image5]:** Tỉ lệ chấp nhận cache bị lỗi thời hoặc không tương thích trạng thái. Mục tiêu:  
  ![][image6]  
* **Admissible Recall ![][image7]:** Tỉ lệ tái sử dụng thành công trên tổng số các trường hợp cache thực sự an toàn.  
* **Route Accuracy ![][image7]:** Tỉ lệ định tuyến chính xác tuyệt đối vào các tầng (![][image8], ![][image9], ![][image10], ![][image11]) dựa trên nhãn Oracle của Dataset.

### **2.2. Nhóm chỉ số Chất lượng nội dung sinh ra (Generation Quality)**

Reviewer sẽ lo ngại việc vá lỗi (![][image10]) bằng slot-filling làm giảm chất lượng hoặc gây mất tự nhiên cho văn bản. Hãy đo đạc trực tiếp trên câu trả lời cuối cùng:

* **Token-Level F1-Score / ROUGE-L:** Đo độ tương đồng giữa câu trả lời được vá (![][image10]) và câu trả lời sinh mới hoàn chỉnh từ ![][image11].  
* **BERTScore (F1):** Đo độ tương đồng ngữ nghĩa sâu để chứng minh việc vá template không làm mất đi ngữ nghĩa của câu trả lời gốc.

### **2.3. Nhóm chỉ số Hệ thống & Chi phí (Efficiency & Cost Metrics)**

* **Mean Routing Overhead (![][image12]) ![][image5]:** Tổng thời gian chạy của bộ định tuyến (Fingerprinting \+ PCC \+ SCAR-L1).  
* **End-to-End Latency Speedup ![][image7]:** Hệ số tăng tốc độ trễ toàn trình so với luồng ![][image11] thuần túy.  
* **Token/API Cost Savings (%) ![][image7]:** Lượng tài nguyên tài chính/token tiết kiệm được khi không phải gọi mô hình lớn sinh lại văn bản ở tầng ![][image11].

## **3\. CHIẾN LƯỢC TOÀN DIỆN VỚI GROQ API TRÊN MACBOOK INTEL I9**

Dù sở hữu MacBook Intel i9 (16GB \- 32GB RAM), việc chạy cục bộ (local) các mô hình lớn như Llama-3-70B thông qua Ollama sẽ khiến CPU bị quá nhiệt (overheat), nghẽn I/O và làm chậm quá trình thu thập thực nghiệm. Sử dụng **Groq API miễn phí** là giải pháp cứu cánh tuyệt vời, cung cấp tốc độ cực cao (300 \- 500 tokens/s).

### **3.1. Phân bổ kiến trúc mô hình tối ưu**

Để vượt qua các giới hạn nghiêm ngặt về Rate Limit của Groq (Requests Per Minute \- RPM, Requests Per Day \- RPD) trong phiên bản miễn phí, ta phân bổ như sau:

| Tác vụ hệ thống | Mô hình sử dụng | Phương thức tối ưu hóa |
| :---- | :---- | :---- |
| **Local Operations** (Graph manipulation) | Python networkx cục bộ | Chạy trực tiếp trên RAM, không tiêu tốn GPU/CPU lớn. |
| **Tier-1 Cheap Fingerprinting** | llama3-8b-8192 | Ép cấu trúc đầu ra JSON cực ngắn để giảm thiểu số lượng Output tokens. |
| **L2 Rebuild / Reconstruction** | llama3-70b-8192 hoặc mixtral-8x7b-32768 | Chỉ gọi khi L0 và L1 bị từ chối bởi PCC. |
| **Oracle Evaluation / LLM Judge** | llama3-70b-8192 | Chạy bất đồng bộ, gom cụm (batching) để tránh kích hoạt chặn API. |

### **3.2. Mã nguồn Python tối ưu hóa: Tránh quá nhiệt & Vượt giới hạn API Rate Limit**

Sử dụng thư viện httpx và cơ chế bất đồng bộ asyncio để điều phối tiến trình một cách mượt mà, đồng thời áp dụng thuật toán **Exponential Backoff với Jitter** kết hợp khống chế luồng bằng **Semaphore** để không bị Groq chặn API 429 Too Many Requests.

\# \-\*- coding: utf-8 \-\*-  
"""  
Mã nguồn điều phối gọi API Groq bất đồng bộ, khống chế Rate Limit  
và tối ưu hiệu năng trên MacBook Intel i9.  
"""  
import asyncio  
import httpx  
import random  
import time  
from typing import Dict, Any

\# Cấu hình API Groq miễn phí  
GROQ\_API\_URL \= "\[https://api.groq.com/openai/v1/chat/completions\](https://api.groq.com/openai/v1/chat/completions)"  
API\_KEYS \= \["gsk\_key\_1\_placeholder", "gsk\_key\_2\_placeholder"\]  \# Cơ chế xoay vòng nhiều API keys nếu cần

\# Khống chế số lượng request đồng thời gửi lên Groq (Semaphore)  
\# Đặt giới hạn nhỏ (2-3) để bảo vệ API Rate Limit (RPM) và không làm nóng máy Intel i9  
sem \= asyncio.Semaphore(3)

async def call\_groq\_with\_backoff(  
    payload: Dict\[str, Any\],   
    key\_index: int \= 0,   
    max\_retries: int \= 5  
) \-\> Dict\[str, Any\]:  
    """  
    Hàm gọi API Groq bất đồng bộ sử dụng thuật toán Exponential Backoff \+ Jitter  
    để xử lý lỗi Rate Limit (HTTP 429\) một cách sòng phẳng.  
    """  
    async with sem:  
        current\_key \= API\_KEYS\[key\_index % len(API\_KEYS)\]  
        headers \= {  
            "Authorization": f"Bearer {current\_key}",  
            "Content-Type": "application/json"  
        }  
          
        for attempt in range(max\_retries):  
            try:  
                async with httpx.AsyncClient(timeout=30.0) as client:  
                    response \= await client.post(GROQ\_API\_URL, json=payload, headers=headers)  
                      
                    if response.status\_code \== 200:  
                        return response.json()  
                      
                    \# Nếu gặp lỗi Rate Limit (429) hoặc lỗi máy chủ (5xx)  
                    elif response.status\_code in \[429, 500, 503\]:  
                        \# Tính toán thời gian chờ tăng dần theo cấp số nhân kết hợp nhiễu ngẫu nhiên (Jitter)  
                        wait\_time \= (2 \*\* attempt) \+ random.uniform(0.1, 1.0)  
                        await asyncio.sleep(wait\_time)  
                    else:  
                        \# Các mã lỗi HTTP khác không cần thử lại  
                        response.raise\_for\_status()  
                          
            except (httpx.RequestError, httpx.HTTPStatusError):  
                if attempt \== max\_retries \- 1:  
                    raise  
                wait\_time \= (2 \*\* attempt) \+ random.uniform(0.1, 1.0)  
                await asyncio.sleep(wait\_time)  
                  
        raise RuntimeError("Đã vượt quá số lần thử lại tối đa do lỗi Rate Limit.")

async def process\_batch\_experiments(dataset\_samples: list):  
    """  
    Hàm điều phối chạy thử nghiệm hàng loạt mẫu dữ liệu song song một cách có kiểm soát.  
    """  
    tasks \= \[\]  
    for sample in dataset\_samples:  
        \# Chuẩn bị payload định tuyến siêu nhẹ bằng Llama-3-8B  
        payload \= {  
            "model": "llama3-8b-8192",  
            "messages": \[  
                {"role": "system", "content": "You are a light JSON classifier."},  
                {"role": "user", "content": f"Extract intent and concept for: {sample\['question'\]}"}  
            \],  
            "response\_format": {"type": "json\_object"}  
        }  
        tasks.append(call\_groq\_with\_backoff(payload))  
          
    \# Chạy song song bất đồng bộ, bảo vệ an toàn cho CPU Intel i9 và băng thông  
    results \= await asyncio.gather(\*tasks, return\_exceptions=True)  
    return results

## **4\. CHIẾN LƯỢC TRIỂN KHAI THỰC NGHIỆM ĐỂ KHÔNG BỊ PHẢN BÁC**

Để biến TRACE-CAG thành một bài báo không thể bị từ chối, bạn cần trình bày phần kết quả theo lối tư duy hệ thống nghiêm ngặt:

### **4.1. Báo cáo sòng phẳng chi phí định tuyến (![][image12])**

Không bao giờ tuyên bố bộ định tuyến là "miễn phí". Reviewer sẽ lập tức tìm điểm sơ hở. Hãy đo đạc chi tiết từng mili-giây tiêu tốn:

* Đo thời gian chạy bằng Python time.perf\_counter() từ khi nhận request, phân tích JSON bằng regex (Tier-0) cho tới khi hoàn tất kiểm tra PCC.  
* Chứng minh bằng biểu đồ rằng: Ngay cả khi cộng thêm ![][image13] định tuyến của TRACE-CAG, tổng thời gian vẫn tiết kiệm được ![][image14] so với việc phải chạy lại ![][image15] tái cấu trúc ở tầng ![][image11].

### **4.2. Vẽ biểu đồ Phân tích Đánh đổi (Trade-off Analysis)**

Hãy vẽ một biểu đồ 2D trong đó:

* **Trục hoành (X-axis):** Tỉ lệ chấp nhận sai hỏng (Unsafe Acceptance Rate \- UAR).  
* **Trục tung (Y-axis):** Độ trễ trung bình hệ thống (Average Latency).

Vẽ 3 đường đại diện cho:

1. **Semantic Cache thường:** Latency thấp nhưng UAR tăng vọt khi tri thức biến đổi (drift).  
2. **L2 Only:** Latency cực cao nhưng UAR bằng 0%.  
3. **TRACE-CAG (Của bạn):** Latency tiệm cận Semantic Cache nhưng giữ vững UAR ở mức 0%. Đây chính là "điểm ngọt" (sweet spot) chứng minh giá trị của toàn bộ bài báo.

## **5\. THỜI GIAN BIỂU TRIỂN KHAI (ROADMAP)**

\[Tuần 1: Chuẩn bị & Tạo Drift\] ──\> \[Tuần 2: Viết Routing Gate\] ──\> \[Tuần 3: Chạy & Phân tích\]

* **Tuần 1: Thiết lập cấu trúc dữ liệu:**  
  * Tải tập validation của HotpotQA.  
  * Viết script Python tự động tạo các bản ghi Metadata (version, profile, epoch).  
  * Thực hiện biến đổi (perturbation) tạo ra các thư mục dữ liệu Drift.  
* **Tuần 2: Hiện thực hóa mã nguồn Giao thức:**  
  * Viết module logic PCC so khớp các điều kiện biên cứng.  
  * Hiện thực hóa logic tính điểm rủi ro ![][image16] và phân tách định tuyến của SCAR-L1.  
  * Thiết lập mã nguồn gọi API Groq bất đồng bộ ở phần 3\.  
* **Tuần 3: Thu thập số liệu & Viết báo cáo thực nghiệm:**  
  * Tiến hành chạy thử nghiệm trên 1000 mẫu đã cấy drift.  
  * Thu thập kết quả, tính toán các chỉ số an toàn và độ chính xác.  
  * Sử dụng thư viện matplotlib hoặc seaborn vẽ biểu đồ phân tích và cập nhật trực tiếp vào tệp mã nguồn LaTeX của bài viết.
