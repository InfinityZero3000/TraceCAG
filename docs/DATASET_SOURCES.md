# Nguồn Dữ Liệu Train Thực Tế Của Dự Án (LexiLingo)

Tài liệu này cung cấp báo cáo chi tiết về các nguồn dữ liệu (raw datasets) đã thực sự được biên dịch và đóng gói trong tập dữ liệu training `train_clean.jsonl` (cập nhật mới nhất), cùng với các liên kết (link) đến các dataset gốc trên HuggingFace.

## Kiểm tra Thực tế (Verification)

Sau khi phân tích trực tiếp tập `train_clean.jsonl` được xử lý cuối cùng (20,709 samples), biểu đồ dưới đây là số lượng mẫu (samples) đóng góp từ các nguồn dữ liệu gốc một cách chính xác dựa trên `metadata.source`. 

Có thể thấy ngoài các nguồn cơ bản được load từ `download_and_inspect_datasets.py`, tập dữ liệu hiện tại đã được scale với một số lượng lớn các datasets NLP nổi tiếng khác như C4, CNN/DailyMail, XNLI, và PubMed để làm phong phú dữ liệu.

| Tên Nguồn Dữ Liệu | Số lượng mẫu thực tế tính trên Train set | Phân loại Task (Task Focus) | Link HuggingFace |
| --- | --- | --- | --- |
| **wi_locness** (và learner) | ~4,579 | Grammar Correction | Nguồn cục bộ / [BEA-2019 Shared Task](https://www.cl.cam.ac.uk/research/nl/bea2019st/) |
| **XNLI** | 3,907 | General / Fluency / Vocabulary | [xnli](https://huggingface.co/datasets/xnli) |
| **OpenOrca** | 2,920 | Dialogue / Instruction Following | [Open-Orca/OpenOrca](https://huggingface.co/datasets/Open-Orca/OpenOrca) |
| **C4** (Colossal Clean Crawled Corpus) | 2,206 | Vocabulary / Fluency (Web data) | [allenai/c4](https://huggingface.co/datasets/allenai/c4) |
| **PubMed** | 1,479 | Vocabulary (Độ khó B2+, chuyên ngành) | [pubmed](https://huggingface.co/datasets/pubmed) |
| **CNN/DailyMail** | 1,452 | Vocabulary / Reading Comprehension | [cnn_dailymail](https://huggingface.co/datasets/cnn_dailymail) |
| **DialogSum** | 1,029 | Dialogue Generation & Summary | [knkarthick/dialogsum](https://huggingface.co/datasets/knkarthick/dialogsum) |
| **WikiText** | 818 | Fluency / Vocabulary (Wikipedia) | [wikitext](https://huggingface.co/datasets/wikitext) |
| **Anthropic-HH** | 420 | Dialogue (Helpful / Harmless) | [Anthropic/hh-rlhf](https://huggingface.co/datasets/Anthropic/hh-rlhf) |
| **AG News** | 369 | Vocabulary Classification (News) | [ag_news](https://huggingface.co/datasets/ag_news) |
| **SNLI** | 338 | Vocabulary / Inference | [snli](https://huggingface.co/datasets/snli) |
| **CoLA** | 229 | Fluency Scoring (Grammar Acceptability) | [nyu-mll/glue](https://huggingface.co/datasets/nyu-mll/glue) (Subset: cola) |
| **SST-2** | 88 | Fluency Scoring (Sentiment/Naturalness) | [nyu-mll/glue](https://huggingface.co/datasets/nyu-mll/glue) (Subset: sst2) |
| **Synthetic** (Auto-generated) | 166 | Lỗi sinh tổng hợp (Synthetic errors) | Nguồn cục bộ (LLM Sinh tự động) |

---

## Giải Thích Việc Chọn Lựa Dữ Liệu

1. **Nhóm Grammar Correction:** 
   * Dữ liệu chủ lực nhất vẫn là ngữ liệu từ người học tiếng Anh thật sự như `wi_locness`, đây là một bộ dữ liệu vàng trong việc fine-tune AI sửa lỗi tiếng Anh ESL (English as a Second Language). Kèm với đó là một lượng nhỏ các câu lỗi được sinh tự động `synthetic`.

2. **Nhóm Vocabulary Classification:**
   * Thay vì chỉ dừng lại ở Simple Wikipedia (như các bản script cũ), bộ dữ liệu tổng hợp hiện tại **có bổ sung Pubmed, C4, và CNN/DailyMail**. Đây là một bước nâng cấp rất mạnh để gom được các từ vựng học thuật, y khoa, tin tức nhằm scale mức độ khó vựng tiếng Anh (mức độ C1-C2). Các dataset như AG News, WikiText cũng kết hợp để trải đều mức sơ cấp tới phức tạp. (Note: Simple Wikipedia đã được nhúng vào nhãn WikiText).

3. **Nhóm Dialogue Generation:**
   * Được mix xuất sắc từ 2 nhóm hội thoại lớn: **OpenOrca** (dạy mô hình trả lời và hoàn thiện câu hỏi theo định dạng Instruct) và **Dialogsum** (giao tiếp hội thoại). Và cuối cùng chặn hành vi bất an toàn thông qua **Anthropic-HH**.

4. **Nhóm Fluency Scoring:**
   * Tập trung mạnh vào **CoLA** (để AI hiểu một câu có "tự nhiên và hợp chuẩn" hay không) cùng **SST-2** và các dataset suy luận sâu như **XNLI** / **SNLI** để máy đối chiếu sự móc nối lý lẽ.

## Quy trình làm sạch hiện tại 
1. Tập hợp các input sẽ được check trùng lặp (Dedup) ở text đầu vào (phát hiện bằng cách map mã băm MD5 dựa vào 200 ký tự đầu tiên).
2. Xóa trường `reasoning` dư thừa làm rối đầu ra trong task Fluency.
3. Sửa định dạng `key_words` trống hoặc lỗi trong Metadata của Vocabulary để về quy chuẩn danh sách `[]`.
4. Ghi trực tiếp ra file định dạng JSONL dùng cho quá trình Tune LLM LoRA.
