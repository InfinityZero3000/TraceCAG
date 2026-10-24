# Bộ bài báo và đề xuất benchmark RAG / TRACE-CAG
Ngày tải: 05/10/2026 (Asia/Saigon).

## Phạm vi
11 PDF gốc từ arXiv và ACL Anthology; không phải bản tóm tắt. sources_manifest.json ghi URL tải, số trang, dung lượng, SHA-256 và đoạn đầu trang 1 để kiểm tra đúng tài liệu.
- 01_methods: HippoRAG 2, HippoRAG, MultiCube-RAG, STRIDE, Search-R1, IRCoT, RAG nền tảng.
- 02_datasets: MuSiQue, HotpotQA, 2WikiMultiHopQA, LV-Eval.
Naive RAG là baseline chung, không có một bài báo duy nhất mang tên này; bài RAG nền tảng được thêm để tham khảo, không xác nhận số 40,3 trong ảnh.
TRACE-CAG: chưa xác minh được bài báo công khai hoặc log hỗ trợ F1 54,9. Không có PDF TRACE-CAG trong gói này.

## Đọc phần nào trước
1. HippoRAG 2: mục 4 Experimental Setup, Bảng 1 (dữ liệu), Bảng 2 (F1 với Llama-3.3-70B), Bảng 3 (retrieval), Phụ lục C Bảng 8/9 (EM/F1 và recall), Phụ lục F (chi phí), G (cấu hình).
2. MultiCube-RAG: mục 4, Bảng 1/2, mục 5.2 về tốc độ, Phụ lục C về tái chạy baseline.
3. STRIDE: mục 4.1, Bảng 1, phần ablation và efficiency; lưu ý 1.000 câu mỗi bộ được mở rộng với 500 câu từ train, không tự coi là cùng ID với HippoRAG.
4. Search-R1: mục 4 và Bảng 2/3, phụ lục cấu hình. Bảng chính dùng EM; không nhập điểm EM vào cột F1.
5. IRCoT: giao thức retrieval, dataset split, backbone và cấu hình nhiều lượt.
6. MuSiQue/HotpotQA/2Wiki/LV-Eval: hiểu cách tạo câu hỏi, supporting evidence và giới hạn của bộ dữ liệu.

## Các số đã xác minh và giới hạn
- HippoRAG 2, GPT-4o-mini, MuSiQue: EM 35,0 / F1 49,3 (Bảng 8).
- HippoRAG 2, Llama-3.3-70B-Instruct, MuSiQue: EM 37,2 / F1 48,6 (Bảng 8; F1 cũng ở Bảng 2).
- MultiCube-RAG, GPT-4o-mini, MuSiQue: EM 39,5 / F1 50,9 (Bảng 2).
- STRIDE, GPT-4o-mini, MuSiQue: EM 33,0 / F1 46,7 (Bảng 1).
- IRCoT trong thí nghiệm MultiCube-RAG, GPT-4o-mini, MuSiQue: EM 18,4 / F1 27,8.
- Search-R1-base PPO Qwen2.5-7B trong bài gốc: MuSiQue EM 19,6; instruct PPO: EM 14,6.
Các số 40,3 Naive RAG; 42,4 Search-R1; 43,1 IRCoT; 54,9 TRACE-CAG trong ảnh chưa được xác minh đúng toàn bộ cấu hình. Không suy ra chúng sai chỉ vì khác kết quả bài khác.

## Đề xuất thiết kế (khuyến nghị, không phải giao thức được tất cả bài báo dùng)
### A. Tách hai câu hỏi nghiên cứu
A1. Hiệu quả phương pháp: dùng cùng reader/checkpoint cho tất cả baseline có thể hoán đổi reader, cùng corpus và ngân sách. Chọn model thực tế của TRACE-CAG và ghi tên chính xác; nhãn “qwen3-27b” cần kiểm tra lại.
A2. Hiệu quả hệ thống hoàn chỉnh: cho phép model riêng (ví dụ Search-R1 đã RL), nhưng công bố khác biệt và đo chi phí/tốc độ. Không quy toàn bộ chênh lệch cho retriever.

### B. Bộ dữ liệu và quy mô
- Đối chiếu nghiên cứu: ưu tiên tái dùng chính danh sách question ID + corpus HippoRAG cung cấp, thay vì tự chọn 1.000 câu rồi so với điểm bài.
- Pilot: 100–200 câu mỗi bộ để kiểm tra pipeline và chi phí; không dùng điểm pilot làm kết luận chính.
- Đánh giá chính: MuSiQue + HotpotQA + 2Wiki, dùng split held-out cố định và danh sách ID được đóng băng; có thể chọn 1.000 câu/bộ nếu chi phí cho phép. LV-Eval là bài thử bổ sung cho kho lớn/nhiễu.
- MuSiQue: báo cáo riêng 2/3/4-hop. Phân biệt MuSiQue-Ans và MuSiQue-Full; loại Full có câu không trả lời được.
- Tách dev để chỉnh prompt/tham số và test để đánh giá cuối. Không dùng đáp án hoặc tài liệu gold để hướng dẫn runtime truy xuất; gold chỉ dùng tạo corpus theo giao thức đã chọn và chấm kết quả.
- Nếu sản phẩm là gia sư tiếng Anh: thêm bộ riêng về lỗi ngữ pháp, phản hồi sư phạm, căn cứ và từ chối khi thiếu chứng cứ. Multi-hop QA không đủ đánh giá toàn bộ chất lượng gia sư.

### C. Baseline tối thiểu
1. Reader không retrieval.
2. BM25 + reader, top-k cố định.
3. Dense RAG + reader (cùng embedding với phương pháp chính khi mục tiêu là đo phần cải tiến graph/planning).
4. IRCoT + cùng reader.
5. HippoRAG 2 + cùng reader.
6. TRACE-CAG đầy đủ.
Sau pilot có thể thêm MultiCube-RAG và STRIDE. Search-R1 là so sánh hệ thống RL riêng, ghi rõ checkpoint và môi trường tìm kiếm.

### D. Hai chế độ ngân sách
- Chế độ tái lập: theo cấu hình từng bài, dùng để kiểm tra có tái tạo gần kết quả công bố không.
- Chế độ công bằng: cùng reader, corpus, embedding nếu phù hợp, giới hạn tài liệu/token/LLM calls hoặc chi phí; cho từng phương pháp chỉnh tham số trên cùng dev budget. Không chỉ ép top-k bằng nhau rồi bỏ qua số lượt retrieval.
Báo cáo cả chất lượng và chi phí, không trộn hai chế độ trong một bảng xếp hạng.

### E. Chỉ số cần xuất
- Answer EM + token F1, dùng cùng normalization và script chấm cho mọi phương pháp.
- Supporting passage recall@5/@10 cho bộ có gold evidence; báo thêm đủ tất cả evidence (all-support recall) vì multi-hop cần cả chuỗi.
- Evidence/citation accuracy nếu TRACE-CAG có dẫn chứng; không gọi chỉ số này là answer F1.
- Chi phí/1.000 câu, token input/output, số LLM calls, số retrieval rounds; latency end-to-end p50/p95; timeout/failure rate.
- Chi phí dựng index, thời gian dựng index, dung lượng và chi phí cập nhật tách khỏi chi phí query.
- Ablation: tắt từng module thực tế của TRACE-CAG; nếu có PCC/SCAR thì tắt riêng và kết hợp. Giữ ngân sách và reader, ghi rõ tác dụng dự kiến.
- Dùng paired bootstrap theo question ID để ước lượng CI 95% cho chênh lệch F1/EM; chỉ phát biểu có ý nghĩa thống kê khi có kiểm định.
- Macro-average mỗi dataset và điểm riêng từng dataset; nếu dùng weighted/micro average phải ghi công thức và số mẫu. Không mặc định cột Avg trong bài là trung bình cộng các cột hiển thị.

### F. Lưu để tái lập
dataset revision/hash, split, question IDs, corpus/hash, chunking, embedding version, index config, model/checkpoint, quantization, prompt version, seed, temperature, top-k, max rounds/token budget, code commit, scorer version, timestamps.
Mỗi câu lưu: question_id, prediction, reference answers, retrieved passage IDs, citations, EM/F1, tokens, calls, rounds, latency, cost, status/error.
Không bỏ câu timeout hoặc câu điểm thấp khỏi mẫu; quy định xử lý lỗi trước khi chạy.

## Bảng kết quả đề xuất
method | reader | dataset/split | N | EM | F1 | recall@5 | all-support recall | p50/p95 seconds | cost/1000 | failure rate
Tách bảng published_reference (trích bài báo) và bảng reproduced_same_protocol (tự chạy cùng giao thức). Chỉ bảng thứ hai dùng làm căn cứ trực tiếp cho tuyên bố TRACE-CAG vượt baseline.
