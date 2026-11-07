# Bộ tài liệu bổ sung cho Mục 7.10 (soạn 2026-11-04)

Hai file Word nằm ở `docs/report-KLCN/`:
- `CNTT-KLCN173_NOI-DUNG-CON-THIEU_Muc-7.10_ket-qua-chua-chay.docx`: nội dung còn thiếu cho sáu phép đo ở Bảng 7.15 (bảng để điền, đoạn văn mẫu, lịch, danh sách rà soát).
- `CNTT-KLCN173_KET-QUA-HIEN-CO_lien-quan-Muc-7.10_phan-tich-va-danh-gia.docx`: phân tích, nhận xét, đánh giá các số hiện có, kèm sáu hình.

Tái lập: `extract.py` (chạy bằng venv của ai-service, PYTHONPATH=<ai-service>:<model-development>) ghi `metrics_710.json`; `make_figs.py` vẽ `figs/`; `docA.js`/`docB.js` (cần `npm install docx@9`) dựng hai file.
Số đo chỉ từ `reports/campaign/reports` và `data/fair-cag-n180.json.gz`; số của khóa luận Mục 7.4 giữ nguyên (xem `THESIS` trong extract.py).
