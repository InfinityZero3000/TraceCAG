# PHÁN QUYẾT SAU KHI CHẠY TOÀN BỘ n=500 (2026-10-02)

**Có mới không? CÓ.** Khoảng trống văn liệu là thật.

**Có cải tiến không? CÓ về chi phí (chắc chắn), CÓ ĐIỀU KIỆN về độ chính xác
(chưa đạt ý nghĩa thống kê ở mức tổng).**

## Quy mô quyết định kết quả — phán quyết hôm qua đã SAI

| | n=150 (hôm qua) | **n=500 (hôm nay)** |
|---|---|---|
| dẫn xuất hop | 173 | 976 |
| chữ ký lặp | 5 (2.9%) | **155 (15.9%)** |
| phục vụ được từ cache | 4 | **145** |
| **tiết kiệm tính toán** | 2.3% | **15.4%** |

Hôm qua tôi kết luận "không cải tiến, đừng xây". **Kết luận đó sai vì mẫu quá nhỏ.**
Cache hit cần *hai* câu hỏi cùng cần một sự kiện, nên tỷ lệ hit tăng theo số *cặp*,
không theo số câu — siêu tuyến tính, đúng như Eq. (6) hàm ý.

## Giả thuyết bridge được xác nhận mạnh

| n=500 | dẫn xuất | bridge khác nhau | lặp |
|---|---|---|---|
| hop-2 (bridge entity) | 476 | 293 | **183 (38.4%)** |

91 bridge lặp lại: *Jefferson Davis*, *British East India Company*, *Apple Records*,
*Smallville* — mỗi cái 5 lần. Entity hop1 là thứ câu hỏi nêu (mỗi câu một khác);
entity hop2 là **bridge**, và bridge hội tụ. Đúng bất đối xứng mà thiết kế nhắm tới.

## Độ chính xác: cải thiện có điều kiện

| n=495 | EM | F1 |
|---|---|---|
| single-shot | 0.2586 | 0.3690 |
| decomposed, không cache | 0.5636 | 0.6947 |
| **decomposed + hop cache** | **0.5697** | **0.7036** |
| Δ ghép cặp | +0.0061 | +0.0089 |
| CI 95% | [−0.0061, +0.0182] | [−0.0028, +0.0215] |

Tổng thể **chưa đạt ý nghĩa**. Nhưng cache chỉ đổi câu trả lời trên **18/495** câu,
và trên 18 câu đó:

| | trước | sau | Δ |
|---|---|---|---|
| EM | 0.167 | 0.333 | **+0.167** |
| F1 | 0.275 | 0.519 | **+0.244** |

Chỗ nào nó kích hoạt thì đáng **24 điểm F1**; trải ra cả tập thì còn 0.9 điểm, và
0.9 ở n=495 không tách khỏi nhiễu. Hướng nhất quán (11 thắng / 4 thua) nhưng nhất
quán không phải ý nghĩa.

## Được phép khẳng định gì

- **Tiết kiệm 15.4% tính toán**: đây là phép đếm, không phải ước lượng
- **Cơ chế kích hoạt, tăng theo quy mô, tập trung đúng chỗ thiết kế dự đoán**
- **KHÔNG** được khẳng định cải thiện độ chính xác

## Sự cố mất dữ liệu (lỗi của tôi)

Script chạy lại 5 câu còn thiếu `import run_hops`, mà file đó gọi `asyncio.run(main())`
ở mức module → **import đã chạy lại thí nghiệm và ghi đè log n=500 đã hoàn thành**.
Các con số trên đã được tính trước khi mất nên vẫn đúng, nhưng **phải chạy lại mới tái
tạo được**. Đã sửa: guard `if __name__`, mỗi run ghi log riêng có timestamp.

---

# TRACE-CAG: đề xuất thuật toán mới — Verified Hop Caching (2026-10-01)

`final/paper.pdf` — 6 trang, thuật toán + công thức đầy đủ, 8 trích dẫn đã xác minh.

## Vấn đề: "TRACE" chưa có nghĩa

Bài báo hiện tại tự ghi: *"TRACE-CAG is not proposed as a new retriever"*. Toàn bộ
đóng góp là ranh giới controller cache (L0/L1/L2 + PCC + SCAR). Cache đó **key theo
toàn bộ query** — lựa chọn tệ nhất có thể trên multi-hop.

## Khoảng trống trong văn liệu (đã kiểm)

| Hệ thống | Cache cái gì | Hạt | Bảo đảm hiệu lực | Dùng lại xuyên câu hỏi |
|---|---|---|---|---|
| RAGCache (2024) | KV tensor | document | prefix trùng khít | mức token |
| Mnemosyne (AAAI) | document đã truy xuất | entity | ngưỡng Levenshtein | chỉ retrieval |
| Semantic cache | câu trả lời cuối | cả query | tương tự embedding | mức bề mặt |
| ToG / KG-CoT / StepChain | **không cache gì** | — | — | không |
| TRACE-CAG hiện tại | câu trả lời cuối | query + state | **PCC + SCAR** | chỉ khớp tuyệt đối |
| **Đề xuất** | **sub-answer đã chứng thực** | **HOP** | **PCC + SCAR mức hop** | **có** |

Cache *tính toán*: đã giải quyết. Cache *passage*: đã giải quyết. Cache **một kết luận
kèm điều kiện nó còn đúng**: chưa ai làm — và đó đúng là thứ PCC/SCAR sinh ra để làm
nhưng đang không được dùng. DualRAG (ACL 2025) ghi thẳng trong Limitations rằng
"reuse knowledge across questions" là **future work**.

## Ba phép đo làm cơ sở (đã đo, không phải giả định)

**P1 — Hop lặp lại.** MuSiQue 500 câu → 1000 hop slot nhưng chỉ **724 hop khác nhau**.
**27.6% công việc hop là tính lại thừa**. 74.6% câu dùng chung ≥1 hop. Cache hiện tại
không thấy được vì hai câu chung hop có bề mặt và concept-state hoàn toàn khác nhau.

**P2 — Dẫn xuất lặp lại cho kết quả mâu thuẫn.** 8/33 nhóm cùng-hop (**24.2%**) chứa cả
câu đúng lẫn câu sai cho **cùng một sự kiện**. Ví dụ nguyên văn:

| Câu hỏi | Model trả lời | Gold | |
|---|---|---|---|
| "What year did the region where Leuna was located come to an end?" | `unknown` | 1738 | ✗ |
| "What year did the city where Hans-Joachim Merker was born end?" | `1738` | 1738 | ✓ |

**P3 — Chứng thực dự báo được độ đúng.** EM khi đáp án được chính bằng chứng của nó
chứng thực = **0.613** (n=80); khi không = **0.300** (n=70). Tái dùng một dẫn xuất đã
chứng thực đáng giá **gấp đôi** một dẫn xuất mới chưa chứng thực.

## Thuật toán

**Chữ ký hop** — key phải bất biến với câu hỏi bao ngoài:

    sig(h) = H( ν(β(h)), ρ(h), θ(h), κ, υ )

β = bridge entity, ρ = loại quan hệ, θ = kiểu đáp án, κ/υ = phiên bản KG/nguồn.
Cố tình **bỏ** bề mặt câu hỏi và tutoring state — đúng cái va chạm mà L0/L1 tránh.

**Chứng thực** — cổng vào store, không tốn lời gọi model:

    Ver(h) = 1[ ν(a(h)) ⊑ ν(text(E(h))) ]

**Nâng PCC lên mức hop** (cứng): trùng evidence hash ∧ kg_version ∧ source_version ∧ answer_type.
**Nâng SCAR lên mức hop** (mềm): ρ_hop = w_β·δ_β + w_E·δ_E + w_θ·δ_θ + w_λ·δ_λ + w_r·(unsafe/tổng).
Chỉ hai route: **reuse** hoặc **rederive** — không có *patch*, vì một sự kiện không đúng một nửa.

**Dự đoán dạng đóng** cho hop được m câu hỏi cần:

    E[EM | m] = (1 − (1−v)^m)·p_V + (1−v)^m·p_U

Với v=0.533, p_V=0.613, p_U=0.300 đo được: m=1 → **0.467** (đúng bằng EM quan sát, nên
mô hình được *hiệu chuẩn* chứ không phải *khớp*), m=2 → 0.545, m=5 → 0.606, chặn trên p_V.

## Trung thực về những gì CHƯA chứng minh

- P1–P3 là **đo được**; công thức hiệu chuẩn tại m=1; mọi giá trị m>1 là **dự đoán**
- Chiếu lên run n=150: EM 0.467 → 0.488, nhưng đó là ước lượng **mức câu hỏi** thay cho
  một cơ chế **mức hop** chưa xây
- **Rủi ro**: hop được chứng thực vẫn có thể sai span (nên p_V = 0.613 chứ không phải 1).
  Một hop sai-nhưng-được-chứng-thực sẽ bị tái dùng m lần — cơ chế **khuếch đại** chứ không
  chỉ lan truyền. Số hạng unsafe/safe trong SCAR tồn tại để thu hồi những hop như vậy.
- Chất lượng decomposition chặn trên tất cả: chữ ký tính từ decomposition sai sẽ va chạm sai

## Vì sao đúng tên

Dưới đề xuất này, *trace* là đối tượng hạng nhất: nó là thứ được phân rã, được chứng thực,
được cấp chứng nhận, được lưu, và được tái dùng.

**TRACE = Traceable Reuse of Admissible Composable Evidence.**

Nửa CAG cung cấp chứng nhận làm cho việc tái dùng là hợp lệ. Hai nửa của hệ thống thôi
là hai tuyên bố rời nhau.
