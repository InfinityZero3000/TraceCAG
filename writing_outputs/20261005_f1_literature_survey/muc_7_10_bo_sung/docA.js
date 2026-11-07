const L = require("./lib"); const { P, H1, H2, H3, BUL, table, box, fig, CAP, GAP, build } = L;
const m = require("./metrics_710.json");
const vn = (x, nd = 1) => x.toFixed(nd).replace("-", "−").replace(".", ",");
const pc = (x, nd = 1) => vn(100 * x, nd);
const sg = (x, nd = 1) => (x >= 0 ? "+" : "−") + vn(Math.abs(100 * x), nd);
const ci = (lo, hi, nd = 1) => `${vn(100 * lo, nd)} đến ${vn(100 * hi, nd)}`;
const k = (n) => Math.round(n).toLocaleString("vi-VN");
const A = m.main_arms, SYS = "rag_topk_ircot_think_guess_cx", F = m.fair_cag180, FS = m.fair_cag180_vs_system, H = m.fair_cag180_by_hop, fm = m.forced_minus_plain, dr = m.drift, pp = m.paraphrase, kg = m.kg[SYS];
const IMG = __dirname + "/figs/";
const W = "[CHỜ ĐO]";
const ch = [];
ch.push(L.P("**NỘI DUNG CÒN THIẾU**", { align: L.AlignmentType.CENTER, size: 36, after: 40 }));
ch.push(L.P("**Các kết quả chưa chạy ở Mục 7.10 (Bảng 7.15)**", { align: L.AlignmentType.CENTER, size: 30, after: 60 }));
ch.push(L.P("Tài liệu thứ nhất trong bộ hai tài liệu bổ sung cho Mục 7.10 · KLCN173 · soạn ngày 04/11/2026 · bản nháp để hoàn tất sau khi có số đo", { align: L.AlignmentType.CENTER, size: 22, italics: true, after: 240, color: "555555" }));
ch.push(box(
  "**Tài liệu này là gì.** Mục 7.10 liệt kê sáu phép đo cần có để trả lời trọn vẹn các câu hỏi nghiên cứu nhưng chưa thực hiện. Với từng phép đo, tài liệu nêu câu hỏi cần trả lời, tình trạng và lý do, số liệu hiện có cùng giới hạn của nó, tiêu chí kết luận đặt trước, cách chạy, một bảng để điền và đoạn văn mẫu cho hai kịch bản có thể xảy ra. Nó không chứa số đo mới và không thay phép đo nào bằng số ước lượng.\n" +
  "**Nhãn.** [ĐÃ CÓ]: số từ báo cáo đã qua bộ kiểm tra hợp lệ của chiến dịch. [SƠ BỘ]: số có thật nhưng chưa thuộc đơn vị chiến dịch đã đóng. [CHỜ ĐO]: ô còn trống, chỉ điền từ báo cáo hợp lệ của chiến dịch.\n" +
  "**Tài liệu đi kèm.** __Kết quả hiện có liên quan đến Mục 7.10__ phân tích các số [ĐÃ CÓ] và [SƠ BỘ]; trong tài liệu này, “Hình B1” đến “Hình B6” chỉ các hình của tài liệu đó."));
ch.push(GAP());

ch.push(H1("1. Tổng quan sáu phép đo chưa thực hiện"));
ch.push(P("Bảng A1 gom tình trạng ngày 04/11/2026 theo panel sẵn sàng bằng chứng và lịch của chiến dịch. Hai phép đo đầu đã nằm trong lịch tự chạy; ba phép đo tiếp theo cần quyết định của người thực hiện, vì cần sửa mã bộ đo hoặc mở rộng phạm vi; phép đo cuối nằm ngoài chiến dịch benchmark.", { indent: true }));
ch.push(CAP("__Bảng A1. Tình trạng các phép đo chưa thực hiện__"));
ch.push(table([330, 1650, 1500, 2260, 1831, 1500], ["#", "Phép đo", "Tình trạng", "Dữ liệu hiện có", "Điều kiện để hoàn tất", "Quota và lịch"], [
  ["1", "RAG top-5 đọc cùng chính sách với hệ thống, 500 câu", "Chờ; đơn vị fair-rag-n500", "Không có nhánh tương ứng; chỉ có bằng chứng gián tiếp (Hình B2)", "Chạy fair-rag-n500: hai nhánh trong một lượt", "≈1,7 triệu token; dự kiến 06/11/2026"],
  ["2", "CAG ngữ cảnh dài đọc cùng chính sách, 500 câu", "Chờ; có số sơ bộ 180 câu", `F1 ${pc(F.f1)}%, hiệu ${sg(FS.delta)} điểm (${ci(FS.lo, FS.hi)}), 179 cặp [SƠ BỘ]`, "Chạy fair-cag-n500", "≈2,6 triệu token; dự kiến 05/11/2026"],
  ["3", "Dữ liệu trôi trạng thái, nhãn duyệt độc lập, có kiểm tra lại lạc quan", "Chưa thực hiện", "Bộ thăm dò 123 mẫu, 5 biến thể, nhãn chưa duyệt (Hình B4)", "Duyệt nhãn; thêm tình huống lạc quan; chạy lại 5 biến thể", "≈1,0 triệu token; chưa xếp lịch"],
  ["4", "Bộ điều khiển trên câu hỏi diễn đạt lại (Bảng 7.11)", "Cần xác nhận lại", "Lượt 21/10/2026, trước khi sửa bộ đo (Hình B5)", "Chạy lại controller-clusters; ghi số ứng viên", "≈0,3 triệu token; chưa xếp lịch"],
  ["5", "Nhánh đồ thị tri thức trên bộ hỏi đáp", "Chưa thiết kế", "Nút mở rộng nhưng không vào ngữ cảnh đọc (Hình B6)", "Thiết kế phép đo; thêm tham số vào ModeSpec", "Chưa ước lượng"],
  ["6", "Thử nghiệm với người học", "Chưa thực hiện", "Không có", "Thiết kế trước–sau có nhóm đối chứng", "Ngoài chiến dịch"],
], { size: 18 }));
ch.push(GAP());
ch.push(P("Một ràng buộc về thứ tự: sau khi hai đơn vị fair-* xong, chiến dịch chạy cổng sẵn sàng và gói đóng băng (dự kiến 06/11/2026). Phép đo 3 và 5 cần sửa mã bộ đo; theo quy trình hiện hành mọi sửa mã sau đóng băng buộc đóng băng lại và chạy lại cổng, nên cần quyết định xem chúng đi vào lượt đóng băng này hay thành một đợt bổ sung riêng, ghi rõ trong khóa luận.", { indent: true }));

// ---- 2.1
ch.push(H1("2. Chi tiết từng phép đo"));
ch.push(H2("2.1 RAG top-5 đọc cùng chính sách với hệ thống (n = 500)"));
ch.push(H3("Câu hỏi cần trả lời"));
ch.push(P(`Khi bộ đọc của RAG top-5 dùng cùng chính sách với hệ thống (suy luận mức thấp, không được trả “unknown”), đường dựng lại còn hơn RAG bao nhiêu? Hiện mức hơn ${sg(m.system_vs.rag_topk.delta)} điểm so với RAG top-5 gộp hai nguồn: truy hồi lai kèm IRCoT và chính sách đọc. Phép đo này tách chúng ra.`, { indent: true }));
ch.push(H3("Tình trạng và lý do"));
ch.push(P("Đơn vị fair-rag-n500 đang chờ. Nó chạy hai nhánh trong cùng một lượt (RAG top-5 cùng chính sách và chính hệ thống) để so sánh ghép cặp trên cùng câu hỏi và cùng điều kiện nhà cung cấp. Ước lượng khoảng 1,7 triệu token. Phiên ngày 04/11 đã dùng 1,91 triệu trên 3,23 triệu token, phần còn lại nhỏ hơn ước lượng đã nhân hệ số 1,10 nên đơn vị chưa bắt đầu được.", { indent: true }));
ch.push(H3("Số liệu hiện có [ĐÃ CÓ] và giới hạn"));
ch.push(P(`RAG top-5 đọc gốc: F1 ${pc(A.rag_topk.f1)}% (KTC ${pc(A.rag_topk.f1_lo)}–${pc(A.rag_topk.f1_hi)}), ${k(A.rag_topk.tokens)} token mỗi câu, trả “unknown” ở ${pc(m.unknown.rag_topk[2])}% câu. Hệ thống: F1 ${pc(A[SYS].f1)}%, ${k(A[SYS].tokens)} token. Chính sách đọc nâng F1 từ ${pc(fm.none.delta)} đến ${pc(fm.ours.delta)} điểm trên bốn bộ truy hồi khác và ${pc(m.ladder_policy_cum.delta)} điểm trên bậc thang 200 câu. Không số nào là số đo của nhánh cần đo; chúng chỉ giải thích vì sao phải đo (Hình B2).`, { indent: true }));
ch.push(H3("Tiêu chí kết luận đặt trước"));
ch.push(P("Một hiệu chỉ được coi là phân biệt được khi KTC bootstrap 95% của hiệu ghép cặp loại 0 trên ít nhất 500 câu. Kết quả phải đi kèm token mỗi câu và số lần gọi, vì mục tiêu của đề tài là ba trục cùng lúc.", { indent: true }));
ch.push(H3("Cách chạy"));
ch.push(P("Đơn vị fair-rag-n500 trong benchmark/campaign_manifest.json, chạy bằng ./benchmark/run_campaign.sh; lệnh tương đương: public-qa --dataset musique_hipporag --n 500 --seed 42 --evidence-mode corpus --modes rag_topk_think_guess rag_topk_ircot_think_guess_cx. Chỉ trích số khi panel sẵn sàng bằng chứng hiển thị trạng thái hợp lệ.", { indent: true }));
ch.push(H3("Bảng kết quả để điền"));
ch.push(CAP("__Bảng A2. RAG top-5 cùng chính sách đọc so với TRACE-CAG (500 câu)__"));
ch.push(table([2700, 700, 1500, 800, 1000, 900, 1471], ["Nhánh", "n", "F1 (%) (KTC 95%)", "EM (%)", "Token / câu", "Lần gọi / câu", "Hiệu so với nhánh này"], [
  ["RAG top-5, đọc gốc [ĐÃ CÓ]", "500", `${pc(A.rag_topk.f1)} (${pc(A.rag_topk.f1_lo)}–${pc(A.rag_topk.f1_hi)})`, pc(A.rag_topk.em), k(A.rag_topk.tokens), vn(A.rag_topk.calls, 2), `${sg(m.system_vs.rag_topk.delta)} (${ci(m.system_vs.rag_topk.lo, m.system_vs.rag_topk.hi)})`],
  ["RAG top-5, cùng chính sách", W, W, W, W, W, W],
  ["TRACE-CAG, đường dựng lại [ĐÃ CÓ]", "500", `${pc(A[SYS].f1)} (${pc(A[SYS].f1_lo)}–${pc(A[SYS].f1_hi)})`, pc(A[SYS].em), k(A[SYS].tokens), vn(A[SYS].calls, 2), "—"],
], { size: 18, center: [1, 2, 3, 4, 5, 6] }));
ch.push(GAP());
ch.push(H3("Đoạn văn mẫu"));
ch.push(P("**Kịch bản A: KTC của hiệu loại 0.** “Khi bộ đọc của RAG top-5 dùng cùng chính sách với hệ thống, F1 của nó là [CHỜ ĐO]% (KTC 95%: [CHỜ ĐO]; n = 500). Đường dựng lại vẫn cao hơn [CHỜ ĐO] điểm (KTC 95%: [CHỜ ĐO]); đây là phần đóng góp của truy hồi lai, cross-encoder và cầu nối IRCoT khi đã tách khỏi chính sách đọc. Mức hơn 30,2 điểm ở Mục 7.4 vì vậy thu lại còn [CHỜ ĐO] điểm, và khoảng [CHỜ ĐO]% mức hơn ban đầu thuộc về chính sách đọc. Chi phí token của hệ thống là [CHỜ ĐO] lần RAG cùng chính sách ([CHỜ ĐO] so với [CHỜ ĐO] token mỗi câu).”", { size: 24 }));
ch.push(P("**Kịch bản B: KTC chứa 0.** “Khi bộ đọc của RAG top-5 dùng cùng chính sách, F1 của nó là [CHỜ ĐO]% và hiệu so với đường dựng lại là [CHỜ ĐO] điểm (KTC 95%: [CHỜ ĐO]), chưa phân biệt được khỏi 0. Khóa luận vì vậy không tuyên bố đường dựng lại hơn RAG top-5 về độ chính xác khi chính sách đọc bằng nhau; mức hơn ở Mục 7.4 được hiểu là thuộc về chính sách đọc. Điểm còn lại của đường dựng lại là chi phí, [CHỜ ĐO] lần token của RAG cùng chính sách, nên đây là một đổi chác chứ không phải một ưu thế.”", { size: 24 }));
ch.push(H3("Cần cập nhật khi có số"));
ch.push(P("Mục 7.4 (đoạn so với RAG), Mục 7.5, Mục 7.11, Bảng K.1, câu trả lời RQ2 ở Mục 7.14, hai bản tóm tắt, và dòng 1 của Bảng 7.15 (xóa hoặc chuyển sang trạng thái “đã đo”).", { size: 24 }));

// ---- 2.2
ch.push(H2("2.2 CAG ngữ cảnh dài đọc cùng chính sách (n = 500)"));
ch.push(H3("Câu hỏi cần trả lời"));
ch.push(P("Khi CAG ngữ cảnh dài (50 đoạn đã truy hồi trong một ngữ cảnh) dùng cùng chính sách đọc với hệ thống, đường dựng lại hơn, ngang hoặc kém CAG bao nhiêu về F1, và với chi phí token chênh bao nhiêu? Phép đo này quyết định khóa luận có được nói “hơn CAG” hay không.", { indent: true }));
ch.push(H3("Tình trạng và lý do"));
ch.push(P("Đơn vị fair-cag-n500 đang chờ, ước lượng khoảng 2,6 triệu token, vừa với ngân sách một ngày của phiên dự kiến 05/11/2026 (khoảng 3,23 triệu). Trước đó đã chạy hai lượt phụ: 30 câu từng câu một và 180 câu.", { indent: true }));
ch.push(H3("Số liệu hiện có [SƠ BỘ] và giới hạn"));
ch.push(P(`Trên 180 câu đầu của cùng bộ mẫu: CAG cùng chính sách có F1 ${pc(F.f1)}% (KTC ${pc(F.f1_lo)}–${pc(F.f1_hi)}), EM ${pc(F.em)}%, ${k(F.tokens)} token và ${vn(F.calls, 2)} lần gọi mỗi câu. Hiệu của TRACE-CAG so với nó là ${sg(FS.delta)} điểm (KTC ${ci(FS.lo, FS.hi)}; p = 0,196; 179 cặp; thắng/thua ${FS.wins}/${FS.losses}, phần lớn cặp bằng nhau). Theo số bước, hiệu là ${sg(H["2hop"].delta)}, ${sg(H["3hop"].delta)} và ${sg(H["4hop"].delta)} điểm ở 2, 3 và 4 bước, cả ba KTC đều chứa 0 (Bảng B3). Đây là số sơ bộ, không thuộc đơn vị chiến dịch đã đóng, nên chỉ được nêu kèm nhãn “sơ bộ”.`, { indent: true }));
ch.push(H3("Cỡ mẫu: điều cần biết trước khi chạy"));
ch.push(P(`Độ lệch chuẩn ghép cặp đo được là 0,40 và ${vn(128 / 179 * 100, 0)}% cặp bằng nhau. Với độ lệch này, nửa chiều rộng KTC ở n = 500 là khoảng ±3,5 điểm. Nếu hiệu thật giữ quanh +3,8 điểm, KTC sẽ rơi vào khoảng [+0,3; +7,4]: sát biên loại 0, nên cả hai kịch bản bên dưới đều có thể xảy ra. Đây là tính toán độ phân giải dựa trên số đo hiện có, không phải dự báo kết quả. Nếu muốn một kết luận chắc hơn trong trường hợp đó, bộ đủ 1.000 câu cho nửa chiều rộng khoảng ±2,5 điểm; việc này nằm ngoài phạm vi 500 câu đã chốt nên cần quyết định riêng của người thực hiện.`, { indent: true }));
ch.push(H3("Tiêu chí kết luận đặt trước và cách chạy"));
ch.push(P("Cùng tiêu chí ở Mục 2.1 (KTC của hiệu ghép cặp loại 0, tối thiểu 500 câu). Chạy đơn vị fair-cag-n500 (nhánh cag_longcontext_think_guess); chỉ trích số khi panel báo hợp lệ.", { indent: true }));
ch.push(H3("Bảng kết quả để điền"));
ch.push(CAP("__Bảng A3. CAG ngữ cảnh dài đọc cùng chính sách so với TRACE-CAG__"));
ch.push(table([2400, 800, 1700, 800, 1000, 900, 1471], ["Nhánh", "n", "F1 (%) (KTC 95%)", "EM (%)", "Token / câu", "Lần gọi / câu", "Hiệu của TRACE-CAG (KTC 95%)"], [
  ["CAG cùng chính sách [SƠ BỘ]", "180", `${pc(F.f1)} (${pc(F.f1_lo)}–${pc(F.f1_hi)})`, pc(F.em), k(F.tokens), vn(F.calls, 2), `${sg(FS.delta)} (${ci(FS.lo, FS.hi)}), 179 cặp`],
  ["CAG cùng chính sách", W, W, W, W, W, W],
  ["TRACE-CAG [ĐÃ CÓ]", "500", `${pc(A[SYS].f1)} (${pc(A[SYS].f1_lo)}–${pc(A[SYS].f1_hi)})`, pc(A[SYS].em), k(A[SYS].tokens), vn(A[SYS].calls, 2), "—"],
], { size: 18, center: [1, 2, 3, 4, 5, 6] }));
ch.push(GAP());
ch.push(H3("Đoạn văn mẫu"));
ch.push(P("**Kịch bản A: KTC chứa 0 (kết quả sơ bộ được xác nhận).** “Khi CAG ngữ cảnh dài dùng cùng chính sách đọc, F1 của nó là [CHỜ ĐO]% (KTC 95%: [CHỜ ĐO]), và hiệu của đường dựng lại là [CHỜ ĐO] điểm (KTC 95%: [CHỜ ĐO]; n = 500), chưa phân biệt được khỏi 0, nhất quán với số sơ bộ trên 180 câu. Khóa luận không tuyên bố hơn CAG về độ chính xác. Về chi phí, CAG dùng [CHỜ ĐO] token mỗi câu, [CHỜ ĐO] lần của đường dựng lại, nên điểm cân bằng mà khóa luận bảo vệ là độ chính xác chưa phân biệt được ở chi phí token thấp hơn.”", { size: 24 }));
ch.push(P("**Kịch bản B: KTC loại 0.** “Ở cùng chính sách đọc, đường dựng lại cao hơn CAG ngữ cảnh dài [CHỜ ĐO] điểm (KTC 95%: [CHỜ ĐO]; n = 500) và dùng ít hơn [CHỜ ĐO]% token. Khóa luận chỉ phát biểu mệnh đề này theo nghĩa hẹp: so với CAG kiểu ngữ cảnh dài lai truy hồi, không so với CAG nạp trước kho vào bộ nhớ KV của mô hình, vốn không thực hiện được ở kho cỡ này.”", { size: 24 }));
ch.push(H3("Cần cập nhật khi có số"));
ch.push(P("Đoạn CAG sơ bộ ở Mục 7.4, Bảng 7.15 dòng 2, Mục 7.11, Bảng 7.9 (thêm dòng cùng chính sách), Hình 7.2 (thêm điểm CAG cùng chính sách), Bảng K.1, RQ2, hai bản tóm tắt; bỏ nhãn “sơ bộ” và con số 180 câu.", { size: 24 }));

// ---- 2.3 drift
ch.push(H2("2.3 Dữ liệu trôi trạng thái với nhãn duyệt độc lập, phủ kiểm tra lại lạc quan"));
ch.push(H3("Câu hỏi cần trả lời"));
ch.push(P("Kết quả an toàn của bộ điều khiển (0/62 mẫu không an toàn bị chấp nhận khi có chứng chỉ) có giữ được khi nhãn do người ngoài nhóm duyệt, và khi hồ sơ người học đổi trong khoảng giữa lúc cổng quyết định và lúc phục vụ (kiểm tra lại lạc quan, Mục 5.7.6)?", { indent: true }));
ch.push(H3("Tình trạng và lý do"));
ch.push(P("Chưa thực hiện. Bảng 7.12 là phép đo thăm dò trên bộ dữ liệu do nhóm dựng. Báo cáo của cả năm biến thể mang dấu exploratory, trạng thái duyệt nhãn là chưa biết, và kiểm tra bao phủ của bộ đo báo thiếu tình huống optimistic_recheck ở mọi biến thể (Bảng B4).", { indent: true }));
ch.push(H3("Số liệu hiện có [ĐÃ CÓ] và giới hạn"));
ch.push(P(`Biến thể không chứng chỉ chấp nhận ${dr.l0_l1_no_certificate.unsafe_accepted}/62 mẫu không an toàn; ba biến thể có chứng chỉ hoặc khớp chính xác chấp nhận 0/62 (cận trên Wilson ${pc(dr.l2_only.unsafe_ci[1])}%); hệ thống đầy đủ phục vụ ${dr.tracecag_cached.safe_served}/60 mẫu an toàn và định tuyến đúng 122/122 (Hình B4). Giới hạn: nhãn tự gán; các nhóm không an toàn trùng với chiều mà cổng cứng kiểm tra; nhóm đổi quan hệ chỉ 2 mẫu; không có tình huống lạc quan.`, { indent: true }));
ch.push(H3("Việc cần làm để hoàn tất (đề xuất, cần quyết định)"));
ch.push(BUL("**Duyệt nhãn độc lập.** Ít nhất hai người duyệt không phải người dựng bộ dữ liệu; báo độ đồng thuận (hệ số Cohen’s kappa) trước khi chạy và nêu cách xử lý mẫu bất đồng (loại hoặc gắn “uncertain”). Báo cáo phải đổi từ trạng thái chưa biết sang đã duyệt."));
ch.push(BUL("**Thêm tình huống kiểm tra lại lạc quan.** Cần một mẫu mà số hiệu phiên bản hồ sơ đổi sau quyết định của cổng và trước lúc phục vụ, để kiểm tra route_coverage_gate.optimistic_recheck chuyển sang đạt. Đây là thay đổi bộ đo, chịu ràng buộc đóng băng ở Mục 1."));
ch.push(BUL("**Tăng cỡ nhóm mỏng và cỡ chung.** Nhóm đổi quan hệ cần tối thiểu 20 mẫu. Với 0 lỗi, cận trên Wilson 95% là khoảng 5,8% ở 62 mẫu không an toàn; để xuống 5% cần khoảng 73 mẫu, để xuống 3% cần khoảng 125 mẫu."));
ch.push(BUL("**Chạy lại năm biến thể** (drift-l2_only, drift-exact_cache, drift-l0_l1_no_certificate, drift-l0_l1_certificate, drift-tracecag_cached), mỗi đơn vị ước lượng 0,2 triệu token, tổng khoảng 1,0 triệu. Nên đặt tên biến thể “L0 + L1, có chứng chỉ” kèm chú thích “không vá” vì định nghĩa của nó tắt bước vá."));
ch.push(H3("Tiêu chí kết luận đặt trước"));
ch.push(P("Chỉ phát biểu tính khái quát khi: trạng thái duyệt nhãn là đã duyệt, kiểm tra bao phủ đạt cả bốn tình huống, và báo cáo kèm KTC Wilson của cả tỷ lệ mẫu không an toàn bị chấp nhận lẫn tỷ lệ mẫu an toàn được phục vụ.", { indent: true }));
ch.push(H3("Bảng kết quả để điền"));
ch.push(CAP("__Bảng A4. Bộ điều khiển trên dữ liệu trôi có nhãn duyệt độc lập__"));
ch.push(table([2300, 1700, 1700, 1250, 1000, 1121], ["Biến thể", "Không an toàn bị chấp nhận (KTC)", "An toàn được phục vụ (KTC)", "Lạc quan: bị chặn / bỏ sót", "Định tuyến đúng", "Kappa của nhãn"], [
  ["Luôn dựng lại", W, W, W, W, W], ["Chỉ L0", W, W, W, W, W], ["L0 + L1, không chứng chỉ", W, W, W, W, W], ["L0 + L1, có chứng chỉ (không vá)", W, W, W, W, W], ["TRACE-CAG đầy đủ", W, W, W, W, W],
], { size: 18, center: [1, 2, 3, 4, 5] }));
ch.push(GAP());
ch.push(H3("Đoạn văn mẫu"));
ch.push(P("**Nếu kết quả giữ nguyên.** “Trên bộ [CHỜ ĐO] mẫu có nhãn được hai người duyệt độc lập (kappa = [CHỜ ĐO]), biến thể đầy đủ chấp nhận [CHỜ ĐO]/[CHỜ ĐO] mẫu không an toàn (KTC Wilson 95%: [CHỜ ĐO]) và phục vụ [CHỜ ĐO]/[CHỜ ĐO] mẫu an toàn. Ở tình huống kiểm tra lại lạc quan, [CHỜ ĐO] trên [CHỜ ĐO] mẫu bị chặn đúng. Kết quả an toàn ở Bảng 7.12 vì vậy giữ được trên dữ liệu có nhãn độc lập, trong giới hạn của cận trên [CHỜ ĐO]%.”", { size: 24 }));
ch.push(P("**Nếu có mẫu không an toàn lọt qua.** “Trên bộ có nhãn độc lập, biến thể đầy đủ chấp nhận [CHỜ ĐO]/[CHỜ ĐO] mẫu không an toàn, tập trung ở nhóm [CHỜ ĐO]. Kết quả 0/62 ở Bảng 7.12 vì vậy không khái quát được, và khóa luận hạ mệnh đề an toàn xuống thành: chứng chỉ chặn các nhóm trôi mà cổng cứng kiểm tra trực tiếp, không bảo đảm với các nhóm khác.”", { size: 24 }));
ch.push(H3("Cần cập nhật khi có số"));
ch.push(P("Bảng 7.12 và Mục 7.8.3 (bỏ nhãn thăm dò nếu đã duyệt), Mục 7.11, câu cuối của Mục 7.8.3 (“kết quả chưa thể phát biểu là…”), Bảng 7.15 dòng 3, Mục 5.7.6 (bổ sung bằng chứng cho kiểm tra lại lạc quan), RQ3.", { size: 24 }));

// ---- 2.4
ch.push(H2("2.4 Bộ điều khiển trên câu hỏi diễn đạt lại (xác nhận lại Bảng 7.11)"));
ch.push(H3("Câu hỏi cần trả lời"));
ch.push(P("Vai trò của tầng L1 và của chứng chỉ trên câu hỏi diễn đạt lại, sau khi bộ đo đã được sửa lỗi trạng thái toàn cục.", { indent: true }));
ch.push(H3("Tình trạng và lý do"));
ch.push(P("Cần xác nhận lại. Đơn vị controller-clusters đã chạy ngày 21/10/2026, trước bản sửa ngày 03/11/2026; bản v3 chỉ tính lại từ cùng các quan sát và không gọi lại mô hình nên không phải phép đo mới. Ước lượng chạy lại khoảng 0,3 triệu token.", { indent: true }));
ch.push(H3("Số liệu hiện có [ĐÃ CÓ] và một điều cần chỉnh trong khóa luận"));
ch.push(P(`Biến thể đầy đủ phục vụ ${pp.tracecag_cached.served_all}/64 quan sát (${pp.tracecag_cached.hit_layers_all.L0} qua L0, ${pp.tracecag_cached.hit_layers_all.L1} qua L1) và dùng ${k(pp.tracecag_cached.prompt_tokens_cold)} token prompt ở lượt lạnh so với ${k(pp.l2_only.prompt_tokens_cold)} khi luôn dựng lại (Hình B5). Mục 7.8.2 hiện viết rằng việc biến thể “L0 và L1, có chứng chỉ” không trúng L1 lần nào chưa giải thích được. Định nghĩa biến thể trong mã (ModeSpec, catalog.py) đặt enable_patch = False cho biến thể này, mà quyết định REUSE chỉ áp dụng khi câu hỏi chuẩn hóa trùng ứng viên, nên cách diễn đạt khác chỉ có thể được phục vụ qua PATCH. Đoạn này nên được viết lại theo lời giải thích đó, kèm chú thích “không vá” ở tên biến thể trong Bảng 7.11 và Bảng 7.12.`, { indent: true }));
ch.push(H3("Việc cần làm để hoàn tất"));
ch.push(BUL("**Chạy lại** đơn vị controller-clusters trên bộ đo đã sửa."));
ch.push(BUL("**Ghi thêm hai đại lượng** mà báo cáo hiện không ghi: số ứng viên L1 được tạo và được xét ở mỗi quyết định, và thứ tự các cách diễn đạt trong từng cụm, để tách được “có ứng viên nhưng bị từ chối đúng” khỏi “chưa có ứng viên”, và tách hiệu ứng dùng chung bộ đệm trong cụm khỏi hiệu ứng trên truy vấn mới."));
ch.push(BUL("**Đề xuất cần quyết định (mở rộng phạm vi):** thêm biến thể có chứng chỉ và vá nhưng tắt kiểm tra lại (enable_recheck = False). Hiện không biến thể nào cô lập vai trò của bước kiểm tra lại, trong khi đó chính là cơ chế của dòng 3."));
ch.push(H3("Bảng kết quả để điền"));
ch.push(CAP("__Bảng A5. Bộ điều khiển trên câu hỏi diễn đạt lại sau khi sửa bộ đo (32 câu × 2 lượt)__"));
const prow = (key, lab) => [lab, `${pp[key].served_all}/64 (${pc(pp[key].served_all / 64)}%)`, `${pp[key].hit_layers_all.L0 || 0} / ${pp[key].hit_layers_all.L1 || 0}`, k(pp[key].prompt_tokens_cold), W, W];
ch.push(table([2500, 1500, 1100, 1250, 1350, 1371], ["Biến thể", "Phục vụ từ bộ đệm [lượt 21/10]", "L0 / L1 [lượt 21/10]", "Token prompt lượt lạnh [lượt 21/10]", "Phục vụ, sau khi sửa", "Ứng viên tạo / xét"], [
  prow("l2_only", "Luôn dựng lại"), prow("exact_cache", "Chỉ L0"), prow("l0_l1_no_certificate", "L0 + L1, không chứng chỉ"), prow("l0_l1_certificate", "L0 + L1, có chứng chỉ (không vá)"), prow("tracecag_cached", "TRACE-CAG đầy đủ"),
], { size: 17, center: [1, 2, 3, 4, 5] }));
ch.push(GAP());
ch.push(H3("Đoạn văn mẫu"));
ch.push(P("“Sau khi sửa bộ đo, biến thể đầy đủ phục vụ [CHỜ ĐO]/64 quan sát, trong đó [CHỜ ĐO] qua L1, và dùng [CHỜ ĐO] token prompt ở lượt lạnh so với [CHỜ ĐO] của biến thể luôn dựng lại. Báo cáo nay ghi số ứng viên được tạo và được xét: [CHỜ ĐO] ứng viên được tạo, [CHỜ ĐO] được xét và [CHỜ ĐO] bị từ chối đúng. Biến thể có chứng chỉ nhưng không vá phục vụ [CHỜ ĐO]/64 quan sát, đúng bằng biến thể chỉ có L0, vì quyết định REUSE chỉ áp dụng cho câu hỏi chuẩn hóa trùng khớp.”", { size: 24 }));
ch.push(H3("Cần cập nhật khi có số"));
ch.push(P("Bảng 7.11, Mục 7.8.2 (đoạn về biến thể có chứng chỉ và hai điều chưa thể kết luận), Mục 7.11, Bảng 7.15 dòng 4.", { size: 24 }));

// ---- 2.5
ch.push(H2("2.5 Nhánh đồ thị tri thức khái niệm trên bộ hỏi đáp"));
ch.push(H3("Câu hỏi cần trả lời"));
ch.push(P("Nhánh đồ thị tri thức đóng góp riêng bao nhiêu cho chất lượng câu trả lời?", { indent: true }));
ch.push(H3("Tình trạng và lý do"));
ch.push(P(`Chưa thiết kế. Số liệu chiến dịch cho biết cụ thể vì sao chưa đo được [ĐÃ CÓ]: bước mở rộng đồ thị chạy ở ${kg.expanded_nonempty}/500 câu và sinh ${k(kg.nodes_total)} nút, nhưng bộ xếp hạng là flat ở 498/500 câu và đồ thị dựng theo đoạn tắt ở 500/500 câu, nên các nút không đến bộ đọc. Hơn nữa ${pc(kg.namespaces.grammar / kg.nodes_total)}% số nút là khái niệm ngữ pháp của bộ học tiếng Anh, không liên quan thực thể của MuSiQue (Hình B6). Vì vậy không có tham số nào để “bật hay tắt” đồ thị ở thứ bộ đọc nhìn thấy.`, { indent: true }));
ch.push(H3("Hai hướng thiết kế (cần quyết định)"));
ch.push(BUL("**Hướng 1, trên MuSiQue.** Thêm một nhánh có đồ thị dựng theo đoạn văn (jit_graph bật, bộ xếp hạng theo đồ thị) và so với nhánh flat trong cùng lượt, mỗi phép so chỉ khác đúng một tham số như quy ước của benchmark. Hướng này gần với phần việc của HippoRAG nên cần nêu rõ nó không phải đồ thị khái niệm của sản phẩm. Chi phí token chưa ước lượng."));
ch.push(BUL("**Hướng 2, trên nhiệm vụ học tập.** Đo nhánh đồ thị trên chính việc nó phục vụ: độ chính xác của khái niệm hạt giống so với nhãn khái niệm trên một bộ câu hỏi ngữ pháp có nhãn, và chất lượng giải thích. Phần độ chính xác khái niệm tính ngoại tuyến từ trường kg_seed_concepts đã được ghi lại, không tốn token. Hướng này khớp mục đích của đồ thị hơn nhưng cần bộ dữ liệu có nhãn mới."));
ch.push(P("Một thăm dò cũ trong tài liệu kỹ thuật (bộ MuSiQue cũ, 2 bước, n = 200) cho thấy xếp hạng giữ nguyên thứ tự của bộ truy hồi cao hơn xếp hạng theo đồ thị +4,4 điểm (p = 0,048); do bộ đo cũ có lỗi nên chỉ được dùng như gợi ý về chiều của hiệu ứng, không đưa vào khóa luận như kết quả.", { indent: true }));
ch.push(H3("Bảng kết quả để điền (khung chung, tùy hướng)"));
ch.push(CAP("__Bảng A6. Giá trị riêng của nhánh đồ thị tri thức__"));
ch.push(table([3000, 1700, 1500, 1500, 1371], ["Cấu hình (khác đúng một tham số)", "Thước đo chính", "Hiệu (KTC 95%)", "Token / câu", "n"], [
  ["Bộ xếp hạng flat (hiện tại)", W, "—", W, W], ["Có đồ thị (hướng 1: jit_graph; hướng 2: khái niệm hạt giống)", W, W, W, W],
], { size: 18, center: [1, 2, 3, 4] }));
ch.push(GAP());
ch.push(P("**Đoạn văn mẫu.** “Để tách đóng góp của đồ thị, nhóm đo một nhánh khác nhánh nền đúng một tham số là [CHỜ ĐO]. Hiệu của nhánh có đồ thị là [CHỜ ĐO] (KTC 95%: [CHỜ ĐO]; n = [CHỜ ĐO]) với chi phí [CHỜ ĐO] token mỗi câu, nên đóng góp riêng của đồ thị là [CHỜ ĐO].” Cho đến khi có số, khóa luận giữ nguyên câu ở Mục 7.13 rằng đóng góp riêng của đồ thị chưa có số liệu.", { size: 24 }));

// ---- 2.6
ch.push(H2("2.6 Thử nghiệm với người học"));
ch.push(H3("Câu hỏi cần trả lời"));
ch.push(P("Việc cá nhân hóa của TRACE-CAG có cải thiện kết quả học của người học so với bản không cá nhân hóa hay không (RQ3, phần hiệu quả sư phạm).", { indent: true }));
ch.push(H3("Tình trạng và lý do"));
ch.push(P("Chưa thực hiện, và không thể thay bằng số liệu benchmark: F1 trên MuSiQue đo khả năng trả lời câu hỏi kiến thức, không đo việc người học tiếp thu. Bảng 7.16 mới là một ma trận đánh giá định tính. Đây là việc thiết kế nghiên cứu hơn là chạy thêm, nên khung dưới đây là đề xuất để người thực hiện quyết định, chưa phải kế hoạch đã chốt.", { indent: true }));
ch.push(CAP("__Bảng A7. Khung thiết kế đề xuất cho thử nghiệm với người học__"));
ch.push(table([2300, 4400, 2371], ["Thành phần", "Đề xuất", "Ghi chú"], [
  ["Thiết kế", "Trước–sau có nhóm đối chứng; phân nhóm ngẫu nhiên", "Nhóm đối chứng dùng bản không cá nhân hóa"],
  ["Đối tượng", "Người học tiếng Anh trình độ [CHỜ XÁC ĐỊNH]", "Nêu tiêu chí nhận vào và loại ra"],
  ["Thời lượng", "[CHỜ XÁC ĐỊNH] tuần", "Gồm một lượt đo giữ lại sau khi kết thúc"],
  ["Chỉ số chính", "Điểm kiểm tra trước–sau theo thang đã chuẩn hóa", "Báo hiệu và KTC, không chỉ p"],
  ["Chỉ số phụ", "Giữ lại sau [CHỜ XÁC ĐỊNH] tuần; mức hoàn thành; thời gian học", "Dùng bộ ghi thời gian học đã có trong ứng dụng"],
  ["Cỡ mẫu", "[CHỜ XÁC ĐỊNH]", "Tính từ độ lệch chuẩn của thang đã chọn"],
  ["Đạo đức", "Đồng ý tham gia, ẩn danh dữ liệu", "Cần phê duyệt trước khi chạy"],
], { size: 18 }));
ch.push(GAP());

// ---- 3 lịch
ch.push(H1("3. Lịch và ngân sách quota"));
ch.push(P("Hình A1 so ước lượng token của các phép đo có đơn vị chiến dịch với hạn mức một ngày (19 tổ chức × 200.000 token × 0,85 ≈ 3,23 triệu). Hai đơn vị fair-* nằm trong hai phiên riêng; năm đơn vị trôi trạng thái và đơn vị diễn đạt lại cộng lại khoảng 1,3 triệu token và vừa trong một phiên, nhưng chỉ chạy được sau khi quyết định các thay đổi bộ đo ở Mục 1. Phép đo 5 chưa có ước lượng và phép đo 6 nằm ngoài chiến dịch.", { indent: true }));
ch.push(fig(IMG + "fig7_budget.png", 520));
ch.push(CAP("__Hình A1. Token ước tính của các phép đo còn thiếu so với hạn mức một ngày của chiến dịch.__"));
ch.push(CAP("__Bảng A8. Thứ tự đề xuất__"));
ch.push(table([1200, 5200, 2671], ["Thời điểm", "Việc", "Điều kiện"], [
  ["05/11/2026", "fair-cag-n500 tự chạy trong phiên mới", "Hạn mức mở lúc 00:05 UTC; Mac không ngủ, không đóng nắp"],
  ["06/11/2026", "fair-rag-n500, rồi cổng sẵn sàng và gói đóng băng", "Cả hai đơn vị fair-* phải hợp lệ"],
  ["Sau 06/11", "Quyết định phép đo 3, 4 và 5: đi vào lượt đóng băng này hay thành đợt bổ sung", "Cần sửa mã bộ đo nên phải đóng băng lại"],
  ["Sau khi có số", "Cập nhật khóa luận theo danh sách ở từng mục; chạy lại pdf/TRACE-CAG.tex", "Chỉ trích số khi panel báo hợp lệ"],
], { size: 19 }));
ch.push(GAP());

// ---- 4 guard
ch.push(H1("4. Điều khóa luận chưa được phát biểu cho đến khi có số"));
ch.push(P("Bảng A9 là danh sách các mệnh đề bị giữ lại, mỗi mệnh đề kèm điều kiện để được phát biểu. Danh sách giúp tránh việc một đoạn văn trong chương khác vô tình đi quá bằng chứng hiện có.", { indent: true }));
ch.push(CAP("__Bảng A9. Mệnh đề chưa được phát biểu và điều kiện__"));
ch.push(table([3700, 3500, 1871], ["Mệnh đề", "Điều kiện để được phát biểu", "Phép đo"], [
  ["Đường dựng lại hơn RAG top-5 khi chính sách đọc bằng nhau", "fair-rag-n500 hợp lệ và KTC của hiệu loại 0", "1"],
  ["Đường dựng lại hơn CAG khi chính sách đọc bằng nhau", "fair-cag-n500 hợp lệ và KTC của hiệu loại 0", "2"],
  ["F1 cao hơn HippoRAG 2 hoặc CAG", "Hiện không: KTC chứa 0; không đổi nếu fair-cag-n500 vẫn chứa 0", "2"],
  ["Cơ chế an toàn khái quát sang lưu lượng thật", "Nhãn duyệt độc lập, kiểm tra bao phủ đạt cả bốn tình huống", "3"],
  ["Kiểm tra lại lạc quan (Mục 5.7.6) đã được kiểm chứng", "Tình huống lạc quan được đo và đạt", "3"],
  ["L1 phục vụ một tỷ lệ cụ thể trên truy vấn mới", "Chạy lại sau sửa bộ đo, ghi số ứng viên, tách hiệu ứng dùng chung trong cụm", "4"],
  ["Đồ thị tri thức cải thiện câu trả lời", "Nhánh có đồ thị khác đúng một tham số, đo ở ≥ 500 câu hoặc bộ nhiệm vụ học tập", "5"],
  ["Cá nhân hóa cải thiện kết quả học", "Thử nghiệm trước–sau có nhóm đối chứng", "6"],
], { size: 19 }));
ch.push(GAP());

// ---- 5 checklist
ch.push(H1("5. Việc còn lại sau khi có số"));
ch.push(P("Ngoài các cập nhật ghi ở từng mục, những nơi sau cần được rà soát một lần khi cả hai đơn vị fair-* hợp lệ.", { indent: true }));
ch.push(CAP("__Bảng A10. Danh sách rà soát__"));
ch.push(table([3000, 6071], ["Vị trí", "Việc cần làm"], [
  ["Bảng 7.15 và Mục 7.10", "Đổi trạng thái từng dòng; xóa dòng đã đo; giữ nguyên lý do cho dòng chưa đo"],
  ["Mục 7.4, 7.5, 7.11, 7.14 (RQ2, RQ3) và Bảng K.1", "Thay số sơ bộ bằng số 500 câu; xem lại câu “không tuyên bố hơn…” theo kịch bản xảy ra"],
  ["Hình 7.2 và Bảng 7.9", "Thêm điểm RAG cùng chính sách và CAG cùng chính sách"],
  ["Mục 7.8.2, Bảng 7.11, Bảng 7.12", "Viết lại giải thích biến thể có chứng chỉ không vá; chú thích tên biến thể"],
  ["Hai bản tóm tắt, Mục 1, kết luận", "Cập nhật câu nêu điểm cân bằng và bỏ nhãn “sơ bộ”"],
  ["docs/TRACE_CAG.md, docs/TONG_KET_BENCHMARK.md, pdf/TRACE-CAG.tex", "Cập nhật số chính và biên dịch lại; chỉ sau khi cổng sẵn sàng đạt"],
], { size: 19 }));
build("Nội dung còn thiếu: các kết quả chưa chạy ở Mục 7.10", "NỘI DUNG CÒN THIẾU · kết quả chưa chạy ở Mục 7.10", ch, process.argv[2]);
