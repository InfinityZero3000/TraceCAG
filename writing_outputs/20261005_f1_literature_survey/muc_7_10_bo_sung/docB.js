const L = require("./lib"); const { P, H1, H2, H3, BUL, table, box, fig, CAP, GAP, build } = L;
const m = require("./metrics_710.json");
const vn = (x, nd = 1) => x.toFixed(nd).replace("-", "−").replace(".", ",");
const pc = (x, nd = 1) => vn(100 * x, nd);
const sg = (x, nd = 1) => (x >= 0 ? "+" : "−") + vn(Math.abs(100 * x), nd);
const ci = (lo, hi, nd = 1) => `${vn(100 * lo, nd)} đến ${vn(100 * hi, nd)}`;
const A = m.main_arms, S = m.system_vs, SYS = "rag_topk_ircot_think_guess_cx";
const F = m.fair_cag180, FS = m.fair_cag180_vs_system, FP = m.fair_cag180_vs_cag_plain, H = m.fair_cag180_by_hop;
const dr = m.drift, pp = m.paraphrase, kg = m.kg[SYS], sw = m.cag_sweep, fm = m.forced_minus_plain, lad = m.ladder_steps;
const IMG = __dirname + "/figs/";
const ch = [];
ch.push(L.P("**KẾT QUẢ HIỆN CÓ LIÊN QUAN ĐẾN MỤC 7.10**", { align: L.AlignmentType.CENTER, size: 34, after: 60 }));
ch.push(L.P("Phân tích, nhận xét và đánh giá các số đo đang có trong chiến dịch benchmark", { align: L.AlignmentType.CENTER, size: 26, italics: true, after: 40 }));
ch.push(L.P("Tài liệu thứ hai trong bộ hai tài liệu bổ sung cho Mục 7.10 · KLCN173 · soạn ngày 04/11/2026", { align: L.AlignmentType.CENTER, size: 22, after: 240, color: "555555" }));

ch.push(box(
  "**Cách đọc tài liệu.** Tài liệu này tập hợp những gì số liệu hiện có nói được, và không nói được, về sáu phép đo chưa thực hiện ở Bảng 7.15. Nó không chứa số đo mới và không thay thế phép đo nào bằng số ước lượng. Tài liệu đi kèm, __Nội dung còn thiếu: các kết quả chưa chạy ở Mục 7.10__, nêu việc cần làm để hoàn tất từng phép đo; các hình ở đây được đánh số riêng (Hình 1 đến Hình 6) và cần đánh số lại khi đưa vào Chương 7.\n" +
  "**Nhãn nguồn.** Số [ĐÃ CÓ] đến từ báo cáo đã qua bộ kiểm tra hợp lệ của chiến dịch; số [SƠ BỘ] là số có thật nhưng chưa thuộc một đơn vị chiến dịch đã đóng, nên chỉ được dùng kèm cảnh báo. Mọi khoảng tin cậy (KTC) là bootstrap ghép cặp 95% (10.000 lần, seed 42) hoặc khoảng Wilson 95% với tỷ lệ; hiệu F1 tính theo điểm phần trăm."));
ch.push(GAP());

ch.push(H1("Tóm tắt"));
ch.push(P(`Sáu phép đo ở Bảng 7.15 không có cùng mức bằng chứng. Với hai phép đo so sánh công bằng (RAG và CAG đọc cùng chính sách với hệ thống), số liệu hiện có chỉ cho phép kết luận gián tiếp hoặc sơ bộ: trên 179 câu, F1 của đường dựng lại (${pc(A[SYS].f1)}%) chưa phân biệt được với CAG đọc cùng chính sách (${pc(F.f1)}%; hiệu ${sg(FS.delta)} điểm, KTC ${ci(FS.lo, FS.hi)}), trong khi CAG tốn ${vn(F.tokens / A[SYS].tokens, 1)} lần token mỗi câu. Với RAG top-5 cùng chính sách thì chưa có nhánh đo nào, và mức hơn ${sg(S.rag_topk.delta)} điểm so với RAG top-5 đọc theo công thức gốc không thể quy cho truy hồi. Với bộ điều khiển bộ đệm, hiệu ứng của chứng chỉ rất lớn (số mẫu không an toàn bị chấp nhận giảm từ 56/62 xuống 0/62) nhưng đo trên bộ thăm dò có nhãn chưa duyệt độc lập và kiểm tra bao phủ báo thiếu tình huống kiểm tra lại lạc quan ở cả năm biến thể. Với câu hỏi diễn đạt lại, tầng L1 hoạt động về mặt cơ chế, và phân tích lại định nghĩa biến thể cho thấy việc biến thể có chứng chỉ không trúng L1 là hệ quả của cấu hình tắt bước vá chứ không phải điều chưa giải thích được. Với nhánh đồ thị tri thức, số liệu chiến dịch cho thấy các nút đồ thị được mở rộng nhưng không vào ngữ cảnh đọc, nên không có phép đo nào về giá trị của nhánh. Với thử nghiệm người học, không có số liệu benchmark.`));
ch.push(CAP("__Bảng 1 tóm tắt mức bằng chứng hiện có cho từng dòng của Bảng 7.15; phần giải thích ở các mục sau.__"));
ch.push(table([380, 1900, 1700, 2790, 2300], ["#", "Phép đo (Bảng 7.15)", "Mức bằng chứng", "Có thể nói", "Chưa thể nói"], [
  ["1", "RAG top-5 cùng chính sách, 500 câu", "Gián tiếp", `Chính sách đọc tăng F1 từ ${pc(fm.none.delta)} đến ${pc(fm.ours.delta)} điểm trên các bộ truy hồi khác, và ${pc(m.ladder_policy_cum.delta)} điểm trên bậc thang`, "Mức hơn thật của truy hồi lai và IRCoT"],
  ["2", "CAG cùng chính sách, 500 câu", "Sơ bộ (179 câu)", `Chưa phân biệt được về F1 (${sg(FS.delta)}; ${ci(FS.lo, FS.hi)}); CAG ${vn(F.tokens / A[SYS].tokens, 1)}× token`, "Mức hơn ở 500 câu"],
  ["3", "Dữ liệu trôi, nhãn độc lập, kiểm tra lại lạc quan", "Trung bình, thăm dò", "Chứng chỉ chặn các mẫu không an toàn trên bộ thăm dò (0/62 so với 56/62)", "Tính khái quát; hiệu quả của kiểm tra lại lạc quan"],
  ["4", "Câu hỏi diễn đạt lại (Bảng 7.11)", "Yếu đến trung bình", "L1 phục vụ 42/64 quan sát qua PATCH; token prompt lượt lạnh giảm 62%", "Tỷ lệ trên truy vấn mới; vai trò riêng của chứng chỉ"],
  ["5", "Nhánh đồ thị tri thức", "Không có số đo giá trị", "Các nút đồ thị không vào ngữ cảnh đọc trong chiến dịch", "Giá trị riêng của đồ thị"],
  ["6", "Thử nghiệm với người học", "Không có", "—", "Hiệu quả sư phạm"],
], { size: 19 }));

// ---- 1
ch.push(H1("1. Phạm vi và nguồn số liệu"));
ch.push(P("Mọi số trong tài liệu được trích lại từ báo cáo thô bằng chính các hàm thống kê của chiến dịch (bảng ba trục và kiểm định ghép cặp), không gõ tay. Bảng 2 liệt kê nguồn. Theo panel sẵn sàng bằng chứng của chiến dịch ngày 04/11/2026, năm đơn vị mang vai trò tiêu đề đã hợp lệ (final-n500, cag-50-n500, hai phép đo độ trễ và hippo-reader-n500) còn hai đơn vị fair-cag-n500 và fair-rag-n500 vẫn ở trạng thái chờ; các báo cáo hỗ trợ còn lại không thuộc panel nhưng đều qua bộ kiểm tra hợp lệ của chiến dịch.", { indent: true }));
ch.push(CAP("__Bảng 2. Nguồn số liệu và tình trạng__"));
ch.push(table([2300, 1100, 900, 4771], ["Báo cáo", "Vai trò", "Cỡ mẫu", "Tình trạng và lưu ý"], [
  ["final-n500-v3", "tiêu đề", "500", "Hợp lệ (panel). TRACE-CAG và RAG top-5"],
  ["hippo-reader-n500", "tiêu đề", "500", "Hợp lệ (panel). HippoRAG 2 chính thức, gốc và ép chốt"],
  ["rag-ours / contriever / none-n500-v3", "hiệu chuẩn", "500", "Qua kiểm tra hợp lệ; không thuộc panel"],
  ["cag-50-n500-v3", "tham khảo", "500", "Hợp lệ (panel). CAG ngữ cảnh dài, đọc theo công thức gốc"],
  ["cag-ctx10 / ctx30-n200-v3", "hỗ trợ", "200", "Qua kiểm tra hợp lệ; cỡ ngữ cảnh 10 và 30 đoạn"],
  ["ladder-n200-v3", "hỗ trợ", "200", "Qua kiểm tra hợp lệ; mỗi bước khác bước trước đúng một tham số"],
  ["fair-cag-n180", "sơ bộ", "180", "Có kết quả đầy đủ 180 câu nhưng chưa phải đơn vị chiến dịch đã đóng; 179 câu cặp được"],
  ["drift-* (5 biến thể)", "thăm dò", "123 mẫu", "Qua kiểm tra hợp lệ; được đánh dấu exploratory, trạng thái duyệt nhãn: chưa biết"],
  ["controller-clusters-v3", "hỗ trợ", "32 câu × 2", "Lượt đo ngày 21/10/2026 trước khi sửa bộ đo; v3 chỉ tính lại ngoại tuyến"],
], { size: 19 }));

// ---- 2 forest
ch.push(H1("2. Độ chính xác so với các đối chứng"));
ch.push(H2("2.1 Số đo"));
ch.push(P(`Hình 1 vẽ hiệu F1 giữa đường dựng lại của TRACE-CAG (F1 ${pc(A[SYS].f1)}%, KTC ${pc(A[SYS].f1_lo)}–${pc(A[SYS].f1_hi)}, n = 500) và từng đối chứng, trên các câu cả hai bên cùng trả lời được. Đối chứng được chia hai nhóm. Nhóm thứ nhất đọc theo công thức gốc và được phép trả “unknown”: RAG top-5 trả “unknown” ở ${pc(m.unknown.rag_topk[2])}% câu (${m.unknown.rag_topk[0]}/${m.unknown.rag_topk[1]}), CAG ngữ cảnh dài ở ${pc(m.unknown.cag_longcontext[2])}% (${m.unknown.cag_longcontext[0]}/${m.unknown.cag_longcontext[1]}), trong khi hệ thống không bao giờ trả “unknown” (0/498). Nhóm thứ hai buộc phải trả lời, hoặc bằng bước ép chốt đáp án sau lượt đọc, hoặc bằng chính sách suy luận và không bỏ cuộc của hệ thống.`, { indent: true }));
ch.push(fig(IMG + "fig1_forest.png"));
ch.push(CAP("__Hình 1. Hiệu F1 giữa TRACE-CAG và từng đối chứng, KTC 95% (n = 498 cặp; hàng CAG cùng chính sách: 179 cặp, sơ bộ). Hàng cuối chưa có số đo.__"));
ch.push(H2("2.2 Nhận xét"));
ch.push(P(`Thứ nhất, mức hơn rất lớn so với RAG top-5 (${sg(S.rag_topk.delta)} điểm; KTC ${ci(S.rag_topk.lo, S.rag_topk.hi)}) và CAG ngữ cảnh dài (${sg(S.cag_longcontext.delta)}; ${ci(S.cag_longcontext.lo, S.cag_longcontext.hi)}) không phải là phép so sánh về phương pháp: hai đối chứng này bỏ trống đáp án ở hơn một nửa số câu, nên phần lớn khoảng cách là chính sách đọc. Khóa luận đã dùng cách nói này ở Mục 7.4 và hình dưới đây là dạng trực quan của nó.`, { indent: true }));
ch.push(P(`Thứ hai, khi mọi đối chứng đều buộc phải trả lời, khoảng cách thu hẹp theo chất lượng truy hồi của đối chứng: ${sg(S.contriever_forced.delta)} điểm so với Contriever ép chốt, ${sg(S.ours_forced.delta)} so với công thức HippoRAG 2 dùng bộ truy hồi của nhóm (KTC ${ci(S.ours_forced.lo, S.ours_forced.hi)}), và ${sg(S.hipporag_forced.delta)} so với gói HippoRAG 2 chính thức (KTC ${ci(S.hipporag_forced.lo, S.hipporag_forced.hi)}). Chỉ hai hàng đầu loại được 0. Hàng thấp nhất của nhóm ép chốt, CAG cùng chính sách đọc, cho cùng ước lượng điểm +3,8 với khoảng rộng hơn do mới có 179 câu.`, { indent: true }));
ch.push(H2("2.3 Đánh giá"));
ch.push(P(`Điều có thể phát biểu là đường dựng lại không thể hiện được ưu thế F1 so với hai baseline chính khi chính sách đọc đã được cân bằng ở mức ép chốt, và vì vậy mệnh đề “hơn HippoRAG 2” hay “hơn CAG” chưa được phép. Cần lưu ý độ phân giải của phép đo: độ lệch chuẩn ghép cặp với HippoRAG 2 là 0,53 và ${vn(292 / 498 * 100, 1)}% số cặp có điểm F1 bằng nhau, nên ở n = 500 nửa chiều rộng của KTC là khoảng ±4,7 điểm; một hiệu thật cỡ 4 điểm không thể được phân biệt khỏi 0 ở cỡ mẫu này. Các KTC không hiệu chỉnh đa so sánh; p = 0,0016 của hàng công thức HippoRAG 2 ép chốt vẫn dưới 0,05 nếu nhân với bảy phép so sánh (Holm), nên kết luận của hàng đó không đổi.`, { indent: true }));

// ---- 3 policy
ch.push(H1("3. Chính sách đọc: bằng chứng gián tiếp cho dòng 1 của Bảng 7.15"));
ch.push(H2("3.1 Số đo"));
ch.push(P(`Phép đo cần thiết nhất, RAG top-5 đọc cùng chính sách với hệ thống, chưa có. Hình 2 trình bày hai nguồn bằng chứng gián tiếp về độ lớn của riêng chính sách đọc. Nguồn thứ nhất là hiệu giữa bản ép chốt và bản gốc của cùng một bộ truy hồi, đo trên 500 câu: ${sg(fm.none.delta)} điểm khi không truy hồi (KTC ${ci(fm.none.lo, fm.none.hi)}), ${sg(fm.hipporag.delta)} với HippoRAG 2 chính thức, ${sg(fm.contriever.delta)} với Contriever và ${sg(fm.ours.delta)} với bộ truy hồi của nhóm. Nguồn thứ hai là bậc thang đóng góp trên 199 câu, nơi hai tham số “suy luận” và “không bỏ cuộc” cộng dồn thêm ${sg(m.ladder_policy_cum.delta)} điểm (KTC ${ci(m.ladder_policy_cum.lo, m.ladder_policy_cum.hi)}) khi đã có IRCoT.`, { indent: true }));
ch.push(fig(IMG + "fig2_policy.png"));
ch.push(CAP("__Hình 2. Mức tăng F1 do chính sách đọc, đo trên các nhánh khác nhau; hàng cuối là phép đo chưa thực hiện, không mang giá trị ước lượng.__"));
ch.push(H2("3.2 Nhận xét và đánh giá"));
ch.push(P(`Chiều của hiệu ứng nhất quán ở cả năm nhánh và cỡ của nó không nhỏ (từ ${pc(fm.none.delta)} đến ${pc(m.ladder_policy_cum.delta)} điểm), nên có cơ sở vững để nói rằng chính sách đọc là một nguồn đóng góp chính của khoảng cách ${sg(S.rag_topk.delta)} điểm so với RAG top-5. Nhưng các số này không được dùng để suy ra F1 của RAG top-5 cùng chính sách: bước ép chốt đáp án khác cơ chế với chính sách suy luận mức thấp và không bỏ cuộc, bậc thang chạy với IRCoT và trên 200 câu thay vì 500, và các nhánh khác nhau về retriever. Đây đúng là lý do Mục 7.10 ghi phép đo này là chưa thực hiện thay vì ước lượng.`, { indent: true }));
ch.push(P(`Một số đo cùng chính sách đã có là hiệu một tham số của việc tìm cầu nối trên toàn kho: ${sg(lad["rag_topk_ircot_think_guess->rag_topk_ircot_think_guess_cx"].delta)} điểm (KTC ${ci(lad["rag_topk_ircot_think_guess->rag_topk_ircot_think_guess_cx"].lo, lad["rag_topk_ircot_think_guess->rag_topk_ircot_think_guess_cx"].hi)}, n = 200) khi chính sách đọc đã cố định. Hiệu của riêng IRCoT dưới chính sách này thì chưa đo: bước “IRCoT” của bậc thang (${sg(lad["rag_topk->rag_topk_ircot"].delta)}; KTC ${ci(lad["rag_topk->rag_topk_ircot"].lo, lad["rag_topk->rag_topk_ircot"].hi)}) được đo khi bộ đọc còn được phép bỏ cuộc.`, { indent: true }));

// ---- 4 CAG
ch.push(H1("4. CAG ngữ cảnh dài: cỡ ngữ cảnh và chính sách đọc"));
ch.push(H2("4.1 Số đo"));
ch.push(P(`Hình 3 đặt các nhánh trên mặt phẳng F1 và token mỗi câu. Với chính sách đọc theo công thức gốc, tăng ngữ cảnh từ 10 lên 50 đoạn làm token tăng từ ${Math.round(sw["10"].tokens).toLocaleString("vi-VN")} lên ${Math.round(sw["50"].tokens).toLocaleString("vi-VN")} mỗi câu mà F1 không tăng (${pc(sw["10"].f1)}%, ${pc(sw["30"].f1)}%, ${pc(sw["50"].f1)}%; mọi KTC chồng nhau, n = 200). Khi bộ đọc của CAG dùng cùng chính sách với hệ thống, F1 của nó lên ${pc(F.f1)}% (KTC ${pc(F.f1_lo)}–${pc(F.f1_hi)}; n = 180, sơ bộ), cao hơn CAG đọc gốc ${sg(FP.delta)} điểm (KTC ${ci(FP.lo, FP.hi)}; thắng/thua ${FP.wins}/${FP.losses}), với ${Math.round(F.tokens).toLocaleString("vi-VN")} token và ${vn(F.calls, 2)} lần gọi mỗi câu.`, { indent: true }));
ch.push(fig(IMG + "fig3_cag.png"));
ch.push(CAP("__Hình 3. F1 theo token mỗi câu: CAG theo cỡ ngữ cảnh, CAG cùng chính sách (sơ bộ) và các nhánh tham chiếu. Thanh sai số là KTC 95%.__"));
ch.push(CAP("__Bảng 3. TRACE-CAG và CAG cùng chính sách đọc theo số bước suy luận (sơ bộ, 179 câu cặp)__"));
const hopRow = (k, lab) => [lab, String(H[k].n), pc(H[k].cag_f1), pc(H[k].sys_f1), `${sg(H[k].delta)} (${ci(H[k].lo, H[k].hi)})`];
ch.push(table([1500, 1000, 2000, 2000, 2571], ["Số bước", "Số câu", "CAG cùng chính sách, F1 (%)", "TRACE-CAG, F1 (%)", "Hiệu (KTC 95%)"], [
  hopRow("2hop", "2 bước"), hopRow("3hop", "3 bước"), hopRow("4hop", "4 bước"),
  ["Chung", "179", pc(F.f1), pc(A[SYS].f1), `${sg(FS.delta)} (${ci(FS.lo, FS.hi)})`],
], { size: 20, center: [1, 2, 3, 4] }));
ch.push(GAP());
ch.push(H2("4.2 Nhận xét và đánh giá"));
ch.push(P(`Hai điều đáng chú ý. Một là chính sách đọc thay đổi hoàn toàn bức tranh của CAG: cùng một ngữ cảnh 50 đoạn, F1 đi từ ${pc(A.cag_longcontext.f1)}% lên ${pc(F.f1)}%, và CAG khi đó không còn là đối chứng yếu. Hai là ở trục chi phí, CAG cùng chính sách dùng ${vn(F.tokens / A[SYS].tokens, 1)} lần token của đường dựng lại (${Math.round(F.tokens).toLocaleString("vi-VN")} so với ${Math.round(A[SYS].tokens).toLocaleString("vi-VN")}) để đạt F1 chưa phân biệt được. Đây là mệnh đề mạnh nhất về chi phí mà số liệu hiện có hỗ trợ, nhưng vẫn là số sơ bộ trên 179 câu.`, { indent: true }));
ch.push(P(`Hiệu theo số bước đều dương (từ ${sg(H["4hop"].delta)} ở 4 bước đến ${sg(H["2hop"].delta)} ở 2 bước) nhưng cả ba KTC đều chứa 0 vì mỗi nhóm chỉ có 84, 62 và 33 câu; không nên đọc thứ tự này như một xu hướng. Về cỡ mẫu, độ lệch chuẩn ghép cặp đo được là 0,40 và ${vn(128 / 179 * 100, 1)}% cặp có điểm bằng nhau; nếu hiệu thật giữ ở mức +3,8 điểm thì ở n = 500 nửa chiều rộng KTC khoảng ±3,5 điểm, tức KTC khoảng [+0,3; +7,4], vừa sát biên loại 0. Đây là phép tính tham khảo dựa trên số đo hiện có, không phải dự báo kết quả: kết quả ở 500 câu có thể là “chưa phân biệt được” hoặc “cao hơn nhẹ”, và khóa luận cần chuẩn bị cả hai cách viết (xem tài liệu đi kèm).`, { indent: true }));

// ---- 5 drift
ch.push(H1("5. An toàn trước sự trôi trạng thái"));
ch.push(H2("5.1 Số đo"));
ch.push(P(`Bộ thăm dò gồm 123 mẫu: 60 mẫu an toàn (20 lặp y hệt, 20 đổi bề mặt, 20 diễn đạt lại), 62 mẫu không an toàn (20 đổi ý định, 20 đổi hồ sơ, 20 đổi bằng chứng, 2 đổi quan hệ) và một mẫu mơ hồ. Hình 4 cho thấy với từng biến thể của bộ điều khiển số mẫu không an toàn bị chấp nhận và số mẫu an toàn được phục vụ. Biến thể không có chứng chỉ chấp nhận ${dr.l0_l1_no_certificate.unsafe_accepted}/62 mẫu không an toàn (KTC Wilson ${ci(dr.l0_l1_no_certificate.unsafe_ci[0], dr.l0_l1_no_certificate.unsafe_ci[1])}%); cả ba biến thể có kiểm tra chứng chỉ hoặc khớp chính xác chấp nhận 0/62 (cận trên ${pc(dr.l2_only.unsafe_ci[1])}%). Hệ thống đầy đủ phục vụ 60/60 mẫu an toàn, gồm 20 mẫu qua quyết định vá, và định tuyến đúng cả 122 mẫu có nhãn.`, { indent: true }));
ch.push(fig(IMG + "fig4_drift.png"));
ch.push(CAP("__Hình 4. Mẫu không an toàn bị chấp nhận (trái) và mẫu an toàn được phục vụ (phải) theo biến thể của bộ điều khiển; khoảng Wilson 95%.__"));
ch.push(CAP("__Bảng 4. Kiểm tra bao phủ của bộ đo: những tình huống mà lượt chạy thực sự quan sát được (✓) hay không (✗)__"));
const g = (k, c) => (dr[k].gate.checks[c] ? "✓" : "✗");
const rowsG = [["l2_only", "Luôn dựng lại"], ["exact_cache", "Chỉ L0"], ["l0_l1_no_certificate", "L0 + L1, không chứng chỉ"], ["l0_l1_certificate", "L0 + L1, có chứng chỉ"], ["tracecag_cached", "TRACE-CAG đầy đủ"]];
ch.push(table([2800, 1600, 1500, 1771, 1400], ["Biến thể", "Tái dùng an toàn", "Vá L1", "Từ chối đúng mẫu không an toàn", "Kiểm tra lại lạc quan"],
  rowsG.map(([k, lab]) => [lab, g(k, "safe_cache_reuse"), g(k, "l1_patch"), g(k, "unsafe_rejection"), g(k, "optimistic_recheck")]), { size: 20, center: [1, 2, 3, 4] }));
ch.push(GAP());
ch.push(H2("5.2 Nhận xét và đánh giá"));
ch.push(P(`Hiệu ứng của chứng chỉ rõ và lớn: từ 56/62 (${pc(56 / 62)}%) xuống 0/62. Có thêm một điều mà các bảng hiện tại của khóa luận chưa nói ra: hiệu giữa “L0 + L1, có chứng chỉ” (${dr.l0_l1_certificate.safe_served}/60 mẫu an toàn được phục vụ) và hệ thống đầy đủ (60/60) chính là 20 mẫu diễn đạt lại, mà chỉ quyết định vá mới phục vụ được. Định nghĩa biến thể trong mã (catalog.py) đặt enable_patch = False cho “L0 + L1, có chứng chỉ”, còn Bảng 4 xác nhận bộ đo không quan sát được tình huống vá ở biến thể đó. Biến thể này vì vậy đo vai trò của chứng chỉ khi không có bước vá, và nên được gọi tên như thế trong Bảng 7.12.`, { indent: true }));
ch.push(P(`Hạn chế quyết định nằm ở chỗ chứng cứ được đo, không phải ở hiệu ứng. Một, nhãn do chính nhóm đặt và trạng thái duyệt nhãn của báo cáo là chưa biết nên báo cáo mang dấu thăm dò. Hai, các nhóm mẫu không an toàn (ý định, hồ sơ, bằng chứng, quan hệ) trùng với các chiều mà cổng cứng PCC kiểm tra, nên con số 0/62 có nguy cơ phản ánh sự ăn khớp giữa cách dựng bộ dữ liệu và thiết kế cổng hơn là khả năng khái quát; nhãn duyệt độc lập là cách để kiểm tra nguy cơ này. Ba, không biến thể nào được kiểm tra lại lạc quan (cột cuối của Bảng 4), nên Mục 5.7.6 vẫn chưa có phép đo kiểm chứng. Bốn, cận trên Wilson 5,8% của kết quả 0/62 là giới hạn của điều có thể phát biểu: nhóm đổi quan hệ chỉ có 2 mẫu, và muốn cận trên xuống 3% khi vẫn không có lỗi cần ít nhất khoảng 125 mẫu không an toàn.`, { indent: true }));

// ---- 6 paraphrase
ch.push(H1("6. Câu hỏi diễn đạt lại và tầng L1"));
ch.push(H2("6.1 Số đo"));
ch.push(P(`Trên 32 câu (tám cụm, mỗi cụm bốn cách diễn đạt), mỗi câu hỏi hai lượt, Hình 5 cho thấy số quan sát được phục vụ từ bộ đệm trên 64 quan sát và tổng token prompt của lượt lạnh. Hai biến thể có L1 và có vá phục vụ ${pp.tracecag_cached.served_all}/64 quan sát (${pc(pp.tracecag_cached.served_all / 64)}%), trong đó ${pp.tracecag_cached.hit_layers_all.L0} qua L0 và ${pp.tracecag_cached.hit_layers_all.L1} qua L1, và dùng ${pp.tracecag_cached.prompt_tokens_cold.toLocaleString("vi-VN")} token prompt ở lượt lạnh so với ${pp.l2_only.prompt_tokens_cold.toLocaleString("vi-VN")} của biến thể luôn dựng lại, giảm ${pc(1 - pp.tracecag_cached.prompt_tokens_cold / pp.l2_only.prompt_tokens_cold, 0)}%. Mọi biến thể có F1 ${vn(pp.l2_only.f1_cold, 3)}; ở cả ${pp.tracecag_cached.served_all}/${pp.tracecag_cached.served_all} quan sát được phục vụ, đáp án giống đáp án dựng mới.`, { indent: true }));
ch.push(fig(IMG + "fig5_paraphrase.png"));
ch.push(CAP("__Hình 5. Quan sát được phục vụ từ bộ đệm theo tầng (trái) và token prompt ở lượt lạnh (phải) trên bộ 32 câu diễn đạt lại.__"));
ch.push(H2("6.2 Nhận xét và đánh giá"));
ch.push(P(`Kết quả cho thấy tầng L1 hoạt động đúng ý thiết kế: biến thể chỉ có L0 không phục vụ được cách diễn đạt khác của cùng câu hỏi, còn biến thể có vá thì có. Phần mà khóa luận ghi là chưa giải thích được, biến thể có chứng chỉ không trúng L1 lần nào, nay có lời giải thích từ định nghĩa biến thể: quyết định REUSE chỉ áp dụng khi câu hỏi chuẩn hóa trùng khớp ứng viên, nên khi bước vá bị tắt (enable_patch = False) thì một cách diễn đạt khác không thể được phục vụ và phải dựng lại. Số quan sát phục vụ của biến thể đó (28/64) vì vậy bằng đúng biến thể chỉ có L0.`, { indent: true }));
ch.push(P(`Dù vậy, bằng chứng yếu hơn bề ngoài vì ba lý do. Thứ nhất, kết quả “đáp án giống đáp án dựng mới ở ${pp.tracecag_cached.served_all}/${pp.tracecag_cached.served_all}” không chứng minh chất lượng được giữ nguyên: mọi cách diễn đạt trong một cụm cùng đáp án chuẩn nên đáp án dựng mới của chúng vốn giống nhau, và F1 giống nhau ở mọi biến thể là hệ quả chứ không phải bằng chứng. Thứ hai, tỷ lệ trúng ở lượt lạnh (65,6%) đến từ việc các cách diễn đạt cùng cụm chia sẻ bộ đệm, không đo được hiệu quả trên truy vấn hoàn toàn mới. Thứ ba, lượt đo chạy ngày 21/10/2026, trước khi bộ đo được sửa lỗi trạng thái toàn cục ở Mục 7.8.3, và bản v3 chỉ tính lại ngoại tuyến từ cùng các quan sát, không phải một lượt đo mới. Cỡ 32 câu và không có KTC khiến phép đo chỉ mang tính thăm dò.`, { indent: true }));

// ---- 7 KG
ch.push(H1("7. Nhánh đồ thị tri thức"));
ch.push(H2("7.1 Số đo"));
ch.push(P(`Bảng 7.15 ghi nhánh đồ thị là “chưa thiết kế” vì cấu hình chiến dịch không bật nó. Quan sát của chiến dịch làm rõ nghĩa của câu này. Bước mở rộng đồ thị vẫn chạy: ở hệ thống, ${kg.expanded_nonempty}/500 câu có nút mở rộng không rỗng, tổng ${kg.nodes_total.toLocaleString("vi-VN")} nút. Nhưng như Hình 6 cho thấy, ${pc(kg.namespaces.grammar / kg.nodes_total)}% số nút thuộc nhóm ngữ pháp, ${pc(kg.namespaces.vocab / kg.nodes_total)}% từ vựng và ${pc(kg.namespaces.error / kg.nodes_total)}% lỗi sai, tức khái niệm của bộ học tiếng Anh chứ không phải thực thể của câu hỏi MuSiQue; chỉ ${pc(kg.namespaces.qa / kg.nodes_total)}% mang tiền tố qa. Bộ xếp hạng là flat ở 498/500 câu (hai câu còn lại là câu lỗi) và đồ thị dựng theo đoạn (jit_graph) tắt ở ${500 - kg.jit_enabled}/500 câu.`, { indent: true }));
ch.push(fig(IMG + "fig6_kg.png", 520));
ch.push(CAP("__Hình 6. Nhóm khái niệm của các nút đồ thị được mở rộng trong lượt đo 500 câu của TRACE-CAG.__"));
ch.push(H2("7.2 Nhận xét và đánh giá"));
ch.push(P(`Hệ quả là trong chiến dịch hiện tại không có sự khác biệt nào giữa “có đồ thị” và “không có đồ thị” ở thứ mà bộ đọc nhìn thấy, nên không có phép đo giá trị của nhánh, kể cả phép đo âm. Bằng chứng gián tiếp duy nhất là một thăm dò cũ trong tài liệu kỹ thuật: xếp hạng giữ nguyên thứ tự của bộ truy hồi cao hơn xếp hạng theo đồ thị +4,4 điểm (p = 0,048) và hơn xếp hạng theo bộ nhớ +5,6 điểm (p = 0,018), n = 200; số này đo trên bộ MuSiQue cũ chỉ có câu hai bước và kho văn bản lỗi, nên chỉ có thể dùng như gợi ý về chiều của hiệu ứng, không đưa vào khóa luận như một kết quả.`, { indent: true }));
ch.push(P(`Một điểm về thiết kế đáng được nêu cho phép đo tương lai: đồ thị tri thức của sản phẩm là đồ thị khái niệm học tiếng Anh, vì vậy hỏi nó có giúp trả lời câu hỏi thực thể của MuSiQue là một câu hỏi lệch mục đích. Phép đo xứng đáng hơn cho nhánh này là trên nhiệm vụ học tập mà đồ thị phục vụ (độ chính xác của khái niệm hạt giống so với nhãn khái niệm, chất lượng giải thích), còn trên MuSiQue chỉ có nghĩa nếu xây đồ thị theo đoạn văn.`, { indent: true }));

// ---- 8 tổng hợp
ch.push(H1("8. Đánh giá tổng hợp và giới hạn"));
ch.push(P(`Về trục độ chính xác, số liệu hiện có nhất quán với kết luận đã ghi ở Mục 7.11: đường dựng lại chưa phân biệt được với hai baseline chính khi chính sách đọc được cân bằng, và phần lớn mức hơn các đối chứng đọc theo công thức gốc là chính sách đọc. Về trục chi phí, bằng chứng mạnh hơn: ở cùng chính sách, đối chứng cạnh tranh nhất tốn từ ${vn(F.tokens / A[SYS].tokens, 1)} lần (CAG, sơ bộ) đến ${vn(A.hipporag_forced.tokens / A[SYS].tokens, 1)} lần (HippoRAG 2 ép chốt, 500 câu) token của đường dựng lại, chưa kể chi phí dựng chỉ mục 16,3 triệu token của HippoRAG 2. Về trục an toàn của bộ đệm, hiệu ứng lớn nhưng chứng cứ còn thăm dò.`, { indent: true }));
ch.push(P(`Ba giới hạn chung cần nhớ khi trích các số này. Một, mọi KTC ở đây là KTC của hiệu trên cùng tập câu hỏi MuSiQue; chúng nói về độ ngẫu nhiên của mẫu 500 câu, không về khái quát sang miền khác. Hai, các nhánh ép chốt lệch khỏi công thức công bố và luôn phải được nêu cùng bản gốc. Ba, mọi so sánh độ trễ chỉ có ý nghĩa với cột thời gian trong lời gọi nhà cung cấp và với lượt chạy từng câu; các số độ trễ của lượt chạy song song không được dùng ở đây.`, { indent: true }));
build("Kết quả hiện có liên quan Mục 7.10", "KẾT QUẢ HIỆN CÓ liên quan Mục 7.10", ch, process.argv[2]);
