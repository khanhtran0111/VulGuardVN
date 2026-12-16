# Cách đọc kết quả R3

## Đọc bảng CSV trước

Mỗi dòng là một phép so sánh trên cùng tập hàm. Cột `estimate` bằng `left` trừ `right`. Dùng `cohort`, `contrast` và `metric` để lọc. Nên xuất cả bảng vào phụ lục, kể cả khi chênh lệch nhỏ hoặc đổi dấu.

Theo `protocol.json`, hai phép so sánh chính đều dùng `metric = roc_auc`. Trên Devign, xem hàng `donor / D`. Trên Big-Vul, xem hàng `all / raw_minus_both`. Trong mỗi trường hợp, đọc riêng seed 43, 44 và trung bình hai seed mới. Số lượt bootstrap theo kế hoạch là 2.000.

| Câu hỏi | Lọc `cohort` | Lọc `contrast` | Đọc kết quả |
|---|---|---|---|
| Devign có nhạy với nhãn của cặp thay thế không? | `donor`, `no_donor` | `delta_cx`, `delta_flip`, `D` | Xem cả hai Δ trước khi diễn giải D. |
| Sự thay đổi D có tập trung ở nhóm có donor không? | `all` | `D_donor_minus_no_donor` | Hiệu trực tiếp giữa D ở hai nhóm, với khoảng tin cậy riêng. |
| Việc thêm LF cuối làm thay đổi xếp hạng Devign bao nhiêu? | `all` | `raw_minus_lf` | Nhánh đối chứng, cùng trọng số ở mỗi seed. |
| Kết quả Big-Vul biến động thế nào khi gộp khoảng trắng? | `all` | `raw_minus_cx` | Hai lần huấn luyện riêng trên nhánh đối chứng. |
| Dấu vết cụ thể nào làm thay đổi xếp hạng Big-Vul? | `all`, rồi `never_cut` | `raw_minus_trail`, `raw_minus_lead`, `raw_minus_both` | Cùng trọng số cho cả bốn đầu vào của mỗi seed. |

**Hướng của hiệu.** `raw_minus_lf` dương nghĩa là điểm tổng hợp ở bản gốc cao hơn sau khi thêm LF. Nếu báo cáo tác động của chỉnh sửa theo hướng “sau trừ trước” thì đổi dấu cả ước lượng và đảo hai đầu mút, từ [a, b] thành [−b, −a]. Dùng cùng một hướng trong suốt bài.

**Các seed.** Cột `aggregation` gồm từng seed và các trung bình sau.

- `42` là mốc lịch sử đã xem trước khi thiết kế R3. `43` và `44` là hai lần lặp mới trên chính thiết kế cũ.
- Ưu tiên `mean_new`, trung bình hai chênh lệch của 43 và 44. Xem hai dòng riêng để phát hiện khả năng đổi dấu. `mean_all` tính thêm seed 42 khi có phép đo tương ứng.
- Các phép chỉnh nhỏ trên Big-Vul chỉ có seed 43 và 44. Không dùng seed 42 của `cx` thay cho một lần can thiệp nhỏ. Không suy ra D mới cho Big-Vul vì đợt này chỉ lặp nhánh đối chứng.
- `descriptive_sd` là độ lệch chuẩn mẫu của chênh lệch giữa các seed, dùng để mô tả. Tránh báo nhiều chữ số hay suy diễn quá mức từ hai lần lặp. Mỗi seed dùng cùng một tập test nên số hàm vẫn giữ nguyên.

## Giải thích các chỉ số

- **Devign.** Δ(cx) là AUC của nhánh có tiếp xúc trừ AUC của nhánh đối chứng khi nhãn gốc được giữ nguyên. Δ(flip) dùng cùng cách tính sau khi đảo nhãn train của cả donor và các hàm đối chứng ghép cặp. D = Δ(cx) − Δ(flip). Nhãn test không đổi. D phản ánh độ nhạy với nhãn theo thiết kế này. Việc đảo nhãn còn làm thay đổi tỷ lệ lớp và trọng số lớp trong hàm mất mát. Không suy từ D rằng đã xác định được cơ chế nội tại của mô hình. Hai nhóm test có thể khác nhau cả về thành phần.
- **Big-Vul.** `all` giữ nguyên toàn bộ anchor của phương án một donor. `never_cut` chỉ gồm những hàm có độ dài tối đa 512 token kể cả token đặc biệt ở cả bốn đầu vào raw, trail, lead, both. Điều kiện xác định bằng tokenizer, trước khi tính chỉ số. Phép phân tích này dùng cùng một tập con cho ba chỉnh sửa. `cx` có thay đổi cách huấn luyện, cách định dạng và lượng mã được nhìn thấy, nên chỉ so sánh với raw trên toàn bộ test.
- **Xếp hạng.** ROC-AUC tính nửa điểm cho hòa. Average precision (AP) gộp các hàm cùng điểm trước khi tính precision. `positive_functions_top_5pct` và `positive_functions_top_10pct` là số hàm mang nhãn dương trong top-k, với k lấy phần nguyên của 5% hoặc 10% số hàm của tập đang xét. Hòa điểm ở top-k được giải bằng SHA-256 của chuỗi `42/{id}`, cố định qua các seed. Recall chia số hàm dương tìm được cho tổng số hàm dương trong tập. Nhân hiệu recall với 100 để báo điểm phần trăm. Các nhãn thuộc bộ dữ liệu, không phải số lỗ hổng đã xác minh.

## Đọc JSON và kiểm tra chất lượng

1. Mở `warnings` và `cohorts`. Xác nhận đúng số hàm, số dương và số cụm. Bảng của tập con tính ngân sách k trên chính tập con. Đơn vị lấy mẫu là `group` trong thiết kế, có thể gồm nhiều commit.
2. Tại `token_checks → all → <biến thể>`, đọc `text_changed`, `token_changed`, `text_only`. Số thứ ba đếm những trường hợp đã sửa văn bản nhưng dãy token mô hình nhận vẫn như cũ. Xem thêm số dương và âm trong tập đổi token. Nếu ít hàm bị tác động, hiệu toàn tập nhỏ vẫn có thể đi cùng thay đổi lớn cục bộ.
3. Tại `raw_minus_variant_logit → <seed>`, xem `tokens_same.max_abs` và `text_only.max_abs` trước khi đọc `token_changed.mean`. Khi đầu vào hữu hiệu và trọng số giữ nguyên, logit kỳ vọng trùng nhau. Bộ chạy kiểm việc này khi suy luận. Bộ tổng hợp còn gắn cảnh báo cho sai số tuyệt đối trên 0,00001. Nếu có cảnh báo, kiểm tra cách xếp batch, padding, checkpoint và ghép ID trước khi diễn giải. Không tự loại các dòng bất thường. Trung bình thay đổi logit của các hàm đổi token là phân tích mô tả.
4. Đối chiếu `ranking`, `donor` và bảng `summary`. Trong bảng chênh lệch D giữa hai nhóm, `left` là D của nhóm có donor, `right` là D của nhóm không donor. Các cột k chỉ dùng cho kết quả top-k.

## Khoảng tin cậy và phạm vi suy luận

Trong mỗi lần bootstrap, lấy các cụm có hoàn lại rồi dùng **cùng số lần xuất hiện của từng cụm** cho mọi cột điểm và seed của phép so sánh. Với D, lấy riêng trong từng nhóm có donor và không donor rồi trừ D của hai nhóm trong cùng lượt. Với xếp hạng, lấy cụm trên tập đang xét, xếp hạng lại và tính lại k cho mỗi lượt. Tính trung bình các chênh lệch theo seed trong từng lượt, không gộp điểm của những lần huấn luyện khác nhau.

Khoảng 95% dùng phân vị 2,5% và 97,5% của các chênh lệch, seed lấy mẫu bằng 42. Số lượt nằm ở `protocol.draws`. Nếu có lượt thiếu lớp, hai cột CI liên quan sẽ trống, xem `valid_draws`. Với tập con không đủ hai lớp hoặc hai cụm, bỏ bảng suy luận tương ứng và ghi rõ giới hạn. Phần mềm bảo lưu các ước lượng điểm gốc khi tính được.

Các khoảng này chỉ đo biến thiên do lấy mẫu lại tập test, có điều kiện trên thiết kế, cặp ghép và các mô hình đã huấn luyện. Chúng không bao phủ toàn bộ biến thiên của việc huấn luyện hoặc chọn split mới. Các CI theo chỉ số là khoảng riêng lẻ, chưa hiệu chỉnh cho nhiều phép so sánh. Ghi rõ phép so sánh chính trong bản khóa. Giữ CI đã báo cáo ở R2 tách biệt với kết quả tính lại ở R3 vì số lượt và thứ tự rút cụm có thể khác nhau.
