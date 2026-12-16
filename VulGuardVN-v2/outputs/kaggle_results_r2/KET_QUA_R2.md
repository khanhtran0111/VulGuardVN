# Kết quả GPU đợt R2 (N1, N2, N3), 12/12/2026

Kết quả gốc nằm trong `r2_kaggle_upload/results/` (zip và log). Bản giải nén ở `n1/`, `n2/`, `n3/` (đã bỏ checkpoint 0,5 GB).

| Notebook | Thời gian thực | GPU dùng / cấp | Trạng thái |
|---|---|---|---|
| N1 raw-control | 0,93 giờ | 1 / 2 T4 | Xong. Logit chạy lại trùng 100% với pilot (2.732/2.732 ID) |
| N2 R2 (4 lượt fit) | 3,81 giờ | 1 / 2 T4 | Xong. Có `interaction.json` |
| N3 Big-Vul UniXcoder | 1,01 giờ | 2 / 2 T4 | Xong. Hai nhánh chạy song song (3.391 s và 3.322 s) |

## N1: tác động nhân quả của ký tự xuống dòng cuối (cùng trọng số)

Nhánh đối chứng huấn luyện lại cho logit trùng từng giá trị với pilot cũ. Giữ nguyên trọng số, chỉ thêm một LF vào 181 hàm test đang thiếu:
- ROC-AUC giảm từ 0,6259 xuống 0,5960, Δ = −0,0300, CI [−0,0387; −0,0213].
- Top 5%: số hàm dương giảm từ 136 xuống 118. Top 10%: từ 225 xuống 193.
- Với 102 hàm mà việc thêm LF làm đổi token, logit giảm trung bình 7,0 (trung vị 9,7). Với 79 hàm mà token không đổi, logit cũng không đổi.

→ UniXcoder dùng trực tiếp tín hiệu "thiếu LF cuối" để xếp hàm lên đầu.

## N2: Devign R2, đảo nhãn train của donor (UniXcoder, seed 42)

| Cohort | Δ(cx), nhãn thật | Δ(cx_dao), nhãn đảo | D = Δ(cx) − Δ(cx_dao) |
|---|---|---|---|
| 1.185 hàm có donor | +0,0436 [0,0237; 0,0612] | −0,0509 [−0,0679; −0,0354] | **+0,0945 [0,0644; 0,1216]** |
| 1.547 hàm không donor | +0,0002 [−0,0114; 0,0102] | +0,0054 [−0,0059; 0,0190] | −0,0053 [−0,0252; 0,0131] |
| Toàn bộ 2.732 hàm | +0,0192 [0,0099; 0,0298] | −0,0196 [−0,0285; −0,0102] | +0,0387 [0,0240; 0,0544] |

- Đảo nhãn của hàm donor cùng commit làm lợi thế **đổi chiều** thành bất lợi. Hiệu ứng chỉ xuất hiện ở các commit có donor. Điều này cho thấy mô hình **chép nhãn** của hàm cùng commit.
- Trên nhóm có donor, Δ(raw) − Δ(cx) = +0,006 [−0,010; 0,023]: hiệu ứng cùng commit **không** đến từ định dạng.
- Gộp khoảng trắng (cx) làm AUC từng nhánh giảm khoảng 0,03–0,04 trên toàn test, đúng với việc bỏ đi dấu vết định dạng.
- So với TF-IDF: D = +0,159 [0,133; 0,187].

## N3: Big-Vul 1 donor với UniXcoder (thiết kế đã khóa 75f49855…)

| Cohort | AUC có donor | AUC đối chứng | Δ AUC | Δ AUC trong commit |
|---|---|---|---|---|
| Toàn bộ (20.271 hàm, 864 dương) | 0,9448 | 0,9526 | **−0,0079 [−0,0128; −0,0033]** | −0,0105 [−0,0198; −0,0028] |
| Có donor (12.127) | 0,9382 | 0,9478 | −0,0095 [−0,0166; −0,0032] | −0,0130 [−0,0208; −0,0058] |
| Không donor (8.144) | 0,9566 | 0,9616 | −0,0049 [−0,0123; 0,0012] | −0,0057 [−0,0270; 0,0125] |

Thứ hạng thay đổi theo nhãn donor (mô tả, trung bình theo phân vị):
- donor âm: anchor dương −0,009, anchor âm −0,001;
- donor dương: anchor âm +0,012, anchor dương −0,008 (chỉ 49 hàm).

### ⚠️ Big-Vul có dấu vết định dạng mạnh

Kiểm tra trên CPU, sau khi đã mở N3, nên đây là phân tích thăm dò:
- Một hồi quy logistic chỉ dùng 5 đặc trưng khoảng trắng, không đọc nội dung mã, đã đạt **AUC 0,904** trên tập chấm. Cả 6 đặc trưng (thêm độ dài) đạt 0,898.
- Dùng riêng từng tín hiệu: số dòng có khoảng trắng cuối dòng đạt AUC 0,775 (hàm dương trung bình 1,57 dòng, hàm âm 0,06); tỷ lệ dòng thụt lề đạt 0,846.
- Bỏ các hàm có khoảng trắng cuối dòng hoặc bắt đầu bằng khoảng trắng thì còn 17.898 anchor, nhưng chỉ còn 243/864 hàm dương. Như vậy 72% hàm dương mang ít nhất một trong hai tín hiệu này. AUC của UniXcoder trên tập còn lại giảm xuống 0,87–0,88.
- TF-IDF bỏ qua khoảng trắng nên chỉ đạt AUC 0,73.

→ AUC 0,95 của UniXcoder trên Big-Vul phần lớn đến từ định dạng. Hiệu ứng âm của donor cùng commit khớp với cơ chế chép nhãn (hàm cùng commit phần lớn là âm, nên kéo hàm dương xuống). Tuy vậy, cần một lượt chạy đã gộp khoảng trắng để tách hiệu ứng này khỏi dấu vết định dạng.

## N4: Big-Vul R2 (cx, cx_dao), UniXcoder, 2 T4 (13/12/2026)

Thời gian thực khoảng 2,0 giờ: cx mất 3.487 s và 3.379 s, cx_dao mất 3.473 s và 3.354 s, hai nhánh chạy song song. Khóa `bigvul_r2.lock.json` (085e8b8b…) khớp 10/10 mục. Kết quả nằm ở `n4/bv_r2/interaction.json`.

AUC từng nhánh trên nhóm có donor (12.127 anchor, 570 dương):

| | Có donor | Đối chứng |
|---|---|---|
| raw (N3) | 0,9382 | 0,9478 |
| cx (gộp khoảng trắng) | 0,6802 | 0,6703 |
| cx_dao (gộp khoảng trắng + đảo nhãn donor) | 0,6012 | 0,6179 |

Chênh lệch trên nhóm có donor (CI 95%, 1.000 lần rút nhóm dùng chung):

| | AUC toàn cục | AUC trong commit (197 commit) |
|---|---|---|
| Δ raw | −0,0095 [−0,0166; −0,0032] | −0,0130 [−0,0208; −0,0058] |
| Δ cx | +0,0099 [−0,0009; 0,0207] | +0,0072 [−0,0018; 0,0152] |
| Δ cx_dao | −0,0166 [−0,0532; 0,0230] | −0,0177 [−0,0426; 0,0079] |
| **D = Δcx − Δcx_dao** (chỉ số chính) | **+0,0265 [−0,0151; 0,0661]** | +0,0249 [−0,0005; 0,0507] |
| Δraw − Δcx | −0,0194 [−0,0323; −0,0075] | |
| raw − cx, nhánh đối chứng | +0,2774 [0,2228; 0,3311] | |

Toàn bộ anchor: D = +0,0220 [−0,0068; 0,0477]. Nhóm không có donor: D = +0,0187 [−0,0224; 0,0431].

Đọc kết quả:
- Gộp khoảng trắng làm AUC của UniXcoder trên Big-Vul giảm khoảng 0,25 (từ 0,95 xuống 0,70), thấp hơn cả TF-IDF (0,73). Phần lớn "kỹ năng" của UniXcoder trên Big-Vul đến từ dấu vết khoảng trắng.
- Hiệu ứng âm của donor ở bản raw gắn với dấu vết định dạng: sau khi gộp khoảng trắng, Δ chuyển sang +0,010, và CI vừa chạm 0.
- Đảo nhãn donor đẩy Δ theo chiều của cơ chế chép nhãn (D dương), nhưng CI chứa 0. D trên Big-Vul (+0,027) nhỏ hơn khoảng 3,5 lần so với Devign (+0,094).
- Cần lưu ý: phép đảo trên Big-Vul đổi 492 nhãn train (mỗi nhánh có 212 nhãn từ âm sang dương và 34 từ dương sang âm). Số hàm dương trong train mỗi nhánh vì thế tăng từ 775 lên 953 (+23%), và AUC của cả hai nhánh cx_dao đều giảm. Điều này có thể làm phép thử kém nhạy hơn ở Devign, nơi phép đảo giữ thành phần lớp gần như cân bằng.
