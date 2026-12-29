# Quyết định lượt GPU Big-Vul R2 (13/12/2026)

Người quyết định: Khánh, kèm đề xuất của Claude. Thầy đã giao quyền tự quyết.

## Thiết kế

Áp dụng đúng hai can thiệp của Devign R2 lên bản thiết kế Big-Vul 1 donor đã khóa (`design.json` SHA `75f49855…`):

| Biến thể | Đầu vào | Nhãn train | Nhãn test |
|---|---|---|---|
| `cx` | `" ".join(code.split())` cho mọi hàm train và test | thật | thật |
| `cx_dao` | như `cx` | đảo ở 492 vị trí thay thế (246 donor và 246 đối chứng ghép cặp) | thật |

Mỗi biến thể có 2 nhánh (có donor, đối chứng), tổng cộng 4 lượt fit UniXcoder, seed 42, cùng cấu hình `UNIX` và cùng checkpoint pretrained ghim như pilot Devign. Điểm của nhánh "raw" lấy từ N3: `scores.csv`, SHA `922682ad…`.

## Chỉ số

- **Chính:** D = [AUC(E,cx) − AUC(C,cx)] − [AUC(E,cx_dao) − AUC(C,cx_dao)], ROC-AUC toàn cục trên **nhóm anchor có donor** (12.127 hàm). Tính bằng `devign/variants_run.py::auc_contrasts`: một lần rút nhóm dùng chung cho cả 6 cột điểm, 1.000 lần, seed 42. Đây là cùng chỉ số chính của Devign R2.
- **Phụ chính:** cùng D nhưng tính trên AUC trung bình bên trong các commit còn cả hai nhãn, trọng số như `evaluate_cohort`.
- **Báo thêm:** Δ(raw), Δ(cx), Δ(cx_dao), Δ(raw) − Δ(cx) trên các nhóm toàn bộ / có donor / không donor; với từng biến thể, chạy `evaluate_cohort` (AP, top 5% và top 10%).
- Không đặt biên tương đương. Báo kết quả bất kể dấu.

## Đã biết khi quyết định

- N3 (raw): ΔAUC −0,0079 [−0,0128; −0,0033]; ΔAUC trong commit −0,0105 [−0,0198; −0,0028]; AUC tuyệt đối khoảng 0,95.
- Big-Vul có dấu vết khoảng trắng: một hồi quy logistic chỉ dùng khoảng trắng đạt AUC 0,903, cao hơn hẳn mô hình chỉ dùng độ dài (0,744).
- Big-Vul với TF-IDF: 1 donor ≈ 0; nhiều donor ≈ 0.
- Devign R2 với UniXcoder: D = +0,094 [0,064; 0,122]. Với TF-IDF: D = +0,159.

## Lý do

Lượt này đối xứng với Devign R2. `cx` bỏ dấu vết khoảng trắng mà UniXcoder dùng trên Big-Vul; `cx_dao` kiểm tra trực tiếp cơ chế chép nhãn. Thiết kế đã được chốt từ Devign trước khi xem bất kỳ kết quả Big-Vul nào. Quyết định chạy dựa trên lý do này, không dựa vào dấu của N3.

## Chi phí

4 lượt fit chạy trên 2 T4, hai lượt song song mỗi đợt, nên khoảng 2 giờ thực (khoảng 4 GPU-giờ).
