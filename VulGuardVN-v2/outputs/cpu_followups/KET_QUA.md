# Hai phân tích CPU ngày 11/12/2026

Cả hai là phân tích thăm dò, chạy sau khi đã mở test. Không có mô hình nào được huấn luyện lại.

## (a) Dấu vết định dạng làm lộ nhãn trong Devign

Script: `pilot_top5_diagnostics.py`, `split_artifact_check.py`, `pilot_artifact_check.py`. Kết quả: `pilot_top5/`, `split_artifact_check.csv`, `pilot_artifact_check.json`.

**Phát hiện**
- Trong `function.json` gốc, hàm bình thường có dòng trống xen giữa các dòng (`\n\n`) và kết thúc bằng xuống dòng.
- Có **1.793 hàm không kết thúc bằng xuống dòng, và 100% số đó là hàm lỗi**. Chúng chiếm 14,4% tổng số hàm lỗi.
- Định dạng này đi theo commit: 1.317 commit có toàn bộ hàm mang định dạng lạ.
- Trên test chính thức có 181 hàm như vậy, tất cả đều là hàm lỗi.

**Pilot**
- Top 5% của UniXcoder đúng 136/136 ở cả hai nhánh, và cả 136 hàm đều mang định dạng lạ.
- Hai giải thích khác đã bị loại: hàm gần trùng (độ giống trung vị 0,12) và hàm cùng tên trong train (tỷ lệ 33%, ngang mức chung 29%).

**Pipeline v2 (split 1 và split 2)**
- v2 cắt ký tự xuống dòng ở cuối hàm, nhưng 746 hàm không có dòng trống vẫn còn, gần như toàn bộ là hàm lỗi.
- UniXcoder (B7) và prefilter học được dấu vết này; TF-IDF thì không, vì nó bỏ qua khoảng trắng.

| Top 5% | Split 1: PF / B7 / TF-IDF / ngẫu nhiên | Split 2: PF / B7 / TF-IDF / ngẫu nhiên |
|---|---|---|
| Như đã báo (gồm hàm mang dấu vết) | 114 / 113 / 78 / 64,1 | 123 / 121 / 80 / 64,0 |
| Trong đó là hàm mang dấu vết | 76 / 76 / 8 | 88 / 88 / 8 |
| Bỏ hàm mang dấu vết (131 hàm được xem) | 78 / 82 / 71 / 60,2 | 81 / 82 / 76 / 59,8 |

- Precision ở top 5% giảm từ 0,84–0,91 xuống còn 0,60–0,63.
- PF và B7 vẫn hơn chọn ngẫu nhiên, nhưng chỉ hơn TF-IDF một ít.
- Cần tính lại khoảng tin cậy trên tập đã bỏ hàm mang dấu vết.

**Kết quả pilot vẫn đứng vững.** Khi bỏ hàm mang dấu vết, chênh lệch AUC của UniXcoder (nhánh có hàm cùng commit trừ nhánh đối chứng):
- toàn bộ test: +0,026, CI [0,018; 0,036];
- nhóm có hàm cùng commit: +0,054, CI [0,040; 0,069].

AUC tuyệt đối của UniXcoder trên toàn bộ test giảm từ 0,648 xuống 0,602 (nhánh có hàm cùng commit) và từ 0,626 xuống 0,576 (nhánh đối chứng). Ở nhánh đối chứng, khi đã bỏ dấu vết, UniXcoder chỉ còn nhỉnh hơn TF-IDF (0,563).

### Điều kiện lọc của từng bảng (bổ sung 12/12)

| Bảng | Điều kiện loại | Tính trên |
|---|---|---|
| Pilot (`pilot_top5/`, `pilot_artifact_check.json`) | Mã **gốc** không kết thúc bằng LF, **hoặc** không có hai LF liền nhau. Trên test chính thức, điều kiện này trùng với "thiếu LF cuối trên mã gốc" (181 hàm, 2.551 hàm còn lại). | `function.json` gốc |
| Split 1 và 2 (`split_artifact_check.csv`) | Không có hai LF liền nhau trong cột `code` **sau tiền xử lý v2**, tức "thiếu dòng trống bên trong". | `records.parquet` của v2 |

Các mẫu số 114 (split 1) và 123 (split 2) là số hàm dương prefilter tìm được trong top 5% **trước khi lọc**.

### Kiểm tra lại bằng script của thầy (`devign/grouped_sensitivity.py`)

Kết quả nằm trong `grouped_split{1,2}_{no_internal_blank,missing_terminal_lf}.json`. Dưới đây là top 5% sau khi bỏ hàm mang dấu vết "thiếu dòng trống bên trong":

| | Split 1 | Split 2 |
|---|---|---|
| PF / B7 / TF-IDF / ngẫu nhiên | 78 / 82 / 71 / 60,2 | 81 / 82 / 76 / 59,8 |
| PF − TF-IDF, recall top 5% (điểm %) | +0,58, CI [−1,03; +2,20] | +0,42, CI [−0,96; +1,81] |
| PF − TF-IDF, recall top 10% (điểm %) | +0,99, CI [−0,91; +2,99] | +1,09, CI [−0,86; +3,29] |
| PF − B7, recall top 10% (điểm %) | −0,58, CI [−1,11; +0,07] | +0,67, CI [−0,17; +1,15] |

**Kết luận:** sau khi bỏ dấu vết định dạng, prefilter **không còn hơn TF-IDF một cách rõ ràng** ở top 5% hay top 10% trên cả hai split. Lọc theo "thiếu LF cuối trên mã gốc" cũng cho kết quả tương tự.

## (b) Big-Vul làm bộ dữ liệu thứ hai cho pilot

Script: `bigvul_audit.py`. Kết quả: `bigvul/bigvul_audit.json`. Nguồn: `data/bigvul/MSR_data_cleaned.csv`.

**Quy mô:** 188.636 hàm, 10.900 hàm lỗi (5,8%), 310 dự án, 4.058 commit, 3.539 CVE. Trung vị 20 hàm mỗi commit; trung bình 46, lớn nhất 1.520.

**Nhãn trong cùng commit: ngược hẳn Devign**
- 3.484/4.058 commit có cả nhãn 0 lẫn 1. 96% hàm lỗi nằm trong các commit này.
- Trong một commit có hàm lỗi, chỉ khoảng 6% số hàm là hàm lỗi.
- Không thấy dấu vết định dạng nào làm lộ nhãn như ở Devign.

**Khi chia ngẫu nhiên theo hàm 80/10/10 (cách chia thường dùng cho Big-Vul; mô phỏng 5 seed)**
- 99,8% hàm test có hàm cùng commit trong train.
- Quy tắc chép nhãn mà thầy dùng cho Devign (lấy nhãn lớn nhất trong cùng commit) chỉ đạt F1 khoảng 0,09: precision 0,05, recall 0,76. Ở Devign, quy tắc này đạt F1 0,7355.
- Quy tắc lấy nhãn đa số: precision khoảng 0,57, recall khoảng 0,09.

**Ý nghĩa cho pilot**
- Ở Devign, hàm cùng commit có cùng nhãn, nên lợi ích từ việc đã gặp hàm cùng commit có thể chỉ là tra nhãn.
- Ở Big-Vul, hàm cùng commit hầu như mang nhãn ngược lại.
- Vì vậy, nếu UniXcoder vẫn hưởng lợi trên Big-Vul thì lợi ích đó đến từ ngữ cảnh của commit hoặc của tệp, không phải từ việc tra nhãn. Nếu không hưởng lợi, cơ chế ở Devign đúng là tra nhãn.

**Khả thi**
- Một cách chia theo commit (seed 42) cho 405 commit test: 20.643 hàm, 920 hàm lỗi. Trong đó 372 commit có từ 2 hàm trở lên, 336 commit có cả hàm lỗi lẫn hàm sạch.
- Có 1.314 đoạn mã trùng hệt nhau nhưng mang nhãn mâu thuẫn, nên cần quy tắc khử trùng.
- Có ngày công bố CVE từ 2006 đến 2019 (thiếu 7%), nên chia theo thời gian cũng được.
- Chi phí GPU chưa ước lượng được vì chưa có thiết kế. Pilot Devign tốn khoảng 0,95 giờ T4 cho mỗi nhánh với 11.292 hàm train (fp32).
