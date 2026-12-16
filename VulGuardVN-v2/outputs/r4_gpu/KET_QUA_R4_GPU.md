# Kết quả R4: CodeBERT theo thiết lập chuẩn CodeXGLUE (16/12/2026)

## Thực hiện

| Bước | Nội dung |
|---|---|
| Đo thời gian (N8) | 1 epoch `codebert_full_123456`. Không tính accuracy validation, không chấm test, không dùng lại |
| Khóa | Mức `core7`, chọn chỉ dựa trên thời gian đo. Bản khóa `lock/plan/lock.json`. Trong `lock/settings.json` có mục `deviations` ghi các sai khác so với mã gốc |
| Mã huấn luyện | `code/r4_train.py` chuyển thể từ `run.py` và `model.py` của CodeXGLUE `ac74a628` (bản gốc ở `reference/`). Dùng hook `export_scores` và `r4.py choose` của thầy |
| Chạy chính (N9) | Đủ 7 lượt, không lỗi. `r4.py report` báo `R4_TABLES_OK` |
| Chi phí thực tế | Khoảng 6,4 giờ chạy trên T4×2, tức khoảng 12,7 GPU-giờ (ước tính trước là 15,4). Một epoch: 918 giây với `full`, 544 giây với `matched` và `clean` |

## Kết quả theo từng lượt (checkpoint chọn bằng validation)

| Tập train | Seed | Epoch chọn | Accuracy test | ROC-AUC | AP | Top 5% (/136) | F1 (p > 0,5) |
|---|---|---|---|---|---|---|---|
| full | 123456 | 4 | 63,54% | 0,709 | 0,682 | 128 | 0,523 |
| matched | 123456 | 4 | 61,57% | 0,671 | 0,630 | 109 | 0,573 |
| matched | 43 | 3 | 61,38% | 0,671 | 0,629 | 111 | 0,540 |
| matched | 44 | 4 | 61,13% | 0,674 | 0,647 | 119 | 0,533 |
| clean | 123456 | 2 | 57,91% | 0,602 | 0,576 | 103 | 0,364 |
| clean | 43 | 3 | 57,47% | 0,596 | 0,577 | 106 | 0,465 |
| clean | 44 | 4 | 55,97% | 0,576 | 0,554 | 100 | 0,493 |

- Mốc công bố của CodeBERT là 62,08%. Lượt `full` đạt 63,54%.
- Mốc dự đoán toàn âm là 54,06%.
- F1 khi gắn cờ tất cả là 0,630, cao hơn F1 của mọi lượt.

## Đối sánh (`report/contrasts.csv`, 2.000 lượt bootstrap)

| Phép so | Ước lượng | KTC 95% |
|---|---|---|
| **Chính: Accuracy(matched) − Accuracy(clean), trung bình 3 seed** | **+4,25 điểm %** | **[1,79; 6,66]** |
| ROC-AUC matched − clean | +0,081 | [0,043; 0,121] |
| AP matched − clean | +0,066 | [0,032; 0,104] |
| Top 5% matched − clean | +10,0 | [−0,01; 19,7] |
| Epoch 5 cố định, accuracy matched − clean | +5,56 | [2,90; 8,32] |
| full − matched (seed 123456), accuracy | +1,98 | [−0,11; 3,94] |
| 1.777 hàm chung commit với full, matched − clean | +8,23 | [5,39; 11,00] |
| 955 hàm còn lại, matched − clean | −3,18 | [−5,67; −0,81] |
| 1.789 hàm không chung commit với validation (kiểm tra độ nhạy) | +0,76 | [−1,08; 2,56] |
| 2.526 hàm bỏ dấu vết, matched − clean | +4,12 | [1,72; 6,51] |
| 2.526 hàm, ROC-AUC CodeBERT clean − TF-IDF clean | +0,008 | [−0,012; 0,028] |

## Diễn giải

- **Hiệu ứng nằm ở các hàm có liên kết với train.**
  - Ở cùng kích thước tập train, giữ liên kết commit và gần trùng với test làm accuracy tăng 4,25 điểm.
  - Phần tăng nằm ở các hàm test có hàm cùng commit trong train: +8,2 điểm.
  - Các hàm không có liên kết thì làm tốt hơn khi train bằng `clean`: −3,2 điểm.
  - Phép so không tách được liên kết commit khỏi liên kết gần trùng.
- **Nhóm không chung commit với validation.**
  - Khoảng tin cậy chứa 0.
  - Nhóm này trộn 706 hàm còn liên kết với `matched` và 1.083 hàm không có liên kết.
  - Ước lượng điểm sau khi xem kết quả (chỉ mang tính mô tả) là +6,8 điểm và −3,2 điểm, triệt tiêu nhau.
  - Epoch 5 cố định (không chọn checkpoint) cho +5,56 điểm. Như vậy hiệu ứng không do chọn checkpoint trên validation, nhưng phép kiểm tra này không phân biệt được hai cách giải thích.
- **Trên 2.526 hàm bỏ dấu vết.** CodeBERT train bằng `clean` không phân biệt được với TF-IDF train bằng `clean`.

Các số này đã được đưa vào bản thảo: RQ5, Discussion 5.1 và 5.4, Introduction, Abstract, Conclusion và Threats.
