# Kết quả các việc CPU của gói R4 (15/12/2026)

Cả bốn phần đều chạy bằng công cụ của thầy trong gói R4, không sửa mã của thầy. Các phần mới đều là phân tích sau khi đã xem điểm, chỉ dùng điểm và bảng đã lưu, không huấn luyện lại.

## 1. Devign: kiểm tra quy tắc xóa dòng (`devign_cues/`)

**Cách điền bảng.** `filled.csv` được tính lại từ chính các tệp nguồn upstream đã tải trong R3.1 (cache, không tải mới), bằng `r3_work/duoi52/fill_cues.py`. Các bước:
- Ghép theo ID gốc.
- So dòng như trong bài: bỏ dòng trống, bỏ khoảng trắng hai đầu.
- `observed`:
  - `unchanged`: giống bản trước commit.
  - `deletion`: chỉ mất dòng, đúng thứ tự.
  - `other`: còn lại.

Mẫu 326 ID trùng hoàn toàn với danh sách trong mẫu của thầy.

**Kết quả** (`doi_chieu/tables.csv`):

| Nhóm (định vị được) | Thay đổi thực tế | Quy tắc cấp tệp (nêu trước) | Quy tắc cấp hàm (thử sau) |
|---|---|---|---|
| Có dấu vết, nội dung nguyên vẹn (100) | 0 | Xóa nhầm **15/100** (đặc hiệu 0,85) | Xóa nhầm **1/100** (đặc hiệu 0,99; ID 17337) |
| Có dấu vết, bị thay đổi (100: 82 chỉ mất dòng, 18 khác) | 100 | Khớp hoàn toàn 75/100 (75/82 ca chỉ mất dòng) | Khớp hoàn toàn 79/100 (79/82) |
| Đối chứng định dạng bình thường (115) | 0 | Lẽ ra xóa 45/115 | Lẽ ra xóa 27/115 |

- **Nhóm có dấu vết.** Với 99/100 hàm còn nguyên, quy tắc cấp hàm dự đoán đúng là không xóa dòng nào. Nghĩa là các hàm này phù hợp với cùng một cơ chế xóa theo nội dung: chỉ là bản sửa lỗi không thêm dòng nào trùng với nội dung của hàm.
- **Nhóm đối chứng.** Với 27/115 hàm, quy tắc lẽ ra phải xóa dòng, nhưng thực tế không mất dòng nào. Nhóm định dạng bình thường không đi qua con đường xuất dữ liệu này.
- **21 ca không khớp quy tắc cấp hàm.** 20 ca là quy tắc xóa thừa: bản lưu vẫn còn một số dòng mà quy tắc lại xóa. 1 ca vừa thừa vừa thiếu.
- **Mẫu thử 24 ca trước đó.** Cả 24 ca đều nằm trong mẫu mở rộng: 15 thiếu ngoặc đóng, 3 chỉ thiếu LF, 6 đối chứng. Vì vậy mẫu mở rộng không phải một kiểm chứng hoàn toàn độc lập.
- **Không định vị được:** 6 hàm chỉ thiếu LF và 5 hàm đối chứng dương.

## 2. Devign: bỏ dấu vết theo hai bước, đủ 3 seed (`devign_subsets/`)

Chạy `check_subsets.py` với R3.1 gốc, `GUI_THAY_R3_devign.zip` và `function.json`. Kết quả `SUBSET_CHECK_OK`, và các dòng seed 42 khớp đúng `verified/subsets.csv` của thầy.

| Tập test | k | Số dương top 5%, cx_C seed 42 / 43 / 44 | TF-IDF_C | raw_C 42 / 43 / 44 |
|---|---|---|---|---|
| Toàn bộ 2.732 | 136 | 108 / 104 / 93 | 82 | 136 / 136 / 136 |
| Bỏ 181 hàm thiếu LF | 127 | 80 / 80 / 63 | 71 | 81 / 74 / 79 |
| Bỏ thêm 25 hàm cuối khác `}` | 126 | 71 / 70 / 53 | 70 | 70 / 66 / 70 |

- Sau bước một, cx vẫn đưa 18–22 hàm mang dấu vết thứ hai lên top 127, trong khi TF-IDF chỉ có 2. Sau bước hai, cx và TF-IDF ngang nhau ở cả ba seed.
- **Số 750 so với 749:** bài dùng định nghĩa "dưới 80% số lần xuống dòng nằm trong cặp `\n\n`" (750 hàm, 748 dương; `r3_work/duoi52/style_stats.py`). Định nghĩa của thầy là "không có cặp `\n\n` nào" (749 hàm, 747 dương). Hai con số chỉ lệch một hàm do khác định nghĩa. Em sẽ dùng định nghĩa của thầy trong bài.

## 3. Big-Vul: cách chọn 405 commit (`bigvul_405/`)

**Đã xác định được quy trình gốc.** Quy trình nằm trong `cpu_followups/bigvul_audit.py`, viết ngày 11/12, trước mọi điểm mô hình Big-Vul:
1. Lấy khóa `project:commit` trên toàn bộ `MSR_data_cleaned.csv`, sắp theo `groupby` của pandas.
2. Rút `4058 // 10 = 405` khóa bằng `numpy.random.default_rng(42).choice(..., replace=False)`.

Script `replay_split.py` chạy lại quy trình này một cách độc lập từ CSV thô (numpy 2.3.5, pandas 3.1.2).

Kết quả `audit_405.py` chế độ đầy đủ (`audit_full/audit.json`):
- `roles_check = ORIGINAL_HASH_AND_MEMBERSHIP_MATCH`
- `replay_check = EXACT_TEST_IDS_AND_COMMIT_KEYS`, và `roles_replayed.csv` **trùng từng byte** với `roles.csv` đã khóa.
- `score_ids = EXACT_ANCHOR_SET` (so với điểm N3).
- Số lượng khớp: 405 commit, 20.643 hàm, 920 nhãn dương, 167.993 hàm trong train pool.

Bài sẽ ghi: chia ngẫu nhiên 10% commit, seed 42, đơn vị chia là (project, commit). Danh sách commit nằm trong `test_commits.csv`.

## 4. Gửi kèm

- Kết quả R3 và R3b: bảng điểm theo ID, báo cáo, bản khóa, mã.
- `r3_work/duoi52`: bỏ thư mục `cache` chứa mã nguồn C.
- `r3_work/bo_sung`.

Danh mục cụ thể nằm ở `DANH_MUC.md`.
