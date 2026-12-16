# R3 · seed 43 và 44 (Kaggle, 13–14/12/2026)

Cả hai phiên chạy trọn, không có cảnh báo nào, và mọi lượt fit đều có `done.json`. Mã băm của ZIP báo cáo khớp với log:

- `GUI_THAY_R3_devign.zip`: `88e23960b60c6c5b78bef6667820c776ef48e6b457365a36e80d597844628d34`
- `GUI_THAY_R3_bigvul.zip`: `01deaf28fd31cf0c881250351ac0473545197ed46f222866e0064a432032fa67`

**Môi trường:** Python 3.13.16, CUDA 13.0, torch 2.11.0+cu130, NumPy 2.1.3, transformers 5.20.2, tokenizers 0.23.3, 2 × Tesla T4. Giống môi trường R2.

**Thời gian.** Bản khóa tạo lúc 14:34 và 14:35 UTC ngày 13/12.

| Phiên | Bắt đầu run (UTC) | Thời gian thực | GPU-giờ T4 |
|---|---|---:|---:|
| N6 Big-Vul | 13/12 15:26 | 2,36 h | 4,7 |
| N5 Devign | 13/12 21:03 | 4,79 h | 9,6 |
| Tổng | | | ≈ 14,3 |

GPU-giờ tính bằng thời gian thực nhân 2 GPU, chưa gồm thời gian khởi động.

**Kiểm tra chất lượng.** Với những hàm có dãy token không đổi, logit raw và logit biến thể trùng tuyệt đối: `max_abs` = 0,0 ở cả hai seed và cả hai bộ. Gồm 2.630 hàm Devign và 18.516 hàm Big-Vul ở biến thể `both`.

## Devign (2.732 hàm test, 1.185 có donor)

ROC-AUC. Khoảng tin cậy 95% bootstrap theo cụm, 2.000 lượt, có điều kiện trên các mô hình đã fit.

| Phép so | Seed 42 (R2) | Seed 43 | Seed 44 | Trung bình 43, 44 |
|---|---|---|---|---|
| **D, nhóm có donor (chính)** | +0,094 [0,066; 0,122] | +0,077 [0,050; 0,106] | +0,082 [0,053; 0,112] | **+0,080 [0,055; 0,105]** |
| Δcx, nhóm có donor | +0,044 | +0,025 | +0,043 | +0,034 [0,020; 0,049] |
| Δflip, nhóm có donor | −0,051 | −0,053 | −0,039 | −0,046 [−0,061; −0,030] |
| D, nhóm không donor | −0,005 | +0,019 | −0,002 | +0,008 [−0,013; 0,027] |
| D có donor trừ không donor | +0,100 | +0,059 [0,023; 0,096] | +0,084 [0,050; 0,120] | +0,071 [0,040; 0,105] |
| Raw trừ thêm LF (đối chứng) | +0,030 | +0,032 | +0,029 | +0,031 [0,022; 0,040] |

- **D lặp lại ở cả ba seed**, với CI của từng seed đều không chứa 0. Cả hai vế đều lặp lại: Δcx dương, Δflip âm. Ở nhóm không donor, D ≈ 0.
- Thêm LF làm thay đổi token của 102 hàm, cả 102 đều dương. Logit trung bình của các hàm này giảm 6,6 (seed 43) và 5,8 (seed 44). Hàm dương trong top 5% giảm từ 136 xuống 102 (seed 43) và 111 (seed 44); trung bình −29,5 [−41; −17,5]. Raw top 5% đạt 136/136 hàm dương ở cả ba seed.

### Phần bổ sung trên CPU (`bo_sung/devign_duoi.py --r3`; thăm dò, giữ cố định các ID của seed 42)

- **52 hàm có điểm cao ổn định qua các seed.** Top 52 của seed 43 trùng 48/52 ID với seed 42; seed 44 trùng 51/52. Hàm mang cờ đuôi chiếm 48/52 (seed 43) và 52/52 (seed 44) của top 52 mới.
- Trên tập 2.526 ID (đã bỏ hàm thiếu LF hoặc mang cờ đuôi), D có donor là 0,092, 0,073 và 0,082 ở ba seed, mọi CI đều không chứa 0.
- **Hiệu quả còn lại (RQ5), trên tập 2.526 ID:**

| Seed | AUC cx | AUC TF-IDF | cx trừ TF-IDF | Top 5% (k = 126): cx so với TF-IDF |
|---|---:|---:|---|---|
| 42 | 0,568 | 0,559 | +0,009 [−0,015; 0,032] | 71 so với 70 |
| 43 | 0,579 | 0,559 | +0,020 [−0,006; 0,045] | 70 so với 70 |
| 44 | 0,559 | 0,559 | −0,001 [−0,022; 0,021] | 53 so với 70 (−17 [−33; −2]) |

- Sau khi bỏ các hàm mang dấu vết, UniXcoder không hơn TF-IDF ở seed nào, và AUC chỉ còn khoảng 0,56–0,58. Seed 44 tìm được ít hàm dương hơn TF-IDF ở top 5%. TF-IDF ở đây là một lần fit cố định của pilot.

## Big-Vul (20.271 anchor, 864 dương)

| Phép so (ROC-AUC) | Seed 42 | Seed 43 | Seed 44 | Trung bình 43, 44 |
|---|---|---|---|---|
| **Raw trừ both (chính), toàn tập** | — | −0,0003 | −0,0001 | **−0,0002 [−0,0008; 0,0004]** |
| Raw trừ trail | — | −0,00002 | −0,00002 | ≈ 0 |
| Raw trừ lead | — | −0,0003 | −0,0001 | −0,0002 [−0,0008; 0,0004] |
| Raw trừ both, `never_cut` (17.923 hàm) | — | −0,0007 | −0,0003 | −0,0005 [−0,0016; 0,0004] |
| Raw trừ cx (hai lần fit riêng) | +0,252 | +0,194 | +0,217 | **+0,206 [0,173; 0,238]** |

- **Các chỉnh sửa tối thiểu gần như không làm đổi xếp hạng.** `both` thay đổi token của 1.755 hàm (232 dương), nhưng mức đổi logit trung bình chỉ khoảng 0,006–0,025. Hàm dương trong top 5% thay đổi −0,5 [−1,5; 3].
- **Gộp khoảng trắng thì làm sập mô hình**, và kết quả lặp lại ở cả ba seed. AP từ 0,832 xuống 0,127. Hàm dương trong top 5% từ 686 xuống 183,5 (trung bình hai seed mới). AUC của cx là 0,754 và 0,738.
- Kết quả này khớp với nhận định đã gửi thầy trước khi chạy GPU: R3 không sửa phần dấu vết mạnh nhất. Phần đó là các dòng chỉ chứa khoảng trắng (AUC 0,777) và độ thụt lề của thân hàm (AUC 0,825). Vậy gần như toàn bộ chênh lệch raw–cx nằm ở các dấu vết mà R3 chưa can thiệp, hoặc ở khác biệt do huấn luyện lại.
- **Bước tiếp theo được đề xuất (chờ thầy duyệt):** chấm các biến thể `wsline` và `dedent` trên checkpoint raw đã lưu của seed 43 và 44, cần khóa trước khi chấm. Chi phí dưới 1 giờ GPU, không cần huấn luyện lại. Checkpoint có trong `r3_kaggle_upload/results/N6-results.zip` và trong output của phiên Kaggle.

## Tệp

- `devign/`, `bigvul/`: báo cáo, bản khóa, `summary.csv`, `metrics.json`, điểm theo ID của từng lượt fit, `done.json` (không kèm checkpoint).
- `../r3_work/bo_sung/ca_ba_seed/`: kết quả bổ sung Devign cho ba seed.
