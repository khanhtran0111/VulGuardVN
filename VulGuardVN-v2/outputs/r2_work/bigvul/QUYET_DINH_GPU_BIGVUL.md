# Quyết định lượt GPU Big-Vul

- Thời điểm ghi: 12/12/2026, trước khi đọc kết quả TF-IDF của phương án nhiều donor (lúc ghi, lượt chấm này đang chạy nền và chưa ai xem kết quả).
- Người quyết định: Khánh. Thầy đã giao quyền tự quyết vì đang bận.

## Quyết định

Chạy **UniXcoder** cho pilot Big-Vul **phương án 1 donor**, dùng đúng bản thiết kế đã khóa:
- `design.json` có SHA-256 `75f49855171542dd57aca4bbd340388cf9644a2e25898b924b7b5b7ec30e20b6`;
- 2 nhánh (có donor, đối chứng), seed 42;
- cấu hình `UNIX` và `fit_unixcoder` của `base/fit.py` (giống pilot Devign), checkpoint pretrained `microsoft/unixcoder-base-nine` ở revision `5f0dc256eb0904af496d427451da5d7f90261676`;
- chấm bằng đúng các hàm của `bigvul/score_cpu.py` (`evaluate_cohort`, `donor_baseline`, `rank_strata`), CI bootstrap ghép cặp theo nhóm, 1.000 lần, seed 42.

Chỉ số chính giữ nguyên như giao thức Big-Vul: ROC-AUC nhánh có donor trừ nhánh đối chứng trên toàn bộ anchor. Chỉ số phụ chính là AUC trung bình bên trong các commit còn cả hai nhãn.

## Lý do

UniXcoder là mô hình chính của pilot Devign, nên phép so Devign với Big-Vul phải dùng cùng mô hình. Quyết định này **không dựa** vào dấu hay mức ý nghĩa của kết quả TF-IDF, đúng như `bigvul/protocol.json` yêu cầu.

## Đã biết khi quyết định

- Kết quả TF-IDF phương án 1 donor: ΔAUC +0,0004 [−0,0086; +0,0075].
- Toàn bộ kết quả Devign đã có (pilot, dấu vết định dạng, TF-IDF R2).

## Để sau

Chưa quyết định có chạy UniXcoder cho phương án nhiều donor hay không; sẽ cân nhắc sau theo chi phí và cỡ mẫu.
