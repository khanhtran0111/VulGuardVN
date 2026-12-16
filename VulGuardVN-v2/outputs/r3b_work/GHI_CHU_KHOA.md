# vg-r3b · chấm thêm biến thể định dạng Big-Vul trên checkpoint raw R3

- `code/layout2.py`, `code/score_layout2.py`: mã R3b (không sửa bộ mã R3 của thầy; chỉ nhập R3 ở chế độ đọc).
- `locks/bigvul_r3b.lock.json`: SHA-256 `2c97ae96108d59b61e2b4a30d7b262ffc64f7acd3b6fe094a368a3f1ad4658df`, tạo lúc 2026-12-14T02:29:02+00:00.

Biến thể: wsline (dòng chỉ chứa khoảng trắng thành dòng trống), dedent (bỏ thụt lề đầu dòng có mã),
flat (bỏ mọi dấu cách/tab ở đầu và cuối dòng). Phép so chính: raw − flat, ROC-AUC, toàn bộ 20.271 anchor,
trung bình seed 43 và 44, cùng trọng số trong mỗi seed. Không huấn luyện lại.
Phiên bản Kaggle Dataset chứa tệp này là mốc thời gian lưu khóa.
