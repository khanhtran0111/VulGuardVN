# vg-r3 · bộ mã R3 của thầy và hai bản khóa

- `R3/`: chép nguyên từ gói R3.1 (`VulGuardVN_R3_1_Khanh.zip`), khớp `R3/MANIFEST.sha256`.
- `locks/devign.lock.json`: SHA-256 `d09ac8bbffa98d1a3a7c7071d7eaf05b2bdaa3c801d8d5ca8bad31aeb333fa68`
- `locks/bigvul.lock.json`: SHA-256 `cf9bc6d0cfc1ced18036af856b9f539cf74ebb831edfb5b05a6201c36d6e87c8`

Hai bản khóa tạo bằng `r3.py prepare` trên máy cục bộ ngày 13/12/2026, trước mọi lượt huấn luyện seed 43/44.
Phiên bản Kaggle Dataset chứa tệp này là mốc thời gian lưu khóa.

Đã biết khi khóa: toàn bộ kết quả R2 seed 42 (N1–N4); các phân tích CPU trong R3.1 (52 hàm, tập 2.526 ID,
ba nhánh TF-IDF trên phân hoạch chính thức); kiểm tra Big-Vul có/không donor ở seed 42; đối chiếu nguồn gốc
một mẫu hàm Devign (dòng chỉ chứa dấu ngoặc nhọn đóng bị mất trong một nhóm hàm dương); đặc trưng khoảng trắng
Big-Vul nằm chủ yếu ở dòng chỉ chứa khoảng trắng và thụt lề thân hàm, phần mà can thiệp tối thiểu của R3 giữ nguyên.
Không thay đổi bộ mã hay thiết kế của thầy.
