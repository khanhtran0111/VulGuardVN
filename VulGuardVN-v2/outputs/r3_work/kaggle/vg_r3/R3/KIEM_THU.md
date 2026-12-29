# Phạm vi kiểm tra và nguồn gốc tệp

## Đã kiểm tra tại máy soạn gói

- Python 3.12, NumPy 2.3.5 và PyTorch 2.8.0 CPU. Đã thử mã huấn luyện trên mô hình nhúng cực nhỏ và bộ tách token giả lập để đối chiếu vòng lặp R2, lưu và nạp lại checkpoint, phát hiện sai seed, thay đổi thứ tự và tệp hỏng. Không sử dụng kết quả giả lập làm bằng chứng thực nghiệm.
- Đã chạy `prepare` và `cpu_r2` của notebook bằng Devign gốc và các điểm N1, N2 thật. Kiểm tra đúng hai hash dữ liệu cx và cx_dao của R2, 2.732 ID test, 181 hàm thiếu LF. Dùng từ vựng và merges của snapshot cũ để đối chiếu độc lập cờ thay đổi token, khớp toàn bộ 2.732 ID, trong đó 102 ID thay đổi.
- Kiểm tra lại D có donor trừ D không donor của seed 42, được khoảng 0,099735. Đây là ước lượng hậu nghiệm. Tệp `cpu/devign_da_kiem.json` là kết quả tham khảo R2, không chứa kết quả seed mới.
- Với Big-Vul, đã kiểm tra hash và thứ tự 20.271 ID của ba bảng điểm R2, bộ lọc trên các tình huống văn bản tổng hợp, phép tính xếp hạng và ví dụ ghép nhiều phiên. Mã kiểm tra lại hash của thiết kế và records.csv trước khi chạy trên dữ liệu thật.
- Đã thử thao tác ghép kết quả nhiều phiên, từ chối thiếu seed hoặc bảng điểm bị sửa, đóng gói báo cáo không kèm trọng số. Kiểm tra các phép tính theo cụm trên dữ liệu giả, gồm trường hợp hòa điểm.

## Cần kiểm tra trên Kaggle

Máy soạn gói không có bộ trọng số UniXcoder đầy đủ, dữ liệu và thiết kế một donor Big-Vul gốc hay GPU T4. Việc nạp Transformers trên Windows cũng gặp hạn chế với thư viện regex. Chưa chạy thực nghiệm 43, 44, chưa kiểm tra được thời gian GPU, phạm vi thay đổi định dạng trên Big-Vul thật hay kết quả của các can thiệp. Vì vậy cần chạy `gpu_check` với snapshot gốc và kiểm tra bản khóa trên máy chạy.

Dùng cùng môi trường R2 nếu có. Python từ 3.11, NumPy và PyTorch cho bộ kiểm thử tổng hợp. Mở terminal tại thư mục `R3` và chạy:

```bash
python -B -m unittest discover -s tests -v
```

Nếu thiếu PyTorch, một số kiểm thử tự bỏ qua. Điều này không tương đương kiểm thử thành công phần huấn luyện. Bộ kiểm thử không tải mô hình hoặc mở tệp nguồn nghiên cứu bên ngoài gói. Các ZIP do kiểm thử sinh nằm trong thư mục tạm và được xóa sau kiểm thử.

## Nguồn đầu vào

- `frozen/fit.py` là bản gốc đã dùng ở R2, giữ để đối chiếu. Chỉ chạy qua `r3.py`. Hàm `read_inputs` sắp các vị trí train Devign đúng thứ tự pilot. Các nhánh không can thiệp lúc chấm dùng trực tiếp hàm huấn luyện gốc. Nhánh raw dùng `engine.py` để có thể lưu trọng số và chấm các bản sửa cùng lúc.
- `frozen/bv_reader.py` giữ các hàm đọc và kiểm tra thiết kế từ `bigvul/score_cpu.py` R2. Không tái ghép các cặp.
- `frozen/seed42.r2` là kho nén CSV và JSON từ N1–N4 trong `R2_GPU.zip`. Tệp gốc có SHA-256 `b28310cc48b5195292612afcd546a25b8ef482f0cdf244a93bab0b8890d3ef91`. Không gồm mã chạy của sinh viên hoặc checkpoint.
- `frozen/design.json` là bản khóa Devign gốc, SHA-256 `25d1aaf55fc9d99fade4e714e312e5a4c4c741b19da2f6b38d1017cb983742ec`. Bộ kiểm tra biến thể giữ nguyên cả nhãn test và vị trí train.
- `MANIFEST.sha256` liệt kê mã băm mọi tệp còn lại trong gói phát hành. Giữ gói này trong nhóm nghiên cứu vì chứa điểm từng ID. Các bản khóa của lần chạy R3 phải được tạo và lưu trước GPU tại nơi thực nghiệm.
