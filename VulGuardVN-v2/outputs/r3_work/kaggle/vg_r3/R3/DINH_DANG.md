# Đọc kết quả can thiệp định dạng trên Big-Vul

Mục tiêu là đo độ nhạy của cùng một mô hình trước hai thay đổi nhỏ ở đầu vào. Dùng trọng số của nhánh đối chứng `raw` đã huấn luyện với seed đang xét, chuyển sang chế độ đánh giá và giữ nguyên tập ID, nhãn, thứ tự mẫu cùng cách tách token. Chỉ thay đổi văn bản lúc chấm điểm. Không huấn luyện lại cho từng biến thể.

| Đầu vào | Thay đổi trên cùng hàm |
|---|---|
| `raw` | Giữ nguyên văn bản trong dữ liệu |
| `trail` | Bỏ dấu cách và tab cuối các dòng mã đủ điều kiện, kể cả dòng cuối nếu tệp thiếu LF |
| `lead` | Bỏ dấu cách và tab ở đầu **dòng vật lý thứ nhất** nếu dòng đó có mã và đủ điều kiện. Giữ thụt lề các dòng sau |
| `both` | Áp dụng cả hai thay đổi trên cùng bản gốc |

### Giới hạn của thao tác

`layout.py` giữ nguyên kiểu xuống dòng LF hoặc CRLF và các dòng trống, kể cả dòng chỉ chứa dấu cách và tab. Dòng có chú thích hoặc chỉ thị tiền xử lý được giữ nguyên. Khoảng trắng bên trong hằng chuỗi và hằng ký tự được giữ lại. Nếu có dấu hiệu nối dòng bằng dấu gạch chéo ngược, chuỗi thô C++, trạng thái chú thích hoặc dấu nháy chưa rõ, hay ký tự xuống dòng bất thường, cả hàm được để nguyên. Do đó số hàm thực sự sửa được có thể nhỏ hơn số hàm mang dấu vết mà phép dò trên CPU từng ghi nhận.

Đây là bộ lọc văn bản thận trọng, không thay thế trình phân tích cú pháp C/C++. Trước khi chạy GPU, nên xem chênh lệch văn bản của một mẫu cố định gồm cả hàm thay đổi và hàm giữ nguyên, chọn theo ID trước khi xem điểm. Hàm `layout.audit(code)` cho biết lý do bỏ qua và số ký tự đã bỏ ở từng vị trí. Hai thay đổi tác động đến các vị trí tách biệt, nhưng tác động của chúng lên điểm mô hình có thể tương tác.

### Cách kiểm tra và diễn giải

1. Giữ cả những ID không thay đổi trong 20.271 hàm test khi báo kết quả toàn tập. Với mỗi biến thể, ghi riêng số hàm thay đổi văn bản, số hàm thay đổi token sau giới hạn 512 và số hàm có nhãn dương trong từng nhóm. Nếu rất ít hàm đổi token, hiệu ứng toàn tập nhỏ cũng chưa loại trừ độ nhạy của mô hình.
2. Kiểm tra nhóm có token đầu vào giữ nguyên. Nếu logit thay đổi, kiểm tra lại chế độ đánh giá, mặt nạ, cách đệm batch và sai số số học trước khi diễn giải. Chỉ phân tích riêng các hàm không bị cắt khi đã kiểm tra độ dài token **trước khi cắt**, gồm cả token đặc biệt, trên tất cả các đầu vào được so sánh.
3. Đối chiếu từng biến thể với `raw` trong cùng seed và trên cùng ID. Khi báo một chênh lệch, ghi rõ thứ tự phép trừ. Dùng cùng lượt rút cụm cho hai cột điểm. Phân tích theo nhóm thay đổi token chỉ là bổ sung.
4. Phép so `raw` và `cx` dùng hai mô hình được huấn luyện riêng và thay đổi cả cấu trúc dòng. Báo phép so này ở hàng riêng. Không diễn giải chênh lệch đó là tỷ lệ hiệu năng do hai dấu vết cụ thể gây ra.

Muốn kiểm tra chính bộ lọc, chạy lệnh sau từ thư mục chứa `layout.py`. Các kiểm thử dùng dữ liệu tổng hợp và chỉ cần Python.

```bash
python -m unittest discover -s tests -p test_layout.py -v
```
