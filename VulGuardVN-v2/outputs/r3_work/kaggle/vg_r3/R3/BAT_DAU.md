# VulGuardVN · R3
## Kiểm chứng thêm seed và can thiệp định dạng

Khánh mở **CHAY_R3.ipynb** và chỉ sửa ô cấu hình. Gói này dùng lại dữ liệu R2. Đã kèm điểm seed 42 cần thiết, thiết kế Devign và phần kiểm tra CPU. Không cần tải lại ZIP cũ nếu còn các đầu vào nêu dưới đây.

**Bắt đầu viết bài ngay.** Đây là đợt kiểm chứng bổ sung. Không tạo split mới, không chạy LLM, Big-Vul nhiều donor hay pha `fit` trong notebook cũ.

### Chuẩn bị

- Giải nén, giữ nguyên cây thư mục `R3`. Nhập notebook vào Kaggle và gắn thư mục mã này dưới dạng Dataset riêng tư. Thư mục chứa `r3.py` là `KIT`. Không chỉ tải riêng notebook.
- Devign cần `function.json` gốc. Gói đã kèm đúng `design.json` của pilot.
- Big-Vul cần `records.csv` và `design.json` của thiết kế **một donor**, bản khóa `75f49855…`. Không dùng dữ liệu của thiết kế nhiều donor.
- GPU dùng thư mục mô hình **pretrained** `microsoft/unixcoder-base-nine` như R2. Không dùng lại trọng số đã fine-tune seed 42.
- Dùng cùng môi trường Kaggle của N1–N4 nếu còn. Xem [HUONG_DAN.md](HUONG_DAN.md) để điền đường dẫn, chia phiên và khôi phục khi gián đoạn.

### Làm theo thứ tự này

| Bước | PHASE | Việc cần làm |
|---|---|---|
| 1. CPU | `prepare` | Chạy `DATASET="devign"`, sau đó `"bigvul"`. Đọc số liệu kiểm tra, xem mẫu ID định dạng. Lưu **hai** tệp trong `R3_work/locks` lên một phiên bản Kaggle Dataset trước khi huấn luyện. Giữ mã SHA-256 và thời điểm tải lên. |
| 2. GPU | `gpu_check` | Chạy một lần khi dùng môi trường mới. Chỉ dùng mẫu giả để thử mô hình và đọc lại checkpoint. Chờ `GPU_CHECK_OK`. |
| 3. GPU Devign | `run` | Chọn `devign`, trỏ `LOCK` đến bản khóa Devign đã lưu. Giữ `STAGE="all"`, `SEEDS=[43,44]`. Mỗi seed chạy raw-control kèm phép LF, rồi hai nhánh cx, rồi hai nhánh cx_dao. |
| 4. GPU Big-Vul | `run` | Đổi sang `bigvul` và đúng bản khóa. Mỗi seed chạy raw-control, tự lưu checkpoint và chấm trail, lead, both, rồi huấn luyện cx-control riêng. |
| 5. CPU | `summarize` | Chạy một lần cho mỗi bộ khi đã đủ cả hai seed. Đọc `warnings` và `summary.csv`. Xem [CHI_SO.md](CHI_SO.md) trước khi diễn giải. |

Mỗi lần chạy notebook chỉ thực hiện **một pha trên một bộ**. Có thể chuẩn bị hai bộ và lưu khóa cùng một phiên CPU. Nếu thiếu đầu vào Big-Vul, phần Devign có thể thực hiện độc lập sau khi lưu khóa riêng.

**Nếu thời gian GPU ngắn**, chọn `STAGE="raw"`, sau đó `"cx"`, cuối cùng `"flip"` riêng Devign. Luôn lưu đầu ra trước khi đóng phiên. Không tạo lại khóa giữa các phiên. Không dùng kết quả bước trước để quyết định có báo kết quả bước sau hay không.

### Khối lượng và đầu ra

| Bộ | Huấn luyện mới | T4-giờ ước tính trước suy luận bổ sung |
|---|---:|---:|
| Devign | 5 lượt × 2 seed | 9,5 |
| Big-Vul | 2 lượt × 2 seed | 3,8–4,0 |

Dự toán dựa trên R2. Thời gian chấm ba biến thể Big-Vul, khởi động, đọc dữ liệu và lưu checkpoint tính thêm. Dùng 2 T4 thì mỗi GPU phụ trách một seed. Nếu chỉ có 1 T4, mã chạy lần lượt.

Gửi lại `GUI_THAY_R3_devign.zip` và `GUI_THAY_R3_bigvul.zip` trong `R3_work/reports/<bộ>/` cùng liên kết hoặc thông tin phiên bản Kaggle chứa bản khóa, log và ghi chú bất thường. Giữ bốn checkpoint raw của hai bộ và hai seed riêng để có thể kiểm tra lại. Không cần gửi kèm trọng số.

**Không bắt buộc** chạy `cpu_r2` để kiểm tra lại seed 42. Hướng dẫn bổ sung nằm trong [cpu/BAT_DAU.md](cpu/BAT_DAU.md). Phân tích Devign cũ đã được tính sẵn. Muốn có CI của D giữa hai nhóm Big-Vul ở seed 42, chọn `cpu_r2` với `DATASET="bigvul"` và gửi thêm `cpu_r2_bigvul.json`. Việc này chỉ cần CPU và tệp thiết kế gốc.

Chi tiết về ba can thiệp nằm trong [DINH_DANG.md](DINH_DANG.md). Xem [KIEM_THU.md](KIEM_THU.md) để biết phần đã kiểm tra và giới hạn.
