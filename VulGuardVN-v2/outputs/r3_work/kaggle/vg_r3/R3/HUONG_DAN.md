# Hướng dẫn chạy R3 trên Kaggle hoặc bằng dòng lệnh

## 1. Đầu vào

Tạo một bản riêng của notebook `CHAY_R3.ipynb`. Các tệp trong thư mục R3 phải còn nguyên. Có thể đặt chúng trong một Kaggle Dataset riêng tư rồi gắn vào notebook. Giữ `frozen/seed42.r2` nguyên dạng. Đây là kho điểm và báo cáo N1–N4 được trích riêng từ ZIP Khánh đã gửi, bỏ các tệp không cần thiết. Không phải trọng số. Không giải nén tệp con.

| Biến trong ô đầu | Cách điền |
|---|---|
| `KIT` | Thư mục **chứa** `r3.py`. Để trống nếu notebook tự tìm được một bản duy nhất. |
| `WORK` | Nơi có quyền ghi. Trên Kaggle nên để trống, dùng `/kaggle/working/R3_work`. |
| `DEVIGN` | Đường dẫn tuyệt đối tới `function.json` của pilot. SHA-256 bắt đầu `0a3b2d56`. Không lưu lại JSON. |
| `BIGVUL` | `bigvul/source/records.csv` như N3–N4. SHA-256 bắt đầu `aa5f4fd7`. |
| `BV_DESIGN` | `bigvul/bv_plan/design.json` của nhánh một donor, SHA-256 `75f49855171542dd57aca4bbd340388cf9644a2e25898b924b7b5b7ec30e20b6`. |
| `MODEL` | Thư mục của snapshot pretrained dùng ở R2. Cần cho `gpu_check` và `run`. Nếu điền trong `prepare`, mã kiểm luôn trọng số trước khi bật GPU. |
| `LOCK` | Đường dẫn **tệp** `devign.lock.json` hoặc `bigvul.lock.json` đã lưu bên ngoài. Chỉ dùng ở `run` và `summarize`. |
| `RUN_ROOTS` | Danh sách thư mục kết quả, chỉ dùng ở `summarize`. Một thư mục gốc chứa các thư mục con `devign` hoặc `bigvul`. Bỏ trống nếu chạy cùng phiên với các lượt huấn luyện. |

Ví dụ điền đường dẫn khi dùng bộ Big-Vul. Thay các tên thư mục giả định bằng tên thật trong phiên của Khánh.

```python
KIT = "/kaggle/input/kit-r3/R3"
BIGVUL = "/kaggle/input/bv-r2/bigvul/source/records.csv"
BV_DESIGN = "/kaggle/input/bv-r2/bigvul/bv_plan/design.json"
MODEL = "/kaggle/input/unixcoder-r2/snapshot"
LOCK = "/kaggle/input/locks-r3/bigvul.lock.json"
```

Không tái tạo thiết kế Big-Vul từ một bản dữ liệu khác. Nếu sai hash, tìm đúng bản gốc. Dữ liệu đổi xuống dòng CRLF/LF, thêm BOM hay JSON thay khoảng trắng cũng có thể khiến hash thay đổi. Để giữ byte, chuyển tệp bằng ZIP rồi giải nén nguyên bản.

### Môi trường

CPU dùng Python từ 3.11 và NumPy. GPU cần thêm PyTorch có CUDA, Transformers và Tokenizers tương thích với snapshot cũ. Nên dùng lại môi trường Kaggle của R2. Bản ghi N1 cho biết Python 3.13.16, NumPy 2.1.3, torch 2.11.0+cu130, Transformers 5.20.2 và Tokenizers 0.23.3. Mã không tự cài đặt hay tải mô hình. Không hạ cấp hay nâng cấp giữa các lượt cùng nghiên cứu. Nếu môi trường đã đổi, ghi nhận thay đổi và ưu tiên diễn giải riêng hai seed mới.

Snapshot là `microsoft/unixcoder-base-nine` tại revision `5f0dc256eb0904af496d427451da5d7f90261676`. Có đủ `pytorch_model.bin`, `config.json`, `vocab.json`, `merges.txt`, `special_tokens_map.json` và `tokenizer_config.json`. Kiểm trọng số theo SHA-256 `e28385bb916434983692dfdd57f5c78c64f92d4a26614965d1e9d150b4a37145`, năm tệp còn lại theo mã Git mà R2 đã dùng. Chọn đúng thư mục chứa trực tiếp sáu tệp.

## 2. CPU trước GPU

Đọc `protocol.json`. Tất cả kết quả seed 42 đã biết. Phân tích này kiểm chứng độ ổn định trên chính các ID cũ, không phải mở một tập kiểm thử độc lập.

1. Chọn `PHASE="prepare"`, `DATASET="devign"`, điền `DEVIGN`. Chạy toàn bộ notebook. Kiểm tra 181/181 hàm thay đổi có nhãn dương. Mã kiểm tra lại hash toàn bộ dữ liệu cx và cx_dao so với N2.
2. Vẫn dùng `prepare`, đổi sang `DATASET="bigvul"`, điền `BIGVUL` và `BV_DESIGN`. Kiểm tra 20.271 ID, 864 dương, 330 cụm, 246 donor ghép cặp, 775 dương mỗi nhánh train. Chương trình đo số hàm mà bộ lọc thận trọng thực sự chỉnh sửa. Mẫu `check_ids` lấy theo hash ID, không chọn theo điểm.
3. Dùng `check_ids` để đối chiếu một vài mẫu với dữ liệu gốc. Xem cả nhóm không đổi và lý do bộ lọc bỏ qua. Tỷ lệ tác động mới có thể thấp hơn phép dò cũ. Không nới bộ lọc theo kết quả trên test. Nếu phát hiện lỗi triển khai trước GPU, sửa và lưu phiên bản mới kèm lý do.
4. Lưu hai bản khóa như chúng được sinh ra, kèm bộ mã R3, trong một phiên bản Dataset riêng tư có ghi thời gian. Kiểm tra SHA-256 của tệp đã gắn lại. Không tự điền thời điểm cũ. Thời điểm tạo cục bộ và mã băm chỉ giúp kiểm toàn vẹn. Bằng chứng về thời điểm nộp là lịch sử phiên bản trên Kaggle.
5. Có thể chọn `cpu_r2` với Big-Vul để bổ sung chênh lệch trực tiếp D có donor trừ D không donor, cùng các khoảng tin cậy raw–cx của seed 42 trên tập đầy đủ. Chỉ cần thiết kế gốc vì đã kèm điểm. Phép tính này không sử dụng kết quả 43 hoặc 44.

Nếu muốn kiểm tra thay đổi mà không in nội dung hàm, dùng đoạn sau trong cùng notebook ngay sau `prepare` của Big-Vul. Các đoạn mã gốc luôn ở lại máy chạy.

```python
import sys, json
sys.path.insert(0, str(root))
import study, layout
from pathlib import Path
plan = json.loads((work/"locks"/"bigvul.lock.json").read_bytes())["plan"]
data, _, _ = study.load("bigvul", Path(BIGVUL), Path(BV_DESIGN))
for variant, ids in plan["layout"]["check_ids"].items():
    for uid in ids[:3]:
        print(variant, uid, layout.audit(data[uid]["func"]))
del data
```

Để truy nguồn dấu vết, đối chiếu cột trước chỉnh sửa ở tệp phát hành với `records.csv` theo bảng ánh xạ ID đã dùng khi chuẩn bị R2. Ghi phiên bản, kiểu hết dòng và số dấu cách/tab bị bỏ ở đầu hàm hoặc cuối dòng. Nếu có đối chiếu với phiên bản mã gốc đã lưu, ghi rõ phần nào xuất hiện ở mỗi công đoạn. Chưa có đối chiếu thì giới hạn kết luận ở bản dữ liệu đã kiểm.

## 3. GPU

Chạy `gpu_check` một lần trên môi trường thật. Mã dùng tám mẫu giả để huấn luyện thử và bốn mẫu giả để kiểm tra khả năng chấm điểm, độ dài token, lưu và nạp trọng số. Trạng thái thử được xóa sau khi kiểm tra. Không đưa kết quả thử vào bảng khoa học. Nếu thất bại, xử lý lỗi trước khi dành nhiều giờ GPU cho nghiên cứu.

Dùng `PHASE="run"`, trỏ lại `LOCK`, `MODEL`, các dữ liệu đúng bộ. Mặc định cả hai seed và `MAX_GPUS=2`. Nếu chỉ có một GPU, bộ chạy tự xử lý lần lượt. Nếu muốn khóa cứng một GPU, dùng `MAX_GPUS=1`.

| Bộ | STAGE | Mỗi seed thực hiện |
|---|---|---|
| Devign | `raw` | Một fit đối chứng trên mã gốc. Lưu checkpoint, chấm raw và thêm LF cuối cho các hàm thiếu. |
| Devign | `cx` | Hai fit, có tiếp xúc `cx_e` và đối chứng `cx_c`. Gộp khoảng trắng trên cả train và test, nhãn gốc. |
| Devign | `flip` | Hai fit `flip_e` và `flip_c`, tương ứng cx_dao của R2. Đảo nhãn của đúng 907 donor ở E và 907 hàm đối chứng ở C. Không đổi nhãn test. |
| Big-Vul | `raw` | Một fit đối chứng, lưu checkpoint, chấm cùng 20.271 hàm ở raw, trail, lead, both. |
| Big-Vul | `cx` | Một fit đối chứng trên cx với nhãn thật. |

`all` thực hiện lần lượt các hàng tương ứng trong bảng. Hai seed có thể chạy song song trên hai GPU. Mỗi seed dùng cùng cấu hình, hai epoch, lô 8, tích lũy gradient 4 bước và tối đa 512 token như R2. Hai nhánh Devign đều có 11.292 hàm train với 10.385 vị trí chung. Số dương mỗi nhánh từ 5.945 thành 6.072 khi đảo. Trọng số lớp được tính lại như R2. Cấu hình này đo độ nhạy theo phép can thiệp ghép cặp, không đủ để chứng minh cơ chế duy nhất là chép nhãn.

Raw và các chỉnh sửa tối thiểu dùng cùng trọng số trong mỗi seed. Để loại sai biệt số học do padding, dùng cùng chiều rộng cho toàn bộ biến thể trong từng lô chấm. Kiểm tra từng ID có token nhìn thấy giống nhau phải cho cùng logit. Mọi lần chấm nguyên bản và biến thể đều thực sự gọi mô hình. Nếu có sai lệch thì dừng kiểm tra. Độ dài thật bao gồm token đặc biệt. Tập `never_cut` dùng giao các trường hợp không bị cắt ở raw, trail, lead và both.

## 4. Lưu, chia phiên và chạy tiếp

Sau mỗi phiên lưu cả cây `R3_work/runs` và log. Ví dụ đường dẫn một lượt:

```text
runs/bigvul/s43/raw/
    request.json
    state/checkpoint.pt
    state/checkpoint.json
    scores.csv
    done.json
```

- Mỗi checkpoint raw khoảng 0,5 GB. Dành ít nhất vài GB trống cho trạng thái đã lưu và tệp tạm. Các lượt cx, flip chỉ lưu điểm và biên nhận.
- Muốn tiếp tục trong cùng thư mục có quyền ghi, dùng lại đúng cấu hình. Mã kiểm tra hash và bỏ qua lượt đã hoàn tất. Với lượt raw đã lưu thành công `state`, có thể chấm lại mà không fit lại. Lượt chưa kết thúc huấn luyện sẽ chạy lại từ đầu. Không có khôi phục giữa epoch.
- Với phiên mới chỉ cần chạy giai đoạn tiếp theo, giữ đầu ra cũ làm đầu vào chỉ đọc. Chọn riêng `STAGE` và `SEEDS` còn thiếu thay vì chạy lại `all`. Khi tổng hợp, gộp qua `RUN_ROOTS`.
- Nếu muốn chấm tiếp từ checkpoint giữa chừng ở phiên khác, sao chép nguyên thư mục lượt đó từ đầu ra cũ sang vị trí cùng cấu trúc dưới `WORK/runs` mới. Ví dụ sau chỉ thực hiện khi thư mục đích chưa tồn tại.

```python
from pathlib import Path
from shutil import copytree
old = Path("/kaggle/input/output-truoc/R3_work/runs/bigvul/s43/raw")
new = Path("/kaggle/working/R3_work/runs/bigvul/s43/raw")
copytree(old, new)
```

Sau đó dùng `STAGE="raw"`, `SEEDS=[43]`, đúng mô hình, bản khóa và môi trường. Không chuyển riêng tệp trọng số, không dùng lại trạng thái seed khác. Nếu thư mục chỉ đọc có lượt đã xong thì không cần sao chép để tổng hợp.

## 5. Tổng hợp và gửi kết quả

Chọn `PHASE="summarize"`, điền `LOCK`, `BV_DESIGN` nếu là Big-Vul. Không cần GPU, `MODEL` hay dữ liệu hàm. Chạy riêng từng bộ. Nếu các phiên được lưu riêng, điền ví dụ:

```python
RUN_ROOTS = [
    "/kaggle/input/r3-raw/R3_work/runs",
    "/kaggle/input/r3-cx/R3_work/runs",
    "/kaggle/input/r3-flip/R3_work/runs",
]
```

Khi còn một phần kết quả trong phiên hiện tại, thêm cả `"/kaggle/working/R3_work/runs"` vào danh sách. Bỏ đường dẫn không có thật. Nếu gặp hai biên nhận khác nhau cho cùng lượt, mã dừng. Đối chiếu log và nguyên nhân, không lựa chọn theo điểm.

Đọc [CHI_SO.md](CHI_SO.md). Mỗi ZIP báo cáo có khóa, giao thức, bảng CSV, kết quả JSON, điểm theo ID, phiên bản thư viện và biên nhận. Không kèm mã hàm hoặc trọng số. Gửi kèm thông tin thời gian khóa và phiên, GPU sử dụng, ghi chú bất thường. Các thời lượng trong biên nhận chỉ tính lần thực hiện tác vụ gần nhất, không bao gồm tất cả lần thử hay thời gian khởi động.

### Nếu dùng dòng lệnh

Mở terminal tại thư mục `R3`. Thay đường dẫn minh họa bằng tệp thật. Lệnh dưới đây ghi các kết quả vào `work`. Giữa pha chuẩn bị và GPU, lưu khóa và sử dụng đúng bản đã lưu.

```bash
python r3.py prepare devign --data /data/function.json --out work/locks
python r3.py prepare bigvul --data /data/records.csv --design /data/bv_plan/design.json --out work/locks
python check_gpu.py --model /model/snapshot
python r3.py run devign --data /data/function.json --model /model/snapshot --lock work/locks/devign.lock.json --out work/runs
python r3.py run bigvul --data /data/records.csv --design /data/bv_plan/design.json --model /model/snapshot --lock work/locks/bigvul.lock.json --out work/runs
python r3.py summarize devign --runs work/runs --lock work/locks/devign.lock.json --out work/reports
python r3.py summarize bigvul --design /data/bv_plan/design.json --runs work/runs --lock work/locks/bigvul.lock.json --out work/reports
```

Để tách lượt, thêm `--stage raw --seeds 43` vào lệnh `run` tương ứng. Để gộp nhiều phiên, dùng `--runs work1/runs work2/runs`. Lệnh phụ CPU R2:

```bash
python cpu/kiem_chung.py frozen/seed42.r2 --bigvul-design /data/bv_plan/design.json --out cpu_r2_bigvul.json
```

Nếu chỉ cần Devign thì bỏ cặp tham số `--bigvul-design` và đường dẫn đi cùng. Chọn tên đầu ra mới nếu tệp đã tồn tại.
