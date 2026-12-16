# R3.1 · Phần CPU (13/12/2026)

Mọi phân tích ở đây là **thăm dò hậu nghiệm**, làm sau khi đã biết điểm R2 seed 42. Không huấn luyện mô hình nào, không thay đổi split hay nhãn.

## 0. Kiểm tra gói và tái lập

- Manifest khớp: 52/52 tệp R3.1 và 27/27 tệp R3. Kiểm thử đạt: `bo_sung` 7/7, `R3` 22/22 (có PyTorch CPU, không bỏ qua kiểm thử nào).
- `devign_duoi.py` (bản seed 42, và bản tạo lại cờ từ `function.json` cùng tokenizer R2) khớp từng byte với `chi_tiet.json`, `devign_52.csv`, `devign_test_2732_diem_va_co.csv` và `donor.csv` của thầy. `xep_hang.csv` và `doi_chieu.csv` chỉ lệch chữ số thập phân cuối của AP (do thứ tự cộng số thực). `flags.json` chỉ khác trường `tokenizers_version` (0.23.3 so với 0.22.2); các cờ và độ dài token trùng khớp.
- Môi trường: Python 3.12.16, NumPy 2.3.5, SciPy 1.17.1, scikit-learn 1.8.0, torch 2.15 CPU, transformers 5.27.1, tokenizers 0.23.3.

## 1. Big-Vul: so sánh nhóm có donor và không donor (seed 42)

Lệnh chạy: `bigvul_doi_chieu.py` và `cpu/kiem_chung.py`, trên `design.json` một donor (75f49855…), bootstrap 10.000 lượt theo cụm, phân tầng. Kiểm tra điểm N3/N4 đạt.

| Có donor trừ không donor | Ước lượng | CI 95% |
|---|---:|---|
| D | +0,0078 | −0,039 đến 0,063 |
| Δraw | −0,0046 | −0,014 đến 0,004 |
| Δcx | +0,0101 | −0,006 đến 0,024 |

- D ở nhóm có donor là +0,0265 [−0,014; 0,066] (12.127 hàm, 246 cụm). D ở nhóm không donor là +0,0187 [−0,020; 0,043] (8.144 hàm, 84 cụm).
- Big-Vul **không** cho thấy hiệu ứng tập trung ở nhóm có donor. Devign thì có: chênh lệch D là +0,0997 [0,066; 0,135], và kết quả giống nhau ở hai dự án: FFmpeg +0,093 [0,038; 0,148], QEMU +0,113 [0,066; 0,162].
- Nhánh đối chứng Big-Vul, raw trừ cx (hai lần fit riêng): AUC +0,252 [0,208; 0,291]. AP 0,834 so với 0,119. Hàm dương trong top 5%: 682 so với 143.

## 2. Devign: nguyên nhân của nhóm 52 hàm

### 2a. Đối chiếu với mã nguồn gốc

**Cách làm.** Với mỗi ID, tải `github.com/<repo>/commit/<commit_id>.patch` và các tệp `.c`/`.h` sau commit từ `raw.githubusercontent.com` (QEMU, FFmpeg). Đảo patch để có tệp trước commit, tìm hàm theo dòng đầu, rồi cắt theo cặp ngoặc. So sánh sau khi bỏ khoảng trắng đầu và cuối mỗi dòng và bỏ dòng trống. Kết quả không ghi mã hàm.

**Mẫu theo đúng đề xuất của thầy** (`source_check.csv`). Lấy 3 ID cho mỗi tổ hợp thiếu LF × vượt 512, thứ tự SHA-256 của `42/{id}`, cộng 12 ID đối chứng ngoài nhóm 52. Cả 24 ID đều tìm được trong nguồn.

- 12/12 ID thuộc nhóm 52 là **bản trước khi sửa** của hàm, nhưng mất toàn bộ các dòng chỉ chứa `}`. 3/12 ID mất thêm vài dòng khác (`return -1;`, `return AVERROR_INVALIDDATA;`, `goto out;`…). **Mọi dòng bị mất đều trùng nội dung với một dòng mà commit sửa lỗi thêm vào.** Không có dòng thừa. Hàm **không bị cắt ở cuối**: các câu lệnh cuối vẫn còn, chỉ thiếu dòng đóng ngoặc.
- Đối chứng ngoài nhóm 52:
  - 3/3 hàm mang cờ đuôi cũng bị sửa đổi theo cùng kiểu.
  - Trong 3 hàm chỉ thiếu LF, 2 hàm trùng chính xác với hàm trước commit; hàm còn lại (25828) mất 4 dòng `return AVERROR_INVALIDDATA;` nhưng vẫn kết thúc bằng `}`.
  - 3/3 hàm dương bình thường và 2/3 hàm âm trùng **chính xác** với hàm trước commit. Hàm âm còn lại (11840) có hai định nghĩa trong `#ifdef _WIN32`, và mình đã chọn nhầm định nghĩa; phép mở rộng bên dưới đã sửa lỗi chọn này.

**Phép mở rộng** (`source_rule.csv`, `rule_local.txt`). Mẫu cố định trước khi tải nguồn: toàn bộ 206 ID test thiếu LF hoặc mang cờ đuôi, cộng 60 hàm dương và 60 hàm âm khác, chọn theo thứ tự SHA-256 của `42/{id}`. Tìm được bản trước commit cho 315/326 ID.

| Nhóm test | Tìm được | Trùng bản trước commit | Bị sửa đổi |
|---|---:|---:|---:|
| Hàm âm | 60/60 | 60 | 0 |
| Hàm dương bình thường | 55/60 | 55 | **0** |
| Thiếu LF, không mang cờ đuôi | 135/141 | 100 | 35 |
| Mang cờ đuôi | 65/65 | 0 | **65** |
| Trong đó: nhóm 52 | 52/52 | 0 | 52 |

- **Quy tắc dự đoán.** Quy tắc nêu trước khi chạy phép mở rộng: bản Devign = hàm trước khi sửa, bỏ mọi dòng có nội dung trùng với một dòng mà patch thêm vào trong cùng tệp. Quy tắc này khớp **chính xác** 75/100 hàm bị sửa đổi.
  - Hai biến thể thử sau đó:
    - Chỉ tính dòng thêm vào bên trong chính hàm: khớp 79/100 (47/52 hàm của nhóm 52).
    - Tính dòng thêm vào trong cả commit: vẫn khớp 75/100.
  - 21 hàm còn lại lệch so với biến thể trong hàm từ 1 đến 9 dòng (trung vị 2).
- 64/65 hàm mang cờ đuôi có dòng `}` trong nguồn gốc nhưng không còn dòng `}` nào trong Devign.
- Không có hàm âm hay hàm dương bình thường nào bị sửa đổi, dù quy tắc lẽ ra sẽ xóa ít nhất một dòng ở 21/55 hàm dương bình thường và 24/60 hàm âm. Như vậy việc xóa dòng chỉ xảy ra ở nhóm hàm dương có định dạng lạ.

**Diễn giải (giả thuyết khớp dữ liệu; chưa có mã trích xuất của Devign).** Một phần hàm dương của Devign có vẻ được dựng lại từ commit sửa lỗi bằng cách xóa các dòng được thêm vào **theo nội dung** thay vì **theo vị trí**. Nếu bản sửa thêm một dòng `}`, mọi dòng `}` trong hàm bị xóa theo. Vì vậy hàm không kết thúc bằng `}`, và số `{` nhiều hơn số `}`. Chỉ nhóm hàm dương này qua bước dựng lại, nên dấu vết gần như hoàn toàn gắn với nhãn.

### 2b. Thống kê trên toàn Devign (27.318 hàm)

- 714/720 hàm mang cờ đuôi không còn dòng nào chỉ chứa `}`, và cả 714 hàm đều dương. Trong các hàm có ít nhất 2 dòng kết thúc bằng `{`, 619 hàm không có dòng `}` nào, 617 trong số đó dương.
- **Có thêm dấu vết thứ ba: kiểu xuống dòng.** 750 hàm dùng `\n` đơn thay vì `\n\n`, và 748 hàm trong số đó dương. 742/750 hàm cũng thiếu LF cuối. Phép gộp khoảng trắng (cx) xóa dấu vết này, nhưng **không** xóa việc mất dòng `}`.

### 2c. Vì sao cx vẫn chấm điểm cao cho các hàm này

- Gộp khoảng trắng không động đến dấu ngoặc, nên sự mất cân bằng `{`/`}` vẫn nằm trong đầu vào cx. TF-IDF chỉ tách token là từ nên không thấy dấu ngoặc. Điều này phù hợp với việc cx và TF-IDF gần như ngang nhau khi tách 206 ID (71 so với 70).
- Giới hạn 512 token: ở 6/6 hàm vượt 512 trong mẫu, dòng `}` bị xóa đầu tiên nằm ở khoảng token thứ 156–273 của đầu vào cx (`visible_prefix.txt`). Vì vậy dấu vết vẫn nằm trong phần mô hình nhìn thấy.
- **Tập 2.526 ID:** trong mẫu, không hàm nào ngoài 206 ID bị sửa đổi (0/55 hàm dương, 0/60 hàm âm). Với mẫu này, nếu vẫn có hàm bị sửa đổi trong số hàm dương còn lại thì tỷ lệ đó nhiều khả năng dưới khoảng 5%. 100/200 hàm thuộc nhóm 206 chỉ khác định dạng, nội dung không bị sửa đổi.
- Tài liệu: Croft và cộng sự (ICSE 2023, *Data Quality for Software Vulnerability Datasets*) báo 265 hàm Devign "bị cắt ở cuối". Chưa đối chiếu định nghĩa của họ; theo phép kiểm tra ở đây, các hàm mang cờ đuôi bị xóa dòng suốt thân hàm, không bị cắt cụt. Chưa tìm thấy công trình nào mô tả cơ chế xóa theo nội dung.

## 3. Big-Vul: phạm vi của các can thiệp định dạng trong R3

`r3.py prepare bigvul` cho biết số hàm có văn bản thay đổi: `trail` 204 (21 dương), `lead` 1.588 (221 dương), `both` 1.788 (238 dương), trên 864 hàm dương.

ROC-AUC của từng đặc trưng trên 20.271 hàm test (`bv_single_feats.txt`, `bv_trailing_kinds.txt`):

| Đặc trưng | AUC | Can thiệp R3 có sửa không |
|---|---:|---|
| Số dòng chỉ chứa khoảng trắng | 0,777 | Không, `layout.py` giữ nguyên loại dòng này |
| Khoảng trắng cuối dòng mã | 0,507 | Có, qua `trail` |
| Tỷ lệ dòng thân hàm được thụt lề | 0,825 | Không, `lead` chỉ sửa dòng đầu |
| Dòng đầu được thụt lề | 0,595 | Có, qua `lead` |

- 488/864 hàm dương có ít nhất một dòng chỉ chứa khoảng trắng; ở hàm âm con số là 248/19.407.
- **Hệ quả:** `raw_minus_both` của R3 chỉ đo phần dấu vết yếu hơn. Đây là cận dưới của độ nhạy định dạng, không phải toàn bộ.
- **Đề xuất (chờ thầy duyệt):** giữ nguyên R3 như đã khóa. Sau khi R3 xong, khóa thêm hai biến thể và chấm trên checkpoint raw đã lưu của seed 43 và 44, không cần huấn luyện lại: `wsline` (đổi dòng chỉ chứa khoảng trắng thành dòng trống) và `dedent` (bỏ thụt lề đầu dòng thân hàm). Chi phí ước tính dưới 1 giờ GPU.

## 4. Bản khóa R3

| Bản khóa | SHA-256 | Tạo lúc (UTC) |
|---|---|---|
| `devign.lock.json` | `d09ac8bbffa98d1a3a7c7071d7eaf05b2bdaa3c801d8d5ca8bad31aeb333fa68` | 2026-12-13T14:34:57 |
| `bigvul.lock.json` | `cf9bc6d0cfc1ced18036af856b9f539cf74ebb831edfb5b05a6201c36d6e87c8` | 2026-12-13T14:35:08 |

- Devign: 181/181 hàm thay đổi khi thêm LF đều dương. Hash dữ liệu cx và cx_dao khớp N2. 10 lượt fit.
- Big-Vul: 20.271 ID, 864 dương, 330 cụm, 775 dương mỗi nhánh train. 4 lượt fit. Bộ lọc bảo vệ bỏ qua 81 hàm (73 có thể nối dòng, 6 có chuỗi thô, 2 có dấu đóng chú thích không khớp).
- Mốc thời gian bên ngoài: phiên bản Kaggle Dataset `vg-r3` (`VG_R3_DATASET.zip`), được tải lên **trước** mọi lượt GPU.
- Đã biết khi khóa: toàn bộ R2 seed 42, các phân tích của R3.1, và các mục 1–3 ở trên.

## Tệp

- `bo_sung/`: `bigvul_doi_chieu.json`, `cpu_r2_bigvul.json` (cả Devign lẫn Big-Vul), `lap_lai_42/`, `tao_lai_co/`.
- `duoi52/`: các script, kết quả CSV/TXT, bộ nhớ đệm nguồn từ GitHub (`cache/`, không gửi).
- `locks/`, `logs/`, `kaggle/build_r3_kaggle.py`.
