# Kiểm tra bổ sung cho R2 ngày 13/12/2026

Đây là **phân tích hậu nghiệm**, dùng lại điểm đã có. Giữ nguyên báo cáo, bản khóa và kết quả chính N1–N4. Không chạy lại mô hình. Mã chỉ đọc CSV và JSON trong gói kết quả, dùng Python từ 3.10 và NumPy. Không cần tải mô hình, tệp mã C/C++ hay checkpoint.

## Chạy trên CPU

Đây là hướng dẫn riêng cho pha tùy chọn `cpu_r2`. Trong notebook R3 chỉ cần chọn pha đó. Nếu dùng dòng lệnh, mở terminal ở thư mục `R3/cpu`. Các lệnh sau dùng kho điểm có sẵn `../frozen/seed42.r2`. Có thể thay bằng đường dẫn đến ZIP kết quả gốc của Khánh.

**Devign đã có kết quả** trong `devign_da_kiem.json`. Để chạy lại, dùng lệnh sau.

```bash
python kiem_chung.py "../frozen/seed42.r2" --out "devign_lap_lai.json"
```

**Để tính cả Big-Vul**, cần thêm bản gốc `bigvul/bv_plan/design.json` của phương án một donor, SHA-256 bắt đầu bằng `75f49855`. Dùng bản đã khóa, không lưu lại bằng trình biên tập. Chạy một lệnh là đủ cho cả hai bộ.

```bash
python kiem_chung.py "../frozen/seed42.r2" --bigvul-design "bigvul/bv_plan/design.json" --out "kiem_tra_hai_bo.json"
```

Nếu dùng notebook, thêm `!` trước lệnh Python. Chọn tên đầu ra mới mỗi lần để tránh ghi đè. Dùng tham số mặc định khi báo số. Gửi lại JSON, phiên bản mã và mã băm thiết kế. Nếu cần tái tính độc lập Big-Vul, gửi kèm tệp thiết kế đã khóa cho đồng tác giả.

## Đọc kết quả

1. `posthoc_D.D_donor_minus_no_donor` so sánh trực tiếp hiệu ứng giữa hai nhóm test. Trong mỗi nhóm, Δ là AUC nhánh có tiếp xúc trừ AUC nhánh đối chứng. D = Δ(cx) − Δ(cx_dao). Đại lượng mới là D ở nhóm có donor trừ D ở nhóm không donor. Ước lượng theo hàm. Bootstrap 10.000 lần, seed lấy mẫu 42, lấy lại các cụm `group` có hoàn lại trong từng nhóm, cùng trọng số cho cả 4 cột điểm. Dừng nếu hai nhóm có cụm chung. Khoảng 95% là hai phân vị 2,5% và 97,5%. Nhóm có donor và nhóm không donor có thể khác nhau về thành phần. Đây là phép kiểm tra tính tập trung của hiệu ứng.
2. `control_arm_all` dùng toàn bộ test của nhánh đối chứng. **Dấu là raw trừ biến thể.** Trên Devign so raw với thêm LF cùng trọng số N1. Trên Big-Vul so raw N3 với cx N4 đã huấn luyện lại, do đó không thể quy tất cả chênh lệch cho một ký tự. Các chỉ số gồm ROC-AUC, average precision (AP), số hàm mang nhãn dương và recall ở 5% và 10%. Dùng 2.000 lần rút cụm chung cho hai cột trên toàn test. Mỗi lần lấy phần nguyên của tỷ lệ nhân số hàm sau lấy mẫu. Sắp xếp hòa điểm top-k theo SHA-256 của `42/{id}`, AUC tính nửa điểm cho hòa, AP gộp theo mức điểm. Không suy ra số lỗ hổng riêng biệt từ số hàm dương.
3. Các khoảng chỉ mô tả bất định do lấy mẫu test với split, cặp ghép và mô hình đã có. Chúng không đo biến thiên huấn luyện. Giữ CI chính thức 1.000 lần của N1–N4 ở bảng gốc. Báo các tương phản mới ở phần bổ sung, gồm cả kết quả chưa rõ. Không coi nhiều lần rút là nhiều seed. Nếu bất kỳ lần rút nào thiếu lớp, kết quả CI tương ứng để trống.

4. Trên Devign, `posthoc_by_project` tính lại D và chênh lệch D riêng cho QEMU và FFmpeg theo cùng cách. Các kết quả theo dự án chỉ là kiểm tra bổ sung trên cùng split, không phải hai lần huấn luyện độc lập. `original_top5_unchanged_token_count` đếm các hàm trong top 5% ban đầu có token đầu vào y nguyên sau khi thêm LF.

## Nguồn và giới hạn

- `devign_rows.json` chỉ chứa ID test, nhãn, mã cụm, tên dự án và cờ có donor, trích từ `base/design.json` của pilot Devign, SHA-256 `25d1aaf55fc9d99fade4e714e312e5a4c4c741b19da2f6b38d1017cb983742ec`. Không kèm mã hàm. Bản trích điểm R3 và ZIP R2 gốc khác hash của tệp chứa, còn nội dung từng bảng điểm được giữ nguyên.
- Đã chạy trên điểm Devign thật. Tệp R2_GPU.zip nhận được có điểm Big-Vul nhưng thiếu thiết kế kèm nhãn và nhóm. Đã kiểm tra thứ tự ID và SHA-256 của ba tệp điểm này, kiểm thử phép tính bằng dữ liệu mô phỏng. Chưa có kết quả Big-Vul tính độc lập ở đây. Khi chạy trên tệp thiết kế gốc, chương trình đối chiếu số đo điểm với N3 và N4 trước khi ghi kết quả.
- Mã chỉ dành cho các kết quả R2 seed 42 trong ZIP ngày 13/12. Chương trình không sửa bản khóa và không dùng để huấn luyện các seed mới.
