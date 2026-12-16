# Dấu vết định dạng trên cả 4 bộ dữ liệu (CPU, thăm dò, 13/12/2026)

Hồi quy logistic chỉ nhìn đặc trưng bố cục, không đọc nội dung mã. Fit trên train, ROC-AUC trên test. Script: `whitespace_probe.py`, `length_control.py`. Kết quả: `length_control.json`.

| Bộ dữ liệu (split) | Chỉ độ dài | Chỉ khoảng trắng | Khoảng trắng + độ dài |
|---|---|---|---|
| Devign (CodeXGLUE chính thức, mã gốc) | 0,523 | 0,573 | 0,582 |
| Big-Vul (thiết kế đã khóa) | 0,744 | 0,903 | 0,901 |
| ReVeal (split HF) | 0,679 | 0,665 | 0,680 |
| PrimeVul v0.1 (split chính thức) | 0,826 | 0,769 | 0,819 |

- Devign và Big-Vul có dấu vết định dạng vượt quá những gì độ dài giải thích được. Ở Devign, dấu vết tập trung vào 14% hàm dương thiếu LF cuối (precision 100%), nên AUC toàn tập phản ánh chưa hết mức độ của nó.
- ReVeal và PrimeVul **không** có dấu vết khoảng trắng vượt quá độ dài.
- PrimeVul có **nhiễu theo độ dài** rất mạnh: chỉ riêng độ dài đã đạt AUC 0,83.
- Thí nghiệm hàm cùng commit không dựng được trên hai bộ này:
  - ReVeal (bản HF) không có commit ID.
  - PrimeVul đặt toàn bộ hàm của một commit về cùng một phía: chỉ 2/686 commit test xuất hiện trong train, và chỉ 1 cặp trước/sau vá bị tách giữa train và test.
