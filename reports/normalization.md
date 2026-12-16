# Chuẩn hóa bình luận trước khi tách từ

Chạy từ thư mục gốc với môi trường đã cài dự án. Trên PowerShell có thể đặt `$env:PYTHONPATH="src"` nếu chưa cài package nội bộ.

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe scripts/run_ablation.py --run experiments/phobert_20261209T133148_913053Z
.\.venv\Scripts\python.exe scripts/run_ablation.py --run experiments/bilstm_20261209T141731_382041Z --modes N4 --output reports/segmented_n0_n4.csv
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Dùng cùng lệnh với thư mục chạy TF-IDF hoặc PhoBERT chứa config.yaml và checkpoint/. N0 luôn được chấm trước. Tham số --output yêu cầu đường dẫn mới để tránh ghi đè. Trong demo, bật chuẩn hóa ở thanh bên để xem văn bản sau xử lý.

## Phương pháp

Từ điển được tạo trong bộ nhớ từ cột text của data/processed/train.csv. Không dùng nhãn, không huấn luyện lại. Mỗi cụm 1–4 tiếng có khóa là dạng không dấu. Giữ cách viết xuất hiện nhiều nhất khi tỷ lệ đạt ít nhất 75% (kể cả cụm chỉ gặp một lần). Các ngưỡng này là lựa chọn ban đầu, chưa tối ưu trên dev. Xem configs/normalization.yaml.

N0 giữ nguyên văn bản. N1 mở rộng teencode. N2 khôi phục dấu. N3 kết hợp N1 và N2. N4 rút gọn ký tự lặp từ ba lần trở lên trước N3. Với N2–N4, chỉ khôi phục dấu ở đoạn có ít nhất hai từ và tối đa 25% từ mang dấu trước khi mở rộng teencode. Khớp cụm dài nhất trước, không vượt dấu câu. Quy tắc có thể sửa sai tên riêng hoặc từ đa nghĩa.

## Đọc kết quả

File normalization_ablation.csv ghi kết quả của 6 checkpoint × 4 điều kiện × 5 chế độ. Bảng dưới ghi Macro-F1 (%) từ N0 đến N4, làm tròn hai chữ số.

| Mô hình | Giờ chạy UTC | Tách từ | Sạch | Không dấu | Teencode | Kết hợp |
|---|---|---|---|---|---|---|
| TF-IDF + LR | 104747 | Tắt | 70,87 → 70,83 | 39,82 → 69,30 | 69,02 → 70,78 | 40,48 → 69,38 |
| TF-IDF + LR | 121638 | Bật | 69,79 → 69,79 | 39,84 → 68,45 | 67,62 → 69,79 | 39,51 → 68,40 |
| BiLSTM | 142815 | Tắt | 74,72 → 74,72 | 41,79 → 73,58 | 73,23 → 74,76 | 45,37 → 73,70 |
| BiLSTM | 141731 | Bật | 77,29 → 77,26 | 44,36 → 74,97 | 76,10 → 77,06 | 46,57 → 75,18 |
| PhoBERT | 145615 | Tắt | 83,39 → 83,31 | 30,54 → 80,20 | 82,65 → 83,09 | 37,83 → 80,02 |
| PhoBERT | 133148 | Bật | 84,29 → 84,29 | 28,22 → 81,33 | 81,39 → 84,46 | 32,57 → 81,41 |

PhoBERT bật tách từ trên nhiễu kết hợp đạt 32,57% khi không sửa, 39,20% khi chỉ mở rộng teencode, 78,57% khi chỉ khôi phục dấu và 81,41% khi kết hợp. Với PhoBERT, lượt chấm này nhóm câu theo độ dài trước khi suy luận trên CPU để giảm padding. Tất cả điểm Macro-F1 N0 khớp metrics.json ở 4 chữ số thập phân theo đơn vị %.

 Mỗi dòng chấm 3.166 câu. changed đếm câu bị sửa trước tách từ. delta_pp là chênh lệch Macro-F1 so với N0 trong cùng điều kiện, tính theo điểm phần trăm. recovery_pct bằng 100 lần chênh lệch đó chia cho mức giảm từ N0 sạch đến N0 nhiễu. Để trống khi mức giảm không dương. Tỷ lệ có thể vượt 100% khi điểm sau sửa cao hơn điểm sạch, nhất là khi mức giảm ban đầu nhỏ.

Teencode mô phỏng có nhiều dạng trùng từ điển chuẩn hóa. Kết quả đo khả năng phục hồi nhiễu đã biết trên UIT-VSFC. N3 và N4 cho điểm giống nhau trên bộ này, nên chưa thể kết luận về tác dụng của quy tắc rút gọn ký tự lặp trên dữ liệu tự nhiên.
