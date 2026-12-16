# Điều chỉnh quyết định cho lớp trung tính

Trong Streamlit, bật **Ưu tiên nhận diện trung tính**. Mặc định tắt. Với xác suất gốc (âm, trung tính, dương), chọn argmax của (p₀, w × p₁, p₂). Các thanh và xác suất của nhãn đã chọn vẫn dùng giá trị gốc. Khi so sánh cả ba checkpoint đại diện, demo cũng hiển thị trung bình cộng ba phân phối trước khi áp dụng hệ số riêng của tổ hợp.

## Tái lập

Từ thư mục gốc dự án chạy trong PowerShell

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -B scripts/tune_neutral.py
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Script tính lại xác suất dev sạch cho sáu checkpoint, chọn w riêng theo F1 trung tính cao nhất với Macro-F1 dev ít nhất bằng mốc w=1. Khi hòa, ưu tiên Macro-F1 cao hơn rồi w nhỏ hơn. Lưới cố định trong src/sentiment/neutral.py. Chỉ sau khi chốt hệ số mới đọc predictions.csv theo ID. Lệnh ghi lại configs/neutral.json và reports/neutral.csv. Các chỉ số trong CSV dùng thang 0–1. hits đếm câu trung tính đúng, false_neutral đếm câu tích cực hoặc tiêu cực bị chuyển thành trung tính theo từng chế độ.

## Test sạch, 167 câu trung tính trên 3.166 câu

| Cấu hình đại diện | w | Đúng | Gán nhầm trung tính | F1 trung tính (%) | Macro-F1 (%) |
|---|---:|---:|---:|---:|---:|
| TF-IDF tắt tách từ | 4 | 31 → 56 | 16 → 88 | 28,97 → 36,01 | 70,87 → 72,96 |
| BiLSTM tắt tách từ | 1,5 | 49 → 55 | 32 → 43 | 39,52 → 41,51 | 74,72 → 75,33 |
| PhoBERT bật tách từ | 1,75 | 90 → 91 | 37 → 40 | 61,22 → 61,07 | 84,29 → 84,22 |
| Trung bình ba mô hình | 2,5 | 58 → 91 | 17 → 50 | 47,93 → 59,09 | 79,01 → 82,81 |

Dev chỉ có 73 câu trung tính. PhoBERT bật tách từ tăng F1 trung tính dev từ 71,88% lên 74,81% nhưng giảm nhẹ trên test. Với TF-IDF, precision trung tính giảm từ 65,96% xuống 38,89%. Các kết quả nhiễu trong CSV dùng xác suất gốc chưa qua tầng chuẩn hóa. Demo cho phép bật đồng thời cả hai tùy chọn, chưa đo riêng tương tác này.

Thử nghiệm bổ sung sau khi xem kết quả test, ngoài CSV chính, lấy trung bình xác suất hai bản PhoBERT cùng ID rồi chọn argmax. F1 trung tính đạt 61,32%, Macro-F1 đạt 84,18%, nhận đúng 88 câu và gán nhầm 32 câu. Chênh lệch nhỏ và chưa được xác nhận trên tập độc lập.
