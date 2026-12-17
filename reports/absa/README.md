# Giai đoạn 1 · Dữ liệu phân tích cảm xúc theo khía cạnh

Tiếp theo, xem [giai đoạn 2 — pipeline và cách chấm điểm](pipeline.md).

## UIT-ViSFD · Điện thoại

Nguồn [UIT-ViSFD của Luong Luc Phan và cộng sự](https://github.com/LuongPhan/UIT-ViSFD). Khi dùng bộ dữ liệu, trích dẫn [SA2SL (2021)](https://arxiv.org/abs/2105.15079). Bản ZIP dùng cho bảng dưới có SHA-256 `d3c068814d23b11473c6bf774a81ffe1916b304501ac10e0c99fcd15f11a16a8`.

| Tập gốc | Bình luận | Cặp có cảm xúc | Tiêu cực | Trung tính | Tích cực | Chỉ OTHERS |
|---|---:|---:|---:|---:|---:|---:|
| Train | 7.786 | 23.872 | 7.464 | 2.903 | 13.505 | 115 |
| Dev | 1.112 | 3.316 | 1.011 | 381 | 1.924 | 18 |
| Test | 2.224 | 6.722 | 2.210 | 817 | 3.695 | 37 |
| Tổng | 11.122 | 33.910 | 10.685 | 4.101 | 19.124 | 170 |

![Số bình luận theo tập, số cặp theo cảm xúc và phân bố 10 khía cạnh](smartphone/eda.png)

- 9.477 bình luận nhắc ít nhất hai khía cạnh có cảm xúc. 5.072 bình luận có từ hai loại cảm xúc trở lên, kể cả trung tính. Xem [thống kê từng tập](smartphone/splits.csv).
- GENERAL có 6.936 cặp, STORAGE chỉ có 132. Riêng STORAGE trên test chỉ có 3 mẫu trung tính. Khi đánh giá cần báo cáo số mẫu bên cạnh F1 từng lớp. Xem [bảng khía cạnh](smartphone/aspects.csv).
- 2.458 bình luận có cờ OTHERS, trong đó 170 bình luận không có cặp có cực tính. Giữ cờ riêng để phân biệt với khía cạnh trung tính.
- [Danh sách trùng](smartphone/duplicates.csv) có 11 nhóm, mỗi nhóm 2 ID. Hai nhóm trong train, một trong dev, ba giữa train và dev, năm giữa train và test. Năm nhóm có bộ nhãn khác nhau, gồm ba nhóm trùng giữa các tập. So sánh toàn văn bản sau NFC, gộp khoảng trắng và casefold. Cả 11 nhóm vẫn trùng khi phân biệt hoa thường. Chưa kiểm tra các câu gần giống về ngữ nghĩa.
- Giữ nguyên thứ tự và phân chia gốc để đối chiếu. Trước khi huấn luyện, nên báo cáo thêm kết quả sau khi loại khỏi train 8 ID trùng với dev/test. Dùng cùng quy tắc cho mọi mô hình. Không dùng nhãn dev/test để sửa nhãn train.

## Tái lập

Chạy từ gốc dự án trong môi trường đã cài package theo [README](../../README.md). Trên máy mới, tải và giải nén một lần bằng PowerShell.

```powershell
New-Item -ItemType Directory -Force -Path data/raw/UIT-ViSFD
Invoke-WebRequest -Uri https://raw.githubusercontent.com/LuongPhan/UIT-ViSFD/main/UIT-ViSFD.zip -OutFile data/raw/UIT-ViSFD.zip
Get-FileHash -Algorithm SHA256 data/raw/UIT-ViSFD.zip
Expand-Archive -LiteralPath data/raw/UIT-ViSFD.zip -DestinationPath data/raw/UIT-ViSFD
```

Sau khi đối chiếu mã băm, chạy bước chuẩn hóa.

```powershell
python scripts/prepare_absa.py
```

Mỗi dòng trong `data/absa/<domain>/<split>.jsonl` là một bình luận. Trường `id` ghép miền, tập và `source_id` lấy từ dữ liệu gốc. `text` giữ nguyên hoa thường, dấu và dấu câu, chỉ chuẩn hóa Unicode NFC và khoảng trắng. Chưa tách từ. `opinions` chứa các cặp `aspect` và `sentiment` (negative, neutral, positive). `others` ghi nhận nhãn OTHERS của UIT-ViSFD. Dùng `opinions: []` khi chỉ có OTHERS, `opinions: null` khi test không được cung cấp nhãn.

`manifest.json` ghi đường dẫn nguồn, SHA-256, số dòng, tình trạng nhãn và tập thiếu. Chương trình từ chối ghi đè dữ liệu khác. Để xử lý phiên bản mới, chọn hai thư mục mới bằng `--output` và `--reports`. Dữ liệu gốc và JSONL chỉ lưu cục bộ. Đối chiếu mã băm JSONL trong manifest giữa máy CPU và máy GPU trước khi chạy thí nghiệm.

Lệnh mặc định chỉ xử lý UIT-ViSFD. Dữ liệu chuẩn hóa nằm trong `data/absa/smartphone/` và báo cáo nằm trong `reports/absa/smartphone/`.
