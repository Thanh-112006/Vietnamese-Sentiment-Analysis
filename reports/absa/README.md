# Giai đoạn 1 · Dữ liệu phân tích cảm xúc theo khía cạnh

Tiếp theo, xem [giai đoạn 2 — pipeline và cách chấm điểm](pipeline.md).

## Cấu trúc thư mục ABSA

Các đường dẫn dưới đây tính từ [thư mục gốc dự án](../../README.md). Phần ABSA dùng riêng dữ liệu điện thoại UIT-ViSFD.

```text
Vietnamese-Sentiment-Analysis/
├── configs/absa/
│   ├── base.yaml                  # Đường dẫn dữ liệu và 8 ID train bị loại
│   ├── tfidf_lr.yaml              # Không tách từ
│   ├── tfidf_lr_segment.yaml      # Có tách từ
│   ├── bilstm.yaml                # Không tách từ
│   ├── bilstm_segment.yaml        # Có tách từ
│   ├── phobert.yaml               # Có tách từ
│   └── phobert_no_segment.yaml    # Không tách từ
├── data/                          # Các nhánh dữ liệu dưới đây lưu cục bộ
│   ├── raw/UIT-ViSFD/             # Train.csv, Dev.csv và Test.csv
│   └── absa/smartphone/
│       ├── manifest.json          # Số mẫu và SHA-256
│       ├── train.jsonl
│       ├── dev.jsonl
│       └── test.jsonl
├── src/sentiment/
│   ├── data/absa.py               # Đọc nhãn và dữ liệu gốc
│   └── absa/
│       ├── data.py                # Nạp JSONL và mã hóa 10 khía cạnh
│       ├── models/
│       │   ├── tfidf_lr.py        # TF-IDF và 10 bộ hồi quy logistic
│       │   ├── encoders.py        # BiLSTM, PhoBERT và attention theo khía cạnh
│       │   └── neural.py          # Huấn luyện, dự đoán, lưu và nạp checkpoint
│       ├── predict.py             # Giải mã và đọc/ghi CSV xác suất
│       └── metrics.py             # Aspect F1, Pair F1 và Exact Match
├── scripts/
│   ├── prepare_absa.py
│   ├── train_absa.py
│   ├── evaluate_absa.py
│   └── compare_absa.py
├── experiments/absa/              # Các lượt chạy cục bộ
├── reports/absa/
│   ├── README.md                  # Nguồn dữ liệu và thống kê
│   ├── pipeline.md                # Lệnh huấn luyện và đánh giá
│   └── smartphone/
│       ├── splits.csv             # Phân bố theo tập gốc
│       ├── aspects.csv            # Số cặp theo khía cạnh và cảm xúc
│       ├── duplicates.csv         # Nhóm bình luận trùng
│       ├── eda.png
│       ├── pipeline_check.json    # Thống kê sau khi lọc
│       ├── comparison.csv         # Điểm dev và test
│       ├── results.md             # Phân tích kết quả
│       └── Bao_cao_ABSA_UIT_ViSFD.xlsx
└── tests/
    ├── test_absa_data.py
    ├── test_absa_pipeline.py
    ├── test_absa_training.py
    └── test_absa_neural.py
```

`data/raw/UIT-ViSFD/` là đường dẫn mà `prepare_absa.py` đọc khi tạo lại dữ liệu. Nếu `Train.csv`, `Dev.csv` và `Test.csv` đang nằm trực tiếp trong `data/raw/`, hãy đặt bản sao vào thư mục con `UIT-ViSFD/` trước khi chạy bước này. Khi đã có đủ JSONL và manifest trong `data/absa/smartphone/`, có thể chạy thẳng `python scripts/evaluate_absa.py check`.

### Tệp của một lượt huấn luyện

Mỗi lượt tạo một thư mục trong `experiments/absa/` hoặc thư mục cha được chỉ định bằng `--output`. Hai tệp test chỉ xuất hiện sau khi chạy `train_absa.py --test-run`.

```text
<tên_lượt_chạy>/
├── config.yaml                    # Cấu hình thực tế đã gộp với base.yaml
├── checkpoint/                    # Trọng số và tài nguyên để nạp lại
├── metrics.json                   # Điểm dev và thông tin huấn luyện
├── dev_predictions.csv            # 10 dòng xác suất cho mỗi bình luận dev
├── test_metrics.json              # Điểm test của cấu hình được chọn
└── test_predictions.csv           # 10 dòng xác suất cho mỗi bình luận test
```

Xem [bảng so sánh](smartphone/comparison.csv) để tra tên lượt chạy ở cột `run` và [báo cáo kết quả](smartphone/results.md) để đọc điểm theo từng khía cạnh.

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
