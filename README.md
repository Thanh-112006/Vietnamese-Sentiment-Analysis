# Phân tích cảm xúc tiếng Việt trên UIT-VSFC và UIT-ViSFD

Dự án so sánh **TF-IDF + Logistic Regression**, **BiLSTM + fastText** và **PhoBERT** trên hai bài toán.

- **UIT-VSFC** phân loại toàn bộ phản hồi sinh viên thành tiêu cực, trung tính hoặc tích cực. Mỗi câu có một nhãn và ba xác suất.
- **UIT-ViSFD** phân tích cảm xúc theo khía cạnh (ABSA) trong đánh giá điện thoại. Ví dụ, “Pin tốt nhưng máy chạy chậm” có thể cho hai cặp `(BATTERY, positive)` và `(PERFORMANCE, negative)`.

[Báo cáo tổng hợp (PDF)](reports/Bao_cao_tong_hop_UIT_VSFC_ViSFD_Nhom_3.pdf) · [Bản Word](reports/Bao_cao_tong_hop_UIT_VSFC_ViSFD_Nhom_3.docx) · [Bảng ABSA (Excel)](reports/absa/smartphone/Bao_cao_ABSA_UIT_ViSFD.xlsx) · [Kết quả ABSA](reports/absa/smartphone/results.md)

## Cấu trúc dự án

```text
Vietnamese-Sentiment-Analysis/
├── README.md
├── pyproject.toml                 # Cấu hình gói Python và các nhóm phụ thuộc
├── requirements.txt               # Cài đặt môi trường
├── configs/
│   ├── base.yaml                  # Cấu hình chung cho UIT-VSFC
│   ├── tfidf_lr.yaml
│   ├── bilstm_no_segment_improved.yaml
│   ├── phobert.yaml
│   ├── normalization.yaml         # Quy tắc chuẩn hóa đầu vào
│   ├── neutral.json               # Hệ số quyết định lớp trung tính
│   └── absa/                      # Cấu hình riêng cho UIT-ViSFD
├── data/
│   ├── raw/                       # Dữ liệu gốc (cục bộ)
│   ├── processed/                 # UIT-VSFC đã làm sạch
│   ├── noisy/                     # Bốn phiên bản test UIT-VSFC
│   ├── embeddings/                # Vector fastText tiếng Việt (cục bộ)
│   └── absa/smartphone/           # UIT-ViSFD đã chuẩn bị (cục bộ)
├── src/sentiment/
│   ├── data/                      # Đọc, kiểm tra và tạo biến thể dữ liệu
│   ├── preprocess/                # Làm sạch, tách từ và chuẩn hóa
│   ├── embeddings/fasttext.py     # Nạp vector cho BiLSTM
│   ├── models/                    # TF-IDF + LR, BiLSTM và PhoBERT toàn câu
│   ├── train.py                   # Huấn luyện trên UIT-VSFC
│   ├── predict.py                 # Nạp checkpoint và dự đoán toàn câu
│   ├── evaluate.py                # Ghép dự đoán với nhãn theo ID
│   ├── metrics.py                 # Macro-F1, accuracy và ma trận nhầm lẫn
│   ├── neutral.py                 # Điều chỉnh quyết định trung tính
│   ├── absa/                      # Mô hình, giải mã và chấm điểm theo khía cạnh
│   └── utils/                     # Cấu hình và seed
├── scripts/
│   ├── prepare_data.py            # Chuẩn bị UIT-VSFC
│   ├── make_noisy_testset.py      # Tạo nhiễu cho tập test
│   ├── run_experiment.py          # Huấn luyện và chấm dev toàn câu
│   ├── run_predictions.py         # Chấm bốn điều kiện test
│   ├── run_ablation.py            # So sánh các bước chuẩn hóa
│   ├── tune_neutral.py            # Chọn hệ số trung tính trên dev
│   ├── prepare_absa.py            # Chuẩn bị UIT-ViSFD
│   ├── train_absa.py              # Huấn luyện hoặc chấm test ABSA
│   ├── evaluate_absa.py           # Kiểm tra dữ liệu và chấm CSV
│   └── compare_absa.py            # Đối chiếu và tổng hợp các lượt chạy
├── experiments/                   # Checkpoint và dự đoán từng lượt (cục bộ)
├── reports/
│   ├── figures/                   # Biểu đồ UIT-VSFC
│   ├── normalization.md           # Kết quả chuẩn hóa
│   ├── neutral.md                 # Kết quả điều chỉnh trung tính
│   ├── error_cases.csv            # Ví dụ phân tích lỗi
│   └── absa/                      # Thống kê, hướng dẫn và báo cáo UIT-ViSFD
├── notebooks/                     # Khám phá dữ liệu và phân tích lỗi
├── app/streamlit_app.py           # Demo UIT-VSFC
└── tests/                         # Kiểm thử cả hai bài toán
```

Cây trên liệt kê các tệp chính. Các mục **cục bộ** được [Git bỏ qua](.gitignore). Xem [cấu trúc ABSA](reports/absa/README.md#cấu-trúc-thư-mục-absa) để tìm từng cấu hình, tệp dự đoán và bảng điểm theo khía cạnh.

## Kết quả chính

Mỗi mô hình được thử với hai chế độ tách từ. Nhóm chọn cấu hình theo điểm trên tập phát triển (dev), sau đó báo cáo điểm trên tập kiểm thử (test). Bảng dùng đầu vào gốc, trước khi thử chuẩn hóa theo quy tắc hoặc điều chỉnh quyết định trung tính.

| Mô hình | Tách từ UIT-VSFC | Macro-F1 toàn câu | Tách từ UIT-ViSFD | Pair Micro-F1 |
|---|---|---:|---|---:|
| TF-IDF + LR | Tắt | 70,87% | Tắt | 73,17% |
| BiLSTM + fastText | Tắt | 74,72% | Bật | 75,53% |
| PhoBERT | Bật | **84,29%** | Bật | **84,42%** |

**Macro-F1 toàn câu** là trung bình F1 của ba lớp. **Pair Micro-F1** gộp số cặp đúng, thừa và thiếu trên 10 khía cạnh. Một cặp chỉ đúng khi khớp cả khía cạnh và cảm xúc của cùng bình luận. Hai cột điểm đo hai nhiệm vụ khác nhau, nên chỉ so sánh các mô hình trong cùng cột.

| Dữ liệu | Train | Dev | Test |
|---|---:|---:|---:|
| UIT-VSFC | 11.426 | 1.583 | 3.166 |
| UIT-ViSFD | 7.778 | 1.112 | 2.224 |

Các số trên đếm bình luận. Với UIT-ViSFD, cấu hình mặc định loại 8 ID train trùng văn bản với dev hoặc test trong 7.786 mẫu gốc. Tập test có 6.722 cặp khía cạnh và cảm xúc. Mỗi cấu hình chạy với seed 42.

## Cài đặt

Dùng Python 3.10 trở lên. Chạy các lệnh PowerShell từ thư mục gốc chứa [pyproject.toml](pyproject.toml). Nếu đã có môi trường, chỉ cần kích hoạt lại và kiểm tra các thư viện cần dùng.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

[requirements.txt](requirements.txt) cài dự án ở chế độ editable. TF-IDF chạy trên CPU. Hai mô hình học sâu có thể dùng GPU khi PyTorch nhận CUDA. Xem [hướng dẫn môi trường ABSA](reports/absa/pipeline.md) cho máy Windows có bản PyTorch CUDA riêng trong `.venv/absa_gpu`.

### Tài nguyên cần chuẩn bị

| Thành phần | Vị trí hoặc cách chuẩn bị |
|---|---|
| UIT-VSFC đã xử lý | Các CSV trong [data/processed](data/processed) và [data/noisy](data/noisy) có sẵn trong Git. Có thể chạy TF-IDF ngay sau khi cài đặt. |
| UIT-ViSFD | Tải dữ liệu theo [hướng dẫn chuẩn bị UIT-ViSFD](reports/absa/README.md), sau đó tạo JSONL như mục ABSA bên dưới. |
| BiLSTM | Đặt vector fastText tiếng Việt tại `data/embeddings/cc.vi.300.vec`. Nếu dùng tệp `.bin`, cài thêm `python -m pip install -e ".[embeddings]"` và sửa `fasttext_path`. |
| PhoBERT toàn câu | Cấu hình dùng `vinai/phobert-base`. Nếu nguồn yêu cầu quyền truy cập, đăng nhập bằng tài khoản có quyền hoặc đặt `pretrained` trỏ đến thư mục mô hình và tokenizer cục bộ. |
| PhoBERT ABSA | Hai YAML dùng chung encoder từ checkpoint UIT-VSFC. Cần cập nhật `pretrained` khi thư mục checkpoint trên máy khác với đường dẫn đã lưu. |

Git bỏ qua `data/raw/`, `data/absa/`, `data/embeddings/` và `experiments/`. Sau khi clone, cần tạo lại hoặc lấy riêng các tài nguyên tương ứng. Tệp báo cáo và bảng điểm không chứa trọng số mô hình.

## 1. Phân loại toàn câu trên UIT-VSFC

### Huấn luyện và chấm điểm

Chọn lệnh phù hợp với mô hình cần chạy. Mỗi lượt đọc train và dev, sau đó tạo thư mục riêng trong `experiments/` chứa `config.yaml`, `metrics.json` và `checkpoint/`.

```powershell
python scripts/run_experiment.py --config configs/tfidf_lr.yaml
python scripts/run_experiment.py --config configs/bilstm_no_segment_improved.yaml
python scripts/run_experiment.py --config configs/phobert.yaml
```

**Để tái lập bảng kết quả**, lưu một bản YAML riêng cho từng cấu hình và truyền đường dẫn đó vào `--config`. Các tệp mẫu có một số giá trị khác với lượt đã chọn.

| Cấu hình đại diện | Thông số cần đối chiếu |
|---|---|
| [TF-IDF + LR](configs/tfidf_lr.yaml) | Đổi `use_segment` thành `false`. Dùng unigram và bigram, `C: 10.0`, `min_df: 1`. |
| [BiLSTM](configs/bilstm_no_segment_improved.yaml) | `use_segment: false`, hai lớp, 256 đơn vị mỗi chiều, dropout 0,4 và tốc độ học 0,0005. |
| [PhoBERT](configs/phobert.yaml) | Giữ `use_segment: true`. Đổi `epochs` thành `5` và `weight_decay` thành `0.05`. |

Gán đường dẫn mà lệnh huấn luyện in sau `Saved run to` cho biến `$run`. Bước chấm dùng đúng cấu hình của checkpoint, ghi `predictions.csv` và cập nhật phần test trong `metrics.json`.

```powershell
$run = Read-Host "Thư mục lượt chạy UIT-VSFC đã chọn"
python scripts/run_predictions.py --config "$run/config.yaml" --checkpoint "$run/checkpoint"
```

### Tái tạo dữ liệu từ bản gốc

Bỏ qua bước này nếu dùng CSV có sẵn. Tải [UIT-VSFC v1.0](https://drive.google.com/drive/folders/1xclbjHHK58zk2X6iqbvMPS2rcy9y9E0X) từ [UIT NLP Group](https://sites.google.com/uit.edu.vn/uit-nlp/datasets). Đặt `sents.txt` và `sentiments.txt` trong từng thư mục `train/`, `dev/` và `test/` dưới `data/raw/UIT-VSFC/`. Giữ nguyên thứ tự dòng để ghép câu với nhãn.

```powershell
python scripts/prepare_data.py --input data/raw/UIT-VSFC --output data/processed
python scripts/make_noisy_testset.py --input data/processed/test.csv --output data/noisy
```

[Mã nhãn](configs/base.yaml) theo thứ tự `0 = negative`, `1 = neutral`, `2 = positive`. CSV lưu câu đã chuẩn hóa Unicode NFC và khoảng trắng, chưa tách từ. Khi bật `use_segment`, [bộ tách từ](src/sentiment/preprocess/segment.py) dùng underthesea và nối các tiếng của từ ghép bằng dấu gạch dưới. Các phiên bản test giữ nguyên ID và nhãn của từng câu.

### Chuẩn hóa và nhận diện trung tính

Nhóm mô phỏng nhiễu trên tập test, giữ nguyên tập huấn luyện. Bộ chuẩn hóa dùng quy tắc teencode và từ điển cụm từ tạo từ train. Kết quả dưới đây là Macro-F1 của PhoBERT có tách từ.

| Điều kiện | Gốc (N0) | Chuẩn hóa đầy đủ (N4) |
|---|---:|---:|
| Sạch | 84,29% | 84,29% |
| Không dấu | 28,22% | 81,33% |
| Teencode | 81,39% | 84,46% |
| Kết hợp | 32,57% | 81,41% |

```powershell
python scripts/run_ablation.py --run "$run"
```

Một số dạng teencode mô phỏng cũng có trong bộ quy tắc. Kết quả trên phản ánh nhiễu có kiểm soát. Xem [phương pháp chuẩn hóa](reports/normalization.md) và [120 kết quả đối chiếu](reports/normalization_ablation.csv).

Thí nghiệm [ưu tiên trung tính](reports/neutral.md) giữ nguyên xác suất, chỉ nhân điểm trung tính khi chọn nhãn. Trên test sạch, F1 trung tính tăng từ 28,97% lên 36,01% với TF-IDF và từ 39,52% lên 41,51% với BiLSTM. PhoBERT giảm từ 61,22% xuống 61,07%. Hai thí nghiệm chuẩn hóa và ưu tiên trung tính được chấm riêng.

Để chạy lại, cập nhật danh sách `RUNS` trong [tune_neutral.py](scripts/tune_neutral.py) theo sáu thư mục thực tế, giữ ba cấu hình đại diện ở đầu danh sách. Mỗi thư mục cần checkpoint và `predictions.csv`. Lệnh `python scripts/tune_neutral.py` ghi lại [hệ số](configs/neutral.json) và [bảng điểm](reports/neutral.csv).

## 2. Phân tích theo khía cạnh trên UIT-ViSFD

### Chuẩn bị và kiểm tra

Đặt `Train.csv`, `Dev.csv` và `Test.csv` trong `data/raw/UIT-ViSFD/`. Nếu đã có `manifest.json` và ba tệp JSONL tại `data/absa/smartphone/`, có thể chạy thẳng lệnh kiểm tra thứ hai.

```powershell
python scripts/prepare_absa.py --domains smartphone
python scripts/evaluate_absa.py check
```

[Loader ABSA](src/sentiment/absa/data.py) kiểm tra SHA-256, ID, nhãn và số dòng. [Cấu hình chung](configs/absa/base.yaml) quy định các ID loại khỏi train. Xem [phân bố khía cạnh trước lọc](reports/absa/smartphone/aspects.csv) và [số mẫu sau lọc](reports/absa/smartphone/pipeline_check.json).

### Huấn luyện sáu cấu hình

TF-IDF dùng chung bộ vector hóa cho mười bộ hồi quy logistic. BiLSTM và PhoBERT dùng [attention riêng cho từng khía cạnh](src/sentiment/absa/models/encoders.py). Khi huấn luyện PhoBERT, nhóm bỏ đầu ba lớp của UIT-VSFC rồi tinh chỉnh toàn bộ encoder cùng đầu ABSA mới. Nguồn khởi tạo trong [bản tách từ](configs/absa/phobert.yaml) và [bản không tách từ](configs/absa/phobert_no_segment.yaml) cần giống nhau để so sánh.

```powershell
$batch = "experiments/absa/run_$(Get-Date -Format yyyyMMdd_HHmmss)"
foreach ($name in 'tfidf_lr','tfidf_lr_segment','bilstm','bilstm_segment','phobert','phobert_no_segment') {
    python scripts/train_absa.py --config "configs/absa/$name.yaml" --output "$batch"
    if ($LASTEXITCODE -ne 0) { throw "Lỗi khi chạy $name" }
}
$runs = Get-ChildItem -LiteralPath $batch -Directory | Select-Object -ExpandProperty FullName
python scripts/compare_absa.py $runs
```

Công cụ so sánh đánh dấu `*` cho cấu hình có Pair Micro-F1 dev cao nhất trong mỗi họ. Với mỗi thư mục được chọn, chạy hai dòng sau một lần. Script từ chối ghi đè kết quả test đã có.

```powershell
$chosen = Read-Host "Đường dẫn thư mục ABSA được chọn"
python scripts/train_absa.py --test-run "$chosen"
```

Sau khi cả ba cấu hình được chọn đã có kết quả test, lệnh sau kiểm tra lại CSV dự đoán theo ID, đối chiếu điểm và lưu bảng mới.

```powershell
python scripts/compare_absa.py $runs --include-test --output "$batch/comparison.csv"
```

### Đọc đầu ra

Mỗi bình luận có 10 khía cạnh. Mỗi khía cạnh nhận bốn xác suất theo thứ tự `absent`, `negative`, `neutral`, `positive`. [Bộ giải mã](src/sentiment/absa/predict.py) chọn trạng thái có xác suất cao nhất rồi loại `absent`, nên một câu trả về **0–10 cặp**. Khía cạnh trung tính vẫn xuất hiện trong kết quả. Cờ `OTHERS` được lưu riêng.

| Mô hình | Aspect Micro-F1 | Pair Micro-F1 | Pair Macro-F1 | Đúng toàn bộ câu |
|---|---:|---:|---:|---:|
| TF-IDF + LR | 83,12% | 73,17% | 66,72% | 30,49% |
| BiLSTM + fastText | 86,05% | 75,53% | 68,56% | 33,18% |
| PhoBERT | **91,62%** | **84,42%** | **81,48%** | **49,73%** |

Aspect Micro-F1 chỉ xét việc phát hiện khía cạnh. Pair Macro-F1 lấy trung bình F1 của 10 khía cạnh. Đúng toàn bộ câu (Exact Match) yêu cầu khớp cả 10 trạng thái. Xem [bảng theo từng khía cạnh và cảm xúc](reports/absa/smartphone/results.md), [CSV so sánh](reports/absa/smartphone/comparison.csv) và [hướng dẫn chạy chi tiết](reports/absa/pipeline.md).

## 3. Phân tích lỗi và kiểm thử

- [Notebook phân tích lỗi](notebooks/error_analysis.ipynb) đọc các dự đoán UIT-VSFC đã lưu. Kiểm tra đường dẫn lượt chạy trước khi mở notebook. [Danh sách 45 trường hợp](reports/error_cases.csv) có 5 trường hợp đã gán nguyên nhân và 40 trường hợp chưa gán.
- [Ứng dụng Streamlit](app/streamlit_app.py) chỉ dùng cho UIT-VSFC. Nếu cần chạy, đối chiếu `MODELS` với checkpoint cục bộ rồi dùng `python -m streamlit run app/streamlit_app.py`. ABSA chạy qua các script dòng lệnh.
- Kiểm thử bằng `python -m pytest -q`. Một số ca nạp mô hình có thể bị bỏ qua khi thiếu checkpoint hoặc thư viện tùy chọn.

Nếu pytest báo lỗi quyền khi tạo thư mục tạm trên Windows, chọn thư mục mới riêng cho lượt chạy.

```powershell
$pytestTemp = Join-Path $PWD.Path ".venv/pytest-$([guid]::NewGuid().ToString('N'))"
python -m pytest -q --basetemp "$pytestTemp"
```
