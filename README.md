# Vietnamese Sentiment Analysis

Dự án phân loại phản hồi tiếng Việt thành ba nhóm tiêu cực, trung tính và tích cực. Khung hiện tại chuẩn bị cho TF-IDF + Logistic Regression, BiLSTM và PhoBERT.

## Cấu trúc thư mục chính

```text
Vietnamese-Sentiment-Analysis/
├── README.md
├── pyproject.toml        # Cấu hình package và dependency
├── requirements.txt     # Cài đặt môi trường
├── configs/             # Cấu hình chung, mô hình và ablation
├── data/
│   ├── raw/             # Dữ liệu gốc lưu cục bộ
│   ├── processed/       # Dữ liệu đã chuẩn bị
│   └── noisy/           # Các biến thể của tập test
├── src/
│   └── sentiment/
│       ├── data/         # Nạp, chia và tạo biến thể dữ liệu
│       ├── preprocess/   # Làm sạch, tách từ và chuẩn hóa teencode
│       ├── embeddings/   # Nạp vector fastText
│       ├── models/       # TF-IDF + LR, BiLSTM và PhoBERT
│       ├── utils/        # Cấu hình và seed
│       ├── metrics.py
│       ├── train.py
│       ├── evaluate.py
│       └── predict.py
├── scripts/             # Lệnh chuẩn bị dữ liệu và chạy thí nghiệm
├── experiments/         # Kết quả theo từng lượt chạy
├── notebooks/           # Khám phá dữ liệu và phân tích lỗi
├── reports/             # Bảng, hình và các ca lỗi
├── app/                 # Khung demo Streamlit
└── tests/               # Khung kiểm thử
```

Phần phân loại cảm xúc toàn câu dùng UIT-VSFC. Phần mở rộng ABSA dùng UIT-ViSFD để phân tích nhận xét về điện thoại. Xem [chuẩn bị dữ liệu và EDA](reports/absa/README.md) và [cách nạp dữ liệu, xuất dự đoán và chấm điểm](reports/absa/pipeline.md).

## 1. Cài đặt môi trường

Dự án yêu cầu Python 3.10 trở lên. Các lệnh dưới đây dùng PowerShell trên Windows và đã được kiểm tra với Python 3.13.5 trong môi trường dự án.

Chạy từ thư mục gốc chứa `pyproject.toml`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

Khi `pip check` trả về `No broken requirements found`, pip đã kiểm tra tính nhất quán của các dependency. Với môi trường đã tạo, chỉ cần kích hoạt lại khi mở terminal mới.

**Ghi chú cho TV2.** Nếu dùng mô hình fastText dạng `.bin` cho BiLSTM, hãy cài thêm nhóm dependency `embeddings` trong môi trường đã kích hoạt.

```powershell
python -m pip install -e ".[embeddings]"
```

## 2. Chuẩn bị dữ liệu UIT-VSFC

Tải **UIT-VSFC v1.0** từ mục dữ liệu của UIT NLP Group. Sau khi tải và giải nén nếu cần, đặt ba tập gốc vào `data/raw/UIT-VSFC/`. Dữ liệu gốc được lưu cục bộ và được Git bỏ qua. [Trang dữ liệu UIT NLP Group](https://sites.google.com/uit.edu.vn/uit-nlp/datasets) · [Tải UIT-VSFC](https://drive.google.com/drive/folders/1xclbjHHK58zk2X6iqbvMPS2rcy9y9E0X)

```text
data/raw/UIT-VSFC/
├── train/
│   ├── sents.txt
│   └── sentiments.txt
├── dev/
│   ├── sents.txt
│   └── sentiments.txt
└── test/
    ├── sents.txt
    └── sentiments.txt
```

Mỗi dòng trong `sents.txt` ghép với dòng cùng vị trí trong `sentiments.txt`. Giữ thứ tự dòng và các tập `train`, `dev`, `test` đã phát hành. Số cặp câu–nhãn tương ứng là 11.426, 1.583 và 3.166. [Thẻ dữ liệu UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback#data-splits)

[Loader UIT-VSFC](src/sentiment/data/loaders.py) sẽ tạo bản ghi `TextExample(id, text, label_id)`. ID có dạng `<split>_<số dòng gốc đủ 6 chữ số>` với số dòng bắt đầu từ 1, chẳng hạn `test_000001`. Cùng một mẫu dùng chung ID trong các biến thể test và `predictions.csv` để có thể ghép dự đoán với nhãn gốc khi chấm điểm.

Mã nhãn trong tệp gốc khớp với thứ tự trong [cấu hình dự án](configs/base.yaml). [Định nghĩa nhãn UIT-VSFC](https://huggingface.co/datasets/uitnlp/vietnamese_students_feedback/blob/main/vietnamese_students_feedback.py)

| `label_id` | Nhãn | Ý nghĩa |
| --- | --- | --- |
| `0` | `negative` | Tiêu cực |
| `1` | `neutral` | Trung tính |
| `2` | `positive` | Tích cực |

### Dữ liệu có sẵn và cách tái tạo

- `data/processed/` chứa ba split gốc `train`, `dev` và `test` đã làm sạch.
- `data/noisy/` chứa bốn điều kiện của tập test gồm `clean`, `no_accent`, `teencode` và `mixed`.

Các CSV trong hai thư mục đều **chưa tách từ**. Mỗi thư mục có một `manifest.json` ghi mã SHA-256 của các CSV tương ứng.

Để tạo lại cả hai bộ dữ liệu, tải UIT-VSFC về `data/raw/UIT-VSFC`, kích hoạt `.venv` và chạy hai lệnh sau từ thư mục gốc của repo.

```powershell
python scripts/prepare_data.py --input data/raw/UIT-VSFC --output data/processed
python scripts/make_noisy_testset.py --input data/processed/test.csv --output data/noisy
```

### Tách từ trước khi đưa vào mô hình

Runner lấy cột `text` từ CSV của tập hoặc điều kiện test đang dùng. Cấu hình mô hình điều khiển bước này bằng `use_segment`. Giá trị `false` chuyển nguyên câu vào mô hình. Với `true`, runner tách từ một lần cho mỗi câu bằng underthesea 9.5.0 trước khi gọi mô hình. Tùy chọn `format="text"` nối các tiếng trong từ ghép bằng dấu gạch dưới và `use_token_normalize=False` tắt chuẩn hóa token. Cả bốn điều kiện test dùng cùng cấu hình tách từ của lần huấn luyện.
## 3. Hướng dẫn chạy test trên checkpoint của tfidf_lr và BiLSTM:
```powershell
$on = "experiments/tfidf_lr_20261202T073006_285352Z"
$off = "experiments/tfidf_lr_20261130T121338Z_puq20n90"

Select-String -LiteralPath "$on/config.yaml","$off/config.yaml" -Pattern "^use_segment:"

python scripts/run_predictions.py --config "$off/config.yaml" --checkpoint "$off/checkpoint"
python scripts/run_predictions.py --config "$on/config.yaml" --checkpoint "$on/checkpoint"

python scripts/run_predictions.py --config configs/bilstm_no_segment.yaml --checkpoint experiments/bilstm_no_segment.pt --output experiments/bilstm_no_segment_predictions.csv

python scripts/run_predictions.py --config configs/bilstm.yaml --checkpoint experiments/bilstm.pt --output experiments/bilstm_predictions.csv
```

## 4. PhoBERT-base (TV3)

### Cài torch có CUDA

`requirements.txt` cài torch theo PyPI, trên Windows đó thường là bản chỉ chạy CPU. Để huấn luyện bằng GPU, cài bản CUDA **trước** khi cài `requirements.txt`. Bản đã kiểm tra: torch 2.6.0+cu124 và transformers 5.26.0, trên RTX 4060 Laptop 8 GB.

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

### Huấn luyện và chấm test

- Mô hình fine-tune toàn bộ `vinai/phobert-base`: 135.000.579 tham số gồm embedding, 12 lớp encoder và đầu phân loại. Thiết lập: 3 epoch, lr 2e-5, batch 16, fp16, warmup 10%. Checkpoint được giữ là epoch có Macro-F1 dev cao nhất.
- PhoBERT cần văn bản đã tách từ, nên `configs/phobert.yaml` đặt `use_segment: true`. Runner gọi underthesea một lần cho mỗi câu, rồi mới đến tokenizer BPE của PhoBERT. Cùng tokenizer được lưu kèm checkpoint và dùng lại khi chấm test và trong demo.
- Huấn luyện mất khoảng 5,5 phút trên RTX 4060 Laptop, tính cả tách từ và nạp mô hình. VRAM cao nhất khoảng 2.6 GiB với batch dài nhất.

```powershell
python scripts/run_experiment.py --config configs/phobert.yaml
$run = "experiments/phobert_20261206T123138_251681Z"   # thư mục lệnh trên in ra
python scripts/run_predictions.py --config "$run/config.yaml" --checkpoint "$run/checkpoint"
```

### Checkpoint trong Git

File trọng số `model.safetensors` nặng 517 MB, vượt giới hạn GitHub, nên bị `.gitignore` bỏ qua. Thư mục `experiments/phobert_20261206T123138_251681Z/` trong Git vẫn có:

- `config.yaml`
- `metrics.json` (điểm dev và bốn điều kiện test)
- Tokenizer: `vocab.txt`, `bpe.codes`, `tokenizer_config.json`, `added_tokens.json`
- `checkpoint/config.json`
- `checkpoint/phobert_meta.json`: cấu hình, phiên bản thư viện, phần trọng số được cập nhật, tỷ lệ chuỗi bị cắt và Macro-F1 dev theo từng epoch

Để nạp lại checkpoint, có hai cách:
- Chạy lại lệnh huấn luyện ở trên. Seed 42 được ghi trong config, nhưng kết quả fp16 trên GPU có thể lệch nhẹ.
- Đặt file `model.safetensors` được chia sẻ riêng vào `checkpoint/`, rồi chạy:

```python
from sentiment.models.phobert import PhoBERTClassifier
model = PhoBERTClassifier.load("experiments/phobert_20261206T123138_251681Z/checkpoint")
model.predict_proba(["giảng_viên dạy rất nhiệt_tình ."])  # (1, 3): tiêu cực, trung tính, tích cực
```

| Macro-F1 (%) | dev | clean | no_accent | teencode | mixed |
|---|---|---|---|---|---|
| PhoBERT-base | 85.82 | 82.27 | 28.05 | 81.89 | 32.85 |

## 5. Phân tích lỗi

[`notebooks/error_analysis.ipynb`](notebooks/error_analysis.ipynb) so sánh ba cấu hình đã chọn theo Macro-F1 dev:

- TF-IDF + LR không tách từ
- BiLSTM không tách từ (dev 0.8142 so với 0.7882 của bản có tách từ)
- PhoBERT

Notebook chỉ đọc các file `predictions.csv` đã lưu. Các file này bị Git bỏ qua, nên cần sinh lại bằng ba lệnh: hai lệnh `run_predictions.py` của LR không tách từ và BiLSTM không tách từ ở mục 3, và lệnh `run_predictions.py` của PhoBERT ở mục 4.

Kết quả:
- [`reports/error_cases.csv`](reports/error_cases.csv): 45 ca chọn theo 6 tiêu chí với seed 42, mỗi ca có nguyên nhân gán tay.
- Ba hình trong [`reports/figures/`](reports/figures/): `macro_f1_by_condition.png`, `macro_f1_drop.png` và `confusion_matrices_clean.png`.

Muốn chạy lại notebook, mở nó trong Jupyter hoặc VS Code với kernel `.venv`.

## 6. Demo Streamlit

```powershell
streamlit run app/streamlit_app.py
```

Demo nhận một câu thô và xử lý giống runner:
1. Chuẩn hóa NFC và khoảng trắng. Tùy chọn viết thường được bật sẵn, vì UIT-VSFC toàn chữ thường.
2. Gọi `predict.load_model` và `predict.predict_texts` như `run_predictions.py`.
3. Hiển thị nhãn kèm ba xác suất theo thứ tự tiêu cực, trung tính, tích cực. Có thể so sánh cả ba mô hình cùng lúc.

Mô hình nào chưa có checkpoint trên máy sẽ được ẩn khỏi danh sách. Khi câu nhập vào không có dấu, demo hiện cảnh báo, vì cả ba mô hình giảm mạnh trên văn bản không dấu.

## 7. Chạy kiểm thử

Từ thư mục gốc repo, kích hoạt `.venv` rồi chạy lệnh sau. Các test loader và làm sạch tự tạo dữ liệu mẫu.

```powershell
python -m pytest -q
```

Nếu pytest báo `PermissionError: [WinError 5]` khi khởi tạo `tmp_path`, dùng một thư mục tạm mới bên trong `.venv` cho lượt chạy đó.

```powershell
$pytestTemp = Join-Path $PWD.Path ".venv\pytest-$([guid]::NewGuid().ToString('N'))"
python -m pytest -q --basetemp "$pytestTemp"
```
