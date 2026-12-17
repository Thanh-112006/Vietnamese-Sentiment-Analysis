# Huấn luyện và đánh giá ABSA trên UIT-ViSFD

Chạy ở thư mục gốc sau khi cài dự án và [chuẩn bị dữ liệu](README.md). Lệnh sau chỉ đọc dữ liệu, kiểm tra SHA-256, ID, số dòng và tính hợp lệ của nhãn, rồi in thống kê. Không cần checkpoint, GPU hay fastText.

```powershell
python scripts/evaluate_absa.py check
```

## Dữ liệu dùng chung

[Cấu hình mặc định](../../configs/absa/base.yaml) bỏ qua 8 ID train có văn bản trùng với dev hoặc test trong [kết quả EDA](smartphone/duplicates.csv). Danh sách được chốt trước huấn luyện. Khi nạp train, chương trình không mở dữ liệu dev/test. Các bản ghi trùng trong cùng tập được giữ nguyên. Để đối chiếu với 7.786 mẫu train gốc, tạo bản cấu hình khác với `exclude_train_ids: []` và truyền `--config` trước `check`.

| Tập | Bình luận | Cặp có cảm xúc | Chỉ OTHERS |
|---|---:|---:|---:|
| Train đã lọc | 7.778 | 23.841 | 115 |
| Dev | 1.112 | 3.316 | 18 |
| Test | 2.224 | 6.722 | 37 |

Đối chiếu [kết quả kiểm tra](smartphone/pipeline_check.json) giữa các máy. Dùng cùng bản dữ liệu, danh sách loại và thứ tự nhãn cho mọi mô hình. Chọn cấu hình trên dev và chỉ chấm test sau khi chốt.

```python
from sentiment.absa.data import ASPECTS, STATES, load_batch
from sentiment.utils.config import load_config

config = load_config("configs/absa/base.yaml")
train = load_batch(split="train", **config)
dev = load_batch(split="dev", **config)
print(train.targets.shape, ASPECTS, STATES)
```

- `ids`, `texts`, `targets` và `others` cùng thứ tự. Chỉ dùng `texts` làm đầu vào. Đặt `use_segment: true` để tách từ bằng underthesea trước khi đưa vào mô hình.
- Mỗi hàng `targets` có 10 cột theo `ASPECTS`. Mã trạng thái theo `STATES` lần lượt là 0 vắng mặt, 1 tiêu cực, 2 trung tính, 3 tích cực. Mỗi khía cạnh chỉ có một trạng thái. Nhãn lặp gây lỗi để tránh ghi đè.
- OTHERS được giữ ở `others`. Mẫu chỉ có OTHERS có 10 số 0. Dự đoán thừa khía cạnh trên mẫu này vẫn bị tính sai.
- Khi lưu checkpoint, lưu kèm thứ tự `ASPECTS`, `STATES` và cấu hình tiền xử lý. Đảm bảo các cột xác suất khớp thứ tự này, kể cả khi bộ phân loại thiếu một lớp. Dùng xác suất sau softmax hoặc `predict_proba`, không truyền logits.

## Giai đoạn 3 · Huấn luyện TF-IDF + Logistic Regression trên CPU

Chạy từ thư mục gốc với môi trường đã cài dự án. Hai lượt dùng cùng tham số và chỉ khác tùy chọn tách từ.

```powershell
python scripts/train_absa.py --config configs/absa/tfidf_lr.yaml
python scripts/train_absa.py --config configs/absa/tfidf_lr_segment.yaml
```

Script gộp YAML với `configs/absa/base.yaml`, chỉ nạp train và dev. TF-IDF học từ train và dùng chung cho 10 bộ phân loại. Bộ vector hóa chuyển chữ thường, dùng unigram và bigram, giữ đặc trưng xuất hiện trong ít nhất hai bình luận train. Nếu một khía cạnh chỉ có một lớp trong train, mô hình luôn trả lớp đó cho khía cạnh này.

Mỗi lần chạy tạo thư mục riêng dưới `experiments/absa/` và in đường dẫn khi hoàn tất. Có thể chọn thư mục cha bằng `--output`. Thư mục chứa `checkpoint/pipeline.joblib`, `config.yaml`, `dev_predictions.csv` và `metrics.json`. So sánh `dev.pair_micro.f1` giữa các lượt trước khi chọn checkpoint.

Sau khi chốt cấu hình, đặt biến PowerShell bên dưới thành đường dẫn thư mục đã chọn. Lệnh đầu chấm lại CSV dev bằng công cụ giai đoạn 2. Lệnh thứ hai nạp checkpoint và tạo `test_predictions.csv` cùng `test_metrics.json` trong thư mục đó, không huấn luyện lại.

```powershell
$run = "experiments/absa/<thu_muc_da_chon>"
python scripts/evaluate_absa.py --config "$run/config.yaml" score --predictions "$run/dev_predictions.csv"
python scripts/train_absa.py --test-run "$run"
```

## Chuyển dự đoán từ GPU sang CPU

Sau khi có mô hình, dùng đầu ra xác suất kích thước `[N, 10, 4]`. Mỗi nhóm 4 số hữu hạn nằm trong [0, 1] và có tổng bằng 1 với sai số tối đa 0,00001. Dùng `dev.texts` đã xử lý trực tiếp để tránh tách từ hai lần.

```python
from pathlib import Path
from sentiment.absa.predict import write_predictions, predict_texts

scores = model.predict_proba(dev.texts)
write_predictions(Path("dev_predictions.csv"), dev.ids, scores)
results = predict_texts(model, ["Pin tốt nhưng chụp ảnh mờ."], use_segment=config["use_segment"])
```

Mỗi dòng CSV gồm `id,aspect,p_absent,p_negative,p_neutral,p_positive`. Xuất đủ 10 dòng cho mỗi ID, kể cả khi mọi khía cạnh đều vắng mặt. Lệnh chấm ghép theo ID và tên khía cạnh, từ chối dòng trùng, thiếu hoặc thừa. Dùng tên file mới cho mỗi lần chạy.

```powershell
python scripts/evaluate_absa.py --output dev_metrics.json score --split dev --predictions dev_predictions.csv
```

Nếu bỏ `--output`, kết quả được in ra màn hình. Khi chấm tập test, truyền `--split test` và file dự đoán tương ứng. Chuyển kèm cấu hình thật của lượt chạy bằng `--config` trước `score`. CSV không lưu cấu hình huấn luyện.

## Cách tính điểm

Chọn trạng thái xác suất lớn nhất cho mỗi khía cạnh. Khi hòa, ưu tiên trạng thái đứng trước trong `STATES`. Kết quả hiển thị bỏ qua `absent`. Trường `confidence` là xác suất của cặp được chọn, không chuẩn hóa lại sau khi bỏ `absent`.

| Chỉ số | Đơn vị được tính đúng |
|---|---|
| `aspect_micro` | Cùng ID và khía cạnh |
| `pair_micro` | Cùng ID, khía cạnh và cảm xúc |
| `pair_macro_f1_by_aspect` | Trung bình F1 của cặp trên 10 khía cạnh, trọng số bằng nhau |
| `exact_match` | Tỷ lệ bình luận đúng toàn bộ 10 trạng thái |
| `per_aspect`, `per_sentiment` | Chi tiết theo khía cạnh và theo cảm xúc |

Dùng **pair_micro.f1** làm chỉ số chính. Các chỉ số nằm trong khoảng 0–1. F1 bằng 2TP / (2TP + FP + FN). Precision, recall hoặc F1 có mẫu số 0 được quy ước bằng 0. Vắng mặt đúng không làm tăng TP. Nếu camera được nhắc đến với cảm xúc tiêu cực nhưng mô hình đoán tích cực, phần nhận diện khía cạnh ghi một TP, phần cặp ghi một FP và một FN.

## Huấn luyện BiLSTM và PhoBERT

Cài các nhóm phụ thuộc neural, segment, dev trong pyproject.toml. Chạy từ thư mục gốc. Mỗi lệnh tạo một thư mục độc lập trong `experiments/absa`. Cả hai chế độ của một họ dùng chung siêu tham số và nguồn khởi tạo, chỉ thay đổi tách từ.

```powershell
$env:PYTHONPATH = "src"
.venv\Scripts\python.exe -B scripts/evaluate_absa.py check
.venv\Scripts\python.exe -B scripts/train_absa.py --config configs/absa/bilstm.yaml
.venv\Scripts\python.exe -B scripts/train_absa.py --config configs/absa/bilstm_segment.yaml
.venv\Scripts\python.exe -B scripts/train_absa.py --config configs/absa/phobert.yaml
.venv\Scripts\python.exe -B scripts/train_absa.py --config configs/absa/phobert_no_segment.yaml
```

Trên máy đã cài riêng PyTorch CUDA ở `.venv/absa_gpu`, đặt `$env:PYTHONPATH = ".venv/absa_gpu;src"` trước lệnh huấn luyện hoặc chấm mô hình học sâu. Có thể kiểm tra bằng `.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"`. Dùng lại `$env:PYTHONPATH = "src"` khi chạy pytest và TF-IDF để tránh lỗi nhận diện đường dẫn DLL có dấu của threadpoolctl trên Windows.

- BiLSTM tạo từ vựng từ train đã lọc, khởi tạo embedding 300 chiều bằng `data/embeddings/cc.vi.300.vec`, cập nhật cả embedding và hai lớp LSTM hai chiều. Mỗi chiều có 256 đơn vị. Độ phủ fastText nằm trong metrics.json.
- Cả hai cấu hình PhoBERT mặc định dùng encoder của checkpoint UIT-VSFC cục bộ đã tinh chỉnh trên phản hồi sinh viên. Mô hình bỏ toàn bộ đầu phân loại cũ. Đổi `pretrained` trong cả hai YAML sang thư mục nguồn tương ứng trên máy khác. Có thể dùng `vinai/phobert-base` khi có quyền tải và ghi rõ thay đổi nguồn trong so sánh. Encoder được tinh chỉnh toàn bộ với tốc độ học 2e-5, đầu mới dùng 1e-3. Khi dự đoán lại, chỉ cần thư mục checkpoint ABSA đã lưu cùng cấu hình.
- Đầu attention tính mười điểm cho mỗi token, loại vị trí đệm trước softmax theo chiều chuỗi. Mười tổng có trọng số đi qua mười phép chiếu riêng thành bốn logits mỗi khía cạnh. Cross-entropy trung bình trên mọi vị trí [B,10], gồm cả absent. Khi suy luận, softmax chỉ áp dụng trên trục bốn trạng thái.
- Chọn epoch có Pair Micro-F1 cao nhất trên dev, giữ epoch sớm hơn khi hòa. Dừng sớm sau số epoch không tăng điểm quy định bởi patience. Không dùng tăng cường dữ liệu hay từ điển chuẩn hóa của miền giáo dục.

## So sánh và chấm test

Cung cấp các thư mục chạy thuộc cùng đợt so sánh. Ví dụ sau giả sử experiments/absa chỉ chứa sáu lượt hiện tại. Dấu * đánh dấu bản tốt nhất theo Pair Micro-F1 dev của từng họ. Chỉ chấm test một lần cho mỗi bản được chọn.

```powershell
$runs = Get-ChildItem experiments/absa -Directory | Select-Object -ExpandProperty FullName
.venv\Scripts\python.exe -B scripts/compare_absa.py $runs
# Thay giá trị dưới đây bằng thư mục có dấu * và lặp lại cho từng họ.
$run = "experiments/absa/<thu_muc_da_chon>"
.venv\Scripts\python.exe -B scripts/train_absa.py --test-run $run
# Sau khi ba bản được chọn đã có test_metrics.json
.venv\Scripts\python.exe -B scripts/compare_absa.py $runs --include-test --output reports/absa/smartphone/comparison_new.csv
```

Công cụ so sánh kiểm tra manifest, danh sách ID loại, thứ tự nhãn, SHA-256 của CSV và tính lại điểm theo ID. Cột selected được quyết định trên dev trước khi đọc test. Kết quả nằm trong khoảng 0–1. Tệp xuất phải có tên mới.
