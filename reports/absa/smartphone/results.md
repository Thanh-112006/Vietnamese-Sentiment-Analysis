# Kết quả ABSA trên UIT-ViSFD

Mỗi bình luận có 10 khía cạnh. Một dự đoán cặp chỉ được tính đúng khi cả tên khía cạnh và cảm xúc đều đúng. Nhóm dùng 7.778 bình luận train sau khi bỏ 8 ID trùng với dev hoặc test, 1.112 bình luận dev và 2.224 bình luận test. Cả ba mô hình dùng seed 42, cùng thứ tự nhãn và cùng bộ chấm. Không tăng cường dữ liệu. Xem [hướng dẫn huấn luyện](../pipeline.md) và [điểm chi tiết](comparison.csv).

[Mở bảng Excel gồm 6 trang tính](Bao_cao_ABSA_UIT_ViSFD.xlsx)

## 01   Kết quả trên tập kiểm thử

UIT-ViSFD  •  2.224 bình luận  •  6.722 cặp khía cạnh và cảm xúc. Ô xanh là điểm cao nhất theo cột.

| Mô hình | Tách từ | Aspect Micro-F1 | Pair Micro-F1 | Pair Precision | Pair Recall | Pair Macro-F1 | Exact Match |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF + LR | Tắt | 83,12% | 73,17% | 79,59% | 67,70% | 66,72% | 30,49% |
| BiLSTM + fastText | Bật | 86,05% | 75,53% | 77,82% | 73,37% | 68,56% | 33,18% |
| PhoBERT | Bật | **91,62%** | **84,42%** | **83,74%** | **85,11%** | **81,48%** | **49,73%** |

Pair Micro-F1 yêu cầu đúng cả khía cạnh và cảm xúc. Pair Macro-F1 tính trung bình đều trên 10 khía cạnh. Exact Match yêu cầu đúng toàn bộ 10 trạng thái trong một bình luận.

PhoBERT đạt Pair Micro-F1 cao nhất, hơn BiLSTM 8,89 điểm. Tuy vậy, chỉ 49,73% bình luận có cả 10 trạng thái đúng.

## 02   Ảnh hưởng của tách từ trên dev

Chọn cấu hình theo Pair Micro-F1 trên 1.112 bình luận dev trước khi đánh giá test.

| Mô hình | Không tách từ | Có tách từ | Chênh lệch (điểm %) | Chọn | Epoch tốt nhất |
|---|---:|---:|---:|---:|---:|
| TF-IDF + LR | 74,53% | 71,48% | -3.04 | Tắt | — |
| BiLSTM + fastText | 75,27% | 75,98% | 0.71 | Bật | 6 |
| PhoBERT | 83,49% | 83,73% | 0.24 | Bật | 5 |

Chênh lệch = bật trừ tắt, tính trước khi làm tròn. Mỗi cấu hình chạy một lần với seed 42.

TF-IDF dùng 10 bộ phân loại hồi quy logistic. BiLSTM và PhoBERT dùng attention riêng cho từng khía cạnh. Cả hai bản PhoBERT cùng khởi tạo từ encoder của checkpoint đã tinh chỉnh trên UIT-VSFC (phobert_20261209T133148_913053Z). Đầu ba lớp cũ bị loại bỏ. Điểm dưới đây phản ánh quá trình chuyển học này. Mỗi cấu hình chạy một seed nên chưa thể khẳng định mức tăng 0,24 điểm của PhoBERT khi tách từ ổn định qua nhiều lần huấn luyện.

## 03   Pair F1 theo khía cạnh

Số cặp là số nhãn thật trong tập test. Điểm của từng hàng tính trên cùng một nhóm nhãn.

| Khía cạnh | Số cặp | TF-IDF + LR | BiLSTM + fastText | PhoBERT |
|---|---:|---:|---:|---:|
| BATTERY | 1.014 | 78,07% | 79,78% | 87,49% |
| CAMERA | 588 | 71,90% | 81,65% | 89,00% |
| DESIGN | 398 | 64,06% | 72,24% | 82,22% |
| FEATURES | 711 | 70,42% | 72,49% | 81,79% |
| GENERAL | 1.381 | 77,69% | 80,44% | 87,34% |
| PERFORMANCE | 1.172 | 74,33% | 73,71% | 83,31% |
| PRICE | 569 | 68,69% | 67,87% | 79,45% |
| SCREEN | 269 | 62,02% | 65,19% | 80,66% |
| SER&ACC | 593 | 70,56% | 72,84% | 82,23% |
| STORAGE | 27 | 29,41% | 19,35% | 61,29% |

STORAGE chỉ có 27 cặp trên test. Cần thận trọng khi diễn giải điểm của khía cạnh này.

## 04   Pair F1 theo cảm xúc

Số cặp là số nhãn thật trong tập test. Điểm của từng hàng tính trên cùng một nhóm nhãn.

| Cảm xúc | Số cặp | TF-IDF + LR | BiLSTM + fastText | PhoBERT |
|---|---:|---:|---:|---:|
| Tiêu cực | 2.210 | 68,59% | 70,33% | 82,57% |
| Trung tính | 817 | 45,67% | 50,59% | 62,95% |
| Tích cực | 3.695 | 80,27% | 82,87% | 89,68% |

Trung tính có F1 thấp nhất ở cả ba mô hình. Trạng thái vắng mặt không được tính là trung tính.

## 05   Phân rã lỗi trên tập kiểm thử

Đếm số cặp. Một khía cạnh được phát hiện đúng nhưng sai cảm xúc tạo một cặp thừa và một cặp thiếu.

| Mô hình | Cặp đúng | Bỏ sót khía cạnh | Thừa khía cạnh | Đúng khía cạnh, sai cảm xúc | Tổng cặp thừa | Tổng cặp thiếu |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + LR | 4.551 | 1.552 | 548 | 619 | 1.167 | 2.171 |
| BiLSTM + fastText | 4.932 | 1.103 | 719 | 687 | 1.406 | 1.790 |
| PhoBERT | 5.721 | 513 | 623 | 488 | 1.111 | 1.001 |

Cặp đúng + bỏ sót khía cạnh + đúng khía cạnh nhưng sai cảm xúc = 6.722 cặp thật. Hai cột cuối đã bao gồm lỗi sai cảm xúc.

## Kiểm tra kết quả

Các thư mục nằm trong experiments/absa, tên đầy đủ ở cột run của comparison.csv. Mỗi thư mục chứa checkpoint, cấu hình, metrics.json và dự đoán dev. Chỉ những bản được chọn có thêm dự đoán và điểm test. scripts/compare_absa.py đã kiểm tra SHA-256 và tính lại điểm từ các CSV theo ID.

Trên Windows với PyTorch 2.11 CUDA 12.8, hai lượt BiLSTM ban đầu báo lỗi khi thoát sau khi lưu. Nạp lại cả hai checkpoint trên CPU cho cùng toàn bộ nhãn dev như trên GPU. BiLSTM được chấm test trên CPU. Mã sau đó tắt cuDNN riêng khi chạy lớp LSTM trên Windows CUDA để tránh lỗi thoát. Hai checkpoint đã lưu được giữ nguyên.
