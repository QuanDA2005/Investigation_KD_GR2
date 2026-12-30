# GR2 · Kiểm tra V10 trên PC chứa checkpoint V8

Giải nén GR2_V10_PC.zip vào thư mục recovery. ZIP có sẵn thư mục LABELED_V10. Sau giải nén, LABELED_V10 và COMPAT_V8 cùng cấp, bên cạnh run_study.py. Không thay file cũ. Nếu đã có LABELED_V10 hãy giữ bản cũ riêng. Không giải nén vào runs_v8.

Mở Windows PowerShell trên PC đã chạy V8. Dùng môi trường .venv_gpu có sẵn. Không cần cài thêm, không tải model, không cần kích hoạt môi trường.

~~~powershell
Set-Location -LiteralPath '.\encoder\recovery'
$py = '..\.venv_gpu\Scripts\python.exe'
& $py -B .\LABELED_V10\tests.py
if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
& $py -B .\LABELED_V10\pc.py check
if ($LASTEXITCODE -ne 0) { throw 'Check failed' }
& $py -B .\LABELED_V10\pc.py all
~~~

Nếu vị trí trên PC khác, chỉ thay đường dẫn Set-Location. Check kiểm dữ liệu, mã V2, model gốc và sự hiện diện của các lượt V8. All kiểm tiếp contract, trọng số và so lại logits 32 mẫu đầu của từng model với ngưỡng sai lệch 0,01. Nếu dừng, giữ nguyên thông báo, không đổi hash và không bỏ bước kiểm. Chỉ dùng checkpoint của chính dự án. Nếu thiếu resume.pt thì các ZIP dự đoán không thay thế được.

All đọc F, 12_ce, 8_kd và 6_kd ở ba seed 12042, 14042, 16042. Mỗi model chạy suy luận 32 cặp kiểm tra, 384 cặp mới, 768 cặp fit. Mạng đóng băng. CPU học các phép đọc tuyến tính và đối chứng. Không chạy train RoBERTa hoặc official test. Có thể bỏ qua pilot. Nếu muốn thử một seed, thay all bằng pilot, lần all sau đó sẽ chạy lại cả seed này.

**Chỉ gửi lại một tệp** LABELED_V10\V10_SEND_all_*.zip tại dòng SEND cuối. Nó chứa meta.json, scores theo câu trong predictions.csv, metrics.csv, native_groups.csv, native_summary.csv, paired.csv, shuffles.csv, lưới và mã. Không đóng gói model hay câu MNLI. Mỗi lần ghi tên mới.

Trước khi xem kết quả, ưu tiên so native và fit_* trên 96 nhóm và từng họ. lofo_* dùng nhãn tổng hợp của năm họ khác nên chỉ làm thăm dò. perm_* là một phép tráo theo lưới. shuffles.csv tổng hợp 100 lần tráo. paired.csv ghi win8 và win6 là số lưới chỉ một mô hình đúng cả bốn ô. ref_both là số lưới F và 12 CE đều đúng theo cách đọc trong dòng đó. Không lấy các tập ref_both khác nhau làm mẫu số chung giữa nhiều cách đọc. Khi phân tích chênh thay đổi đầu đọc, giữ nguyên nhóm theo native của F và 12 CE hoặc dùng toàn bộ lưới.

Chưa chạy phần GPU của gói ở máy phân tích. Không có ước lượng tốc độ được đo cho V10 trên RTX 3060. Nếu chạy thành công, meta.json có thời gian thực tế.
