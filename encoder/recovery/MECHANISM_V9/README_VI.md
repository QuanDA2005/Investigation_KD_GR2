# GR2 V9 · Bước duy nhất đề nghị chạy trên PC

Đọc KET_QUA_VA_FRAMEWORK_V9.md trước, sau đó SURVEY_V9_VI.md và THIEU_PDF.md. Bản ZIP PC chỉ đưa thêm mã. Không copy đè V8, không tạo venv, không cài thư viện, không tải model, không train. Chỉ dùng checkpoint do chính bạn tạo. Không dùng checkpoint tải trên mạng thay thế.

## Trên PC có RTX 3060

Giải nén GR2_V9_PROBE_PC.zip vào recovery ngay cạnh COMPAT_V8. Kiểm tra có MECHANISM_V9\probe_v9.py, MECHANISM_V9\pair_core.py, run_study.py và COMPAT_V8\runs_v8\plan.json tính từ thư mục v2. Mở PowerShell trong v2. Dùng Python của .venv_gpu trước đây.

    & ..\.venv_gpu\Scripts\python.exe -B .\MECHANISM_V9\test_core.py
    & ..\.venv_gpu\Scripts\python.exe -B .\MECHANISM_V9\probe_v9.py check

Nếu CHECK OK, chạy một lượt này.

    & ..\.venv_gpu\Scripts\python.exe -B .\MECHANISM_V9\probe_v9.py all

Lệnh all đọc F và 12 CE, 8 KD, 6 KD của ba seed. Tải một model mỗi lần. Dùng điểm gốc V8 sau đối chiếu ID, hash và chạy lại 32 dòng đầu để kiểm sai lệch. Mỗi model tính thêm 1.986 cặp chéo và 32 cặp kiểm tra. Không cần pilot trước. Có thể dùng pilot thay cho all nếu chỉ còn seed 12042, khi đó bỏ qua check vì check đòi đủ ba seed. Pilot tự kiểm đầu vào. Không gộp output pilot và all. Chưa đo thời gian GPU. Khi hiện SEND, gửi lại một file V9_PROBE_all_*.zip trong MECHANISM_V9. File gồm điểm theo cặp, bảng nhóm, metadata và hai script, không chứa văn bản gốc hay trọng số.

Nếu thiếu resume.pt, dừng và ghi nhận đường dẫn bị thiếu. Không chạy lại V8 tự động. ZIP V8 gửi trước đây không chứa các checkpoint này. Nếu load lỗi giữ nguyên chế độ weights_only. Không tắt kiểm tra an toàn. Khi mất điện hoặc dừng, probe cần chạy lại từ đầu, kết quả V8 không bị sửa.

## Tái lập phân tích CPU trong thư mục GR2 trên máy lưu trữ

Trong thư mục gốc ., cần bộ MNLI train cũ, các tệp kết quả V8 và môi trường CPU có pyarrow. Dữ liệu văn bản chỉ được ghép trong bộ nhớ bằng SHA-256. Chạy trong bản sao nếu muốn giữ nguyên từng tệp CSV của V9. Các lệnh này tạo lại CSV của V9.

    $v = '.\recovery'
    $p = '.\encoder\.venv_cpu\Scripts\python.exe'
    & $p -B "$v\COMPAT_V8\RESULTS_1798561958532516900\verify.py"
    foreach ($s in 'selector','diagnostic','contrast','sensitivity','shortcut','support','test_core') {
        & $p -B "$v\MECHANISM_V9\$s.py"
        if ($LASTEXITCODE -ne 0) { throw "Stopped at $s" }
    }

- groups.csv, directions.csv và time.csv ghi nhóm, hướng nhầm và diễn biến. 0=C, 1=E, 2=N.
- contrasts.csv ghi chênh mức giảm H0 trừ H1 hoặc biến thể cùng bootstrap. adjust=1 chia tầng theo margin F. sensitivity.csv và sensitivity_strata.csv kiểm độ nhạy.
- offset.csv ghi hiệu chỉnh điểm C, extra_false_C đếm số dự đoán C sai tăng thêm, kể cả đổi từ nhãn sai khác sang C. auc.csv dùng đơn vị phần trăm.
- shortcut.csv ghi mô hình một phía và mức giảm theo nhóm. support.csv ghi số cặp có thể tạo trước khi chạy probe.
- pair_core.py có hàm loss phụ dạng PyTorch để xem công thức. 7 test CPU kiểm tra logic thuần Python. Không có PyTorch trong môi trường phân tích hiện tại, chưa test autograd, GPU hoặc chạy trên checkpoint V8. Chưa tích hợp loss vào training. Không dùng official test.
