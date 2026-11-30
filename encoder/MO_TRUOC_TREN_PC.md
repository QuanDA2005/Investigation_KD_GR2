# GR2 · Chạy trên PC Windows

## Chạy lượt đầu tiên

Giải nén `GR2_PC_CHAY_NGAY_PS51_2026-11-30.zip` vào `.` trên PC có GPU. ZIP tự tạo thư mục `GR2_Encoder_Recovery` bên trong, chứa `CHAY_THU.ps1` và `experiment.py`. Nếu đã giải nén gói cũ, thay riêng `setup_gpu.ps1` trong thư mục đang dùng bằng file cùng tên ở gói mới. Bản sửa tương thích với Windows PowerShell 5.1. Lượt RoBERTa tạo `.venv_gpu` khi cần.

Mở PowerShell và chạy:

```powershell
Set-Location -LiteralPath "."
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\GR2_Encoder_Recovery\CHAY_THU.ps1"
```

Lần đầu sẽ cài thư viện, tải dữ liệu/model, kiểm tra CUDA rồi chạy pilot. Pilot fine-tune RoBERTa-base/large trên NLI, cắt bản base từ 12 xuống 8 layer và thử phục hồi bằng nhãn thật. Lượt KD dùng soft targets nằm ở bước sau. Nếu đã cài gói RoBERTa trước đây, dùng thư mục đang chứa `CHAY_THU.ps1`. Nếu đã chạy và dừng giữa chừng, chạy lại đúng lệnh ở thư mục đó để tiếp tục từ checkpoint có sẵn. Nếu còn đang chạy, chờ lượt hiện tại hoặc xem log.

## Gửi lại kết quả

Khi xong, gửi `RESULTS.md` và `SUMMARY.json` trong `.\encoder\studies\clean_selection_ce_v1`. Nếu study dừng trước khi tạo hai file này, gửi `launcher.log` trong thư mục study. Nếu study chưa được tạo, gửi lỗi PowerShell. Nếu muốn kiểm tra sớm sau warm-up, có thể gửi `WARMUP_SANITY.json` ngay khi file xuất hiện. Giá trị teacher/full trong file đó đo trên cùng tập selector validation.

## Sau khi có kết quả lượt đầu

`teacher_audit.py` đối chiếu teacher và student theo từng mẫu. `kd_followup.py` so CE với CE có thêm KD trên đúng tập huấn luyện. `depth_int8.py` đo nén trọng số và cắt layer trên CPU. Lệnh cụ thể có trong `HUONG_THUC_NGHIEM_TIEP_2026-11-30.md`. Nếu đã giải nén gói chạy cũ vào một thư mục khác, có thể chép riêng ba file Python và tài liệu hướng dẫn này cạnh `CHAY_THU.ps1` đang dùng để lấy phần bổ sung.
