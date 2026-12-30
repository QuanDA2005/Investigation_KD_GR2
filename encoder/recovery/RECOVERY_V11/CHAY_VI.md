# Chạy V11 trên PC đã chạy V8 và V10B

Giải nén GR2_V11_PC.zip vào .\encoder\recovery. RECOVERY_V11 phải nằm cùng cấp với COMPAT_V8, runs và run_study.py. Không thay file cũ. Dùng .venv_gpu có sẵn ở GR2_Encoder_Recovery. Không cài thêm thư viện, không tải lại model.

Cần checkpoint V8 6_ce, 6_kd, 8_kd cho từng seed, dự đoán tham chiếu 12_ce_s12042 bước 0, plan.json, teacher_fit.npz của V2, warmup_full/model, fit + selector_val và data/mnli_train_0.parquet như V10B. Không cần chạy lại V10B. Dự trù trống 16 GiB cho cả ba seed. Nếu thiếu bất cứ tệp nào, giữ nguyên cấu trúc và gửi thông báo lỗi.

## 1. Check

~~~powershell
Set-Location ".\encoder\recovery"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\RECOVERY_V11\CHAY_V11.ps1 -Stage Check
~~~

Chờ CHECK PASSED. Kiểm gradient trên tensor giả, dữ liệu, CUDA, replay 32 mẫu mỗi nguồn seed đầu và một bước cập nhật tạm trong RAM trên 64 dòng fit với mask giả. Không lưu model thử, không sửa V8. Những seed khác kiểm replay khi tạo cache.

## 2. All hoặc Pilot

Sau Check thành công, nếu muốn chạy trọn gói thì dùng thẳng All.

~~~powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\RECOVERY_V11\CHAY_V11.ps1 -Stage All
~~~

Nếu chỉ muốn thử seed đầu với đủ mười nhánh, dùng Pilot thay cho All. Sau đó chạy All sẽ dùng lại seed đã hoàn thành nếu không đổi code.

~~~powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\RECOVERY_V11\CHAY_V11.ps1 -Stage Pilot
~~~

Không chạy song song. Cache in tiến độ mỗi 4.000 câu. Training bắt đầu tại 1001, in bước đầu và mỗi 25 bước, hiện thời gian còn lại cho riêng nhánh đang chạy. Lưu tiếp tục mỗi 250 bước trong runs/active.pt. Khi gián đoạn chạy lại cùng lệnh với cùng phiên bản. Thời gian mất từ mốc gần nhất có thể phải chạy lại. Chỉ giữ một optimizer đang chạy, mỗi nhánh đã xong còn student.pt, lịch sử và kết quả. Không xóa thư mục runs. Không đổi code giữa Pilot và All.

Theo V8, 1.000 bước khoảng 7 phút trên máy cũ, riêng 30.000 bước khoảng 3,5 giờ. Cộng cache, lưu, đọc, đánh giá và xử lý phụ, nên dự trù 1,5–2 giờ cho Pilot và 4–6 giờ cho All. Chưa đo V11 trên RTX 3060. Dùng nvidia-smi -l 3 ở cửa sổ khác nếu muốn xem hoạt động GPU.

## 3. Gửi lại

Gửi file ở dòng SEND cuối, RECOVERY_V11\V11_SEND_3seeds_*.zip. Nếu mới xong một seed, gửi V11_SEND_1seeds_*.zip. ZIP chứa điểm theo ID băm, log số, hợp đồng và mã, không có văn bản MNLI, checkpoint hay vector thô. File .contrasts.json được tạo cạnh ZIP, có thể tính lại từ ZIP. Nếu bị dừng, gửi thông báo lỗi cuối và ZIP gần nhất. Không cần gửi ZIP của các seed trước khi đã có 3seeds.

## 4. Kiểm tra và xem lại tùy chọn

~~~powershell
& ..\.venv_gpu\Scripts\python.exe -B .\RECOVERY_V11\test_v11.py -v
$zip = Get-ChildItem -LiteralPath .\RECOVERY_V11 -Filter 'V11_SEND_3seeds_*.zip' | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if ($zip) { & ..\.venv_gpu\Scripts\python.exe -B .\RECOVERY_V11\analyze.py $zip.FullName }
~~~

Protocol chi tiết trong PROTOCOL_VI.md. Không dùng V11 để mở official test.
