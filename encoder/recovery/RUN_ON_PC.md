# GR2 v2 · Chạy trên PC

## Đặt folder

Giải nén CODE_PC.zip vào folder GR2_Encoder_Recovery đã chạy trên PC. Kết quả là một thư mục con recovery nằm cạnh experiment.py và .venv_gpu. Giữ nguyên cấu trúc con baseline/. Code mới dùng snapshot loader bên trong package và dùng lại môi trường .venv_gpu của project.

Đường dẫn PC đã được bạn cung cấp là .\encoder. Bên trong cần còn studies\clean_selection_ce_v1\data, warmup_full\model, warmup_full\run.json và result.json. Checkpoint phải là RoBERTa-base12lớp, raw pretrained rồi task-fit3.000updates như lượt cũ. Folder Work hiện thiếu những GPU artifacts này nên chỉ kiểm CPU tại Work.

## Lệnh đầu tiên

Mở PowerShell trong thư mục con recovery.

    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\CHAY_V2.ps1 -Stage Check

Nếu folder mới nằm nơi khác, chỉ rõ project.

    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\CHAY_V2.ps1 -Stage Check -Project ".\encoder"

Check xác minh file, split isolation, nguồn warmup và CUDA. Nó không train và không cài thư viện. Nếu thiếu file, gửi đúng tên file bị thiếu.

## Chạy theo thứ tự

    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\CHAY_V2.ps1 -Stage Controls
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\CHAY_V2.ps1 -Stage Analyze

Controls chạy full12 CE continuation và suffix/even full recovery, mỗi model3seeds, lưu mốc0/100/1.000. Chạy liền từ100đến1.000 trong cùng training trajectory. Đây là9trainingruns, tất cả lấy mẫu từ toàn fit pool với effectivebatch32. Full12control là phần thiếu quan trọng để diễn giải83,18%.

    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\CHAY_V2.ps1 -Stage Head
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\CHAY_V2.ps1 -Stage Analyze

Head chạy suffix/even với encoder frozen và classifier train, thêm6runs. Dùng paired metrics so phần encoder thực sự cần sửa. Giá trị nghiên cứu của stage này là phân biệt cơ chế, chưa có loss mới.

    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\CHAY_V2.ps1 -Stage Search
    .\..\.venv_gpu\Scripts\python.exe .\analyze_study.py --study .\runs\recovery_v2 --require-complete-search

Search có8masks×3seeds, dùng lại6CEruns suffix/even đã hoàn thành nếu contract khớp. Analyzer với require-complete-search đòi đủ8masks,3seeds và3mốc. Nó ghi lựa chọn accuracy/retention theo seed và aggregate3seeds. Mọi kết quả vẫn trên selector_val.

    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\CHAY_V2.ps1 -Stage Losses
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\CHAY_V2.ps1 -Stage Analyze

Losses tạo teacher-fit cache từ full12 rồi kiểm CE/groupCE/KD/gatedKD/retain trên suffix/even,3seeds. SáuCEruns dùng lại được nên stage thêm24runs khi Controls đã xong. Ưu tiên đọc Controls/Head trước khi mở panel này. Nó dùng teacher125M đã có, không tải teacher355M mới.

## Kết quả cần gửi

runs\recovery_v2\ANALYSIS.json là bảng paired theo nhóm và selection. Các step_*\predictions.jsonl chứa điểm từng cặp. contract.json ghi nguồn/settings, complete.json có training cost, STAGE_*.json có tổngwalltime. Gửi ZIP những file JSON/JSONL này cùng log khi cần kiểm toán. Có thể để weights/resume.pt lớn lại trên PC.

Mỗi run lưu rolling resume.pt chứa model/optimizer/scaler. Lặp lại cùng stage sẽ tiếp tục hoặc bỏ qua run đã complete đúng contract. Chỉ chạy một stage mỗi lần. Study lock được OS giải phóng khi process thoát. Contract thay đổi sẽ báo lỗi, dùng --study mới khi đổi code hoặc protocol.

Muốn giữ riêng checkpoint deployment, dùng run_study.py với --save-final ngay từ đầu một study. Default giữ weights trong resume.pt để tiếp tục nghiên cứu. Tăng/đổi export flags sau complete sẽ bị contract từ chối thay vì âm thầm bỏ yêu cầu.

## Kiểm code

    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\CHAY_V2.ps1 -Stage Tests

Các tests dùng tiny random RoBERTa trên CPU và synthetic examples. Scores trong tests không mang ý nghĩa task accuracy. Thí nghiệm khoa học dùng checkpoint125M/96M thật.

## Tài nguyên và isolation

Ước tính theo run cũ, một lượt8layer1.000bước có thể khoảng6–7phút train riêng trênRTX3060. Full12vàevaluation/cache/save có thể chậm hơn. TổngControls có thể hơn1giờ, Search và Losses vài giờ. Đây là ước tính để sắp lịch, actualtime ởSTAGE_*.json. Nhiều optimizer checkpoints có thể chiếm hàng chụcGB, giữ khoảng trống trước khi chạy panel lớn.

V2 không tải hay đánh giá official test. Code chỉ đọc fit và selector_val của source study. Chưa có lệnh mở final holdout/HANS. Khi thiết kế đã khóa, cần triển khai final-evaluation path độc lập với kiểm tra premise overlap.
