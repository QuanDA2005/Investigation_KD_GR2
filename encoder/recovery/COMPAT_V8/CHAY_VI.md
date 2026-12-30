# Chạy GR2 V8 trên PC

## Việc cần làm

Chỉ giải nén GR2_COMPAT_V8_PC.zip một lần vào thư mục recovery trên PC. Thấy COMPAT_V8\pc.py cùng với COMPAT_V8\v2_lock.json, còn run_study.py và runs ở ngoài COMPAT_V8 là đúng. Giữ môi trường .venv_gpu cũ ở cấp GR2_Encoder_Recovery. Không sửa mã cũ, không tải model, không cài thư viện, không chạy lại Controls. Không chép gói bằng chứng lên PC.

Cần checkpoint studies\clean_selection_ce_v1\warmup_full\model, fit và selector_val trong data của study đó, cùng runs\recovery_v2 chứa INPUTS.json, reference, suffix_full_ce_s42\contract.json, teacher_fit.npz và teacher_cache.json. Nếu xóa cache thì dừng khi check báo thiếu. Không dùng cache không rõ nguồn. Chỉ dùng mã và checkpoint từ project tin cậy.

~~~powershell
Set-Location ".\encoder\recovery"
& ..\.venv_gpu\Scripts\python.exe -B .\COMPAT_V8\pc.py check
~~~

Khi hiện CHECK OK, nếu cần biết có nên nén thêm, chạy một seed trước.

~~~powershell
& ..\.venv_gpu\Scripts\python.exe -B .\COMPAT_V8\pc.py pilot
~~~

Gửi lại COMPAT_V8\COMPAT_SEND_1seeds_*.zip. Nếu mục tiêu là kết quả ba seed, chạy tiếp lệnh dưới, giữ nguyên các tệp. Có thể chạy all thẳng sau check. Không chạy hai lệnh train cùng lúc.

~~~powershell
& ..\.venv_gpu\Scripts\python.exe -B .\COMPAT_V8\pc.py all
~~~

Gửi bản COMPAT_SEND_3seeds_*.zip khi đã xong. Nếu gián đoạn, lặp lệnh cũ. Có trạng thái tiếp tục trong runs_v8, ghi mỗi 50 bước. ZIP gửi đi chỉ gồm mã, kế hoạch, log, số đo, dự đoán và tổng hợp. Không gửi resume.pt. Nếu có lỗi hãy gửi nguyên traceback. Không sửa script giữa các lượt.

## Phạm vi

Mỗi seed chạy tuần tự 12 CE, 8 CE/KD/Gated, 6 CE/KD/Gated. Mỗi model bắt đầu từ cùng F đã warmup. Giữ các lớp đầu, cập nhật tất cả tham số bằng AdamW 1.000 bước, đo 0/100/1.000 bước. Teacher logits [40000,3] cố định, không đổi minibatch theo nhánh. Seed 12042, 14042, 16042 để tránh trùng khoảng seed + step giữa ba lượt. Chỉ kiểm tra trên selector cũ. Không dùng reserve, không chạy official test. all hoàn thành 21 lượt tính cả pilot, bỏ qua lượt đã đủ trong cùng kế hoạch.

Nên dư 13 GiB cho pilot, 32 GiB cho all. Ước lượng RTX 3060 12 GB khoảng 55–80 phút cho pilot, 2 giờ 45 đến 4 giờ cho all tính từ đầu. Dựa trên thời gian train lưu từ V2 khoảng 612–632 giây cho 12 CE và 445–452 giây cho 8 CE, ngoại suy 6 lớp và cộng nạp, ghi và inference. Không phải giờ đo V8. Peak CUDA gồm optimizer. p50 chỉ là 10 đo batch 1 kèm tokenizer sau 5 warmup, chưa đủ cho cam kết tốc độ. Không dùng để kết luận tiết kiệm thời gian huấn luyện.

## Trạng thái

Đã kiểm tra CPU với RoBERTa nhỏ khởi tạo ngẫu nhiên, dữ liệu và tokenizer giả, bảy nhánh × hai bước có backward, kiểm tra kích thước, lặp lượt hoàn tất và xuất ZIP. Đã so hash bốn tệp trainer với log gốc. Chưa chạy check trên PC của bạn, chưa chạy CUDA V8, chưa biết đã còn cache hay không. Mục đích là đo tác động của độ nén, chưa triển khai loss mới. Kiểm tra quan trọng nằm ở summary.json, interaction_pp. Luôn xem cả mức tuyệt đối của từng model.
