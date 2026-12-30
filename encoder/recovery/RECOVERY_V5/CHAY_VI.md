# GR2 Recovery V5 · hướng dẫn PC

Giải nén ZIP để RECOVERY_V5 nằm ngang hàng với REP_V3, runs, baseline và run_study.py. Không chép đè bất kỳ file cũ. Giữ lại .venv_gpu, data/mnli_train_0.parquet và studies/clean_selection_ce_v1 ở cấp GR2_Encoder_Recovery. Không cần tải gì. Chỉ dùng trên project và checkpoint do bạn tạo.

Mở PowerShell 5.1. Chạy lần lượt, chờ check thành công.

```powershell
Set-Location ".\encoder\recovery"
& ..\.venv_gpu\Scripts\python.exe -B .\RECOVERY_V5\study.py check
```

Khi thấy CHECK OK. Reserve=3000, kiểm tra dung lượng trống trên PC. Nên có 30 GiB cho all (22 trạng thái khoảng 1,16 GB mỗi bản và chỗ cho ghi tạm), 19 GiB cho first, 10 GiB cho screen. Để máy cắm điện, không ngủ và không chạy job GPU khác cùng lúc.

```powershell
& ..\.venv_gpu\Scripts\python.exe -B .\RECOVERY_V5\study.py all
```

Chạy một lần. Tự xuất RECOVERY_V5/RECOVERY_SEND_*.zip ở ba mốc. Gửi bản đầu khi thấy SEND để kiểm tra sớm, cứ để tiếp tục chạy và gửi bản mới nhất khi xong. Dòng complete evaluation seeds [] chỉ có số thăm dò. [2042] là một lượt xác nhận. [2042, 4042] là đủ. Không cần gửi các resume.pt.

- screen dừng sau 6 lượt mới seed 42, khoảng 55–80 phút. Tái sử dụng 2 lượt CE từ V2. Có thêm 8 phép dò tuyến tính. Chưa đánh giá tập mới.
- first gồm screen và thêm 8 lượt, ước tính tổng khoảng 2–2,8 giờ.
- all gồm first và thêm 8 lượt, tổng khoảng 3,2–4,5 giờ. Ước tính dùng log 445–501 giây/1.000 bước V2, cộng thời gian inference, nạp và ghi. Không phải số đã đo ở V5.
- Nếu gián đoạn, gõ lại lệnh all. Không chạy hai lệnh đồng thời. Code cũ lưu mỗi 50 bước. Không sửa file study.py giữa các lượt. Nếu thiếu thời gian, sau khi dừng dùng lệnh sau để đóng gói phần có sẵn.

```powershell
& ..\.venv_gpu\Scripts\python.exe -B .\RECOVERY_V5\study.py export
```

Nếu báo lỗi, giữ nguyên out và gửi nguyên đoạn traceback. Không cần chạy lại Controls, KD, REP hay BLOCK. Không chạy official test.

## Đọc kết quả

selector.csv in accuracy dạng 0–1, NLL thấp tốt hơn, p50_ms chỉ từ 10 ví dụ, không đủ so sánh tốc độ nghiêm túc. reserve.csv dùng đơn vị 0–1. comparison.csv dùng % và điểm phần trăm. Đọc progress.json trước vì bảng chỉ tổng hợp các seed đánh giá đã hoàn tất. ZIP gồm log, chỉ số, mã băm premise và bit đúng/sai, không gồm câu gốc hoặc weights.

Câu hỏi chính là xếp hạng 8 kiến trúc theo accuracy sau 100 bước có tốt hơn ngay khi cắt trong việc chọn model phục hồi 1.000 bước hay không. So thêm với Suffix mặc định, Even, ridge khi khóa encoder, NLL và kỳ vọng chọn đều. Xem cả chênh lệch với Suffix và khoảng bất định. Nếu chỉ thắng acc0 nhưng thua hoặc hòa Suffix, chưa chứng minh lợi ích triển khai. Chỉ chạy CE trong lượt này để cô lập lựa chọn cấu trúc. Không tự chọn lại quy tắc khi thấy kết quả tập mới.
