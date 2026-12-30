# V6 · Chọn một cặp lớp để đổi sau khi cắt đuôi RoBERTa

Giải nén để SWAP_V6 nằm cạnh REP_V3, baseline, runs và run_study.py trên PC. Không thay đổi gì trong RECOVERY_V5. Nếu V5 đang chạy, chờ xong. Project cũ cần các contract của V2, checkpoint warmup_full, tập fit và selector. Không tải gì. Chỉ dùng checkpoint của chính bạn.

```powershell
Set-Location ".\encoder\recovery"
& ..\.venv_gpu\Scripts\python.exe -B .\SWAP_V6\pc.py check
```

Nếu CHECK OK, chạy một trong hai lựa chọn sau.

```powershell
& ..\.venv_gpu\Scripts\python.exe -B .\SWAP_V6\pc.py screen
```

screen chỉ đo trên fit. Chương trình dùng 1.024 câu để học đầu đọc ridge và 1.024 câu khác để chọn cấu trúc. Tách theo tiền đề. Khi in SEND, gửi SWAP_V6\SWAP_SEND_*.zip. Dừng ở đây nếu gấp. Không báo điểm probe là điểm sau train.

```powershell
& ..\.venv_gpu\Scripts\python.exe -B .\SWAP_V6\pc.py all
```

all bao gồm screen, tự động dùng lại nếu đã có. Tối đa 5 cấu trúc khác nhau × 2 seed × 1.000 bước. Nên trống 15 GiB khi chạy all. Nếu cả bốn cách đều chọn Suffix, code dừng vì không có cấu trúc mới. Nếu gấp, thay all bằng first để lấy seed 6042 trước. Chạy lại all để tiếp tục. Mỗi seed có một file SEND. Khi chạy lại có thể có ZIP trùng nội dung. Đọc accuracy.json để biết số seed hoàn tất. Không cần gửi resume.pt. Nếu muốn đóng gói giữa chừng, dùng export sau khi dừng hẳn chương trình.

## Đầu ra

- pc6/shortlist.json ghi top 3 trước khi thử từng cặp thật. pc6/decision.json khóa quyết định sau khi đo trực tiếp ba cặp của từng quy tắc và so với giữ nguyên Suffix.
- pc6/audit.json đo cả 32 cặp để kiểm tra chất lượng shortlist. common_endpoint dùng cùng một loss sau khi học đầu đọc mới, càng thấp càng tốt. Giá trị regret là chênh lệch loss, không phải accuracy. Gap bằng 0 chỉ nói danh sách có cặp tốt nhất theo probe trong 32 cặp. Không thể kết luận về accuracy sau học lại từ đó.
- pc6/accuracy.json có accuracy theo seed trên selector_val cũ sau 1.000 bước CE nếu có chạy. So repaired_matched với repaired_independent để kiểm tra tác dụng tương tác cùng cách sửa. So với old_matched để xem học lại đầu đọc có ích. So với fixed để biết có đáng đổi lớp. Các quyết định chọn cùng cấu trúc dùng chung đúng một lượt train cho mỗi seed.
- old dùng softmax của head cũ. repaired dùng điểm ridge ba chiều, không nhất thiết là xác suất. Mọi nhánh chọn bằng sai số bình phương so với one-hot, rồi bỏ ridge và train cùng mô hình 8 lớp với head gốc. Đối chứng đổi đầu đọc có cả khác biệt về thang điểm. Không dùng KD. Không dùng reserve của V5 hay official test.
- Ở chế độ kiểm toán, huấn luyện đầu đọc trên 45 cấu hình. Thuật toán đề xuất một mình cần 13 cấu hình cơ sở và tối đa 3 cặp thật. Chưa phải bằng chứng chạy nhanh hơn trên phần cứng.
- Chỉ chạy pc.py trên PC. swap.py là module được nhập bởi pc.py, lệnh cpu của module này dành riêng cho môi trường thử cục bộ khác. tests.log dùng mô hình đồ chơi.

