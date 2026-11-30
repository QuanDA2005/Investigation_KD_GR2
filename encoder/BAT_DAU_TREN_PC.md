# Chạy thực nghiệm GR2 trên PC

Giải nén `GR2_ENCODER_GPU_PC_2026-11-30.zip` vào thư mục GR2 cũ. ZIP tạo thư mục con `GR2_Encoder_Recovery`. Đường dẫn có thể khác giữa hai máy. Mở PowerShell trong thư mục con có `CHAY_THU.ps1` và chạy:

```powershell
.\CHAY_THU.ps1
```

Máy cần Python, GPU NVIDIA có CUDA và mạng cho lần cài/tải đầu. Script tạo môi trường Python riêng trong `.venv_gpu`, tải RoBERTa-base, RoBERTa-large và dữ liệu train MNLI, rồi chạy lượt `clean_selection_ce_v1`. Script lấy thư mục chứa chính nó làm gốc cho dữ liệu, model và kết quả.

Đây là bản chạy tiếp pilot cắt tầng RoBERTa của GR2. Nó giữ 8 tầng và so năm cách chọn dữ liệu hồi phục, mỗi cách 1.000 lượt cập nhật bằng nhãn. Teacher được dùng để lọc chung tập ứng viên. Số liệu pilot trước đó và lý do có các đối chứng nằm trong `REPORT_VI.md` và `NGHIEN_CUU_TIEP_2026-11-30.md`.

Tiến độ nằm trong `studies\clean_selection_ce_v1\launcher.log`. Khi chạy xong, mở `studies\clean_selection_ce_v1\RESULTS.md`. Nếu quá trình huấn luyện bị ngắt, chạy lại cùng lệnh trong cùng thư mục để tiếp tục từ checkpoint đã lưu.
