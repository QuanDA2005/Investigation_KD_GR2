# Thứ tự chạy trên RTX 3060 12 GB

## Việc cần làm ngay

Giữ nguyên V3. Đặt PowerShell ở recovery. Nếu chưa chạy thì kiểm tra trước.

```powershell
& ..\.venv_gpu\Scripts\python.exe .\REP_V3\run_rep.py check
```

Khi báo available 21, missing trống và không báo lỗi, chạy thẳng lệnh sau.

```powershell
& ..\.venv_gpu\Scripts\python.exe .\REP_V3\run_rep.py all
```

Pilot là seed 42 với hai lượt train head và bảy checkpoint cũ. All gồm cả pilot, tổng cộng sáu lượt head và 21 checkpoint cũ. Nếu pilot đã chạy, để nó xong rồi chạy all. Hai head hoàn tất được dùng lại. F và hai model vừa cắt được chạy lại. Nếu thiếu resume.pt, V3 có thể chỉ xuất một phần. Check chỉ kiểm tra file, đến lúc thực sự chạy mới kiểm tra nội dung và replay. Không chạy lại 21 lượt cũ nếu chưa xác định thiếu gì.

### Cách ước tính thời gian

Dựa trên complete.json và metrics.json ở GR2_KD_SEND_3seeds_1798316466264687000.zip. Với 18 lượt 8 block, phần training cũ 445–501 giây/1.000 update, trung vị theo mask khoảng 456–461 giây. Đánh giá FP32 2.000 mẫu 4,0–4,4 giây cho 8 block và 5,6–5,8 giây cho 12 block. Controls cũ mất 4.714 giây gồm các bước phụ.

V3 giữ 8.000 microbatch/lượt, max length cố định 192 khi train. Giả định head-only mất khoảng 3–5 phút mỗi lượt do còn forward qua encoder, tokenizer, lưu trạng thái nhưng không backward qua encoder. Tạm dành 8–20 giây mỗi model cho nạp, encode, lấy hidden states và so sánh, cộng overhead khởi động, kiểm hash và đánh giá. Pilot 10 lượt trích xuất, all 24 nếu đủ file. Ước tính làm tròn 9–17 phút cho pilot, 25–45 phút cho all từ đầu. Không phải benchmark V3. Ổ chậm, antivirus, RAM thiếu, GPU đang bận có thể làm vượt khoảng. Sau pilot có thể lấy gần 3 lần thời gian pilot làm mốc tổng all, còn khoảng 2 lần khi đã xong pilot. Không cần chạy pilot chỉ để tính thời gian.

Gửi REP_V3\REP_SEND_*.zip mới nhất. Nếu cần kiểm tra đủ, xem inventory.json, 36 dòng dữ liệu heads.csv, 392 dòng layers.csv, 23 dòng errors.csv, 18 dòng early.csv và 21 dòng vs_continued.csv.

## Phần bổ sung V4

Chỉ sau khi xong V3. Không thay file nào của V3. Giải nén GR2_BLOCK_V4.zip vào v2. Lệnh tùy chọn để phân tích ảnh hưởng từng block với checkpoint F có sẵn.

```powershell
& ..\.venv_gpu\Scripts\python.exe .\BLOCK_V4\interventions.py
```

Gửi BLOCK_V4\BLOCK_SEND_*.zip. Không cộng thời gian V4 vào ước tính trên. Đọc FRAMEWORK_VI.md để xem cách diễn giải. Đây là chẩn đoán ở selector_val, chưa train chính sách phục hồi mới.
