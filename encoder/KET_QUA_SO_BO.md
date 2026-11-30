# GR2 · Kết quả sơ bộ có thể báo cáo ngày 30/11/2026

## Câu hỏi và phép thử

Sau khi cắt RoBERTa-base từ 12 xuống 8 lớp, có thể phục hồi độ chính xác bằng cách ưu tiên các mẫu mà việc cắt lớp làm giảm điểm cho nhãn đúng không? Khi giữ cùng cách chọn mẫu, có thêm lợi ích từ xác suất teacher không?

Pilot CPU dùng public checkpoints đã được huấn luyện upstream trên NLI. Mỗi nhánh phục hồi dùng 128 mẫu fit được chọn, 40 bước và seed 42. Bảng dưới dùng cùng 128 mẫu dev NLI. Nhánh `damage` ưu tiên mẫu có độ chênh điểm của nhãn đúng so với nhãn cạnh tranh giảm mạnh sau khi cắt lớp. CE học từ nhãn thật. KD thêm loss từ phân phối dự đoán của teacher vào CE.

## Số đã xác minh

| Cấu hình | Tham số | Đúng / 128 | Accuracy |
|---|---:|---:|---:|
| RoBERTa-base 12 lớp | 124.6M | 125 | 97.66% |
| Bản 8 lớp ngay sau cắt | 96.3M | 64 | 50.00% |
| 8 lớp, chọn ngẫu nhiên rồi CE | 96.3M | 103 | 80.47% |
| 8 lớp, chọn theo lỗi sau cắt rồi CE | 96.3M | 108 | 84.38% |
| 8 lớp, cùng cách chọn theo lỗi rồi CE + KD | 96.3M | 105 | 82.03% |

Việc cắt 4 lớp làm giảm **22,75% tham số**. Trong lượt này, phục hồi bằng CE với chọn mẫu theo lỗi đạt thêm **5 câu đúng** so với CE chọn ngẫu nhiên, tương đương **3,91 điểm phần trăm**. Khoảng bootstrap 95% theo premise cho chênh lệch này là **−2,34 đến +10,16 điểm phần trăm**, qua mức 0. Thêm KD vào nhánh chọn theo lỗi giảm **3 câu đúng** trong pilot. Quy mô mẫu, một seed và khả năng checkpoint đã gặp dữ liệu NLI upstream giới hạn diễn giải. Chưa có căn cứ kết luận phương pháp chọn mẫu vượt trội hay KD làm hại một cách ổn định.

## Bước kiểm tra trên PC

Lượt trên RTX 3060 khởi tạo từ hai RoBERTa raw pretrained được tải cho study, huấn luyện NLI trên tập fit rồi mới đánh giá trên phần dữ liệu tách riêng. Nó chạy độc lập với pilot CPU ở trên. Gói hiện tại kiểm tra các cách phục hồi bằng CE trước, sau đó có thể bổ sung một cặp CE–KD khớp dữ liệu. Chưa có số đánh giá từ lượt RTX 3060 tại thời điểm viết. Chưa chạy official test.

Nguồn số liệu nằm trong `studies/cpu_public_checkpoint_pilot_v1/RESULTS.md`, `SUMMARY.json`, `full_eval_dev/metrics.json` và `pruned_init_eval_dev/metrics.json`, tính từ thư mục thực nghiệm `encoder`.
