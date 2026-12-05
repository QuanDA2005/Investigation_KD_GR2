# GR2 · Chọn lớp dựa trên khả năng phục hồi

Ngày 06/12/2026. Hướng nghiên cứu đã chọn là nén cấu trúc encoder NLP với ngân sách phục hồi cố định. Câu hỏi là liệu tín hiệu từ một giai đoạn luyện ngắn có giúp chọn 8 trong 12 lớp sao cho sau khi luyện đủ, model giữ được các nhóm dự đoán khó. Mốc 100 bước, mô hình đầu tiên, chỉ số theo nhóm và ba seed là lựa chọn thiết kế của lượt này. Chưa xác nhận kết quả GPU hoặc novelty.

## Phương pháp dự kiến

1. Khởi tạo mọi cấu hình từ cùng RoBERTa-base 12 lớp đã fine-tune. Mỗi cấu hình giữ đúng 8 lớp theo thứ tự gốc, giữ nguyên tokenizer, chiều rộng và classifier.
2. Với mọi cấu hình, dùng cùng dữ liệu `fit`, minibatch và loss CE để luyện thử 100 optimizer updates. Dùng `selector_val` để xếp hạng, lấy số liệu ở mốc 0 và 100. Chấm accuracy chung và tỷ lệ mất dự đoán đúng ở từng nhóm định trước. Với nhóm `g`, tỷ lệ mất là số cặp mà bản 12 lớp đúng nhưng bản nén sai chia cho số cặp bản 12 lớp đúng trong `g`. Báo cỡ nhóm, accuracy tổng và cả số mẫu bản nén sửa được mà bản gốc dự đoán sai. Nhóm lexical overlap là lát cắt theo đặc trưng quan sát được. Bộ HANS dành cho kiểm tra lỗi do lối tắt từ vựng ở giai đoạn sau.
3. Khi xây dựng phương pháp sau pilot, so các quy tắc xếp hạng dưới cùng tập ứng viên. Đối chứng gồm cắt bốn lớp trên, cắt xen kẽ, chọn theo accuracy ngay sau cắt và chọn theo accuracy sau 100 bước. Phương pháp đề xuất dùng tỷ lệ lỗi còn sót của nhóm yếu nhất sau mốc 100, với độ chính xác chung làm ràng buộc. Khóa định nghĩa nhóm, mức accuracy tối thiểu và quy tắc tie trước kiểm định. Nếu hai lát cắt baseline có tín hiệu đủ rõ, mở rộng ứng viên với các vị trí cắt liên tiếp và phân tán. Đánh giá thứ hạng đầu kỳ so với thứ hạng sau 1.000 bước, đo paired bootstrap theo premise, ba seed phục hồi và sau đó lặp với seed huấn luyện checkpoint gốc khác. Toàn bộ thời gian thử ứng viên nằm trong chi phí phương pháp.
4. Chọn cấu hình trên `selector_val` và đánh giá cuối trên tập chưa dùng chọn phương pháp. Dev của pilot cũ đã được xem. Tập mới phải loại các nhóm premise từng dùng để fit, chọn cấu hình hoặc đọc dev. Giữ official test khóa cho tới khi thiết kế hoàn chỉnh. Đo accuracy tổng, nhóm yếu, thời gian huấn luyện/tìm cấu trúc, latency, VRAM và kích thước checkpoint.

## Paper gần nhất

- Minitron đã luyện ngắn nhiều kiến trúc trước khi chọn ứng viên và quan sát thứ hạng thay đổi trong giai đoạn đầu. [Minitron, §2.3, Hình 9](https://arxiv.org/html/2407.14679)
- Repair Changes Which Layers to Remove đã đưa chính bước bù tuyến tính vào việc chọn lớp và kiểm tiếp bằng LoRA. [§6 và §7.5](https://arxiv.org/html/2610.30552v1)
- What Breaks and What Comes Back kiểm tra phục hồi theo năng lực trên model đã cắt cố định và tính chi phí các lượt thử. [§4.3–4.4](https://arxiv.org/html/2611.00877v1)
- HANS cung cấp kiểm tra có kiểm soát cho NLI dùng lối tắt theo từ vựng/cú pháp. [HANS](https://aclanthology.org/P19-1334/)

Tuyên bố cần kiểm chứng là xếp hạng theo lỗi theo nhóm sau 100 bước dự báo và cải thiện chất lượng cuối trên dữ liệu độc lập khi giữ nguyên model size và tính cả chi phí. Thắng so với chọn theo điểm ngay sau cắt chưa đủ. Nếu cách chọn theo accuracy chung sau 100 bước ngang bằng hoặc tốt hơn, bằng chứng cho phần phương pháp theo nhóm chưa đủ. Nếu 100 bước xếp hạng kém so với 1.000, phải đo thêm khả năng dự báo trước khi dùng điểm mốc 100 để loại ứng viên.

## Lượt chạy có sẵn

Chép [CHAY_DEPTH_RECOVERY.ps1](../encoder/CHAY_DEPTH_RECOVERY.ps1) cạnh `experiment.py` trên PC RTX 3060, trong thư mục `GR2_Encoder_Recovery` đã chạy lượt cũ. Script dùng lại `.venv_gpu`, `studies/clean_selection_ce_v1/warmup_full/model` và các tập đã chuẩn bị. Đây là lượt đo đường phục hồi của hai baseline `suffix` và `even`, chưa triển khai tìm nhóm lớp mở rộng hoặc chọn lớp theo nhóm lỗi.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\CHAY_DEPTH_RECOVERY.ps1 -Stage Check
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\CHAY_DEPTH_RECOVERY.ps1 -Stage Probe
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\CHAY_DEPTH_RECOVERY.ps1 -Stage Curve
```

`Probe` đánh giá trước khi luyện và chạy 6 lượt 100 bước. `Curve` bỏ qua các lượt đã hoàn thành và thêm 6 lượt 1.000 bước từ cùng initializer, với cùng lịch lấy minibatch theo seed. Tất cả lượt dùng CE và toàn bộ **pool** fit, không chọn trước 4.000 mẫu. Batch 4, accumulation 8, max length 192, AMP và gradient checkpointing. Số bước là optimizer updates, một update dùng 32 cặp. CSV, dự đoán từng cặp, model và log nằm trong `studies/depth_recovery_curve_v1/`. CSV có accuracy, lát cắt từ evaluator, tham số và latency. Các tỷ lệ mất theo base và xếp hạng nhiều ứng viên là công việc ở giai đoạn nghiên cứu sau lượt này.

Đã chạy 7/7 test CPU của pipeline cũ. Đã kiểm cú pháp Windows PowerShell 5.1, nhánh báo thiếu đầu vào và việc bóc trường cho CSV trên dữ liệu mẫu. Lượt Probe/Curve GPU chưa chạy trong phiên này vì máy Work thiếu `.venv_gpu` và `warmup_full` của lượt RTX 3060. Tập dev và official test chưa được mở trong lượt chạy này.
