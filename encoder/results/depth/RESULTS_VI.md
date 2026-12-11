# GR2 · Kết quả Probe và Curve nhận ngày 11/12/2026

Nguồn là hai CSV người dùng cung cấp trực tiếp. Bản sao trong thư mục này khớp SHA-256 với nguồn. `selector_probe.csv` gồm 117 dòng, 9 lượt đánh giá. `selector_curve.csv` gồm 195 dòng, 15 lượt đánh giá. Mỗi lượt có 13 nhóm. Toàn bộ dòng Probe trùng khớp tương ứng trong Curve. Mỗi nhóm nhãn, độ dài, lexical overlap và genre cộng lại đúng số lượng và số dự đoán đúng toàn tập. Đây là kiểm tra tính nhất quán các số được xuất, chưa kiểm toán checkpoint hoặc quá trình train trên PC.

## Kết quả trên 2.000 cặp selector validation

| Cấu trúc | Ngay sau cắt | Sau 100 bước, mean ± SD | Sau 1.000 bước, mean ± SD |
| --- | --- | --- | --- |
| 12 lớp, mốc tham chiếu | 81,50% | Chưa có continuation control | Chưa có continuation control |
| 8 lớp đầu, bỏ 4 lớp cuối, `suffix` | 32,85% | 80,77 ± 0,26% | 83,18 ± 0,20% |
| 8 lớp rải đều, `even` | 44,90% | 74,60 ± 0,59% | 77,83 ± 0,19% |

SD là độ lệch chuẩn mẫu của ba recovery seed 42/73/101 theo tên lượt. Không phải confidence interval. Ba seed dùng cùng checkpoint ban đầu và cùng tập đánh giá. Điểm suffix sau 1.000 bước lần lượt 83,15 / 83,00 / 83,40%. Điểm even là 77,75 / 77,70 / 78,05%. Chênh lệch cùng seed là 5,40 / 5,30 / 5,35 điểm phần trăm.

## Diễn giải

Xếp theo điểm ngay sau cắt sẽ chọn even, trong khi suffix tốt hơn sau 100 và 1.000 bước ở cả ba seed. Kết quả hỗ trợ việc xét chất lượng sau phục hồi khi so hai cấu hình này. Chưa đủ dữ liệu để khẳng định xếp hạng bằng 100 bước đáng tin trên nhiều cấu hình, model hoặc ngân sách. Quy tắc chọn cấu trúc theo nhóm lỗi đề xuất ngày 06/12 chưa được triển khai trong lượt chạy này.

Suffix ở bước 0 có accuracy contradiction 0%, entailment 0%, neutral 100%. Toàn bộ dự đoán đúng tại mốc này thuộc nhãn neutral. CSV không có ma trận nhầm lẫn để biết các cặp contradiction/entailment bị dự đoán thành nhãn nào. Một giả thuyết cần kiểm tra là cắt bỏ các lớp cuối làm lệch tín hiệu đầu vào classifier, sau đó CE điều chỉnh lại. Cần logits, predictions và checkpoint để xác minh cơ chế.

| Nhóm | Số cặp | Bản 12 lớp | Suffix sau 1.000 bước, mean | Even sau 1.000 bước, mean |
| --- | --- | --- | --- | --- |
| Contradiction | 692 | 80,35% | 85,89% | 80,49% |
| Entailment | 651 | 87,71% | 83,56% | 83,56% |
| Neutral | 657 | 76,56% | 79,96% | 69,36% |
| Hơn 64 token | 163 | 81,60% | 79,35% | 74,44% |

Nhóm nhãn và nhóm độ dài có giao nhau. Suffix cải thiện accuracy tổng nhưng entailment giảm 4,15 điểm và cặp dài giảm 2,25 điểm so với mốc 12 lớp. Nhóm overlap >= 0,8 có 90 cặp, không đủ thay cho bộ kiểm tra có kiểm soát như HANS. Accuracy nhóm chưa cho biết đúng những mẫu nào bị mất hay sửa. Tỷ lệ mất dự đoán đúng của bản gốc cần ghép predictions theo ID.

Hai bản 8 lớp có 96.296.451 tham số so với 124.647.939 của bản 12 lớp, giảm 22,75%. Trung bình ba p50 sau 1.000 bước là 5,13 ms/cặp với suffix và 5,48 ms/cặp với even, mốc 12 lớp là 7,48 ms/cặp. Phép đo gồm tokenize và forward batch 1 theo evaluator. Tỷ số với suffix khoảng 1,46 lần. Đây là tỷ số giữa thời gian một mốc base với trung bình các p50 riêng, không phải benchmark đồng thời có kiểm soát nhiệt độ/tải nền. CSV không có peak VRAM hoặc tổng thời gian train/search.

## Điều kiện so sánh

81,50% ở đây là selector_val. 84,85% từng báo cáo cho bản 12 lớp là internal dev. Không đặt hai điểm khác tập cạnh nhau để kết luận model thay đổi. Lượt chọn mẫu cũ dùng subset 4.000 cặp. Script mới đặt select-size=0 và lấy minibatch từ toàn bộ fit pool. Chênh lệch điểm giữa hai lượt có cả thay đổi dữ liệu và tập đo, nên chưa quy hoàn toàn cho cách cắt.

Bản 8 lớp sau 1.000 bước hơn mốc base 1,68 điểm trên selector_val. Cần thêm bản 12 lớp luyện tiếp cùng dữ liệu, seed, 1.000 bước và loss để biết gain tương đối với một baseline được luyện tiếp. Cùng số bước có thể so ảnh hưởng quy trình, nhưng chi phí giữa hai độ sâu khác nhau cần đo riêng. Tập selector_val đã dùng phân tích lựa chọn cấu hình, kết quả trên đó là pilot. Chưa đánh giá độc lập, chưa dùng KD, chưa xác nhận novelty.

## Bằng chứng cần nhận tiếp

ZIP chính thư mục `studies/depth_recovery_curve_v1` trên PC, ưu tiên các `selector/predictions.jsonl`, `metrics.json`, `run.json`, `result.json`, `training.jsonl` và các file của `full_selector`/`*_step0_selector`. Các file model và resume nặng có thể để lại trên PC. Các predictions cho phép đo mất/sửa theo từng cặp và bootstrap theo nhóm premise. Run/log cho phép xác nhận seed, số bước, dữ liệu, chi phí và checkpoint initializer.

Sau kiểm toán các records, bước thực nghiệm tiếp là full12 CE continuation control trên cùng fit pool và ba seed, đồng thời mở rộng các ứng viên cắt để kiểm tra quy tắc xếp hạng trên selector_val. Thiết kế kiểm định cuối cần tập độc lập và tiếp tục khóa official test. Ưu tiên kiểm tra thêm lợi ích của tín hiệu nhóm so với accuracy tổng sau cùng 100 bước trước khi xây phương pháp phức tạp hơn.
