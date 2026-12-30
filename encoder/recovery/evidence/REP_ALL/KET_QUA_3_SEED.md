# GR2 · Phục hồi RoBERTa sau cắt lớp

Thay báo cáo pilot seed 42. Nguồn REP_SEND_1798477400855339100.zip, BLOCK_SEND_1798475637938703200.zip và GR2_KD_SEND_3seeds_1798316466264687000.zip. Dùng python -B verify.py tại thư mục này để tái tính bảng thống kê. Mỗi cấu hình đo trên cùng 2.000 câu MNLI selector_val, ba seed 42, 73, 101. Không dùng official test. Đã kiểm CRC ZIP mới, hash mã V3 và dự đoán từng câu, đủ sáu log head × 1.000 bước. Các tệp xác nhận encoder không đổi và cả 23 bản ghi replay báo sai khác logits bằng 0. Không có trọng số để tự chạy lại GPU hoặc tính lại CKA từ vector thô.

## Huấn luyện

RoBERTa-base 12 block học CE 3.000 bước trên 40.000 mẫu, đạt 81,50%. Bản tiếp tục CE 1.000 bước đạt trung bình 83,32%. Hai bản 8 block giữ lớp 1–8 (Suffix) hoặc 1,3,4,6,7,9,10,12 (Even). Mỗi hàng sau cắt là nhánh độc lập từ cùng trọng số ban đầu. CE học nhãn thật, KD thêm phân phối mềm từ model 12 lớp trước cắt, gated chỉ thêm khi teacher đúng.

| Accuracy trung bình | Suffix | Even |
|---|---:|---:|
| Ngay sau cắt | 32,85% | 44,90% |
| Chỉ head, 100 bước | 62,97% | 61,55% |
| Chỉ head, 1.000 bước | 74,68% | 64,33% |
| Cả model CE, 100 bước | 80,62% | 74,87% |
| Cả model CE, 1.000 bước | 83,05% | 77,92% |
| CE + KD, 1.000 bước | 83,17% | 78,28% |
| CE + gated KD, 1.000 bước | 83,32% | 77,90% |

Chỉ head ở seed 42/73/101 lần lượt là Suffix 74,55/74,50/75,00 và Even 64,20/64,25/64,55. Tám lớp đầu còn thông tin có thể khai thác. Cập nhật encoder kèm head có lợi hơn chỉ sửa head, nhất là Even. Không suy ra lượng kiến thức đã mất. Thời gian training head ghi trong complete.json khoảng 137–140 giây/lượt.

## Hình học và hành vi

CKA lớp cuối với model trước cắt ở CE/KD/gated là 0,8821/0,8962/0,8926 cho Suffix và 0,7916/0,8174/0,8134 cho Even. Cả hai nhánh KD đều tăng CKA so với CE ở từng seed cho cả hai mask. Độ chính xác không theo cùng quy luật. Even KD thường thay đổi −0,40/+0,80/+0,70 điểm phần trăm theo seed. Các khoảng bootstrap theo premise đã tính ở PRIOR_V4/stability.csv đều chứa 0.

V3 dùng 1−PNKA để phân biệt câu model gốc đúng mà CE cuối làm sai. AUROC sau phục hồi là 0,932/0,939 (Suffix/Even), ngay sau cắt là 0,704/0,715. Margin F đạt 0,861/0,815, margin CE sau 100 bước đạt 0,913/0,915. Đã dùng nhãn thật để tính margin.

V4 dùng tập điều kiện khác, yêu cầu cả F và bản 12 lớp tiếp tục train đều đúng. Khi thêm PNKA và tác động trả lại các block, AUROC dự báo rủi ro CE đổi 0,8424 → 0,8409 cho Suffix và 0,8103 → 0,8611 cho Even. MSE dự báo chênh đúng/sai KD so với CE của bộ đủ cao hơn bộ cơ sở ở cả bốn so sánh trung bình. Chưa có lý do học gate theo tín hiệu này.

## Kiểm tra kế tiếp

Khóa thí nghiệm giữ lớp 8 trong Even, thay bằng bỏ 7 hoặc 9. So với Even và Suffix cùng khởi tạo gốc, số lớp, lịch batch và 100/1.000 bước CE, ba seed. Theo dõi thêm nhóm câu mất và sửa. Đây là đối chứng hoán đổi, không tách hoàn toàn tác động của lớp 8 khỏi lớp bị bỏ thay. Cần tập độc lập để xác nhận vì selector_val đã dùng thăm dò nhiều lần. Chưa chốt novelty.
