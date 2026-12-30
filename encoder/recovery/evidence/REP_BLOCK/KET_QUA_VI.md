# GR2 · Kết quả V3 và V4 trên MNLI

Đã kiểm tra CRC hai ZIP, mã run_rep.py và interventions.py khớp bản gốc. Chạy python -B check.py tại thư mục này để in lại thống kê từ CSV. Dữ liệu do PC gửi, chưa chạy lại GPU. 40.000 fit, 2.000 selector_val nội bộ, không chạy official test. Selector đã dùng nhiều lần, kết quả thăm dò.

## V3 · REP_SEND_1798337436046383800.zip

Chỉ có seed 42 (12 dòng heads, 152 dòng layers, 9 dòng errors). Inventory 21 là số checkpoint có sẵn. Hai verified_head xác nhận encoder không đổi. Head là bộ phân loại phi tuyến được giữ từ model gốc rồi học CE. Các cách phục hồi khởi đầu độc lập từ cùng bản vừa cắt, không nối tiếp nhau.

| Giữ 8 block | Vừa cắt | Head CE 100 → 1000 | Toàn bộ CE 100 → 1000 | KD 1000 | Gated 1000 |
|---|---:|---:|---:|---:|---:|
| Suffix | 32,85% | 63,55 → 74,55% | 80,90 → 83,10% | 83,45% | 83,40% |
| Even | 44,90% | 61,75 → 64,20% | 75,15 → 78,00% | 77,60% | 77,40% |

CKA cuối so với F ở Suffix từ 0,6005 lên 0,8853 với CE, 0,9035 với KD. Even từ 0,3341 lên 0,7844 và 0,8178. Even KD giống F hơn nhưng đúng ít hơn CE 8/2000 câu. CKA toàn tập không đồng nhất accuracy. 1−PNKA ở thời điểm cuối phân biệt câu F đúng rồi CE làm sai với câu giữ được ở AUROC 0,935 và 0,944. Đo ngay sau cắt để dự báo cùng loại lỗi về sau chỉ đạt 0,705 và 0,698. Không dùng tín hiệu cuối như dự báo sớm.

## V4 · BLOCK_SEND_1798475637938703200.zip

30 cấu hình, kiểm tra lại logits ba mốc sai khác tối đa 0. Khôi phục từng tập con trong bốn block bị cắt, giữ nguyên head. Đóng góp Shapley trung bình vào margin nhãn đúng cao nhất ở block 9 của Suffix (+1,142) và block 8 của Even (+1,518). Đây là đơn vị logit, phụ thuộc nhóm lớp bị bỏ.

AUROC dự báo student CE sai trong nhóm F và F+ cùng đúng, trung bình 42/73/101. F+ tiếp tục học CE 1.000 bước không cắt. Hồi quy ridge 5 fold theo premise trên selector. Hai dòng KD và gated cùng dùng mục tiêu rủi ro CE, không nhân đôi. Khác tập điều kiện V3.

| Biến đầu vào | Suffix | Even |
|---|---:|---:|
| Nhãn, độ dài, margin trước và sau, dự đoán sau cắt đúng hay sai | 0,8424 | 0,8103 |
| Thêm PNKA | 0,8460 | 0,8271 |
| Thêm tác động block và cặp block vào cơ sở | 0,8394 | 0,8581 |
| Tất cả | 0,8409 | 0,8611 |

Even tăng ở từng seed với tất cả biến, Suffix không ổn định. MSE dự báo lợi ích KD khi dùng tất cả biến cao hơn cơ sở ở cả 4 so sánh trung bình. Suffix KD 0,032170 so 0,032092, gated 0,031691 so 0,031547. Even KD 0,039501 so 0,039285, gated 0,037321 so 0,037038. Không đồng nhất dự báo lỗi với tác động của huấn luyện. Không dùng các nhãn này để tự chọn mẫu trên test.

Ưu tiên lấy REP_SEND đủ 3 seed. Sau đó đối chiếu Even bỏ 2,5,8,11 với biến thể giữ 8 và bỏ 7 hoặc 9 cùng ngân sách. Đây là giả thuyết cần xác nhận trên split mới, chưa chứng minh block 8 gây ra khoảng cách sau train. Chưa có cơ sở chọn gate KD theo Shapley.
