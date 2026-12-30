# V6 · Kết quả thăm dò và quyết định

Đã chạy trên CPU với nli-roberta-base công khai, dùng 128 cặp fit để khớp từng ridge và 64 cặp fit khác để chấm. Không có premise chuẩn hóa chung giữa hai phần. Mô hình công khai có thể đã học các câu này. Chiều dài tối đa 96. 45 cấu trúc thật với khoảng 880 giây cho khâu đo, chỉ kiểm tra phép xấp xỉ khi sửa đầu đọc. Không dùng làm điểm MNLI của dự án. Chưa chạy CE, CUDA hoặc đối chứng head cũ trong pilot này. Không dùng dev, reserve hay test.

## Câu hỏi

Trong 32 cách lấy lại một block và bỏ một block khác quanh Suffix, cho phép đo trực tiếp ba cặp sau khi đã xếp hạng bằng 13 cấu trúc tạm. Quy tắc có xét tương tác sau khi khớp lại đầu đọc chọn tốt hơn cách cộng riêng không?

| Cách xếp | Vị trí thực của cặp đề xuất đầu tiên trên 32 | Xếp đúng trên 496 so sánh | Cặp sau khi đo lại top 3 | Loss thật | Kém cặp tốt nhất |
|---|---:|---:|---|---:|---:|
| Cộng riêng | 10 | 315/496 = 63,51% | lấy 9 bỏ 2 | 0,29484 | 0,00920 |
| Xét tương tác | 31 | 277/496 = 55,85% | lấy 9 bỏ 3 | 0,34212 | 0,05648 |
| Chọn đều 3 cặp rồi lấy tốt nhất, kỳ vọng toàn bộ 4.960 bộ | — | — | — | 0,33746 | 0,05181 |
| Đo hết 32 | — | — | lấy 11 bỏ 2 | 0,28564 | 0 |

Càng thấp càng tốt với loss và chênh lệch loss. Suffix có loss 1,03928. 496 so sánh phụ thuộc nhau vì chỉ có 32 cấu trúc cùng đo trên một tập. Không suy luận ý nghĩa thống kê từ số 496. Vòng này cặp tốt nhất là theo phép dò ridge trên 64 câu, chưa biết cặp nào tốt nhất sau train.

## Vì sao thất bại?

- Cộng riêng cho điểm xấp xỉ âm ở 13/32 cặp. Điểm này chỉ dùng xếp hạng. Nó không thể là ước lượng chính xác của sai số bình phương ở các cặp ấy.
- Hiệu chỉnh dự đoán dương ở cả 32 cặp, đúng dấu của phần dư. Biên độ trung bình 0,96765 so với phần dư thật 0,38485. Chỉ 6/32 cặp giảm sai số tuyệt đối. Trong xếp hạng, sửa 74 nhưng làm hỏng 112 so sánh đang đúng.
- Ví dụ lấy 11 bỏ 2. Điểm cộng riêng −0,0494. Quy tắc mới cộng 1,1644 nên dự đoán 1,1150. Khi ghép thật, loss là 0,2856. Cặp tốt nhất bị phạt quá mạnh. Một lý do có thể là cả hai hiệu ứng đơn cùng chứa sai số của đầu đọc Suffix, và ridge được khớp lại trên rất ít mẫu. Chưa xác định nguyên nhân.

## Thử hậu kiểm

Lập ma trận C gồm bốn hàng là lớp lấy lại và tám cột là lớp bỏ. Trừ trung bình từng hàng và cột rồi cộng trung bình chung. Phần còn lại không thể biểu diễn bằng cách cộng điểm riêng của một hàng và một cột. Phần này chỉ chiếm 1,50% tổng biến thiên của C quanh trung bình. Với ma trận loss thật, con số tương ứng là 12,57%. Cosine giữa hai phần còn lại là −0,5804. Đây là bằng chứng mô tả trên pilot về việc dự báo lệch chiều tương tác riêng của cặp. Không chứng minh do head, do dữ liệu hay do liên kết phi tuyến.

Khi chỉ giữ phần hiệu chỉnh đã trừ trung bình, tỷ lệ xếp đúng là 61,69% và chênh top 3 là 0,03614. Vẫn thua cộng riêng. Phép này được nghĩ ra sau khi quan sát điểm nên không dùng làm phương pháp chính hoặc thay kết quả gốc.

## Quyết định

Chưa chọn V6 làm phương pháp chính trong báo cáo. Có thể trình bày giả thuyết, thuật toán và kết quả âm. Chạy pc.py screen trên checkpoint và fit chuẩn để kiểm tra chất lượng xấp xỉ với 1.024 + 1.024 câu. Nếu repaired_matched không cải thiện common_endpoint so với repaired_independent hoặc hai nhánh trả cùng cấu trúc, không có căn cứ chi ngân sách train nhằm tuyên bố lợi ích của tương tác. Nếu cải thiện và trả mask khác nhau, chạy all để kiểm chứng trên CE với Suffix và hai đối chứng. Đánh giá tiếp trên selector cũ chỉ là thăm dò. Giữ nguyên V5.

## Tái tính tại workspace

Từ SWAP_V6 chạy python -B audit_pilot.py, python -B mechanism.py cpu_engineering/summary.json và python -B center.py cpu_engineering/summary.json. Đã kiểm khớp loss từng cặp trực tiếp từ điểm từng mẫu, kỳ vọng toàn bộ bộ ba và quyết định chọn. Hai lệnh cuối nhận được cả file pc6/audit.json của PC. Bản ZIP bằng chứng không chứa dữ liệu thô hoặc trọng số. audit_pilot.py cần cây dữ liệu fit gốc trong encoder.

## Short English report

I tested a method for choosing a layer exchange under a fixed depth budget. Starting from the first eight blocks of RoBERTa, I added one removed block or dropped one retained block at a time. I fitted a separate linear classifier after each change. I then used per-example changes in the three class scores to predict which pairs of changes would work well together. I checked the top three proposals directly. On a small CPU pilot, the interaction term reduced the share of correctly ordered pairs from 63.51% to 55.85%. The correction was often too large. This pilot tests a search rule on frozen representations. It does not measure final accuracy after retraining.

