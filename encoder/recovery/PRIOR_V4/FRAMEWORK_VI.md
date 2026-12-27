# GR2 V4 · Từ ảnh hưởng của cắt lớp đến lợi ích phục hồi

## Quyết định

Tiếp tục V3 trên PC. V4 là nhánh chẩn đoán bổ sung, chạy độc lập sau khi V3 xong. Mục tiêu dài hạn là đạt accuracy tốt với student 8 block, hạn chế làm mất những quyết định vốn đúng, chỉ dùng một model ở inference. Chọn Suffix làm cấu hình chính và Even làm đối chứng kiến trúc vì đây là kết quả thăm dò đã biết. Chưa có bằng chứng cho một loss mới.

English summary. We ask whether the examples at risk after pruning are also the examples that benefit from distillation. We restore subsets of the four removed blocks to measure changes in the correct-class margin. We compare these changes with the observed difference between matched CE and KD runs. The analysis is exploratory. A training policy needs a separate experiment.

## 1. Kết quả mới từ dữ liệu thật

Đã chạy paired.py với GR2_KD_SEND_3seeds_1798316466264687000.zip. Đối chiếu hash dự đoán, ID, nhãn và argmax. Cùng 2.000 câu selector_val, 1.896 nhóm premise, ba seed. F là model 12 lớp sau 3.000 bước, F+ là bản tiếp tục CE 1.000 bước cùng seed. A là student CE, B là student KD xuất phát cùng mask, lịch batch và ngân sách. Gọi d = 1[B đúng] − 1[A đúng]. Giá trị +1 là sửa được, −1 là làm hỏng, 0 là độ đúng không đổi.

| Cặp với CE | Sửa ≥1 seed | Sửa ≥2 | Sửa cả 3 | Hỏng ≥1 | Hỏng cả 3 | Điểm % trung bình và khoảng bootstrap 95% |
|---|---:|---:|---:|---:|---:|---:|
| Suffix KD | 84 | 16 | 0 | 78 | 2 | +0,117 [−0,381, +0,622] |
| Suffix gated | 81 | 21 | 1 | 67 | 2 | +0,267 [−0,267, +0,813] |
| Even KD | 108 | 19 | 2 | 93 | 0 | +0,367 [−0,218, +0,945] |
| Even gated | 94 | 14 | 2 | 95 | 0 | −0,017 [−0,568, +0,536] |

Ví dụ suffix gated, seed 42 sửa 32 và hỏng 26, seed 73 sửa 35 và hỏng 32, seed 101 sửa 36 và hỏng 29. Chênh lệch gộp là 16 lượt đúng trên 6.000 lượt dự đoán ghép cặp. Sáu câu có lúc được sửa và lúc bị hỏng. Do đó không trừ 81 cho 67 để tính accuracy. Ít giao giữa ba seed có thể xảy ra chỉ vì biến cố hiếm. Chưa kiểm định đối với mô hình ngẫu nhiên.

Khoảng trên lấy trung bình d qua ba seed cho từng câu rồi bootstrap 5.000 lần theo nhóm premise. Đây là bất định do lấy mẫu câu, có điều kiện trên các model đã train. Không bao quát dao động khi train lại từ đầu. Sampler v2 ghép seed + step nên các seed có batch trùng. Không coi selector_val là independent test.

### Câu vốn đúng có khó sửa hơn không?

Nếu đồng thời F và F+ đúng mà A sai, ghi nhận một lỗi tương đối với cả hai đối chứng. Suffix CE có 42, 44, 49 lỗi như vậy, trong đó 10 câu nằm trong cả ba seed. Even có 131, 131, 134 lỗi và 59 câu chung. Tiêu chí này loại các câu mà full12 tiếp tục học cũng đã sai. Không xác định nguyên nhân duy nhất là pruning.

Trong nhóm F đúng và A đã sai ở bước 100, suffix gated có chênh lệch −1 trên 330 lượt câu × seed so với CE cuối. Ở Even KD thường là +14 trên 707 lượt. Đây là nhóm điều kiện theo đường học CE, không phải can thiệp KD bắt đầu từ bước 100. V3 thấy margin tại 100 phân biệt khá tốt lỗi cuối nhưng quan sát đó không đảm bảo ưu tiên những câu này sẽ cải thiện KD.

## 2. Khung thực nghiệm đã có code

```
F sau 3.000 bước CE
├─ F+ học thêm 1.000 bước CE                    đối chứng
├─ Bỏ 4 block → A, B, gated B học độc lập      kết quả V2 đã có
├─ Bỏ 4 block → chỉ cập nhật head               V3, chờ GPU
├─ Vector từng tầng → CKA, cosine, PNKA         V3, chờ GPU
└─ Trả lại từng tổ hợp block, giữ nguyên head   V4, chờ GPU
                 ↓
   Tách nguy cơ mất câu khỏi lợi ích quan sát của KD
                 ↓
   Nếu tín hiệu đủ ổn định mới thử can thiệp vào training
```

V4 đặt vào lại đúng trọng số từ F, giữ nguyên thứ tự ban đầu. Suffix thiếu block 9, 10, 11, 12. Even thiếu 2, 5, 8, 11, tính từ 1. Mỗi mask có 2⁴ = 16 tập con được trả lại, hai cấu hình trùng nhau là F và F thiếu block 11. Tổng cộng 30 lượt forward toàn bộ 2.000 ví dụ, không cập nhật trọng số. V4 xác thực F và hai endpoint chưa sửa bằng dự đoán đã lưu. Chỉ cần F cùng dự đoán V2 cho phần này. Nó không đọc hidden state bước 100.

Với mỗi câu, m(S) là logit nhãn đúng trừ logit cao nhất của nhãn khác khi trả lại tập S. Đóng góp block i được tính từ trung bình mức tăng m(S ∪ {i}) − m(S) qua mọi thứ tự trả lớp. Đây là giá trị Shapley trên bốn block có điều kiện tám block còn lại. Tổng bốn đóng góp phải bằng m(F) − m(bản cắt). Tương tác i,j là trung bình đều của m(S ∪ {i,j}) − m(S ∪ {i}) − m(S ∪ {j}) + m(S) qua bốn bối cảnh còn lại. Đó là sai phân bậc hai, không cộng vào tổng Shapley. Tương tác dương có nghĩa cùng trả hai lớp tăng margin nhiều hơn tổng hai tác động riêng trong bối cảnh đó. Đo trên model chưa phục hồi, không phải ước lượng tác động của việc cập nhật một lớp trong lúc train.

## 3. Hai câu hỏi, bốn bộ đặc trưng

A. Trên các câu F và F+ đều đúng, dự báo A sẽ sai. Lấy AUROC cao hơn làm tín hiệu. Dòng A lặp lại giữa KD và gated vì A dùng chung. Không đếm hai lần.

B. Trên tất cả các câu, dự báo d giữa hai model cuối. Báo MSE thấp hơn so với dự báo hằng trên tập train của mỗi fold, số sửa/hỏng trong 20% câu có dự báo lợi ích cao nhất, so với hiệu quả toàn tập. Nhóm 20% cố định để mô tả, không phải kết quả một model đã train với gate. Nếu mô hình đoán toàn 0, MSE cũng có thể rất thấp vì d hiếm khác 0.

Cả hai dùng cùng ridge, hệ số phạt 10 sau chuẩn hóa theo fold, 5 fold theo hash premise. Đặc trưng margin gồm nhãn, log độ dài, margin F, margin sau cắt, và tính đúng sau cắt. Ba đối chứng còn lại thêm PNKA, thêm bốn đóng góp và sáu tương tác, hoặc thêm tất cả. PNKA được tính trên cả tập không dùng nhãn, có tính transductive. Các mô hình dự báo được fit chéo trong selector_val đã xem nhiều lần, không dùng để cập nhật student. Kết quả chỉ dùng chẩn đoán. Không kết luận d là lợi ích nhân quả của việc thêm KD riêng cho một training example. Hai model đã học theo hai chính sách toàn tập khác nhau.

## 4. Phương pháp huấn luyện đề xuất nếu qua sàng lọc

Giả thuyết có thể bác bỏ là tín hiệu từ can thiệp cấu trúc giúp tìm nhóm mà KD giữ được nhiều câu đúng hơn CE ở cùng chi phí. Đề xuất chạy nhánh chung tới 100 bước CE rồi tách từ **cùng checkpoint có cả optimizer**, cùng thứ tự batch, 900 bước tiếp. V2 chỉ lưu logits bước 100, nên không nối giả từ đó. Phải tạo prefix mới và giữ checkpoint thật. V4 chưa triển khai phần train này.

1. Tạo một study mới, chia theo premise trước cả warmup. Dành tập meta trong train để học luật, tập validation riêng để chọn cấu hình và khóa thiết kế. Không tái dùng selector hiện tại để xác nhận. F từng thấy toàn bộ fit nên không thể mặc nhiên coi một phần fit cũ là sạch.
2. Trên fit, chia nhóm theo rủi ro, nhãn và độ dài. Ngẫu nhiên bật KD theo nhóm hoặc tắt nhóm trên các nhánh ghép cặp. Đo trên meta tách biệt số câu giữ, mất và sửa. Can thiệp này mới cho biết tác dụng của việc cấp KD vào nhóm training. Không lấy nhãn d trên selector làm nhãn gate trực tiếp.
3. Thử CE, KD toàn bộ, gated theo F đúng, random cùng tỷ lệ, margin, PNKA, hiệu ứng block, cả hai. Cố định tổng hệ số KL theo lô hiệu dụng và tách thử nghiệm có/không chuẩn hóa. Giữ teacher, temperature, batch, số update, số mẫu, head và ngân sách tìm kiếm. Ghi thêm chi phí tính 30 masks, số lượt teacher, VRAM, wall time và latency model cuối. Nếu chi phí lấy đặc trưng quá cao, thử chỉ một block mỗi lượt hoặc học bộ xấp xỉ rẻ trên fit.
4. Đích chính là giảm câu trước đúng sau sai ở cùng kích thước, có ràng buộc accuracy và số câu sửa được. Chốt biên chấp nhận với thầy trước khi đánh giá xác nhận. Báo bootstrap theo premise, seed riêng và độ nhạy theo mask. Đối chứng ngoài miền như HANS cần quy tắc gộp nhãn và báo theo nhóm. Chưa chạy official test.

Dừng hướng gate nếu chỉ dự báo được rủi ro, nếu lợi ích không lặp lại trên seed khác, nếu không vượt margin cùng chi phí, hoặc nếu model giảm lỗi mới bằng cách sao chép lỗi teacher. Khi đó xem lại head và vị trí lớp thay vì thêm loss. Nếu head-only đủ gần full CE, ưu tiên bài toán giảm chi phí sau nén. Nếu Even luôn kém, dùng Even làm điều kiện phân tích chứ không ép thành model triển khai.

## 5. Lệnh chạy tùy chọn sau V3

Giữ REP_V3 hiện tại. Giải nén GR2_BLOCK_V4.zip vào thư mục v2, để BLOCK_V4 nằm ngang hàng REP_V3, baseline và runs. Chạy từng lệnh ở thư mục v2, sau khi V3 đã xong.

```powershell
& ..\.venv_gpu\Scripts\python.exe .\BLOCK_V4\interventions.py
```

Gửi BLOCK_V4\BLOCK_SEND_*.zip mới nhất. Tệp chỉ có thống kê, kiểm tra và code. Không cài thư viện, không tải model. Nếu ngắt giữa chừng, V4 tính lại từ đầu. Cần file gốc V2 như V3 check. Không chạy V4 đồng thời với V3 khi đo thời gian.

Kiểm thử CPU đã chạy trên mô hình RoBERTa ngẫu nhiên nhỏ, đi qua đủ 30 tổ hợp, kiểm tra đồng nhất Shapley trên bài toán biết trước, tách premise, rò rỉ target giữa fold và ZIP đầu ra. Chưa chạy GPU thật. Thời gian V3 dự kiến không bao gồm V4. Để tính lại audit cũ trên máy có ZIP ba seed, dùng python paired.py <đường dẫn ZIP>. Script này chỉ dùng thư viện chuẩn.
