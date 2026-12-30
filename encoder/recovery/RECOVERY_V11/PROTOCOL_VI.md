# V11 · Phục hồi biểu diễn có chọn lọc sau cắt lớp

30/12/2026 · 1.0 · Khóa trước khi xem điểm V11. Câu hỏi chính là trong cùng 1.000 bước bổ sung, dùng bản 8 lớp để dạy lại các câu bị mất và bản 6 lớp cũ để giữ các câu đúng có giúp bản 6 lớp hơn việc tiếp tục KD bình thường không?

## Nền và động cơ

V10B trên 3.000 cặp MNLI train tách riêng có 6 KD 75,53%, 8 KD 81,93%. Quy tắc u_only_N sửa 345 nhưng làm hỏng 501 trên 9.000 lượt. Ngay cả nếu chọn hoàn hảo giữa native và u, trần là 79,99%. Điều này giới hạn hai quyết định cố định. Chưa chứng minh thông tin mất vĩnh viễn, mọi classifier đều thất bại hoặc sáu block là không đủ. V8 còn tăng từ 56,50% đến 75,65% khi học KD từ bước 100 đến 1.000 trên selector cũ. Vì vậy cần tách học thêm khỏi tác dụng của biểu diễn.

## Các model và dữ liệu

F là RoBERTa-base 12 lớp sau 3.000 bước CE. A là 8 KD cùng seed. S₀ là 6 KD sau 1.000 bước. Hai bản nén đã được cắt từ F bằng cách giữ các block đầu rồi học nhãn thật và logits F. Chỉ student S sáu lớp được cập nhật trong V11. F, A và S₀ được dùng ở eval để lấy đích cố định, mỗi lần chỉ cần một model trên GPU. Không cần teacher khi triển khai.

Dùng 40.000 câu fit cũ. Tham chiếu dự đoán trên chính fit nên R đo bất đồng trên dữ liệu đã học, có thể bị thiên lệch và có thể nhỏ. Không gọi đây là ước lượng nhân quả của việc cắt lớp. Mọi mask tạo trên fit. Đánh giá nội bộ V11 dùng 3.000 premise riêng từ bucket 8 MNLI train, loại toàn bộ premise selector V8 và V10B, mỗi premise một cặp, lấy theo hash không theo nhãn. Bucket 0–7 dùng fit, bucket 9 không mở. Không tuyên bố chưa từng xuất hiện trong mọi pretraining. Không đọc official validation/test. Hash tập mới và hợp đồng cũ trong inputs.json. Không dùng tập mới để chọn loss, ngưỡng hoặc checkpoint.

## Đường đi của dữ liệu

1. Tokenize premise và hypothesis thành input IDs và attention mask [B,192] khi train. Trong eval padding động tới 192. Thứ tự nhãn C, E, N lần lượt mâu thuẫn, suy ra, chưa đủ thông tin.
2. Encoder 6 block tạo [B,L,768]. Vector đầu câu h=[B,768] lấy từ token đầu ở block cuối, trước dense, tanh và đầu ra. Đầu phân loại gốc tạo z=[B,3]. Mỗi model có hệ tọa độ riêng nhưng cùng điểm khởi tạo F. Giống chiều không đảm bảo khớp, do đó có đối chứng 12 và 8.
3. Trên fit, đặt R=1 nếu F và A cùng đúng, S₀ sai. K=1 nếu S₀ đúng. Còn lại vẫn học CE và KD gốc. R, K rời nhau. Ví dụ giả định nhãn thật C, hai bản lớn đều trả C còn S₀ trả N, ta muốn kéo h về A. Với câu thật N mà S₀ đã trả N, ta muốn tránh dịch h quá xa S₀. Tất cả được tính trước, không truyền gradient về bản cũ.
4. Mỗi vector tham chiếu fit được lưu FP16 và tính loss bằng FP32. Học toàn bộ 6 block còn lại, embeddings và đầu phân loại. Không thêm module vào mạng inference.

## Loss

Với p=softmax(z), t=softmax(z_F/2), q=softmax(z/2), D(h,v)=1−cos(h,v). Loss gốc cho một mẫu là

    L₀ = CE(z,y) + 0,5 × 2² × KL(t || q).

Đặt w_G(i) = G(i)/max(0,10, mean_fit(G)). Số sàn 0,10 giới hạn trọng số ở 10 khi R hiếm. Đây là siêu tham số thiết kế, chưa tối ưu. Trung bình theo microbatch rồi tích lũy tám lượt. Bản chính dùng

    L = L₀ + 0,5 w_R D(h,h_A) + 0,25 w_K D(h,h_S₀).

Gradient của L₀ theo z là p−onehot(y)+(q−t). Với chuẩn khác 0 và ngoài ngưỡng epsilon, gradient D theo h là (cos(h,v)·h/‖h‖−v/‖v‖)/‖h‖. Nhánh phụ cập nhật encoder, không đi trực tiếp qua đầu phân loại. CE và KL cập nhật cả hai. K là ràng buộc mềm. Nó không bảo đảm câu đúng sẽ không đổi. Student có dropout khi train, tham chiếu ở eval nên K còn đo cả hiệu quả ổn định dưới dropout. Với hai vector đơn vị, D bằng nửa bình phương khoảng cách Euclid.

## Mười lượt độc lập mỗi seed

| Tên | Thay đổi so với nền | Câu hỏi |
|---|---|---|
| ce_more | Từ V8 6 CE, tiếp tục CE | Học nhãn thật lâu hơn giúp bao nhiêu so với chính nó? |
| kd_more | Từ V8 6 KD, tiếp tục L₀ | Đối chứng chính cho thêm thời gian |
| fit12 | L₀ + 0,5 D(h,h_F) mọi câu | Học trực tiếp hidden 12 lớp có ích không? |
| fit8 | L₀ + 0,5 D(h,h_A) mọi câu | Nguồn trung gian 8 lớp có phù hợp hơn F? |
| repair | L₀ + nhánh R | Chọn câu cần cứu thay cho khớp tất cả |
| guard_only | L₀ + nhánh K | Riêng việc giữ trạng thái cũ có ích không? |
| permuted_guard | Giữ K, chọn R giả trong nhóm S₀ sai, khớp số lượng theo nhãn thật và nhãn đoán | Giá trị của thông tin hai mức độ sâu. R giả được phép trùng R, xem overlap |
| swap_guard | Giữ nguyên R,K, xoay vòng vector A giữa các câu R có cùng nhãn thật và nhãn đoán | Có cần đúng vector của từng câu? Nhóm một phần tử không đổi |
| full_guard | Giữ R,K, thay đích A bằng F | Có cần 8 lớp làm nguồn đặc trưng khi giữ nguyên mask? |
| repair_guard | Cả R và K như công thức | Phép so chính với kd_more |

Ngoại trừ ce_more, các lượt khởi đầu từ cùng checkpoint 6 KD trong từng seed, giữ optimizer AdamW, scaler AMP và luật lấy mẫu cũ. V8 không dùng scheduler, lấy seed + chỉ số bước cho từng lần lấy mẫu và dropout. Tiếp từ chỉ số 1.000, không dùng lại bước 0. LR 2e-5, weight decay 0,01, clip norm 1, microbatch 4 × tích lũy 8. Cùng ID theo thứ tự trong từng seed, so SHA từng batch. Ba seed 12042, 14042, 16042. Có thể có sai biệt CUDA không xác định. Nhánh CE có lịch sử khác, không diễn giải CE so KD như tác động riêng của đổi loss ở bước 1.000. Giữ cùng số update, báo thêm chi phí tạo cache, thời gian và VRAM. Không khẳng định bằng FLOPs. Không dùng teacher cache từ nguồn thay thế.

## Cách kết luận

Điểm chính là accuracy ở đúng bước 2.000 của repair_guard trừ kd_more. Không chọn điểm tốt nhất trong đường cong. Chỉ xem là tín hiệu đáng xác nhận khi cả ba chênh đều dương và cận dưới CI 95% ghép cặp trên premise lớn hơn 0. Nếu nhánh chính thua, không đổi nhánh khác thành kết quả xác nhận. Báo thay đổi số câu F đúng bị mất và số S₀ đúng bị phá trên tổng mẫu. Chỉ nói giảm hồi quy nếu chênh lệch tương ứng và cận trên CI đều âm. Không kết luận tương đương khi CI chứa 0.

Tính fixed, broken, lost_F, R_saved, các chiều nhầm C/N, accuracy, cosine trên R và K, đường học ở 1.250, 1.500, 1.750, 2.000. Trong summary.csv, fixed và broken luôn so với start6, kể cả ở ce_more. Dùng bảng contrasts để so ce_more với start_ce. R của tập đánh giá chỉ dùng báo cáo sau dự đoán. Cosine tăng riêng chưa chứng minh phục hồi chức năng. Thời gian p50 và p95 gồm tokenizer và forward FP32 batch 1 trên 50 cặp sau 10 warmup. Peak bytes là CUDA allocated của quá trình học. seconds ở các dòng start là thời gian chuẩn bị tham chiếu, các dòng train là thời gian update giữ lại, không gồm I/O và eval.

5.000 bootstrap dùng chung ID giữa các model và seed, không coi 9.000 lượt độc lập. Pilot 1 seed chỉ mô tả. So sánh phụ có nhiều phép thử, không hiệu chỉnh, dùng để phát triển giả thuyết. Nếu swap_guard ngang bản chính thì chưa có bằng chứng về thông tin riêng của từng câu. Nếu permuted_guard ngang thì chưa tách được chọn theo độ sâu khỏi tập trung vào lỗi cũ. R và P có thể khác độ khó và mức đúng của A. fit8 và repair cũng khác tổng trọng số khi R hiếm. Nếu kd_more tự khép phần lớn khoảng cách, phải ưu tiên giải thích thiếu bước. Nếu tất cả còn thấp, cần xem lịch học, vị trí cắt và khớp theo quan hệ trước khi thêm loss.

Đây là giả thuyết thực nghiệm, không tuyên bố thuật toán mới. Chỉ thêm 1.000 bước chưa chứng minh hội tụ. V11 không thay đổi mask cắt và không đánh giá độ bền ngoài miền.
