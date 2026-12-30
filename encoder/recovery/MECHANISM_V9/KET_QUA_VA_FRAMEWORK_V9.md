# GR2 V9 · Khi cắt lớp, mô hình còn dùng quan hệ giữa hai câu đến đâu?

**Đề xuất chính.** Giữ 8 lớp + KD làm phương án thực dụng. Dùng 6 lớp để nghiên cứu kiểu năng lực bị mất. Trước khi train, thử thay đổi cách ghép hai câu mà giữ nguyên tập từ trong từng phía. Chỉ phát triển loss nếu mô hình nhỏ mất phản ứng nhất quán với việc ghép cặp và phần mất đó có liên hệ với lỗi trên câu thật.

Simple English. A smaller model may still recognize obvious clues but miss contradictions that require comparing both sentences. We will test how much the score changes when we switch the two premises. If compression weakens a reliable response, we will try teaching the student to recover it.

## 1. Điều V8 cho biết

MNLI cho một premise P và một hypothesis H. Nhãn C là mâu thuẫn, E là suy ra, N là chưa đủ thông tin. Teacher F là RoBERTa-base đã fine-tune 3.000 bước bằng nhãn. Mốc 12 CE học tiếp 1.000 bước, giữ nguyên 12 tầng. Hai student giữ 8 hoặc 6 tầng đầu và cùng đầu phân loại. Chỉ các tầng còn lại và đầu phân loại được cập nhật, toàn bộ teacher đứng yên. Mỗi nhánh bắt đầu độc lập. KD là CE cộng tín hiệu xác suất từ F. Gated KD tắt riêng phần học từ F khi F sai.

Đã chạy lại verify.py bên V8. ZIP COMPAT_SEND_3seeds_1798561958532516900.zip khớp SHA-256, 63 tệp dự đoán, 126.000 dòng, 21 lượt đủ 21.000 bước, ba seed 12042, 14042, 16042. Tái dựng từ mnli_train_0.parquet khớp hash 40.000 dòng fit và 2.000 dòng selector, 1.896 nhóm premise. Dữ liệu fit và selector tách theo premise chuẩn hóa. Không dùng official test. Không huấn luyện lại RoBERTa.

| Mốc | Accuracy | Mất câu F đúng / 2.000 | Tham số | Latency p50 ghi ở V8 |
|---|---:|---:|---:|---:|
| 12 CE | 82,53% | 4,03% | 124,65M | 10,28 ms |
| 8 CE | 82,88% | 4,30% | 96,30M | 5,58 ms |
| 8 KD | 83,25% | 3,65% | 96,30M | 5,51 ms |
| 6 CE | 74,98% | 12,42% | 82,12M | 4,23 ms |
| 6 KD | 75,65% | 11,47% | 82,12M | 4,32 ms |
| 6 Gated KD | 75,65% | 11,45% | 82,12M | 4,38 ms |

8 KD → 6 KD mất trung bình 152 câu đúng ròng. Trong đó 101 câu là C, 47,67 là E và 3,33 là N. Đây là chênh số lượng đúng sau khi bù cả hai chiều. Không diễn giải thành 152 câu cụ thể luôn hỏng.

## 2. Từ 63 lỗi cũ đến quan sát mới

Trong 1.444 câu F và cả ba bản 12 CE đều đúng, 63 câu bị cả chín bản 6 tầng sai. Có 44 câu mâu thuẫn, 40/44 có cùng nhãn sai ở cả chín bản. Một con số 40 khác là 40/44 có hypothesis không trúng bộ dò phủ định. Hai tập 40 này không mặc định trùng nhau.

Ví dụ thật ở vị trí 638 tính từ 0 trong selector, diễn ý bằng tiếng Việt. Câu đầu nói người đó về nhà thấy hài lòng với công việc. Câu sau nói người đó lê bước về nhà, bất mãn với công việc nặng nhọc. Nhãn dữ liệu là mâu thuẫn. F có biên đúng xấp xỉ 6,4. Ba seed 6 KD đều chọn trung lập. Dấu hiệu quan trọng có thể là sự đối lập giữa hài lòng và bất mãn. Một ví dụ chưa cho biết neuron hay tầng nào gây lỗi.

H0 là không phát hiện một trong các từ no, not, never, neither, nobody, nothing, nowhere, none, nor, without trong H. Tách n't thành not. H1 là có phát hiện. Đây là bộ dò từ vựng đã chọn khi phân tích kết quả, không đo hiểu nghĩa phủ định. Kiểm tra trên **toàn bộ** 692 cặp mâu thuẫn để tránh chỉ phân tích các câu đã biết chắc bị sai.

| Recall trên C | n | 8 CE | 6 CE | 8 KD | 6 KD | 6 Gated KD |
|---|---:|---:|---:|---:|---:|---:|
| H0 | 415 | 80,64% | 55,90% | 80,00% | 58,23% | 58,23% |
| H1 | 277 | 91,10% | 87,00% | 91,70% | 87,85% | 88,21% |

**21,77 so với 3,85 điểm.** Phần chênh mức giảm là 17,92 điểm, khoảng bootstrap 95% [13,25, 22,27]. Lấy trung bình hiệu ghép cặp ba seed cho từng câu rồi lấy mẫu lại theo premise, 2.000 lượt. Khoảng này có điều kiện trên các model đã train, chưa tính bất định khi train lại và việc chọn nhóm sau khi xem kết quả. Với CE, chênh tương ứng 20,65 [15,60, 25,53]. Hiện tượng xuất hiện cả khi không dùng KD. Không thể kết luận KD gây ra hiện tượng.

Cụ thể với H0, mâu thuẫn bị dự đoán thành trung lập tăng từ 12,93 lên 28,27%, sang suy ra từ 7,07 lên 13,49%. Cần chú ý cả chiều ngược. Với H1 nhưng nhãn đúng là E, tỷ lệ dự đoán nhầm thành C tăng từ 8,09 lên 11,00%. Với H1 nhưng là N, tỷ lệ này tăng từ 14,24 lên 16,32%. Chỉ tăng điểm C cho mọi câu sẽ có tác dụng phụ.

## 3. Các cách giải thích cạnh tranh đã kiểm tra

| Giả thuyết | Phép thử thực tế | Điều còn đứng vững |
|---|---|---|
| Chỉ là bộ dò tùy ý | Dùng bốn từ của Idrissi gồm no, never, nobody, nothing. Thử thêm chỉ not, ba từ và bản mở rộng. | Hiệu chênh mức giảm lần lượt 16,95, 9,39, 16,95 và 17,98 điểm. Quy mô nhạy với định nghĩa. Dấu cùng chiều. |
| H0 đơn giản là câu F kém tự tin | Chia theo biên F, nhãn đúng trừ đối thủ mạnh nhất, khoảng một logit, chặn hai đầu. Chuẩn hóa theo tỷ lệ mẫu gộp, tối thiểu 5 mẫu mỗi nhóm trong một tầng. | Còn 15,21 [10,06, 20,29] điểm. 1.994/2.000 bootstrap hợp lệ do có lần tầng rỗng. Không xem đây là điều chỉnh cho mọi loại độ khó. |
| Do thể loại, độ dài, trùng từ | Xét riêng 5 thể loại. Sau đó ghép thô theo biên F rộng 2, thể loại, ngưỡng 40 token và 50% từ H có mặt trong P. | Năm thể loại cùng chiều, chênh từ 12,92 đến 22,17. Ghép thô giữ 419/692 cặp và còn 14,60 điểm. Khác quần thể, không so trực tiếp hai con số. |
| Chỉ lệch ngưỡng dự đoán | Chọn một hằng số cộng vào logit C bằng accuracy trên 4 fold, đánh giá fold thứ 5, tách theo hash mới của premise. Quét −3 tới 3 bước 0,05. | 6 KD từ 75,65 lên 75,88%, từng seed −0,20, +0,80 và +0,10 điểm. Không giải quyết phần lớn khoảng cách 7,60 điểm. Chỉ loại được phép sửa đơn giản này. |
| Chỉ đổi độ tự tin đồng loạt | AUC nhãn C so với hai lớp còn lại bằng zC − max(zE,zN), trong từng nhóm. | Trên H0, 8 KD 93,79 xuống 6 KD 87,46. H1 từ 95,64 xuống 93,44. Một độ lệch cộng cố định không đổi thứ tự này. |
| Chỉ là danh sách từ phủ định | Học bộ phân loại Naive Bayes đa thức chỉ từ unigram trên 40.000 fit, prior đều, làm trơn cộng 1. Kiểm tra riêng H, H bỏ các dấu trên và chỉ P. | Accuracy tương ứng 44,65%, 42,10%, 32,80%. Trong 415 C/H0, ở 300 câu mà bộ chỉ đọc H đoán sai, 8 KD 76,22%, 6 KD 50,44%. Ở 115 câu còn lại, 89,86% và 78,55%. Khi chia theo bộ chỉ đọc P, mức giảm gần nhau 21,29 và 22,59. |
| 6 lớp học chậm hơn | Theo dõi C/H0 và C/H1 ở bước 100 và 1.000. | C/H0 của 6 KD tăng 35,82 → 58,23, C/H1 88,93 → 87,85. Ở bước 100, 6 CE tương ứng 36,31 và 77,02. Lợi sớm của KD rất không đều. Chưa biết đường học dài hơn sẽ hội tụ ở đâu. |

Kiểm tra mã chia fold phát hiện tiền tố hash chia dư cho 5 sẽ gom tất cả selector vào một fold, vì quy tắc chọn selector đã lấy dư 10 bằng 8. Bản cuối băm lại với tiền tố v9fold và kiểm tra từng fold có trên 250 mẫu. Không sử dụng kết quả của phép chia bị lỗi.

**Giới hạn quan trọng nhất.** Từ V8 chỉ có thể nói bản 6 tầng mất khả năng phân biệt mâu thuẫn nhiều hơn ở những câu thiếu dấu hiệu từ vựng thuận lợi. Nén có thể làm mất tín hiệu kết hợp, nhưng độ khó ngữ nghĩa, phân bố từ, vị trí cắt và tốc độ tối ưu vẫn là lời giải thích cạnh tranh. Naive Bayes đo tính đoán được của dữ liệu. Nó không đọc được cơ chế bên trong RoBERTa.

## 4. Giả thuyết và thiết kế đề xuất

Tên mô tả tiếng Anh là **Recovery of Cross-Sentence Interactions after Depth Pruning**. Tên dùng trong hồ sơ là V9. Ý tưởng trung tâm là dùng thay đổi khi học tiếp đủ 12 tầng làm mốc cho mức phản ứng ổn định mà student nên giữ. Phần đã có tiền lệ và các bài gần nhất ở SURVEY_V9_VI.md.

### 4.1. Một phép can thiệp thay cho một vòng train mới

Ví dụ tự tạo. A nói “Căn phòng rất yên tĩnh”, a nói “Tiếng ồn trong phòng chói tai”. B nói “Buổi hòa nhạc rất ồn”, b nói “Buổi hòa nhạc rất yên tĩnh”. Hai cặp gốc mang nhãn C. Khi đổi câu đầu giữa hai cặp, ý nghĩa thay đổi. Ta quan sát thay đổi điểm. Không tự gán neutral hay bất kỳ nhãn nào cho hai cặp chéo.

Với hai cặp gốc cùng nhãn, thể loại và nhóm H, chạy model trên (A,a), (B,b), (A,b), (B,a). Một batch B nhóm cho tensor token [4B,L], L tối đa 192. Logits [4B,3] → [B,4,3] theo thứ tự C,E,N. Điểm C là s = zC − (zE + zN)/2. Dùng trung bình ở phép đo tương tác để giữ tính tuyến tính. Phép AUC ở trên dùng đối thủ mạnh nhất.

**I = [s(A,a) + s(B,b) − s(A,b) − s(B,a)] / 2.**

Nếu s(P,H) = u(P) + v(H) + b, từng hạng tử xuất hiện một lần dấu cộng và một lần dấu trừ. I bằng 0. Một model chỉ thấy từ never rồi tăng logit C không thể tự tăng I bằng hiệu ứng cộng này. Mọi tín hiệu phi tuyến như cùng chủ đề, số lượng từ trùng hoặc phát hiện cặp vô nghĩa vẫn có thể tạo I. I lớn không tự chứng minh suy luận tốt.

Đo cả thang gốc và chuẩn hóa bằng độ lệch chuẩn của s trên các cặp thật, riêng mỗi model. Trong probe dùng đầu ra selector để mô tả, trong training tương lai chỉ tính thang trên fit và đóng băng trong từng khoảng cập nhật. Tổng hợp các nhóm riêng. Cùng cặp và seed cho mọi model. Không ghép bằng cách nhìn model nào sai.

### 4.2. Điều kiện để đi tiếp

Đã tạo được 993 cặp đôi trên selector. Trong C/H0 có 206 cặp đôi, C/H1 có 137. Khi giới hạn thay đổi độ phủ từ tối đa 0,20 cho từng hypothesis sau ghép chéo, còn 56 và 28. Ở 0,10 chỉ còn 25 và 8. Đây là giới hạn thật của dữ liệu. Cần công bố độ phủ, không chọn riêng một ngưỡng cho kết quả đẹp.

Mốc chính là 0,20, hai mốc còn lại kiểm độ nhạy. Với mỗi cặp đôi C, xét I8KD − I6KD và I12CE − I6KD, so chênh trung bình của hai nhóm H0 và H1. So cả I chuẩn hóa và I thô. Kiểm thêm tỷ lệ I dương, số câu gốc đúng trong từng cặp, sai lệch với F và chi phí. Kiểm tra kết quả tập con không bị cắt token. Khoảng tin cậy cần ghép theo cụm premise liên thông vì một premise có thể thuộc nhiều cặp. File probe xuất đủ chỉ số dòng để ghép lại, chưa tự tính kiểm định này.

Chỉ chuyển sang train khi tín hiệu yếu đi ở 6 lớp trên cặp có kiểm soát trùng từ, cùng chiều qua seed, gắn với lỗi thật sau kiểm soát biên ban đầu và có thể kiểm lại bằng cặp tối thiểu có người xác nhận. Nếu cả 8 lẫn 6 cùng phản ứng tương đương, hoặc hiệu ứng biến mất khi kiểm soát trùng từ, dừng hướng này. Nếu 6 lớp vẫn học nhanh tới mốc cuối, phải xét khả năng thiếu bước trước khi gán lỗi cho kiến trúc.

### 4.3. Phương pháp huấn luyện có điều kiện

Nếu phép thử ủng hộ giả thuyết, tạo cặp mới **chỉ trên fit**. Dùng F và một bản đối chứng 12 CE học tiếp cùng ngân sách. Trên các cặp gốc C mà cả hai dự đoán đúng, đặt b = max(0, min(I_F, I_12CE)) trên thang chuẩn hóa. Còn lại b = 0. Lấy mức thấp hơn là quy tắc bảo thủ sơ bộ, chưa phải cận tin cậy. Một model 12 CE tăng chi phí offline. Mục tiêu là không cố tái tạo những gì đã biến động ngay cả khi không cắt. Nếu hai model cùng học sai shortcut, bộ lọc này vẫn có thể thất bại.

Loss gốc giữ nguyên trên **mọi mẫu thật**. L_base = CE(y,pS) + 0,5 × T² KL(pF,T ‖ pS,T), T = 2. Mỗi xác suất KD là softmax(logits/T). Thêm λ nhân trung bình trên các cặp của 1[b>0] × Huber(max(0,b−I_S)), ngưỡng Huber 1. Ưu tiên tập C chung cả hai nhóm dấu, không mã hóa quy tắc cứ thiếu phủ định là tăng điểm C. Không có CE hay nhãn giả trên hai ô chéo. Gradient đi vào cả bốn lần chạy student qua loss phụ. Teacher và model 12 CE chỉ tạo đích offline. Khi triển khai vẫn một encoder 6 tầng, cùng classifier.

Nếu d=b−I_S dương và b dương, đạo hàm loss phụ theo I_S là −min(d,1) trước hệ số và trung bình. Dấu của gradient theo s hai ô thật là âm và hai ô chéo là dương. Với s thô, chia thêm cho 2 lần độ lệch chuẩn bị khóa. Khi I_S đã đủ, không có lực kéo nó về đúng giá trị teacher. Rủi ro là model có thể chỉ hạ điểm cặp chéo dễ nhận biết. Cần báo tách thay đổi hai ô thật và hai ô chéo, đo recall C/H0, tỷ lệ E,N bị gán C, accuracy và NFR. Không nhận tiến bộ nếu I tăng nhưng câu thật không khá hơn.

### 4.4. Phép bác bỏ tối thiểu

Chưa train bất kỳ nhánh V9 nào. Nếu qua điều kiện trên, dùng đúng các mẫu, seed, lịch optimizer, số forward, tổng token và số bước như nhau. Cần ghi cả chi phí cache. Hai đối chứng trực tiếp là KD độc lập từng ô với cùng dữ liệu ghép và cùng loss một phía nhưng đích chỉ từ F. Đối chứng thứ nhất kiểm giá trị của tương tác, thứ hai kiểm giá trị của 12 CE. So thêm chi phí với việc tiếp tục KD thường bằng thời gian tương đương. Nếu không vượt được cách đơn giản hơn thì thu hẹp đóng góp về phân tích. Không dùng selector để chọn λ hay đánh giá xác nhận. Phải khóa tập xác nhận độc lập theo premise, không mặc định dev cũ còn sạch.

**Giá trị hiện nay** là phát hiện có thể tái tính từ dự đoán thật và một giả thuyết có phép bác bỏ. Chưa xác nhận tính mới, chưa biết V9 tăng điểm, chưa chạy official test. Phần hiện thực có mã probe và hàm loss phụ, chưa có trainer tích hợp cho V9.
