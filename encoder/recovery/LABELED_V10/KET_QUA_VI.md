# GR2 V10 · Sau khi nén, mô hình còn phân biệt đúng hai câu được ghép với nhau không?

[Khảo sát 36 bài](SURVEY_VI.md) · [Mã chạy trên PC](CHAY_VI.md) · [384 câu và nhãn](grids.jsonl) · [Kết quả V9](../MECHANISM_V9/RESULTS_1798631487599169600/KET_QUA_V9_VI.md)

**Phát hiện trên V8.** Khi chỉ cho phép cùng mức báo nhầm, bản 6 lớp vẫn nhận ra ít mâu thuẫn hơn 8 lớp. Vậy lời giải thích “6 lớp chỉ hơi ngại chọn mâu thuẫn” không đủ. Ba điểm đầu ra đã xếp các ví dụ theo thứ tự kém hơn đối với biên đang xét. Để biết lỗi phát sinh trong encoder hay ở đầu phân loại phải lấy thêm vector bên trong đúng các checkpoint.

**Phát hiện trên bộ hoán đổi mới.** Đã chạy CPU trên RoBERTa công khai và hai checkpoint cũ. Bản đủ 12 lớp cũng gặp vấn đề khi đổi vai. Nếu teacher đã sai thì việc student sai cùng câu chưa cho thấy tác hại của nén. Chưa chạy bộ mới trên checkpoint V8, vì máy này chỉ có bản xuất dự đoán V8 và V9. Không huấn luyện lại encoder, không dùng official test.

## 1. Bài toán và dữ liệu thật

P là câu cho trước. H là câu cần xét. C = contradiction, hai câu không thể cùng đúng trong cùng tình huống. E = entailment, từ P suy ra H. N = neutral, P chưa đủ để quyết định H. Mã hóa C/E/N tương ứng 0/1/2. H0 và H1 ghi bộ dò không thấy hoặc có thấy từ phủ định ở H. H0 vẫn có thể mang nghĩa phủ định.

Mốc F là RoBERTa-base 12 tầng đã học MNLI 3.000 bước. Student giữ 8 hoặc 6 tầng đầu, học thêm 1.000 bước từ cùng nguồn bằng nhãn và KD. Đối chứng 12 CE tiếp tục học nhãn. V8 có ba seed 12042, 14042, 16042. Trên selector nội bộ gồm 2.000 cặp, accuracy 12 CE là 82,53%, 8 KD là 83,25%, 6 KD là 75,65%. Đã dùng selector để đặt câu hỏi nên mọi phân tích trên đó là thăm dò.

V9 ghép 993 nhóm có hai cặp thật và hai cặp chéo. Với mức thay đổi trùng từ ≤ 0,20, có 56 nhóm C/H0 và 28 nhóm C/H1. Hiệu tương tác 8 trừ 6 bằng 0,278 và 0,167. Chênh hai hiệu 0,111 có khoảng bootstrap 95% [−0,066, 0,283]. Điểm câu gốc đóng góp phần lớn chênh H0. Khi [tra lại](lookup.json) bằng hash chính xác nội dung P, H trên 392.702 dòng train tại đây, **0/1.986 ô chéo** có bản ghi khớp. Không thể điền nhãn thật cho chúng bằng cách nhìn nhãn ban đầu. Bản xuất V9 còn thiếu logits riêng từng ô chéo. V10 dùng nhóm mới với quy tắc nghĩa xác định trước.

## 2. Phép thử trên các dự đoán V8

**Thử sửa đầu ra.** Lấy z gồm ba logits, trừ trung bình ba số trên từng câu. Học z+b hoặc z+zA+b bằng cross-entropy trung bình cộng 0,005 lần tổng bình phương tham số điều chỉnh. Năm fold cố định bằng hash nhóm premise, học trên bốn phần và chấm phần còn lại. Lặp theo từng seed, giữ nguyên mạng. Đây là học bộ hiệu chỉnh trên selector có kiểm tra ngoài fold, không phải đánh giá độc lập. [Kết quả từng seed](v8_readout.csv) · [Mã](v8_output.py).

| Mô hình và cách đọc | Accuracy | Recall C/H0 | Recall C/H1 | E,N bị gọi là C | NLL ↓ |
|---|---:|---:|---:|---:|---:|
| 8 KD gốc | 83,25% | 80,00% | 91,70% | 7,54% | 0,558 |
| 6 KD gốc | 75,65% | 58,23% | 87,85% | 8,92% | 0,702 |
| 6 KD thêm bias | 76,28% | 64,34% | 89,29% | 11,19% | 0,676 |
| 6 KD affine | 76,13% | 62,57% | 89,05% | 10,73% | 0,586 |

Đổi bias giúp khoảng 6,10 điểm phần trăm recall H0 nhưng tăng 2,27 điểm tỷ lệ gán nhầm C. Với affine, xác suất theo NLL khá lên rõ hơn accuracy. Độ tin cậy xác suất và chất lượng chọn nhãn là hai câu hỏi khác nhau.

**Thử cùng mức báo sai.** Xét m = z_C − max(z_E,z_N). Trong mỗi nhóm H và seed, lấy ngưỡng theo thứ tự m trên E,N để tỷ lệ nhận nhầm C không vượt trần. Chấm tỷ lệ C thật vượt ngưỡng. Dùng dấu lớn hơn nghiêm ngặt để xử lý hòa. Ngưỡng được xác định bằng nhãn ngay trên mẫu đo như khi đọc đường ROC. Không dùng ngưỡng này để triển khai. [Mã](fixed_fpr.py) · [Số đầy đủ](v8_fpr.csv).

| Trần báo sai | H0, 8 KD → 6 KD | H1, 8 KD → 6 KD | Chênh mức giảm H0 trừ H1, điểm % [95%] |
|---|---|---|---|
| 5% | 75,34 → 48,76 | 86,16 → 62,94 | 3,36 [−6,28, 18,26] |
| 10% | 85,14 → 63,37 | 91,34 → 80,99 | 11,42 [3,28, 20,61] |
| 15% | 90,04 → 71,33 | 93,38 → 88,81 | 14,14 [7,97, 18,86] |

Tại 10%, chênh H0 là **21,77 điểm** [17,52, 26,79]. H0 có 415 C và 1.109 E/N. H1 có 277 C và 199 E/N. Bootstrap ghép cặp 1.500 lượt trên 1.896 nhóm premise, lấy lại ngưỡng trong từng lượt, giữ ba seed chung. Khoảng này mô tả biến thiên theo câu có điều kiện trên các mạng đã học, chưa hiệu chỉnh nhiều so sánh. Chênh lệch theo dấu phủ định phụ thuộc trần. Không suy ra từ phủ định gây ra lỗi. Một dịch chuyển hằng số của m giữ nguyên thứ tự, nên riêng nó không thể xóa chênh này. Một đầu đọc khác trên vector 768 chiều vẫn có thể làm được.

## 3. Bộ hoán đổi có nhãn

Ví dụ đầu tiên của bộ thật, cùng nói về một buổi hòa nhạc, một thời điểm bắt đầu.

| Tiền đề | H₁. The concert started at 1 a.m. today. | H₂. The concert started at 4 a.m. today. |
|---|---|---|
| The concert began at exactly 1 a.m. today. | E | C |
| The concert began at exactly 4 a.m. today. | C | E |

Thay started bằng did not start làm E và C đổi chỗ. Với P là Ada chơi violin hôm qua, H là Ben chơi violin hôm qua, cả H lẫn phủ định của H đều chưa biết, nhãn N. Không áp đặt thế giới đóng. Với trận đấu, ghi rõ chỉ có một người thắng. Với đua, hai người về đích theo thứ tự được nêu, cùng cuộc đua. Với khóa, giả định hai trạng thái loại trừ nhau cùng lúc.

- 6 họ gồm giờ, trạng thái, thứ tự, vai trò, thiếu thông tin với P khẳng định và với P phủ định. Mỗi họ có 8 biến thể, mỗi biến thể hai cách nói H. 48 khối, 96 lưới, 384 câu khác nhau. 160 C, 160 E, 64 N. 96 tiền đề không trùng MNLI train sau chuẩn hóa chữ thường và khoảng trắng. Đảo vai và thứ tự giữ nguyên túi từ ở từng phía. Tên và từ có thể lặp giữa các họ.
- Nhãn sinh từ quy tắc logic, được kiểm tra chéo bằng cách đọc từ trong chuỗi ở tests.py. Chưa được người gán nhãn độc lập. Các ví dụ có thể có cách hiểu khác ngoài giả định. Không dùng 384 câu như 384 quan sát độc lập, không coi đây là bộ chuẩn mới. [Dữ liệu](grids.jsonl) · [Trình tạo](design.py).
- Đúng cả nhóm, ký hiệu All4, đòi hỏi cả bốn nhãn argmax đúng. Với một phía cố định, cả hai nhãn đều xuất hiện nên chỉ đọc P hoặc chỉ đọc H không thể đạt All4. Tính thêm đúng từng ô, theo nhãn, sai C, và biên nhãn đúng trừ đối thủ lớn nhất. Hai biến thể phủ định cùng khối chia sẻ P.
- Với các lưới có C, s = z_C − (z_E + z_N)/2. Lấy trung bình s trên ô C trừ trung bình trên hai ô còn lại, chia độ lệch chuẩn s của model trên selector gốc. Đảo dấu khi C nằm ngoài đường chéo. Không tính cho nhóm không có C. Cột positive_direction_pct trong metrics dùng hiệu giữa đúng hai lớp hiện diện, chỉ để đọc thứ tự, có sử dụng nhãn. Không so trực tiếp trị số này với I của V9.

## 4. Đầu đọc và kết quả CPU

Hai câu ghép thành token IDs [B,L]. Encoder trả [B,L,768]. Tách vị trí đầu được h [B,768]. Khi tắt dropout, u = tanh(Wh+b) có 768 chiều. z = Vu+c có 3 chiều. Đầu gốc chọn argmax z. Cách đọc khác cố định mạng, lần lượt lấy z, h hoặc u làm đầu vào cho hồi quy ridge tới ba cột one-hot. Mọi đầu đọc dùng cùng tập ví dụ trong từng phép đo. Đây là phép kiểm tra xem nhãn có thể được đọc tuyến tính đến đâu. Không có gradient cập nhật RoBERTa.

Trừ trung bình X,Y trên phần học. Với dữ liệu đánh giá T cũng trừ trung bình X, dự đoán là T Xᵀ(XXᵀ+λI)⁻¹Y cộng trung bình nhãn. λ = 0,01 tr(XXᵀ)/min(n,d), tối thiểu 10⁻⁹. Có ba chiều so với 768 chiều nên dung lượng khác nhau. Không diễn giải chênh lệch như lượng thông tin tuyệt đối.

**Phép chính trên CPU** dùng 768 cặp MNLI từ fit của pilot CPU, 256/nhãn lấy theo hash cố định, không dùng nhãn tổng hợp khi học. Model nli-roberta-base công khai được giữ nguyên hoặc chỉ giữ 8/6 tầng đầu kèm classifier cũ, chưa phục hồi. Đây là mô phỏng cắt tức thời riêng với V8.

| Mô hình CPU | Gốc đúng từng câu | Gốc All4 | Đọc z | Đọc h | Đọc u |
|---|---:|---:|---:|---:|---:|
| 12 tầng | 263/384 | 34/96 | 35/96 | 39/96 | 40/96 |
| Cắt còn 8 | 160/384 | 0/96 | 2/96 | 10/96 | 11/96 |
| Cắt còn 6 | 64/384 | 0/96 | 0/96 | 4/96 | 8/96 |

Mô hình vừa cắt 8 chọn E cả 384 lần, bản 6 chọn N cả 384 lần. Dù vậy, đổi đầu đọc cứu được một số nhóm. Ở 6 tầng, 7/8 nhóm được đầu đọc u làm đúng là trạng thái khóa. Ở 12 tầng, 40 nhóm đúng của u gồm 16 giờ, 16 trạng thái và 8 thứ tự. Không nhóm nào về vai trò hay thiếu dữ kiện qua được. Đầu gốc 12 cũng chỉ đúng 1/16 nhóm thứ tự và 0/16 nhóm vai trò. Mô hình gốc đã có điểm yếu này.

**Phép thăm dò thứ hai** học trên năm họ tổng hợp, chấm họ thứ sáu chưa dùng rồi gộp sáu lượt. Mỗi lượt 320 học, 64 chấm. Đầu u của bản đủ lớp đạt 54/96, so với 40/96 khi chỉ học MNLI. Bản cắt 8 đạt 24/96, bản cắt 6 đạt 3/96. Không coi đây là cải thiện từ một phương pháp huấn luyện. Nguồn, số nhãn và phân bố khác nhau. Đối chứng hoán vị nhãn theo cả lưới 100 lượt cho u lần lượt trung bình 6,92, 2,62 và 1,53 nhóm. Riêng 6 tầng, 3 nằm trong dải phân vị 0–6 của đối chứng. Không kết luận 6 đã học được quy tắc trên phép này. Đây là kiểm tra độ nhạy mô tả, không phải p-value.

Hai bản 8 tầng của pilot cũ đã phục hồi ngắn bằng CE hoặc KD đều đúng 224/384 và 16/96 với đầu gốc. Chúng khác nguồn và mặt cắt V8. [Điểm CPU](pilot_metrics.csv) · [Phân họ](pilot_native_summary.csv) · [Đọc từ MNLI](natural_metrics.csv) · [100 đối chứng](shuffles.csv).

## 5. Quy tắc đọc kết quả PC đã khóa trước khi có số V8 trên bộ mới

1. So các quyết định gốc theo cùng lưới, từng seed và họ. Báo mọi lưới và cả phần F với 12 CE cùng đúng, kèm mẫu số. Nếu nhóm tham chiếu quá ít, chưa kết luận cho họ đó. Không lọc theo việc 6 hay 8 sai.
2. Ưu tiên đầu học từ 768 fit MNLI. Với cùng cách đọc, xem mức tăng All4 của 6 so với mức tăng của 8 và 12, đối chiếu cả error C, N và số cặp thay đổi hai chiều. Đọc z cứu được gợi ý lỗi quyết định. Đọc u hơn z gợi ý chiếu cuối bỏ sót tín hiệu. Đọc h hơn u gợi ý biến đổi bên trong classifier. Kết quả chỉ có trên tập tổng hợp cần xem như phụ thuộc khuôn.
3. Nếu 8 và 12 làm được mà 6 kém cả ở h, u và z qua nhiều họ, chỉ nói tín hiệu khó đọc bằng phép đo này. Cần tách vị trí cắt, mức hội tụ và đầu đọc phi tuyến trước khi nói encoder mất thông tin. Nếu cả hai độ sâu cùng yếu hoặc điểm tương tác tăng mà nhãn không tốt hơn thì dừng hướng loss tương tác.
4. Không chọn loss hay train mới trong V10. Trước thử nghiệm phương pháp cần thêm lưới do người viết độc lập, mốc xác nhận tách theo premise và khuôn, rồi đối chiếu lại các phương pháp gần nhất trong survey.

## 6. Tái lập và giới hạn

Mọi mã nằm trong LABELED_V10. Các bước CPU dùng dữ liệu và mô hình sẵn trong encoder. Dùng Python có tokenizers và pyarrow cho lookup.py và prepare_cpu.py. Dùng Python có NumPy cho tests.py, v8_output.py, fixed_fpr.py, cpu_forward.py, measure.py, diagnose.py, cpu_forward.py --natural, natural.py và perm_control.py, theo thứ tự đó. Để giữ nguyên kết quả đã báo cáo, chạy trong bản sao cùng cấp. Cần nguyên cấu trúc V8, V9 và file ZIP nguồn. Mã NumPy đọc safetensors FP32, kiểm trước với 12 logit vector đã lưu từ model đủ tầng, sai số tuyệt đối tối đa 0,0000023842. Không kiểm độc lập với PyTorch cho từng mạng cắt. Việc tính feature MNLI đầy đủ CPU mất khoảng 234 giây ở máy này, không dùng số đó để suy ra thời gian GPU. Không có bộ cài mới.

**Simple English.** The six-layer model misses more contradictions even when both models have the same false-alarm limit. A different threshold cannot explain the whole gap. We built 96 groups with four known labels each. The public model already fails some role swaps before pruning. We need the saved V8 models to check where the information becomes hard to read.
