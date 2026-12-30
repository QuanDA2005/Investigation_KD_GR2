# GR2 · Khả năng thay thế sau khi cắt lớp

V8 · 29/12/2026 · Đọc SURVEY_VI.md để tra 31 paper. CHAY_VI.md dành cho PC. Phạm vi là MNLI nội bộ, chưa đụng official test. Đây là phân tích và thiết kế kiểm chứng, chưa phải thuật toán đã chứng minh mới.

## 1. Vấn đề và lựa chọn

Một hệ thống đã có encoder 12 lớp. Ta muốn thay bằng encoder nhẹ hơn. Nếu một khách hàng hỏi lại loại câu model cũ xử lý tốt, model mới sai thì tăng accuracy ở chỗ khác chưa chắc bù được. Trường hợp này có ý nghĩa khi bảo toàn hành vi là yêu cầu của ứng dụng. GR2 chưa có ngưỡng chấp nhận từ bên triển khai.

Hai việc khác nhau cần chứng cứ riêng. Thứ nhất, cắt lớp có làm mất nhiều câu đúng hơn việc tiếp tục học cùng số bước với đủ 12 lớp? Thứ hai, trên đúng cấu trúc bị cắt, KD có giảm phần mất đó mà vẫn sửa được lỗi cũ? Nếu cả hai hiệu ứng đều rất nhỏ, không có lý do để thiết kế thêm một loss phức tạp ở mức nén ấy.

**Quyết định.** Giữ 8 lớp đầu làm mốc thực dụng. Thử 6 lớp đầu để tìm xem lợi ích của KD có phụ thuộc độ nén. Chưa tiếp tục V6 hay tự động tăng KD trên các mẫu khó. 6 lớp có lý do từ [On the Effect of Dropping Layers](https://arxiv.org/pdf/2004.03844v3), còn lợi ích ở quy trình cắt sau fine-tune cần đo. Chỉ đáng chạy nếu bài toán còn muốn giảm tài nguyên thêm. Khi mục tiêu chỉ là 8 lớp, báo cáo kết quả hiện tại và ưu tiên xác nhận độc lập.

## 2. Pipeline thực tế

MNLI nhận premise và hypothesis, phân loại 3 quan hệ. Fit gồm 40.000 cặp. Selector có 2.000 cặp, 1.896 nhóm premise. Một batch nhỏ có token IDs và mask [4,192] lúc train. RoBERTa cho hidden states [4,192,768], head lấy vị trí đầu và trả logits [4,3]. Tích lũy 8 batch cho mỗi optimizer step. AdamW, lr 2e-5. Ba mốc cần gọi đúng tên.

- F là RoBERTa-base đã học CE 3.000 bước. Đây là mốc giả định đang triển khai và teacher cố định. F đúng 1.630/2.000. Các lượt này không dùng RoBERTa-large làm teacher.
- C (F+) là F học tiếp CE 1.000 bước, giữ cả 12 lớp. Nó đo phần thay đổi do học tiếp theo đúng quy trình CE.
- S giữ 8 lớp đầu, bỏ khối 9–12. Cùng chiều 768 nên đầu ra khối 8 đi thẳng vào head cũ. Mỗi nhánh bắt đầu lại từ F vừa cắt, sau đó cập nhật toàn bộ student 1.000 bước. Even bỏ 2, 5, 8, 11. Hai cấu trúc 8 lớp đều có 96.296.451 so với 124.647.939 tham số, giảm 22,75%. Chỉ S chạy khi suy luận.

Ký hiệu z là 3 logits của student, p=softmax(z), q=softmax(z/T), t=softmax(z_F/T), T=2. Hàm loss thực trong study_core.py là

    CE = −log p[y]
    L = mean(CE + 0.5 × g × T² × KL(t || q))
    dL/dz trên một mẫu trước chia batch = p − onehot(y) + 0.5 × g × T × (q − t)

Với CE, g=0. Với KD, g=1. Với Gated KD, g=1 khi F dự đoán đúng, còn lại bằng 0. Cả ba đều học nhãn thật trên mọi mẫu. Chỉ gradient của nhánh KL bị tắt. Gate bật ở 93,2275% fit, vì vậy KD và Gated KD chỉ thay tín hiệu trực tiếp trên 6,7725% fit. Chưa chứng minh đây là nguyên nhân kết quả hai nhánh gần nhau. Đây là biến thể của [focal distillation](https://arxiv.org/pdf/2011.09161v3), không nhận là loss mới.

## 3. Kết quả đo lại từ từng dự đoán GPU đã lưu

F đúng rồi M sai là mất (L). F sai rồi M đúng là sửa (G). NFR = L/2.000. Nếu chia cho 1.630 thì phải ghi là tỷ lệ mất có điều kiện. Accuracy(M) = (1.630 − L + G)/2.000. Dưới đây là trung bình seed 42, 73, 101 ở bước 1.000, nên số câu có phần thập phân.

| Bản thay | Accuracy | Mất | Sửa | NFR | NFR trừ C, điểm % |
|---|---:|---:|---:|---:|---:|
| C 12 CE | 83,317% | 71,33 | 107,67 | 3,567% | 0 |
| Suffix 8 CE | 83,050% | 78,00 | 109,00 | 3,900% | +0,333 |
| Suffix 8 KD | 83,167% | 76,67 | 110,00 | 3,833% | +0,267 |
| Suffix 8 Gated KD | 83,317% | 75,67 | 112,00 | 3,783% | +0,217 |
| Even 8 Gated KD | 77,900% | 168,33 | 96,33 | 8,417% | +4,850 |

**Đọc dòng Gated KD.** So với C, mất thêm 4,33 câu và sửa thêm 4,33 câu. Đây là chênh lệch ròng khi cùng so với F. Nếu trực tiếp so C với S cùng seed, mỗi chiều có 70,67 câu đổi từ đúng sang sai. Mốc +0,483 điểm % của V7 dùng các cặp khác seed và bản tham chiếu khác. Không dùng lẫn ba phép tính.

So với CE 8 lớp, Gated KD tăng 0,267 điểm % accuracy, khoảng bootstrap 95% [−0,283, +0,806]. NFR giảm 0,117 điểm % [−0,509, +0,283]. So với C, chênh NFR từng seed là −0,40 / +0,35 / +0,70 điểm %, trung bình +0,217 [−0,403, +0,869]. Không đủ chứng cứ xác nhận thắng CE hay tương đương 12 lớp. Khoảng chứa 0 vẫn cho phép thiệt hại có ý nghĩa ứng dụng.

## 4. Ba phép thử rẻ quyết định hướng tiếp

1. **Dừng sớm.** Suffix Gated ở 100→1.000 bước tăng 80,80→83,32%. Trong 1.630 câu F đúng, 63,33 câu sai ở bước 100 được sửa lại, 34 câu đúng lúc 100 chuyển sai, 41,67 sai ở cả hai mốc. Cùng lúc C mất 60,67→71,33. Dừng ở 100 kém trên cả accuracy và giữ câu đúng của Suffix. Chỉ có hai mốc, không biết 400 hay 700 ra sao.
2. **Độ chắc của F.** Chia 1.630 câu F đúng theo khoảng cách logit nhãn đúng với đối thủ mạnh nhất thành 5 nhóm bằng nhau. 326 câu có biên nhỏ nhất chiếm 56,33/75,67 lỗi Gated, nhưng C cũng mất 56/71,33 tại đây. Tập trung nhiều lỗi tuyệt đối chưa xác định phần lỗi tăng thêm do thay quy trình. Hai tập lỗi có thể khác ID.
3. **Rủi ro sai và lợi ích của KD.** Dùng CE ở bước 100 của seed j xếp hạng 1.630 câu F đúng theo margin student từ thấp lên. Đánh giá cùng ID ở bước 1.000 của seed k khác j. So CE và Gated ở k trên cùng câu. Có 6 cặp có thứ tự. Đây là mô phỏng chẩn đoán trên selector, hoàn toàn không huấn luyện bằng các ID này.

| Số câu student yếu nhất | CE sai | Gated sửa được so với CE | Gated làm sai thêm | Chênh số câu đúng |
|---|---:|---:|---:|---:|
| 50 | 23,50 | 3,17 | 3,17 | 0 |
| 100 | 37,67 | 6,83 | 6,83 | 0 |
| 200 | 55,67 | 10,83 | 10,00 | +0,83 |
| Cả 1.630 | 78,00 | 19,00 | 16,67 | +2,33 |

100 câu chứa khoảng 48,3% trong 78 lỗi CE cũ. Chênh số đúng Gated−CE trong 100 câu dao động từ −7 đến +5 tùy cặp. KD thường sửa 6,50 và làm sai thêm 7,00. Dùng thứ hạng margin C trừ thứ hạng S ở bước 100 để lấy 100 câu có độ tụt lớn nhất chỉ bắt được 3 lỗi CE về sau. Hạ ưu tiên quy tắc này. Đừng diễn giải các số trên là hiệu ứng của việc tăng trọng số 100 mẫu train. Chưa làm can thiệp ấy.

## 5. Bước có thể dẫn tới phương pháp

Đặt E(d,o) = NFR(S_d,o) − NFR(C). Tại cùng độ sâu, E(d,KD) − E(d,CE) đúng bằng NFR(S_d,KD) − NFR(S_d,CE). Mốc C triệt tiêu. Có C giúp quyết định có nhu cầu sửa lỗi, không tự tạo ra thuật toán. Tương tự, trừ rủi ro C trong loss với hệ số cố định không làm thay đổi gradient.

Phép thử chính V8 là [Gate−CE ở 6] − [Gate−CE ở 8], tính riêng với NFR và accuracy. NFR âm nghĩa là gate giảm tỷ lệ mất câu đúng nhiều hơn ở 6 so với ở 8. Xem thêm chênh tuyệt đối tại 6 vì tương tác âm vẫn có thể xảy ra khi cả hai đều bị hại. KD thường làm đối chứng. Có thể dừng sau pilot nếu sai quy trình hoặc tài nguyên không cho phép, không chọn seed theo điểm. Chưa có kết quả 6 lớp. C (12 CE) là đối chứng không cắt. Không dùng nó để tuyên bố đã tách hoàn toàn tương tác giữa kiến trúc và loss khi thiếu 12 KD.

Nếu 6 CE đã ổn, dừng phát triển loss. Nếu 6 CE còn mất nhiều câu nhưng Gated phục hồi mà không làm giảm accuracy, xác nhận lại trên dữ liệu độc lập trước khi phức tạp hóa. Nếu cả hai đều không sửa được và chi phí triển khai thực sự cần 6 lớp, thử can thiệp sau.

**Giả thuyết có thể bác bỏ.** Một nhóm dễ sai khi nén có thể học tốt hơn từ nhãn thật, trong khi một nhóm khác cần phân phối teacher. Để phân biệt, dành riêng một phần train theo premise trước cả warmup mới. Trên phần này tạo bốn nhóm theo C và S sau học ngắn đúng/sai trong các mẫu F đúng. Chia thành phần can thiệp và phần đo độc lập. Từ cùng một trạng thái S và optimizer, cùng mini-batch và RNG, lần lượt chỉ bật KD cho một nhóm, hoặc chỉ tăng CE, hoặc dùng trọng số ngẫu nhiên cùng tỷ lệ, hoặc giữ CE. Đo ảnh hưởng lên **cả bốn nhóm** trên phần đo, tính thêm mọi câu F sai có thể được sửa hoặc bị bỏ lỡ. Đảo fold, lặp seed. Chưa lấy gradient giống teacher làm đại diện cho lợi ích.

Chỉ khi tác động khác nhau và lặp lại giữa các nhóm mới xây quy tắc phân bổ tín hiệu dựa trên lợi ích quan sát, khóa quyết định trước khi đo trên phần xác nhận. Khi đó cần so với JTT/DMU, focal distillation, MSE, RW-KD, tăng số bước CE tương đương chi phí và Gate cố định. Nếu thứ hạng lợi ích đổi theo seed hoặc CE tăng trọng số cũng đạt như vậy, bác bỏ nhu cầu. Đây là đề xuất kiểm tra cơ chế, chưa viết trainer cho nhánh điều kiện này. Phải rà thêm intervention-based data valuation, bilevel reweighting và group-wise distillation trước khi nhận đóng góp.

## 6. Độ tin cậy và tái lập

Mọi số ở phần 3–4 là exploratory. Bootstrap theo 1.896 premise, lấy lại 4.000 lần có hoàn lại, ghép cặp model trên cùng mẫu rồi trung bình seed, giữ nguyên model. Khoảng percentile mô tả bất định do lấy mẫu, chưa bao quát train mới hay hiệu chỉnh nhiều so sánh. Các lượt cũ dùng seed + step, có lặp chuỗi batch. Đổi seed khi xếp hạng vẫn dùng cùng ID, sáu cặp phụ thuộc. Selector cũ dùng nhiều lần. Chưa dùng reserve V5, dev mới hay official test.

Trong cây v2 chạy python -B COMPAT_V8/audit.py rồi python -B COMPAT_V8/benefit.py (nạp screen.py). Cần REP_V3/audit_logits.py, REP_V3/v2_lock.json và evidence/KD_1798316466264687000/GR2_KD_SEND_3seeds_1798316466264687000.zip. SHA-256 ZIP là 862135bfaf80dad51ce9bc220c15145cf146483d769754348b77d5ebdb6992a8. Kiểm CRC, hash dự đoán, thứ tự ID và nhãn. Các bảng đã có được so trùng khi chạy lại. scores, paired, trajectory, margin là kết quả chính. screen và states đo lỗi so với C. benefit đo sửa và mất so với CE. Các tệp mean là trung bình theo kiểu ghép.

In simple English. A smaller model may reach the same accuracy and still lose old correct answers. We measured those losses against an unpruned update. Early mistakes predicted later errors, but the hardest 100 cases showed no net gain from gated KD on average. We will test whether stronger compression changes the value of KD. We have not established a new training method.
