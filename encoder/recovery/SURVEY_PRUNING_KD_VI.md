# Từ cắt lớp đến phục hồi bằng KD

## Kết luận về tiền lệ

Đã có các bài chọn kiến trúc dựa trên phục hồi ngắn, dùng KD trong lúc cắt, đo từng dự đoán bị đổi, tăng trọng số KD ở câu teacher làm đúng và tối ưu nhóm yếu. Chưa xác minh một bài trùng toàn bộ giao thức GR2. Đổi model, số bước, ngưỡng hoặc ghép các thành phần chưa đủ chứng minh đóng góp mới.

Trong bản này, “đã đọc” chỉ áp dụng cho các phần ghi dưới đây. Đây là khảo sát bổ sung có chủ đích cho SURVEY.md và READING_LEDGER.json của v2. Không cộng các liên kết mới vào 37 PDF đã lưu. Có nguồn chỉ đọc trên web, chưa lưu PDF hoặc xác minh phiên bản xuất bản cuối cùng. Các số bài khác là tác giả báo cáo, chưa tái lập. Các bài arXiv và bản OpenReview cần kiểm tra tình trạng công bố trước khi trích như bài đã phản biện.

## Quy trình tìm nguồn

Tìm theo cơ chế trên web và chỉ mục toàn văn arXiv, sau đó đối chiếu PDF gốc. Các cụm từ chính gồm “training-aware selection structured pruning”, “recovery aligned layer pruning distillation”, “pruning worst-group compression”, “negative flips NLP model updates”, “backward trust compatibility”, “encoder layer deletion decision flips”, “focal distillation” và “RoBERTa MNLI four layers pruning”. Theo trích dẫn từ ACL Industry 2023 §2 đến Yan và Xie 2021, từ NeurIPS 2021 đến công trình compatibility trước đó. Chưa đi hết mọi tài liệu trích dẫn xuôi. Chọn theo giao nhau với nhiệm vụ, cách cắt, cách phục hồi hoặc thước đo. Không dùng kết quả benchmark khác giao thức để xếp hạng GR2.

## 1 Cấu trúc nhỏ nào có thể học lại tốt

| Nguồn và vị trí đọc | Phương pháp hoặc kết quả liên quan | Hệ quả cho GR2 |
|---|---|---|
| [On the Effect of Dropping Layers of Pre-trained Transformer Models](https://arxiv.org/pdf/2004.03844v3) §3, bảng 2 | Bỏ lớp trước khi học tác vụ. RoBERTa trên MNLI từ 86,44% xuống 86,20% khi bỏ bốn lớp trên. | Phải có baseline giữ tám lớp đầu. GR2 cắt sau khi học tác vụ. |
| [Greedy-layer Pruning](https://arxiv.org/pdf/2105.14839) §3.1 | Mỗi vòng thử bỏ thêm một lớp từ phương án tốt nhất ở vòng trước. Giảm số ứng viên phải xét. | Tám cấu hình định sẵn ở v2 chỉ là mẫu nhỏ trong 495 cách giữ tám lớp. Cần đối chứng tìm kiếm khi đề xuất thuật toán. |
| [From Entropy Rate to Redundancy](https://openreview.net/pdf/eb0a4889e9d9c113f68229536dee7e26cfe33c2f.pdf) §4, bảng 1, bản OpenReview | RoBERTa-base cắt 4/12, dùng chỉ số dư thừa giữa các tầng rồi fine-tune thêm 5 epoch. MNLI 78,40% trước và 78,60% sau theo bảng. | Gần về mô hình, độ sâu và tác vụ. Khác số bước và tập đánh giá. Không tuyên bố 83,18% thắng bài này. |
| [Minitron](https://arxiv.org/pdf/2407.14679) §4, hình 9 | Luyện ngắn các kiến trúc khả thi. Ở nhóm 8B thứ hạng thay đổi đến khoảng 300 bước. | Chọn theo thứ hạng sau luyện ngắn đã có. 100 bước của GR2 phải được kiểm chứng riêng. |
| [DarwinLM](https://arxiv.org/pdf/2502.07780) hình 2, bảng 5 | Tìm kiếm tiến hóa, huấn luyện tăng dần và loại ứng viên. So có và không dùng tín hiệu huấn luyện. Lợi ích rõ hơn sau train dài. | So cùng chi phí với chọn theo accuracy và chọn không luyện. Không nhận ý tưởng sàng lọc nhiều vòng là mới. |
| [Repair Changes Which Layers to Remove](https://arxiv.org/pdf/2610.30552) §7.5, hình 6 | Chọn nhóm lớp có tính đến ánh xạ tuyến tính bù phần đã cắt. Sau 200 bước LoRA, RGS có perplexity trung bình thấp hơn ReplaceMe ở 7/8 cấu hình. | Cách sửa ảnh hưởng lựa chọn. Cần kiểm tra liệu xếp hạng bằng CE có còn đúng nếu cuối cùng dùng KD. |
| [What Breaks and What Comes Back](https://arxiv.org/pdf/2611.00877) phần thí nghiệm chi phí trong kho v2 | Đo thiệt hại và phục hồi theo năng lực của model sinh. Chi phí các lượt thử có thể làm mất lợi ích của chiến lược chọn dữ liệu. | Nếu chạy 8 ứng viên 100 bước và tiếp tục 1 ứng viên thêm 900, tổng là 1.700 bước mỗi seed. Nếu train đủ cả 8 để nghiên cứu thì chi phí thật là 8.000 bước, chưa tính full12. |

## 2 Những gì bị mất khi accuracy phục hồi

| Nguồn và vị trí đọc | Phương pháp hoặc kết quả liên quan | Hệ quả cho GR2 |
|---|---|---|
| [Beyond Preserved Accuracy](https://aclanthology.org/2021.emnlp-main.832.pdf) §3–5 | Đo BERT nén có khớp nhãn dự đoán và phân phối xác suất của bản gốc không. | Giống bản gốc có thể gồm lặp lại lỗi. Tách đúng, sai và mức đồng thuận. |
| [Model Preserving Compression](https://proceedings.neurips.cc/paper_files/paper/2022/file/f8928b073ccbec15d35f2a9d39430bfd-Paper-Conference.pdf) phần prediction correlation | Nén bằng phân rã nội suy và đánh giá tương quan dự đoán với model ban đầu. | Bảo toàn hành vi là mục tiêu đã có trong compression. |
| [Characterising Bias in Compressed Models](https://arxiv.org/pdf/2010.03058) phần đánh giá theo nhóm | Điểm trung bình có thể che mất thiệt hại tập trung trên một số nhóm. | Thống kê theo nhãn và độ dài, báo kích thước nhóm. Các nhóm này chưa xác định năng lực suy luận nhân quả. |
| [Backward-Compatible Prediction Updates](https://proceedings.neurips.cc/paper/2021/file/012d9fe15b2493f21902cd55603382ec-Paper.pdf) phần metrics | Backward Trust Compatibility (BTC) đo xác suất vẫn đúng khi bản cũ đúng. | Retention trong GR2 chính là BTC tính trên từng nhóm. Negative flip rate dùng mẫu số toàn nhóm sẽ khác 1 − BTC. |
| [Accuracy is Not All You Need](https://arxiv.org/pdf/2407.09141) hình 2 | Thử bỏ lớp cuối, WANDA và lượng tử hóa. Dù accuracy không đổi, đúng sang sai có thể bù sai sang đúng. | Đếm riêng lost và fixed. Đếm flip khi nén đã có tiền lệ. |
| [How Divergence Becomes Decision Flips](https://arxiv.org/pdf/2610.00694) hình 2 | Xét thay đổi khoảng cách giữa hai logit đầu. Đổi quyết định phụ thuộc hướng dịch chuyển qua biên. | KL giảm chưa bảo đảm ít câu bị sai hơn. Đo trực tiếp cả hai. Kết quả next-token không tự áp dụng định lượng cho MNLI. |
| [When Compression Scores Cannot Decide](https://arxiv.org/pdf/2608.02940) §2 và §5.2 | Xếp hạng theo rủi ro nhóm lớn nhất. Điểm cục bộ có thể dự đoán sai thứ hạng của cấu hình hoàn chỉnh. | Mục tiêu nhóm yếu nhất trong pruning đã có. Bài dùng KL hoặc chênh lệch loss của mask cố định. GR2 dùng đúng/sai sau học phục hồi. |

## 3 Vai trò cụ thể của KD

| Nguồn và vị trí đọc | Phương pháp hoặc kết quả liên quan | Hệ quả cho GR2 |
|---|---|---|
| [CoFi](https://aclanthology.org/2022.acl-long.107.pdf) §3 | Học mask nhiều mức, khớp đầu ra và trạng thái ẩn, cho phép đổi ánh xạ tầng. | Kết hợp KD và structured pruning đã có. GR2 giữ nguyên chiều ẩn và chỉ bỏ block. |
| [LOOP](https://arxiv.org/pdf/2610.25679) phương trình 7–10 | Student sinh lời giải, teacher cố định hướng dẫn từng token. Bình phương gradient loss KD theo cổng của tầng và tín hiệu biến đổi biểu diễn giúp chọn lớp cắt tiếp. | Đã có cách liên kết trực tiếp KD với chọn lớp. MNLI chỉ cho ba điểm lớp mỗi câu, không có chuỗi sinh như LOOP. |
| [Sirius-Tiamat](https://arxiv.org/pdf/2611.26339) §18, hình 20 | Encoder 28 xuống 16 tầng. Đổi quyết định trên dữ liệu cùng họ từ 44% sau cắt xuống 9,7% với nhãn thật và 8,6% với distillation. Chênh lệch p=0,17. Trên benchmark ngoài họ là 44,4% và 45,0%. | Tiền lệ rất sát. Tác giả đếm mọi quyết định đổi, ngay cả khi sửa lỗi. Họ so hai mục tiêu riêng. GR2 thêm KD vào CE và cần đếm riêng đúng thành sai. |
| [Positive-Congruent Training](https://openaccess.thecvf.com/content/CVPR2021/papers/Yan_Positive-Congruent_Training_Towards_Regression-Free_Model_Updates_CVPR_2021_paper.pdf) bảng 1, phương trình 7 | Focal distillation ưu tiên sample model cũ dự đoán đúng qua hệ số nền cộng hệ số thưởng khi đúng. | gated_kd của v2 là trường hợp hệ số nền bằng 0 ở mức công thức trọng số. Cần ghi nguồn và dùng làm đối chứng. |
| [Regression Bugs Are In Your Model](https://aclanthology.org/2021.acl-long.515.pdf) bảng 3 | Nghiên cứu lỗi mới khi cập nhật NLP. So KL với khớp CLS. Ở MRPC cùng kiến trúc, chỉ số RNF giảm từ 4,17% xuống 1,72% trong cấu hình báo cáo. | Ngay cả khi giữ nguyên kiến trúc vẫn có câu bị mất. Đây là lý do rất cụ thể để có full12 được train tiếp. |
| [Regression-Free Model Updates for Spoken Language Understanding](https://aclanthology.org/2023.acl-industry.52.pdf) §1–3 | Vận dụng focal distillation cho phân loại và gán nhãn token. Giảm negative flips tới 30% tương đối ở phân loại nhưng có thể hạn chế học nhãn mới. | Báo cả số câu sửa được để không thưởng một model chỉ biết bắt chước. |
| [Robust Distillation for Worst-class Performance](https://proceedings.mlr.press/v216/wang23e.html) phần mục tiêu và kết quả trong kho v2 | Thay đổi mục tiêu teacher và student. Teacher có kết quả nhóm tốt hơn không mặc nhiên đem lại student tốt hơn. | Trọng số nghịch tần suất trong retain là trung bình có trọng số, chưa phải tối ưu trực tiếp nhóm tệ nhất. |
| [Robustness Challenges in Model Distillation and Pruning for NLU](https://aclanthology.org/2023.eacl-main.129.pdf) §4, bản lưu v2 | Dùng biến thiên loss qua nhiều mức pruning để điều chỉnh mục tiêu mềm trên NLU. | Cần so với trọng số theo độ khó nếu đề xuất dùng mức thiệt hại để điều chỉnh KD. |
| [Distilling Robustness into NLI Models](https://aclanthology.org/2024.findings-acl.132.pdf) §2 | Ưu tiên ví dụ student làm sai và kết hợp tăng dữ liệu theo miền. | Phân biệt câu khó sẵn với câu chỉ sai sau cắt. |
| [TALAS](https://aclanthology.org/2026.acl-long.1509.pdf) §3 | Lab Linh Ngo Van dùng embedding cuối teacher hướng dẫn các tầng trên student, kèm tự chưng cất và tối ưu ASAM. | Đây là cầu nối với KD biểu diễn. Chỉ thêm khớp tầng khi có lý do từ chẩn đoán. Hiện v2 chỉ khớp ba logit lớp. |

## 4 Chuỗi suy luận từ số liệu của chính GR2

1. Bài toán là thay một encoder đang hoạt động bằng bản nhỏ hơn. Trước đây SciFact nén vector đầu ra. Ở đây giảm số phép tính mỗi lần đọc cặp câu. Đối tượng thay đổi, câu hỏi về giá trị tăng thêm của teacher vẫn giữ nguyên.
2. Pilot 4.000 câu chọn theo mức giảm margin đạt 76,40% còn random 76,90% trên dev, một seed. Chưa có bằng chứng ưu tiên cách này. Không dùng chênh lệch với 83,18% để tính lợi ích vì đã đổi split, dữ liệu và cách cắt.
3. Trên selector, suffix thua even ngay sau cắt nhưng hơn 5,35 điểm sau 1.000 bước. Đây là lý do đo sau phục hồi. Hai ứng viên chưa đủ đánh giá thuật toán search. Với sàn 80,50%, sau 100 bước trung bình chỉ suffix đủ điều kiện. Chọn theo accuracy hay retention đều chỉ có một lựa chọn. Không thể dùng cặp này để chứng minh tiêu chí nhóm tốt hơn.
4. Suffix đạt 83,18% so với 81,50% ban đầu, nhưng entailment từ 87,71% xuống 83,56%. Trong 651 câu entailment, bản gốc đúng 571, suffix đúng 552, 533 và 547. Trung bình hụt 27 câu ròng. Đây là cận dưới trung bình của số câu đúng thành sai. Chưa biết có bao nhiêu câu khác được sửa và có bao nhiêu lỗi do train tiếp. Không kết luận mất năng lực entailment.
5. Đối chiếu theo cùng ID với full12 tiếp tục train. Gọi F là bản 12 lớp ban đầu, C là bản 12 lớp train thêm và S là bản 8 lớp train thêm. Trong các câu F đúng, lập bảng C đúng S sai, C sai S đúng, cả hai sai và cả hai đúng. Báo từng ô bên cạnh accuracy và số câu S sửa được trong các câu F sai. Đây là phép so sánh có đối chứng, chưa phải bằng chứng nhân quả cho từng câu.
6. Nếu có phần mất thêm đáng kể và ổn định, mới đặt câu hỏi liệu phân phối của F có thể bảo vệ những câu đó mà không cản việc học câu F sai. Nếu không thấy, báo kết quả âm và kiểm tra độ ổn định thay vì tự động đưa ra một loss mới.

## 5 Phép thử quyết định

Chốt trước suffix là phương án chính theo kết quả thăm dò, even làm đối chứng kiến trúc. Teacher cố định là F, không phải RoBERTa-large của pilot chọn mẫu. Cùng checkpoint 8 lớp, fit pool, thứ tự batch theo seed, 1.000 updates, optimizer và mốc đo cho CE, CE+KD, CE+gated KD. Code hiện có trong study_core.py và run_study.py. Chưa chạy hay xác minh hiệu quả KD trên GPU v2. Stage Losses mặc định chạy cả panel lớn, không phải lệnh pilot ba nhánh.

Với cùng một câu, z là ba logit. CE lấy −log softmax(zS)[y]. KD thêm 0,5 × T² × KL(softmax(zF/T) || softmax(zS/T)), T=2. Teacher không nhận gradient. Trên logit student, gradient bổ sung là 0,5 × T × (pS,T − pF,T), nhân gate nếu dùng. Student vẫn học nhãn đúng trên mọi câu. Chỉ student cần chạy khi suy luận.

Trước khi giải thích gated KD, đo tỷ lệ teacher đúng trên fit và từng nhóm. Nếu hầu hết đều đúng, gate gần như luôn bật. Nếu ít câu được bật, tổng lực KD giảm. Cần đối chứng KD cùng trọng lượng trung bình và kiểm tra gate ngẫu nhiên cùng tỷ lệ theo nhóm trước khi gán cải thiện cho chọn đúng câu. Hai đối chứng này chưa có trong v2.

So sánh chính là số câu F đúng bị mất dưới CE+KD so với CE ở cùng kiến trúc. Đồng thời báo số câu sửa và accuracy. Nếu KD giảm lost nhưng làm tụt fixed tương ứng, đây là đánh đổi giữa tính nhất quán và khả năng sửa lỗi. Nếu cả hai cùng tốt, kiểm chứng trên dữ liệu độc lập. Tách riêng ảnh hưởng kiến trúc bằng cách tính lợi ích KD trên suffix trừ lợi ích KD trên even. Nếu gần 0 thì chưa có lý do gắn quyết định cắt vào KD. Không dùng selector để tuyên bố điểm cuối. Khóa tiêu chí, kiểm tra trùng premise và dùng tập mới trước khi xác nhận. Không chạy official test.

Tài liệu số liệu đi kèm ở ../evidence/RTX3060_DEPTH_EVIDENCE_2026-12-11/selector_curve.csv và ../evidence/RTX3060_EVIDENCE_2026-11-30/SUMMARY.json. Các seed cũ có phần trùng chuỗi minibatch. Lần xác nhận dùng dải seed tách biệt và báo kết quả riêng. Không suy tính độc lập từ ba lượt cùng checkpoint.
