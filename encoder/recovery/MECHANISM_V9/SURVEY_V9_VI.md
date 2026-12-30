# V9 · Survey theo vấn đề mất quan hệ giữa hai câu sau khi nén

Mục đích là tìm những gì đã được làm đủ gần để loại ý tưởng trùng. Bản này bổ sung hồ sơ đến V8. Mình đối chiếu những đoạn quan trọng trong bài gốc và bản trích từ PDF đã lưu. Các con số thuộc bảng của tác giả, không do GR2 tái lập. Đọc sâu ở đây nghĩa là đã xem mô tả cách làm, thí nghiệm hoặc chứng minh liên quan và giới hạn của chúng. Mình không đánh dấu đã đọc hết mọi trang, phụ lục, mã nguồn hoặc toàn bộ các bài trong chuỗi trích dẫn.

**Đọc trước** các mục 1, 3, 4, 5, 6, 9, 12, 13 và 14. Hai nhóm gần nhất là KD giữ độ bền trên MultiNLI và các phép tách phần tương tác trong mô hình hai đầu vào. Các bài này được đối chiếu lại sau khi đã có kết quả V8. Không dùng các bài tìm sau làm nguồn gốc lịch sử cho V8.

## I. Từ dấu vết trong dữ liệu đến ảnh hưởng của nén

### 1. [Annotation Artifacts in Natural Language Inference Data](https://aclanthology.org/N18-2017.pdf) · NAACL 2018, bảng 2 và phân tích từ
Người viết hypothesis biết trước họ phải tạo một câu thuộc nhãn nào. Cách viết do đó có thể tiết lộ đáp án. Tác giả bỏ premise, học bộ phân loại fastText từ hypothesis. MultiNLI matched đạt 53,9% so với chọn lớp phổ biến 35,4%. Dấu phủ định là một trong nhiều dấu vết. Đây là lý do kiểm tra từng phía riêng. Không thể suy ra mô hình đủ hai câu thật sự dùng mẹo chỉ vì mô hình một câu đoán được.

### 2. [HypoNLI](https://aclanthology.org/2020.lrec-1.846.pdf) · LREC 2020, §2, bảng 1–3
Khai thác mẫu từ kể cả vị trí gián đoạn rồi dùng MLP. Trên MultiNLI matched, đặc trưng mẫu 52,9%, unigram 49,8%, fastText 53,7%. Có thể bỏ vài từ phủ định mà vẫn còn nhiều dấu vết. GR2 kiểm thêm Naive Bayes sau loại dấu, không coi là tái lập HypoNLI.

### 3. [Simple Data Balancing Achieves Competitive Worst-Group-Accuracy](https://proceedings.mlr.press/v177/idrissi22a/idrissi22a.pdf) · 2022, bảng 1 và kết quả nhóm
Họ bắt chéo nhãn với thuộc tính phụ. Riêng MultiNLI dùng no, never, nobody, nothing ở câu thứ hai. Lấy mẫu cân bằng theo nhóm đạt 68,9% ở nhóm yếu nhất, gDRO đạt 78,0% trong cấu hình báo cáo. Điều này dẫn tới hai quyết định. Thử lại chính bốn từ đó và so việc học tương tác với việc cho xem cùng mẫu nhiều hơn. Điểm của GR2 là recall nhãn C trong nhóm, không nhất thiết là điểm nhóm yếu nhất trong benchmark của bài.

### 4. [Debiased Distillation by Transplanting the Last Layer — DeTT](https://arxiv.org/pdf/2302.11187v1) · phương pháp, bảng 1–2
Khởi đầu bằng teacher đã giảm thiên lệch. Chuyển tầng phân loại cuối sang student và ghép biểu diễn trước classifier, nhấn mạnh những mẫu mô hình thiên lệch dự đoán sai. Trong bản v1, MultiNLI trung bình/nhóm yếu nhất là 74,8/70,2 so với SimKD 70,7/64,1. Teacher của GR2 chỉ học CE. Không giả định teacher đó đã loại shortcut. Điểm DeTT do DEDIER báo cáo lại khác bản v1 nên giữ riêng.

### 5. [Using Early Readouts to Mediate Featural Bias in Distillation — DEDIER](https://arxiv.org/pdf/2310.18590v2) · V4/227, §4.1–4.3, bảng 1
Đặt classifier phụ ở tầng sớm. Nếu tầng sớm sai mà tự tin, trọng số của mẫu tăng theo hàm mũ của biên tự tin. Cập nhật trọng số trong quá trình KD. MultiNLI trung bình 80,1%, nhóm yếu 78,9%, so với DeTT 78,9/77,9 trong bảng này. Đây là tiền lệ rất sát. Dùng một tầng nông để xác định câu dễ bị shortcut rồi tăng KD không đủ khác. V9 thử thay đổi đại lượng cần truyền, không chỉ trọng số mẫu.

### 6. [Robustness Challenges in Model Distillation and Pruning for NLU — RMC](https://aclanthology.org/2023.eacl-main.129.pdf) · EACL 2023, §4.1, hình 1, bảng phục hồi
Đo loss một mẫu qua năm mức tỉa, dùng phương sai ước lượng độ khó, điều chỉnh phân phối teacher. Chênh lệch dễ–khó tăng từ 16,1 lên 22,7 điểm khi độ thưa tăng từ 0,4 lên 0,85. Ước lượng nhóm khó đạt 82,8% theo nhãn proxy của nghiên cứu cũ. Đây là lý do không gọi việc phát hiện nhóm khó sau nén là mới. Tỉa trọng số và cắt nguyên block có cơ chế khác nhau.

### 7. [Distilling Robustness into NLI Models with Domain-Targeted Augmentation](https://aclanthology.org/2024.findings-acl.132.pdf) · bản lưu V4/340, bảng 1 và 3
DMU tăng tần suất mẫu student dự đoán sai, DTA bổ sung dữ liệu theo miền. TinyBERT được KD có SNLI-hard 60,02%, DMU 65,94%, nhưng SNLI test từ 80,34 xuống 80,25. Điểm cao hơn trong một nhóm không đảm bảo mọi nhóm khá lên. Thiết kế V9 phải đo cả lỗi mới ở E và N, và tách hiệu ứng tăng số lần xem mẫu.

### 8. [Beyond Preserved Accuracy](https://aclanthology.org/2021.emnlp-main.832.pdf) · EMNLP 2021, bảng 1
BERT 6 tầng cắt rồi fine-tune và Pure KD đều 81,1 trên MNLI-m. Độ đồng ý nhãn với teacher lại là 87,7 và 89,2. Cần phân biệt khớp nhãn, khớp phân phối và tính bền. V8 giữ riêng câu sửa đúng và câu đánh mất. V9 thêm phản ứng khi thay đầu vào.

### 9. [Do Students Debias Like Teachers?](https://arxiv.org/pdf/2510.26038v1) · hình 4–5, bảng 1
Tách hai đối chiếu teacher với student và student có KD với không KD. Tổng hợp qua nhiều backbone và tập, augmentation giảm khoảng cách liên quan đến shortcut ở hai phép đối chiếu lần lượt 4,5 và 1,7 điểm theo báo cáo. Khởi tạo từ teacher chỉ cải thiện 1,2 và 0,2. Cần tách tác động của nén khỏi tác động riêng của KD. Không suy từ đây ra hiệu quả trên checkpoint GR2.

### 10. [An Analysis of Negation in Natural Language Understanding Corpora](https://arxiv.org/pdf/2203.08929) · bảng 3–4
Phân biệt có biểu thức phủ định với trường hợp phải hiểu phủ định mới giải được. Trên QNLI, macro F1 của RoBERTa với câu có phủ định là 0,91, ở mẫu phủ định quan trọng là 0,67. Tập và phép đo khác. H0 của ta chỉ là không trúng bộ dò. Ví dụ trái nghĩa, số lượng và thay thực thể đều có thể gây mâu thuẫn.

## II. Từ sai số một câu đến cách đo quan hệ

### 11. [Unlearn Dataset Bias in NLI by Fitting the Residual](https://arxiv.org/pdf/1908.10763) và [Mind the Trade-off](https://aclanthology.org/2020.acl-main.770.pdf)
DRiFt học mô hình thiên lệch trước, học phần bổ sung bằng kết hợp điểm khi train. Bảng 3, BERT MNLI cùng phân phối từ 84,5 xuống 84,3 với DRiFt-HYPO. Mind the Trade-off dùng xác suất nhãn đúng β của mô hình thiên lệch để điều chỉnh teacher theo lũy thừa 1−β. Cấu hình HANS tăng từ 61,1 lên 69,1, giữ 84,3 trên MNLI-m dev. Cả hai tạo đối chứng quan trọng nếu V9 chỉ hoạt động vì làm yếu các tín hiệu bề mặt.

### 12. [Don't Take the Premise for Granted](https://aclanthology.org/P19-1084.pdf) và [Debiasing NLU Models via Causal Intervention and Counterfactual Reasoning](https://cdn.aaai.org/ojs/21389/21389-13-25402-1-2-20220628.pdf)
Bài đầu đã thay premise bằng premise ngẫu nhiên, điều khiển gradient để hạn chế thông tin chỉ từ hypothesis, và chỉ rõ không có nhãn đáng tin cho cặp thay. Thử nghiệm tổng hợp phụ thuộc mạnh vào hệ số. Bài thứ hai phân tách nhánh hypothesis và nhánh kết hợp theo mô hình nhân quả. Bảng 2, CICR-SUM đưa SNLI-hard từ 80,53 lên 85,83 nhưng SNLI từ 90,53 xuống 90,14. V9 không có dữ liệu can thiệp đã xác minh nhãn nên không gọi phép hoán đổi là bằng chứng nhân quả.

### 13. [Does my multimodal model learn cross-modal interactions? — EMAP](https://aclanthology.org/2020.emnlp-main.62.pdf) · thuật toán 1 và bảng 1
Chấm chéo các đầu vào để chiếu hàm dự đoán về tổng hai hàm riêng. Trung bình hàng cộng trung bình cột trừ trung bình chung. Mạng phi tuyến ở kiểm tra tổng hợp từ 99,0% xuống 53,8% sau phép chiếu. Trên một lưới 2×2, phần dư tại ô đầu bằng một phần tư hiệu chéo. Thống kê V9 gấp đôi phần dư này. Đây là tiền lệ toán học trực tiếp. Công thức trừ chéo tự nó không phải đóng góp mới.

### 14. [Causal Distillation for Language Models](https://aclanthology.org/2022.naacl-main.318.pdf) · DIITO, bảng 1
Đổi trạng thái ẩn giữa các mẫu ở tầng tương ứng của teacher và student rồi khớp đầu ra sau can thiệp. Ở WikiText 0,1B token, 6 tầng, GLUE 75,80 với DistilBERT và 76,67 với DIITO Full. Ý tưởng truyền phản ứng dưới can thiệp đã có. V9 dùng câu đầu vào và đáp ứng chéo của bốn tổ hợp, không yêu cầu ghép vị trí neuron.

### 15. [DISCO](https://aclanthology.org/2023.acl-long.302.pdf) và [Few-Shot KD with Counterfactual Explanations](https://openreview.net/pdf/6fd15bcec3aa1d606c8d318eec7c42e736372b6c.pdf)
DISCO sinh biến thể văn bản, lọc bằng độ trùng từ, phủ định và teacher để hạn chế đổi nhãn theo mẹo. Bảng 1 ghi soft flip trung bình 93,33 ở mẫu đánh giá. Bài thứ hai huấn luyện trên gốc và ví dụ phản thực, với 8 mẫu Amazon Polarity, KD từ 0,671 lên 0,758 khi thêm COD. Đổi dữ liệu đã có thể giúp. Nếu chỉ KD riêng từng ô cũng tốt bằng V9 thì không nhận lợi ích riêng của loss tương tác.

### 16. [Winoground](https://arxiv.org/html/2204.03162v1) và [How to Make Cross Encoder a Good Teacher for Efficient Image-Text Retrieval?](https://arxiv.org/pdf/2407.07479)
Winoground dùng hai ảnh và hai mô tả có cùng từ nhưng đổi quan hệ. CLIP ViT-B/32 có group score 8,00. Họ biết cặp nào đúng, GR2 không có nhãn cặp ghép chéo. CPRD giữ thứ hạng nhóm âm khó thay vì bắt chước mọi điểm, bảng 5 ghi tổng recall 313,2 so với KL 303,3. Chọn ghép chéo và huấn luyện xếp hạng không mới. Trong GR2, hai cặp gốc cùng nhãn và độ thay đổi trên hai chiều cùng tham gia một ràng buộc.

### 17. [A Unified Approach to Interpreting KD via Interactions](https://arxiv.org/pdf/2607.08776v1) và [MINT](https://arxiv.org/pdf/2612.07069)
Bài đầu phân rã tương tác giữa các biến đầu vào. Penalty CIP ở công thức 5 giảm độ lớn tương tác phức tạp, hình 8 báo cải thiện ở phần lớn cấu hình sinh. Không phải cứ giữ mọi tương tác là tốt. MINT dùng tích song tuyến tính hai phép chiếu ảnh và chữ để khớp hướng thay đổi trong quá trình chưng cất tập dữ liệu. Flickr30K với 100 cặp tổng hợp đạt IR@10 54,2. Hai bài chặn tuyên bố chung rằng chưa ai distill interaction. Bài toán còn lại là giữ có chọn lọc một phản ứng cụ thể bị mất khi giảm độ sâu của cùng encoder.

## III. Những cơ chế khác từng mới dừng ở sàng lọc, nay xem kỹ thêm

Mã V4/k trỏ tới PRIOR_V4/focus/k.txt và PDF tương ứng. Các bài dưới đây là các nguồn để giới hạn tuyên bố. Trạng thái hội nghị của các preprint không được suy từ header của bản thảo.

| Bài | Cơ chế, kết quả và hệ quả cho V9 |
|---|---|
| [Understanding Performance Collapse via Decision Representation Transitions](https://arxiv.org/pdf/2605.07271) · V4/100, §3–4.3.3 | Dùng chênh xác suất đáp án đúng và đối thủ, phân bố lựa chọn qua tầng và pruning lặp. Trong cấu hình của bài, ở 37,5% có phục hồi một phần, từ 40,6% xuất hiện giới hạn. Không chuyển ngưỡng này sang RoBERTa. Hai mốc V8 chưa đủ suy ra 6 lớp thiếu năng lực vĩnh viễn. |
| [Gradient Knowledge Distillation](https://arxiv.org/pdf/2211.01071) · V4/110, công thức 6–7, bảng 1 | Khớp gradient chuẩn hóa theo CLS qua ánh xạ tầng và thêm ghép hidden state. MNLI-m 82,9 so với vanilla KD 82,2 với biến thể GKD. Có tiền lệ dạy độ nhạy, nhưng đạo hàm tại một điểm khác thay đổi hữu hạn giữa các cặp. |
| [AD-KD](https://aclanthology.org/2023.acl-long.471.pdf) · V4/129, bảng 1 | Integrated Gradients, chọn chiều quan trọng và khớp tầm quan trọng token cho nhiều nhãn. MNLI-m test 83,1 so với 82,7 vanilla KD. Không được đồng nhất attribution của một token với tương tác hai đầu vào. |
| [Rethinking Selective KD](https://arxiv.org/pdf/2602.01395) · V4/28, bảng 1–2 | Tách chọn vị trí, lớp và mẫu. Chọn 20% vị trí theo entropy student đạt 64,8 so với full KD 64,4 trong cấu hình tác giả. Không mặc định chọn mẫu theo độ khó là mới. |
| [Task-Preserving KD](https://arxiv.org/pdf/2609.39338) · V4/199, định lý 1, bảng 1 và 3 | Student có thể đã tách nhãn đúng tốt hơn teacher. Khớp toàn bộ KL có thể xung đột với bảo vệ từng biên. Thử nghiệm cập nhật có điều kiện ở CE20 và CE60 có lợi trên 16/16 cặp ở mỗi trạng thái. Không suy ra tăng accuracy MNLI. Gợi ý chỉ phạt thiếu hụt, không kéo student mạnh hơn quay về teacher. |
| [Layer-wise Curriculum Learning](https://aclanthology.org/2026.emnlp-main.2259.pdf) · V4/381, bảng 1 | Học từng đoạn, đóng băng dần và cập nhật cache. BERT 6 tầng đạt MNLI 82,2 so với MiniLM 83,0 ở 160 và 360 GPU-giờ theo bảng. Tốc độ học và chất lượng cuối có thể khác. |
| [ReCal](https://arxiv.org/pdf/2610.11332v2) · V4/52, bảng 1 | Hiệu chuẩn lựa chọn kênh trước quá trình phục hồi. Qwen3-8B, trung bình sau OPD 38,7 so với Wanda 35,5. Không loại được giả thuyết cấu trúc khởi tạo chi phối khả năng phục hồi của V8. |
| [Positive-Congruent Training](https://arxiv.org/pdf/2011.09161v3) · công thức 7 | Trọng số của khoảng cách bằng α cộng β khi model cũ đúng. Đặt α bằng 0 cho ra logic gated. V8 không phát minh cách gate. |
| [As easy as PIE](https://aclanthology.org/2025.findings-naacl.364.pdf) · §2–4 | So nhãn đa số qua nhiều khởi tạo sau pruning. Số bất đồng thay đổi theo kiến trúc, mức và cách tỉa. Chín bản 6 tầng của V8 chia sẻ khởi tạo, không phải chín phép thử độc lập. |

## IV. Phần trùng và khoảng trống

Đã có đo nhóm phủ định, học theo độ khó khi nén, tăng KD ở nhóm yếu, ghép chéo đầu vào, phân rã tương tác và distill đáp ứng sau can thiệp. Ba công trình cần đặt sát nhau nhất là DEDIER, EMAP và DIITO. DMU là đối chứng chọn mẫu. DISCO là đối chứng tạo dữ liệu. CIP đưa ra một phản biện với việc cố giữ tất cả tương tác.

Điều mình chưa thấy được kiểm tra trực tiếp trong các đoạn đã đọc là dùng **độ biến động khi học tiếp mà giữ nguyên số tầng để xác định phần đáp ứng kết hợp tối thiểu cần phục hồi sau cắt**, chỉ phạt khi student thấp hơn phần ổn định đó. Một khi đổi ngân sách hay cách chuẩn hóa mà kết quả mất đi, không được kết luận đã tìm ra cơ chế chung. Cần tra tiếp functional ANOVA, effect matching, modality synergy, difference-in-differences distillation, distillation for structured pruning, regularization under output drift. Không có chứng minh về tính mới.

## V. Phạm vi và khả năng truy lại

Các hướng truy nguồn đã dùng gồm hypothesis-only → annotation artifacts → phương pháp loại bias, RMC → nhóm dễ và khó, DEDIER → DeTT → chia nhóm MultiNLI, KD can thiệp → DIITO và counterfactual augmentation, tương tác hai đầu vào → EMAP, Winoground, CIP, MINT. Đây là cả liên hệ phương pháp lẫn trích dẫn. Không khẳng định mọi mũi tên là trích dẫn trực tiếp. Đã đối chiếu bản lưu và nguồn công khai, không tải mã lạ để chạy. Danh mục chưa đọc đủ ở THIEU_PDF.md và CAN_DOC_THEM.csv. Không cộng các lượt đọc này với 601 dòng cũ thành tổng paper khác nhau.
