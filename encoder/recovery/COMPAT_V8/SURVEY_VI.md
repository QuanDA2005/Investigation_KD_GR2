# GR2 V8 · Sau khi nén, những dự đoán đúng nào bị mất?

Rà soát có trọng tâm ngày 29/12/2026. Trọng tâm là encoder phân loại sau structural pruning, đối chứng học tiếp không nén, và vai trò KD. Các kết quả dưới đây thuộc từng paper. Không xếp hạng chúng cùng điểm nội bộ của GR2.

## Kết luận từ literature

Ba ý đơn giản đã có tiền lệ trực tiếp. Đếm câu đổi đáp án sau nén đã có PIE. Chỉ truyền phân phối teacher khi teacher đúng nằm trong họ focal distillation. Tối ưu accuracy với giới hạn thay đổi và học trọng số KD theo từng mẫu cũng đã có. Điểm còn đáng kiểm tra là quyết định khi nào cần can thiệp sau cắt, so với biến động của cùng một lần học tiếp giữ nguyên độ sâu. Đây là câu hỏi thực nghiệm, chưa phải tuyên bố mới.

## 1. Nén và thay đổi hành vi

| Công trình và nơi đối chiếu | Đầu vào → cách làm → kết quả | Hệ quả với GR2 |
|---|---|---|
| [On the Effect of Dropping Layers, v3](https://arxiv.org/pdf/2004.03844v3) · bảng drop top | Transformer pretrained → bỏ khối trên cùng → học tác vụ. RoBERTa MNLI 12/8/6 lớp đạt 86,44/86,20/84,44%. | Có lý do kiểm tra 6 lớp khi 8 gần bão hòa. Thứ tự của ta là fine-tune trước, cắt sau. Không lấy điểm paper làm chuẩn thắng thua. |
| [Characterising Bias in Compressed Models, v2](https://arxiv.org/pdf/2010.03058v2) · bảng 2 | Nhiều model gốc và nén → tìm bất đồng giữa dự đoán tổng hợp → kiểm tra phần dữ liệu đó. Độ chính xác trên nhóm CIE thấp hơn đáng kể. | Báo cáo theo từng mẫu có tiền lệ. Bất đồng còn chứa sửa sai và đổi từ một nhãn sai sang nhãn sai khác. |
| [Going Beyond Classification Accuracy Metrics in Model Compression, v2](https://arxiv.org/pdf/2012.01604v2) · §3–4 | Nén mạng ảnh với regularization và loss bắt chước đầu ra. Trên các cấu hình thử, số CIE giảm tới 4,1 lần. CE kết hợp MSE đồng trọng số đã rất cạnh tranh. | Nếu đề xuất loss giữ hành vi phải so cả logit MSE đơn giản. CIE không cùng định nghĩa với lỗi đúng→sai. |
| [As easy as PIE, NAACL Findings 2025](https://aclanthology.org/2025.findings-naacl.364.pdf) · §2–4 | BERT/BiLSTM, kể cả SNLI → 8 cách tỉa trọng số, 5 mức, 30 khởi tạo → so nhãn đa số giữa hai họ model. 9.840 lượt tính cả mốc gốc. Các mẫu bất đồng thường dài và phức tạp hơn. | Gần ở NLP và thay đổi theo mẫu. Phải tách phiếu đa số khác nhau với một cặp checkpoint thật đang được thay thế. |
| [Robustness Challenges in Model Distillation and Pruning for NLU, EACL 2023](https://aclanthology.org/2023.eacl-main.129.pdf) · RMC, bảng 40% | Đo phương sai loss của từng mẫu ở 5 độ thưa → ước lượng độ khó → làm mềm teacher theo mẫu. BERT 40% có MNLI 84,0→84,2 và HANS 54,7→58,6. | Ngay cả dùng tín hiệu do pruning để sửa KD trên NLI cũng đã có. HANS đo khả năng chống lối tắt, khác lỗi mới trên cùng phân phối. |
| [PASER, v3](https://arxiv.org/pdf/2502.12594v3) · §3, bảng 1 | Gom instruction theo năng lực → phân bổ theo suy giảm → cân chi phí, nhất quán nội dung. Tác giả báo cáo phục hồi với 4–20% dữ liệu ở các cấu hình LLM của họ. | Chọn lại dữ liệu vì mức hư hại có tiền lệ. GR2 giữ số bước và nguồn fit, không suy ra tiết kiệm dữ liệu. |
| [Two Pitfalls of Block-Replacement Search, v4](https://arxiv.org/pdf/2611.35558v4) · §4–5 | Chọn cấu trúc thay khối LLM → so chỉ báo trước và sau hồi phục với thứ hạng cuối. Dưới 7B, accuracy sau 100 bước giúp xếp đúng thêm khoảng 30 điểm % số cặp theo bài. | Xếp cấu trúc khác chọn mẫu để KD. Mốc 100 là điểm đo đã có trong log, chưa có lý do coi nó tối ưu. |

## 2. Giảm lỗi mới lúc học

| Công trình | Cơ chế và kết quả | Phần đã được xử lý |
|---|---|---|
| [Positive-Congruent Training, v3](https://arxiv.org/pdf/2011.09161v3) · bảng 1–2 | Thêm khoảng cách KL hoặc MSE logits với trọng số α + β I[bản cũ đúng]. Khi train lại trên ILSVRC12, NFR 6,44% → 2,50% với FD-KL và 2,35% với FD-LM. | GR2 gated là trường hợp α=0, β>0 xét về quy tắc trọng số. Tốc độ học và thang đo loss khác nhau. |
| [Regression Bugs Are In Your Model!, ACL 2021](https://aclanthology.org/2021.acl-long.515.pdf) · §4, bảng 2–3 | BERT cũ → bản cập nhật, thử distillation và ensemble. Trên MNLI-m base→base, distillation so với update thường tăng accuracy 83,55→83,77 nhưng NFR 3,56→4,32. Base→large lại có NFR 3,95→3,76. | Lý do trực tiếp cần báo cáo cả hai chỉ tiêu và đối chứng seed. Không phải kết quả của pruning 12→8. |
| [Churn Reduction via Distillation, v2](https://arxiv.org/pdf/2106.02654v2) · mệnh đề 1, hình 2 | Ràng buộc độ thay đổi so với base → phân phối đích trộn teacher và nhãn → tìm hệ số theo ngân sách. KD thường tốt ở các thử nghiệm IMDb Transformer của bài. | Đặt ràng buộc rồi viết Lagrangian chưa đủ mới. Churn còn tính thay đổi có lợi, NFR chỉ đếm mất câu đúng. |
| [ELODI, v3](https://arxiv.org/pdf/2205.06265v3) · bảng 1 | Ensemble làm đích, ép chênh logits trên các lớp nổi bật, dùng model đơn khi triển khai. ResNet-18→50, NFR 2,11% với K=10. | Chi phí tạo ensemble phải tính. Với MNLI chỉ có 3 lớp, chọn top 10 vô nghĩa. |
| [Regression-Free Model Updates for Spoken Language Understanding, ACL Industry 2023](https://aclanthology.org/2023.acl-industry.52.pdf) · bảng 1 | Thử focal distillation trên phân loại miền, ý định và nhãn token. SLURP intent có NFR 2,47→1,63%, accuracy 88,63→88,24%. | Minh họa cái giá có thể phải trả để giữ đáp án cũ. |
| [MUSCLE, EMNLP Findings 2024](https://aclanthology.org/2024.findings-emnlp.430.pdf) · bảng 4 | Adapter tương thích học qua KD khi đổi LLM. HellaSwag Llama 1→2 giảm NFR tương đối 40,60%, nhưng Phi 1.5→2 tăng 7,77%. | Cần điều kiện dừng khi KD không giúp. Đây là thay thế thế hệ LLM. |
| [FlipGuard, v2](https://arxiv.org/pdf/2410.00508v2) · (11), bảng 1 | Dùng reward phát hiện suy giảm và chỉ bật phạt KL có điều kiện lúc alignment. Có giảm lỗi trên nhiều cấu hình, phụ thuộc giám khảo. | Đã có conditional constraint theo tác hại. Nguồn reward khác nhãn đúng NLI. |
| [Mitigating Negative Flips via Margin Preserving Training, v2](https://arxiv.org/pdf/2511.08322v2) · bảng 1 | Điều chỉnh biên logits khi thêm lớp nhãn và focal KD hai nguồn. ImageNet1k, MPT-KL NFR 6,09%, PCT-KL 8,09%. | Không đồng nhất thêm nhãn mới với bỏ tầng encoder. Bảo toàn margin nói chung đã có tiền lệ. |

## 3. Có nên dồn KD vào mẫu khó?

| Công trình | Phương pháp và phát hiện | Bài học |
|---|---|---|
| [An Empirical Study of Example Forgetting, v3](https://arxiv.org/pdf/1812.05159v3) · §3–4 | Theo dõi đúng→sai trong quá trình học. Mẫu nhiễu nhãn bị quên nhiều. | Hai mốc của ta không cho biết có bao nhiêu lần quên giữa chúng. |
| [Does Knowledge Distillation Really Work?, v2](https://arxiv.org/pdf/2106.05945v2) · hình 1 | Đo độ giống dự đoán teacher và generalization khi thay dữ liệu, tối ưu, kiến trúc. Hai mục tiêu có thể tách nhau. | Chỉ tăng đồng thuận đầu ra hay CKA không chứng minh chất lượng. |
| [Just Train Twice, ICML 2021](https://proceedings.mlr.press/v139/liu21f/liu21f.pdf) · bảng 1 | Học ngắn, tìm tập lỗi, train lại với trọng số lớn hơn. MultiNLI worst-group 67,9→72,3%, trung bình 82,4→80,4%. | Cần đối chứng tăng trọng số CE, đo cả nhóm dễ và khó. |
| [Distilling Robustness into Natural Language Inference Models, v3](https://arxiv.org/pdf/2305.13067v3) · §2.4, bảng 1 | DMU tăng tần suất ví dụ student đoán sai trong KD. BERT→TinyBERT, SNLI-hard 60,02→65,94 nhưng MNLI-m 55,82→54,08. DTA thêm dữ liệu theo miền là can thiệp khác. | Sát nhất với việc nhắm lỗi sớm trên NLI. Chính kết quả trái chiều là lý do phải tách rủi ro sai với hiệu quả can thiệp. |
| [RW-KD, EMNLP Findings 2021](https://aclanthology.org/2021.findings-emnlp.270.pdf) · §3, (11), bảng 1 | Học trọng số CE và KD theo mẫu bằng bước cập nhật giả và gradient trên meta validation. MNLI-m/mm 80,4/79,5→82,1/80,8 so với vanilla KD. | Gradient alignment theo mẫu đã có. Dùng nhãn validation để học thì phải dành tập đánh giá khác. |

## 4. Giải pháp ngoài loss và kiểm định thay thế

| Công trình | Pipeline và kết quả | Ranh giới |
|---|---|---|
| [Backward-Compatible Prediction Updates, v1](https://arxiv.org/pdf/2107.01057v1) · bảng 1 | Lưu dự đoán cũ → cập nhật posterior → quyết định khi nào đổi. Trong chuỗi ImageNet, ngân sách 100%, NFR của Replace 6,05%, CR10 0,53%, accuracy 79,2 và 77,0%. | Tận dụng cache trên cùng mục, khó áp dụng với câu mới liên tục. |
| [Backward Compatibility During Data Updates by Weight Interpolation, v1](https://arxiv.org/pdf/2301.10546v1) · bảng 2 | Nội suy trọng số trước và sau update. MASSIVE Add Data, NFR 2,8→1,4%, accuracy 83,2→83,4%. | Hai bộ tham số cần tương thích. Không nội suy trực tiếp 12 và 8 tầng. |
| [Gated Fusion, v1](https://arxiv.org/pdf/2302.02080v1) · bảng 1 | Dùng gate phối hợp hai bản ở suy luận. MRPC base→large có NFR 4,12→1,18%, accuracy 87,40→87,45%. | GR2 chỉ dùng gate lúc train, chỉ chạy student lúc dự đoán. |
| [Measuring and Reducing Model Update Regression in Structured Prediction, v2](https://arxiv.org/pdf/2202.02976v2) · bảng 3 | Sinh nhiều ứng viên cấu trúc rồi rerank theo bản cũ. BCR giảm NFR ở parsing, đôi lúc tăng accuracy. | Cần nhiều ứng viên và chi phí chấm bổ sung. |
| [Maintaining Stability and Plasticity for Predictive Churn Reduction, v1](https://arxiv.org/pdf/2305.04135v1) · bảng 1 | Kết hợp các phiên bản dựa trên độ tin cậy, có cả biến thể distill. CIFAR10 có chỉ số Crel 4,354 với Distill và 2,017 với AMC Combined. | Không gộp Crel của bài với NFR của ta. |
| [Learn then Test, v5](https://arxiv.org/pdf/2110.01052v5) · §2–3 | Biến việc chọn tham số có ràng buộc rủi ro thành kiểm định nhiều giả thuyết, có ví dụ kiểm soát FDR. | Chọn nhiều checkpoint rồi báo khoảng của bản tốt nhất trên cùng dữ liệu không tạo bảo đảm. |
| [Efficiently Controlling Multiple Risks with Pareto Testing, v1](https://arxiv.org/pdf/2210.07913v1) · hình 3–5 | Một phần dữ liệu tìm biên Pareto, phần khác kiểm định tuần tự. Có BERT/MNLI, chi phí thấp trong thí nghiệm hai mục tiêu và thử cả abstention. | Giảm chi phí dưới giới hạn mất accuracy đã có. Không nhận biên Pareto làm novelty. |
| [Pay Only for Disagreement, v2](https://arxiv.org/pdf/2609.17560v2) · bảng 2 | Kiểm tra chênh rủi ro trung bình, chỉ cần gán nhãn khi dự đoán khác trong giả thiết loss của bài. Có cả lượt không thể đưa ra kết luận. | Accuracy ròng không ràng buộc riêng lỗi mất câu đúng. MNLI đã có nhãn. |
| [Where Did the Update Go?, v1](https://arxiv.org/pdf/2611.04192v1) · bảng 2–3 | Khai báo vùng muốn thay đổi, đo thay đổi ngoài vùng và thử neo model. Nhiều update chỉ có khoảng 7–36% thay đổi nằm trong vùng. | Không có vùng cần bảo vệ được giao trước thì đừng tự chọn nhóm sau khi nhìn kết quả rồi gọi đó là cam kết. |
| [Darwinian Model Upgrades, v1](https://arxiv.org/pdf/2210.06954v1) · bảng 1 | Kế thừa chọn lọc và thích nghi embedding gallery khi thay encoder ảnh. Thử trên landmark retrieval. | Tương thích vector với index cũ khác bảo toàn câu từng làm đúng. |
| [RAGFlip, v1](https://arxiv.org/pdf/2610.07266v1) · bảng 2–6 | Thay BM25 bằng retriever khác, đếm truy vấn giữ/mất/cứu, thử RRF cùng ngân sách. Có tăng ròng cùng lúc mất truy vấn cũ, kết quả nhạy với định nghĩa thành công. | Nối lại câu hỏi SciFact. Bài dùng NQ, HotpotQA, FiQA. Không lấy điểm RRF cũ làm bằng chứng cho KD. |

## 5. Phạm vi kiểm tra

31 công trình trong bốn bảng. Đối chiếu theo đoạn ở nguồn chính, gồm động cơ, cơ chế và kết quả hoặc ví dụ đối với bài phương pháp thống kê. Không đọc trọn từng phụ lục, không tái lập số của tác giả. Số phiên bản là dòng in trong PDF đã truy xuất, hoặc dùng bản hội nghị ở ACL/PMLR. Bản arXiv là nguồn cho nội dung tác giả báo cáo, không tự suy diễn trạng thái phản biện. Các bài được nhắc lại từ vòng trước không cộng thành số mới. [Dataset Cartography](https://aclanthology.org/2020.emnlp-main.746/) mới đối chiếu abstract ở vòng này, ngoài bốn bảng.

Các đường lần trích dẫn đã kiểm tra ở thân bài hoặc danh mục tài liệu, mũi tên từ bài trích đến bài được trích.

- MUSCLE → Regression Bugs, Positive-Congruent Training, ELODI. FlipGuard → Regression Bugs, Positive-Congruent Training. Regression Bugs → Positive-Congruent Training.
- BCWI và Gated Fusion → công trình của Yan và Xie về lỗi mới. Margin Preserving Training so PCT, ELODI ngay trong bảng 1.
- Distilling Robustness → JTT. Pareto Testing → Learn then Test. RAGFlip → Positive-Congruent Training. As easy as PIE → Hooker 2019 về mất dự đoán sau nén.

Nhóm từ khóa đã dùng gồm negative flips + pruning, update regression + NLP, prediction churn + constrained distillation, compression identified exemplars, backward compatible prediction, conditional congruence, sample-wise KD reweighting, example forgetting, Pareto testing + BERT, no-regression certification. Dùng web và truy vấn nội dung arXiv, lọc bài có phương pháp hoặc tiêu chí sát, sau đó đối chiếu PDF chính. Chưa duyệt hết trích dẫn xuôi/ngược. Một đầu mối cần bản tác giả là [How Does Pruning Change Decisions in Large Language Models?](https://neurips.cc/virtual/2026/poster/151804), chưa lấy được văn bản nguồn chính, không dùng làm bằng chứng. Không coi việc chưa thấy nghiên cứu trùng hệt là chứng minh mới.
