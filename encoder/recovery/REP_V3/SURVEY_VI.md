# Giữ lại biểu diễn khi nén encoder

GR2 · REP_V3 · Tổng quan theo cơ chế và đề cương thực nghiệm trên MNLI

## 1. Vấn đề

Hai mô hình cùng đạt 83,32% vẫn có thể trả lời khác nhau. Nếu ta rút gọn một mô hình đã dùng tốt, nên biết nó còn đọc được quan hệ giữa hai câu không, nó đánh mất câu nào, và liệu có cách nhận ra rủi ro ấy sớm để chọn cách phục hồi. Đây là câu hỏi về **giữ năng lực sau nén**. Ba phép thử trong gói này đo ba khía cạnh khác nhau.

* Khả năng khai thác thông tin. Khi khóa encoder, đầu phân loại có học được cách dùng vector mới không?
* Hình học. Những cặp câu vốn được mô hình xem là giống nhau có còn gần nhau không?
* Hành vi. Thay đổi ấy có tập trung ở những câu trước đúng, sau sai không?

Một ví dụ giả định. “A boy is sleeping” và “A child is awake” là một cặp mâu thuẫn. Mô hình có thể vẫn xếp cặp này gần các cặp mâu thuẫn khác, nhưng hệ tọa độ của cả cụm bị xoay. Đầu đọc cũ có thể chọn sai. Một đầu đọc học lại có thể sửa lỗi. Ngược lại, nếu cặp này bị trộn vào cụm trung lập, đổi đầu đọc có thể ít tác dụng. Hai cơ chế có thể cùng xuất hiện. Ta dùng thí nghiệm để phân biệt, chưa biết cơ chế nào đúng.

## 2. Những bài nên đọc đầu tiên

### A. Cắt lớp và huấn luyện lại đầu phân loại

[Fine-Tuned Transformers Show Clusters of Similar Representations Across Layers](https://aclanthology.org/2021.blackboxnlp-1.42.pdf) · Phang, Liu, Bowman, BlackboxNLP 2021, tr. PDF 2–4, hình 2–3. Đây là tiền lệ sát nhất.

- Đầu vào là các ví dụ validation của từng tác vụ, có MNLI. Họ thu vector CLS từng tầng, tính CKA giữa tầng trong mô hình trước và sau fine-tune. Một số tầng trên của RoBERTa và ALBERT tạo cụm giống nhau.
- Họ cắm đầu phân loại vào một tầng sớm hơn. UNTUNED dùng nguyên head đã học. TUNED chỉ cập nhật head. TUNEDORIG dùng encoder chưa học tác vụ và học head. Bài có cả ELECTRA và kết quả phụ thuộc kiến trúc.
- Ví dụ họ nêu rõ trong văn bản là RoBERTa trên Yelp Polarity, bỏ bốn lớp trên mà không học lại đạt 95,5 so với 96,1. Không gán con số Yelp cho MNLI. Hình 3 không bảo đảm mọi lần bỏ bốn lớp đều an toàn.
- GR2 lặp logic UNTUNED và TUNED cho suffix, thêm even với đường truyền bị thay đổi bên trong, rồi so với cập nhật toàn bộ bằng CE và KD. Chưa chạy TUNEDORIG. Việc đo CKA kèm head-only đã có tiền lệ trực tiếp.

[On the Effect of Dropping Layers of Pre-trained Transformer Models](https://arxiv.org/pdf/2004.03844v3) · bảng 2. Bỏ các tầng trên trước khi fine-tune, RoBERTa 12 và 8 tầng cho MNLI 86,44 và 86,20. GR2 cắt sau khi đã fine-tune trên 40.000 mẫu rồi mới phục hồi. Sai khác về thứ tự, dữ liệu và ngân sách khiến hai số không thể dùng xếp hạng. [Greedy-layer Pruning](https://arxiv.org/pdf/2105.14839) chọn dần các lớp và xét đánh đổi tốc độ với chất lượng trên GLUE. Muốn tuyên bố tìm mask tốt phải vượt cách cắt đơn giản và greedy cùng chi phí tìm kiếm.

[Undivided Attention](https://arxiv.org/pdf/2012.11881) · bảng kết quả tr. 3, bảng 4 tr. 6. Bài bỏ bớt thành phần feed-forward giữa các attention block trong BERT, dùng linear probes và CKA. MNLI từ 82,83/83,38 ở n=1 thành 81,64/82,32 ở n=2. Họ vẫn giữ attention. GR2 xóa cả block và dùng head RoBERTa phi tuyến. Hai thiết kế không đo cùng một phép cắt.

### B. Giữ hình học có phải một cách KD mới?

[Patient Knowledge Distillation for BERT Model Compression](https://aclanthology.org/D19-1441.pdf) chọn một số tầng cuối hoặc cách quãng của teacher và ràng buộc biểu diễn của student bằng sai số sau chuẩn hóa. [TinyBERT](https://aclanthology.org/2020.findings-emnlp.372.pdf) truyền embedding, attention, hidden states qua ánh xạ và đầu ra ở hai giai đoạn. [DistilBERT](https://arxiv.org/pdf/1910.01108) kết hợp mục tiêu mô hình ngôn ngữ, phân phối mềm và cosine khi pretrain. [MiniLM](https://arxiv.org/pdf/2002.10957) bắt chước phân phối attention và quan hệ giữa các value ở tầng cuối. Đây là các câu trả lời khác nhau cho câu hỏi **giữ thông tin gì**.

[CoFi, Structured Pruning Learns Compact and Accurate Models](https://aclanthology.org/2022.acl-long.107.pdf) · §3. Học mask thô và mịn, distill dự đoán và ghép động các tầng để học trạng thái ẩn. Bởi vậy, kết hợp structured pruning với hidden-state KD đã có. Ở v2, mask cố định và chỉ có KD trên logits. V3 kiểm tra điều gì thay đổi trước khi bổ sung loss.

[Improving Language Model Distillation Through Hidden State Matching](https://proceedings.iclr.cc/paper_files/paper/2025/file/2fb462e23667ad5e6471a4e9af8e4774-Paper-Conference.pdf) · ICLR 2025, §3 và bảng 6. Tính ma trận quan hệ của hidden states bên teacher và student, dùng CKA trong huấn luyện để khớp hai không gian khác chiều. Trên GLUE test MNLI-m với student 6 × 384, LinBERT 80,1 và CKABERT 81,0. Teacher BERT-base 84,6. Đây là đối chứng trực tiếp nếu sau này dùng loss 1 − CKA. V3 chỉ tính CKA khi đánh giá nên chưa hề kiểm nghiệm lợi ích của loss đó.

[Maximizing the Effectiveness of Larger BERT Models for Compression](https://aclanthology.org/2025.acl-long.1067.pdf) · hình 3 và bảng 5. MC3KD khai thác tương quan chính tắc và chọn tầng. Ablation MNLI-m của only selection, only MC3, kết hợp là 76,66 / 76,54 / 76,85. Teacher lớn hơn không tự bảo đảm chuyển giao tốt. Cần tách chất lượng teacher, cách ghép tầng và loss.

[Similarity-Preserving KD](https://arxiv.org/pdf/1907.09682) so Gram chuẩn hóa theo hàng của các mẫu trong batch. [Relational KD](https://arxiv.org/pdf/1904.05068) giữ khoảng cách cặp và góc của bộ ba. [Contrastive Representation Distillation](https://arxiv.org/pdf/1910.10699) kéo cặp teacher–student cùng mẫu lại so với mẫu âm. Quan hệ giữa các ví dụ đã là mục tiêu KD lâu nay. Nếu chuyển từ chẩn đoán sang training, batch nhỏ và cách chọn mẫu âm có thể ảnh hưởng kết quả. Tích lũy gradient 8 lần trên batch 4 không tự sinh Gram 32 × 32.

### C. Ba bài của nhóm có Linh Ngo Van

| Bài | Tín hiệu truyền | Ý nghĩa cho GR2 |
|---|---|---|
| [EMO, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.385.pdf) | Ghép token bằng MinED, so quan hệ attention trên token quan trọng bằng CKA, ghép hidden cuối bằng optimal transport có trọng số. | Giải quyết khác tokenizer. V3 cùng tokenizer và cùng chiều 768, có thể so trực tiếp để tránh thêm cơ chế ghép token. |
| [TALAS, ACL 2026](https://aclanthology.org/2026.acl-long.1509.pdf) | Dùng embedding cuối teacher làm mốc cho tầng trên của student, truyền thông tin giữa các tầng student, kèm ASAM. | Gợi ý không ép mọi tầng sớm bắt chước đầu ra cuối. Cột source và output trong V3 giúp phân biệt hai mốc đo. |
| [MIPIC, Findings ACL 2026](https://aclanthology.org/2026.findings-acl.676.pdf) | Tự distill cấu trúc quan hệ giữa embedding lồng nhau và chuyển dần thông tin qua độ sâu với Progressive Information Chaining. | Đã có phương pháp phối hợp chiều rộng biểu diễn và độ sâu. GR2 cố định chiều ẩn và đo tổn thất do bỏ block sau fine-tune. |

Điểm nối với retrieval là cùng nghiên cứu hình học biểu diễn. Trong MNLI, cả hai câu đi chung vào một encoder. Vector đầu câu đã chứa tương tác giữa tiền đề và giả thuyết. Trong bi-encoder retrieval, query và document được mã hóa riêng. Để đưa kết luận sang retrieval phải đo thêm thay đổi hàng xóm, thứ hạng và nDCG trên dữ liệu độc lập.

### D. Đo từng câu và sự thay đổi hành vi

[Investigating the Effects of Fairness Interventions Using Pointwise Representational Similarity](https://arxiv.org/pdf/2305.19294) · TMLR 2025, tr. 4, công thức 1 và §3. Lấy các ma trận biểu diễn đã trừ trung bình cột. Tính ma trận quan hệ từng cặp rồi so hàng i giữa hai mô hình bằng cosine. Đó là PNKA. Bài xem tác động của can thiệp fairness lên từng cá nhân và kết quả tác vụ. V3 dùng 1 − PNKA và một bản bỏ quan hệ của mẫu với chính nó. PNKA là thước đo kế thừa.

[Beyond Preserved Accuracy](https://aclanthology.org/2021.emnlp-main.832.pdf) phân biệt trùng nhãn và giống phân phối của mô hình nén với bản gốc trên BERT. [Regression Bugs Are In Your Model!](https://aclanthology.org/2021.acl-long.515.pdf) đo negative flips khi cập nhật mô hình NLP. [What Do Compressed Deep Neural Networks Forget?](https://arxiv.org/pdf/1911.05248) tìm Pruning Identified Exemplars qua bất đồng giữa nhóm model gốc và nén trên ảnh. [Accuracy is Not All You Need](https://arxiv.org/pdf/2407.09141) ghi nhận các trường hợp độ chính xác đổi ≤2% mà số câu đổi đáp án ≥5% trên LLM. Đổi đáp án gồm cả sai sang một đáp án sai khác. Vì thế GR2 đếm riêng lost và fixed.

[Robustness Challenges in Model Distillation and Pruning for Natural Language Understanding](https://aclanthology.org/2023.eacl-main.129.pdf) · bảng 4. Dùng độ khó theo các mức cắt để điều chỉnh tín hiệu teacher. Với BERT bị cắt 40% trọng số, RMC đạt MNLI 84,2 và HANS 58,6. Chênh lệch trên MNLI có thể nhỏ nhưng một nhóm khó vẫn thay đổi mạnh. GR2 chưa có bằng chứng về HANS. [Sirius-Tiamat](https://arxiv.org/pdf/2611.26339) báo cáo trên Laya, khi xóa 6 lớp thì tỷ lệ đổi quyết định là 0,9% trong miền và 9,1% ngoài miền. Đây là preprint, có thí nghiệm dữ liệu tổng hợp. Cần tách đúng/sai theo gold khỏi trung thành với model gốc.

### E. CKA có đủ để quyết định cắt lớp?

[Kornblith, Similarity of Neural Network Representations Revisited](https://proceedings.mlr.press/v97/kornblith19a/kornblith19a.pdf) giải thích CKA tuyến tính bất biến với phép quay trực giao và đổi tỷ lệ chung. [Ding, Grounding Representation Similarity with Statistical Testing](https://arxiv.org/pdf/2108.01661) yêu cầu độ nhạy với thay đổi quan trọng và độ đặc hiệu trước nhiễu. [Davari, Reliability of CKA](https://arxiv.org/pdf/2210.16156) cho thấy có thể làm CKA biến động khi hành vi đổi ít. [Revisiting Model Stitching](https://arxiv.org/pdf/2106.07682) thử ghép hai phần model bằng một bộ nối học được để kiểm tra khả năng thay thế chức năng. Đây là lý do phải đo cả khả năng đọc, hình học và lỗi.

[Designing and Interpreting Probes with Control Tasks](https://aclanthology.org/D19-1275.pdf) cảnh báo đầu dò đủ mạnh có thể tự học tác vụ. [Fine-Tuning Can Distort Pretrained Features](https://arxiv.org/pdf/2202.10054) cho thấy linear probing có thể hơn full fine-tune ngoài miền trong một số thiết lập thị giác. V3 dùng lại head có dense và tanh. Nếu head-only kém, còn có thể do learning rate hoặc tối ưu, chưa thể kết luận kiến thức mất vĩnh viễn.

[Do Coresets, Pruning, and Quantization Preserve Neural Network Representations?](https://raw.githubusercontent.com/mlresearch/v326/main/assets/shinde26a/shinde26a.pdf) · GRaM workshop, bảng 2–3. REPS kết hợp hạng, neuron còn hoạt động, độ tách lớp và phổ. Trong thí nghiệm ResNet-18 CIFAR-10, bảng 3 ghi PLCC 0,9735 với trọng số đề xuất và 0,9878 với trọng số bằng nhau. Không dùng r≈0,988 làm bằng chứng rằng CKA sẽ dự báo được lỗi MNLI.

### F. Các phương pháp khác cần so nếu chuyển sang đề xuất thuật toán

| Nhóm | Việc đã có | Hệ quả |
|---|---|---|
| Chọn nơi cắt bằng tương đồng | [Effective Layer Pruning](https://arxiv.org/pdf/2405.17081) tạm bỏ tầng và so biểu diễn trước classifier bằng CKA. [SGLP](https://arxiv.org/pdf/2410.14720) phân đoạn theo similarity rồi đánh giá trong đoạn bằng GradNorm. [Pruning Everything, Everywhere, All at Once](https://arxiv.org/pdf/2506.04513) kết hợp cắt tầng và filter. | Hai mask của GR2 chưa đủ để khẳng định có thuật toán chọn tầng. |
| Bù sai lệch | [LaCo](https://aclanthology.org/2024.findings-emnlp.372.pdf) gộp tầng có điều kiện cosine, [Ghosted Layers](https://arxiv.org/pdf/2605.15491) giải ánh xạ tuyến tính tại biên, [GPTailor](https://proceedings.iclr.cc/paper_files/paper/2026/file/5c99f2254833533c2a8ca0e0be04d77e-Paper-Conference.pdf) chọn và ghép từ các bản fine-tune. [FuseCorrect](https://arxiv.org/pdf/2612.19916) xét tương tác xuyên token. | Nếu mất mát tập trung ngay chỗ nối, thử bộ nối tuyến tính cùng đối chứng head-only. Các bài này chủ yếu về decoder. |
| Phục hồi có điều kiện | [Repair Changes Which Layers to Remove](https://arxiv.org/pdf/2610.30552v1) xét phép sửa trong lúc chọn lớp. [LOOP](https://arxiv.org/pdf/2610.25679) xen kẽ bỏ một lớp với on-policy distillation. [SPSR](https://aclanthology.org/2026.findings-emnlp.1057.pdf) dùng tương quan Pearson và mô-đun thay thế nhẹ. [GradMAP](https://arxiv.org/pdf/2602.14649) kết hợp gradient và phép chiếu. | Ý tưởng dùng khả năng phục hồi thay cho chỉ số tức thời đã có. Phải kiểm tra thêm giá trị của tín hiệu từng câu. |
| Tính bền vững | [Towards Robust Pruning](https://aclanthology.org/2023.emnlp-main.79.pdf) xét cả lỗi tích lũy từ tầng trước, [Compressing LLMs](https://arxiv.org/pdf/2310.01382) xem xét chất lượng ngoài độ chính xác thông thường. | Sau sàng lọc nội bộ cần dữ liệu mới và đánh giá theo nhóm. |
| Biểu diễn và chức năng | [Effective Does Not Mean Useful](https://arxiv.org/pdf/2609.39259) đặt bài toán thay thế theo từng đầu vào. [Reading Between the Layers](https://arxiv.org/pdf/2611.31496) khảo sát đầu dò trên 25 mô hình, 13 bộ dữ liệu. [Train Large, Then Compress](https://arxiv.org/pdf/2002.11794) xét chi phí train và quy mô ban đầu. | Độ giống, khả năng dùng biểu diễn và chi phí huấn luyện là ba trục khác nhau. |

## 3. Gap có thể bác bỏ

Trong các bài đã đối chiếu, chưa xác định được một kết quả giải đáp đồng thời câu sau trên encoder phân loại đã fine-tune. **Khi cùng bỏ bốn block, thay đổi quan hệ của từng câu ngay sau cắt có giúp nhận ra những lỗi còn tồn tại sau phục hồi, ngoài thông tin về độ khó sẵn có của câu và sự thay đổi do tiếp tục train model nguyên vẹn không?** Đây là câu hỏi thực nghiệm còn cần kiểm tra. Chưa chứng minh ưu tiên công bố.

Tín hiệu phản chứng quan trọng là khoảng cách điểm của nhãn đúng ở F đã phân biệt lỗi về sau rất tốt. Nếu PNKA chỉ lặp lại thông tin đó, dừng ý tưởng dùng PNKA để chọn mẫu. Nếu head-only gần bằng full CE cho suffix nhưng kém xa cho even, có lý do kiểm tra xem vị trí cắt thay đổi nhu cầu sửa encoder hay không. Nếu PNKA cao mà vẫn có lỗi mới, xem hướng quyết định của head, calibration và lớp nhãn trước khi thêm loss mới.

Ba thử nghiệm kiểm tra khả năng giải thích. Muốn chứng minh lợi ích độc lập, bước kế tiếp là so mô hình dự báo lỗi chỉ dùng margin với mô hình thêm PNKA bằng dự đoán ngoài fold theo premise, sau đó xác nhận trên split chưa dùng. Không dùng nhãn selector để train student. Nếu tín hiệu vượt đối chứng mới thử loss quan hệ trên fit, cùng số bước, cùng dữ liệu, so CE, logit KD, SP và CKA-KD. Có thêm đối chứng trọng số ngẫu nhiên và theo margin, đo thời gian train, bộ nhớ, latency và tỷ lệ sửa sai. Tránh giữ nguyên mọi quyết định sai của F.

## 4. Phạm vi đọc

Xem [sổ nguồn](LEDGER.md) cho URL, mức đọc và bài chưa lấy được. Đã tra cứu OpenAlex theo 11 truy vấn, thêm 4 lượt truy vết bài trích dẫn có lọc. Chỉ mục trả về một phần tài liệu. Các bài có PDF được đọc theo phần liên quan, không đồng nghĩa đọc từng phụ lục hay tái lập số liệu. Các số của paper thuộc protocol của tác giả. Tên viết ngắn trong bảng dẫn trực tiếp tới bản đã dùng. Chi tiết code và số liệu GR2 ở [hướng dẫn](README_VI.md).
