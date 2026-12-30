# Survey V11 · Phục hồi biểu diễn sau khi bỏ block Transformer

30/12/2026 · [Thiết kế](PROTOCOL_VI.md) · [Bảng nguồn](PAPERS.csv) · [35 truy vấn bổ sung](SEARCH.csv) · [Kết quả V10B](../LABELED_V10/V10B_RESULTS_1798640040864670100/KET_QUA_VI.md)

## Từ vấn đề đến phương pháp

Giảm 12 xuống 6 lớp làm thay đổi cả quá trình xử lý trước khi tạo vector và cách đầu cuối đọc vector. Với V10B, 8 KD đạt 81,93%, 6 KD đạt 75,53%. Ngay cả khi có nhãn để chọn giữa native 6 KD và đầu phụ u thì trần chỉ 79,99%. Đó là giới hạn của hai lựa chọn cụ thể. Dữ liệu không cho biết model thiếu bước, mất thông tin hay chỉ cần một ánh xạ đầu ra khác.

- CoFi, PKD và RAIL cho thấy học lại vector có cơ sở, nhưng phải xác định học ở đâu và khớp với ai. V11 giữ một vị trí chung, ngay trước classifier, thử F và A riêng biệt.
- Teacher Assistant KD và Dynamic KD đặt vấn đề về khoảng cách năng lực. Bản 8 lớp đã có accuracy gần F. V11 hỏi liệu nó có cung cấp đích dễ học hơn, chưa biết kết quả.
- Selective KD, RMC, ReCal, DeTT và DEDIER cho thấy chọn nơi truyền tín hiệu đã có tiền lệ. GR2 có thể xem câu F và 8 đều đúng nhưng 6 sai như một dấu hiệu cần phục hồi. Cùng tiêu chí trên V8 selector tìm được 178, 191 và 186 ca theo từng seed. Đây chỉ là phép kiểm logic. V11 sẽ tự tính lại trên fit, không lấy các ID đó để train.
- PCT và Darwinian Model Upgrades đặt vấn đề mất hành vi đúng. Dùng S₀ của chính student làm mốc cho những câu nó đã đúng. V10B khiến nguy cơ này đo được, quy tắc N đã cứu 345 lượt nhưng phá 501.
- CoDIR đặt câu hỏi liệu ghép đúng input quan trọng hay chỉ cần vector cùng nhãn. Đó là lý do có swap_guard. Các bài về tương quan và quan hệ gợi ý phương án khác khi cosine theo từng chiều quá cứng.

## Khoảng trống đáng kiểm

Trong các thiết lập đã kiểm, chưa thấy bảng nào trả lời đầy đủ câu hỏi sau. Sau khi RoBERTa được cắt và đã phục hồi bằng KD đầu ra, việc phân công hai nguồn đặc trưng tĩnh cho hai nhóm câu có tăng số quyết định được phục hồi mà không tăng hồi quy, khi so với chỉ học thêm, dùng cùng loại lỗi và tráo định danh teacher trong từng loại lỗi hay không?

Đây là khoảng trống về cơ chế và bằng chứng trong một thiết lập cụ thể. Có tiền lệ cho từng thành phần. Một tổ hợp khác, một tập dữ liệu khác hay việc dùng ba độ sâu không tự xác lập novelty. Các bài chưa mở được bên dưới có thể thay đổi kết luận. Nếu phương pháp chính chỉ bằng việc học thêm, báo đúng kết quả âm. Nếu hơn KD nhưng bằng swap_guard, dừng phát biểu về tri thức riêng của câu. Nếu thay 8 bằng F vẫn bằng nhau, không gán đóng góp cho assistant. Nếu R rất ít hoặc hoán vị trùng gần hết, ghi phép thử thiếu sức phân biệt.

## Phạm vi nguồn

22 hồ sơ dưới đây gồm 16 bài được kiểm tra theo phương pháp và bảng gốc trong vòng này, TED và 5 bài kế thừa từ đợt trước. Không phải 22 bài mới. Xem nguồn tại từng tiêu đề. Bảng là số tác giả công bố theo chính cấu hình mô tả. Không gộp điểm từ GLUE test, MNLI nội bộ, ảnh, retrieval và LLM. Trích xuất web có thể thiếu trang, không tuyên bố đã đọc mỗi dòng phụ lục hoặc đã tái lập thí nghiệm tác giả. Phiên bản arXiv có thể khác bản xuất bản. Có rà lại các nhánh citation như Dynamic KD dẫn đến Teacher Assistant, RAIL và CoDIR đối chiếu PKD, Darwinian đối chiếu PCT, DEDIER đối chiếu DeTT. Đây là khảo sát có trọng tâm, không phải tổng quan hệ thống bao phủ mọi bài.

## Nén BERT và khôi phục hidden representation

### 1. [Structured Pruning Learns Compact and Accurate Models (CoFi)](https://aclanthology.org/2022.acl-long.107.pdf)

ACL 2022, §3.2, §4.3, Bảng 5

**Cách làm.** Học mask ở nhiều mức gồm cả khối attention, FFN, head và chiều. Với một số lớp teacher, tìm FFN student còn hoạt động gần nhất sau phép chiếu W bằng MSE. Cộng loss tầng với loss đầu ra. Tăng dần độ thưa và fine-tune tiếp.

**Kết quả.** Ở mức thưa 95% theo định nghĩa bài, MNLI 80,6. Bỏ layer loss còn 79,7, bỏ cả hai 78,2, mapping cố định 80,5. SST-2 bỏ layer loss lại tăng 90,6 lên 91,1.

**Hệ quả cho GR2.** Bài sát nhất về pruning encoder cùng hidden KD. Lợi ích khớp lớp không đều và mapping động hơn cố định rất ít ở bảng này. GR2 khóa mask, chỉ thay tín hiệu sau bước 1.000. Không so trực tiếp với tỷ lệ tham số có tính embedding của ta.

### 2. [Patient Knowledge Distillation for BERT Model Compression](https://aclanthology.org/D19-1441.pdf)

EMNLP-IJCNLP 2019, §3, công thức 6–7, Bảng 2

**Cách làm.** BERT 12 sang 6. Teacher cung cấp CLS ở các tầng 2,4,6,8,10 với Skip hoặc 7–11 với Last. Student học năm tầng trung gian bằng MSE trên vector chuẩn hóa, ngoài nhãn và logits. Lớp cuối teacher được dành cho tín hiệu dự đoán.

**Kết quả.** MNLI-m/mm là 81,5/81,0 với Skip và 80,9/81,0 với Last. Chọn cách ghép có thể thay đổi một split mà không đổi split kia.

**Hệ quả cho GR2.** MSE chuẩn hóa tương đương hai lần khoảng cách cosine ở vector đơn vị. fit12 của V11 chỉ khớp CLS cuối, không được gọi là bản tái lập PKD.

### 3. [RAIL-KD · RAndom Intermediate Layer Mapping for Knowledge Distillation](https://aclanthology.org/2022.findings-naacl.103.pdf)

Findings NAACL 2022, Hình 1 và bảng GLUE BERT12→DistilBERT6

**Cách làm.** Ở mỗi epoch chọn ngẫu nhiên năm lớp trong 1–11 của BERT hoặc 1–23 của RoBERTa-large, sắp theo độ sâu. Chiếu riêng từng lớp hoặc nối các lớp rồi chiếu về 128 chiều, chuẩn hóa, tối ưu khoảng cách.

**Kết quả.** BERT12 sang DistilBERT6, MNLI dev 82,7 cho KD thường, 83,3 cho PKD, 83,5 cho cả hai RAIL. Đây là dev, khác bảng test của PKD.

**Hệ quả cho GR2.** Khi có ngân sách, thay mapping mới là hướng cạnh tranh. Ở V11, ghép cùng chiều từ cùng F để tránh thêm projector học được. Vẫn có thể lệch tọa độ.

### 4. [Contrastive Distillation on Intermediate Representations for Language Model Compression (CoDIR)](https://arxiv.org/pdf/2009.14167)

arXiv 2009.14167v1, §3 và Bảng 1

**Cách làm.** Mean pool token của từng lớp, nối các vector 6d và 12d, chiếu hai phía về m chiều. Cặp dương là cùng input, trong fine-tune dùng âm khác nhãn và bộ nhớ lưu đặc trưng. Thêm contrastive loss vào loss nhiệm vụ và KD đầu ra.

**Kết quả.** MNLI-m/mm, MLM-Pre + Fine 82,9/82,0. CoDIR-Fine 83,6/82,8. Ghép CoDIR-Pre và Fine 83,5/82,7. Ghép thêm không luôn tốt hơn.

**Hệ quả cho GR2.** Đã có học đúng cặp câu giữa teacher và student. V11 dùng swap_guard để hỏi ghép đúng từng câu có thật sự hữu ích hơn vector của câu khác cùng nhãn và cùng hướng lỗi.

### 5. [Less is More · Task-aware Layer-wise Distillation for Language Model Compression (TED)](https://proceedings.mlr.press/v202/liang23j/liang23j.pdf)

ICML 2023, §3, Bảng 2, đã đối chiếu ở mốc trước

**Cách làm.** Đóng băng hai backbone để dạy filter từng lớp bằng đầu nhiệm vụ. Bỏ đầu phụ, giữ teacher và filter teacher cố định rồi cập nhật student cùng filter của nó để khớp đặc trưng đã lọc.

**Kết quả.** DeBERTaV3-base sang xsmall trên MNLI dev, KD 88,5/88,1, layer-wise 88,8/88,3, TED 88,8/88,7.

**Hệ quả cho GR2.** Nhiều thông tin không liên quan nhiệm vụ có thể gây bất lợi. Nếu cosine tăng mà accuracy không tăng, có lý do thử khớp phần đặc trưng liên quan nhiệm vụ sau này.

## Phục hồi sau pruning và giới hạn chuyển từ decoder

### 6. [Compact Language Models via Pruning and Knowledge Distillation (MINITRON)](https://arxiv.org/pdf/2407.14679)

arXiv 2407.14679v2, Bảng 1, Hình 4

**Cách làm.** Prune Nemotron 15B xuống khoảng 8B theo độ sâu hoặc chiều rộng. Huấn luyện lại khoảng 1,8B token. Xét logits và điểm trung gian ở các thành phần Transformer. Bảng 1 theo dõi KL đầu ra trước và sau huấn luyện.

**Kết quả.** Chỉ giảm độ sâu, KL 8,35 xuống 0,49 và LM validation loss 2,155. Giảm MLP, attention và embedding, KL 6,33 xuống 0,37 và validation loss 2,049. Tổ hợp cả bốn có KL ban đầu 5,35 nhưng validation loss 2,062.

**Hệ quả cho GR2.** Xếp hạng ứng viên ngay sau cắt có thể khác sau train. Phải đo theo số bước. Là mô hình sinh và ngân sách khác xa MNLI.

### 7. [Ghosted Layers · Unconstrained Activation Alignment for Recovering Layer-Pruned LLMs](https://arxiv.org/pdf/2605.15491)

arXiv 2605.15491v3, công thức 4–8, Bảng 3

**Cách làm.** Đo X trước và sau đoạn block bị loại trên cùng dữ liệu. Fit M=X_pre†(X_post−X_pre) bằng SVD có ngưỡng. Tại ranh giới dùng x+xM để ước lượng phần bị loại, không cần backprop toàn mạng.

**Kết quả.** LLaMA-3.1-8B, bỏ 7/32 theo LLM-Streamline, full operator đạt trung bình 60,01, chỉ đường chéo 43,89. Đó là ablation dạng toán tử.

**Hệ quả cho GR2.** Khôi phục activation ở ranh giới đã có tiền lệ. GR2 bỏ đuôi, classifier còn học tiếp. Không thể suy từ hai đầu V10B sang giới hạn của một phép chiếu được học mới.

### 8. [LOOP · Recovery-Aligned Iterative Layer Pruning via On-Policy Distillation](https://arxiv.org/pdf/2610.25679)

arXiv 2610.25679v1, công thức 9, 17 và Bảng 1

**Cách làm.** Dùng quỹ đạo do student sinh. Teacher đông cứng còn nhận đáp án chuẩn để chấm từng prefix. Kết hợp Block Influence với bình phương gradient loss phục hồi theo gate của lớp, tích lũy EMA, lặp bước cắt với phục hồi trong ngân sách tổng.

**Kết quả.** Qwen3-4B-Instruct cắt 15%, mean bốn bài toán 37,71% khi OPD với BI, 45,08% với LOOP. Bản đầy đủ 54,05%.

**Hệ quả cho GR2.** Dùng thông tin phục hồi để chọn layer đã có. NLI encoder dự đoán một nhãn không có chuỗi prefix do student sinh. V11 giữ nguyên sáu lớp.

### 9. [ReCal · Calibrating Structured Pruning for On-Policy Distillation Recovery](https://arxiv.org/pdf/2610.11332)

arXiv 2610.11332v2, §3–4, Hình 2 và Bảng 1

**Cách làm.** Tạo model thăm dò đã cắt, chấm KL của từng token trên cùng prefix của teacher. Chia năm nhóm theo mức tổn thương, cố định membership để theo dõi. Dùng KL chuẩn hóa theo từng phản hồi để cân điểm chọn cấu trúc, sau đó SFT và OPD.

**Kết quả.** Nhóm 20% bị ảnh hưởng cao nhất ban đầu chiếm 64,6% phần sai khác còn lại sau SFT, 69,3% sau OPD. Tỷ trọng tăng không đồng nghĩa KL tuyệt đối tăng. Qwen3-8B ReCal sau SFT 38,2, sau OPD 38,7.

**Hệ quả cho GR2.** Ý tưởng dùng tổn thương lúc đầu để định hướng phục hồi đã có. V11 xét một câu sau 1.000 bước và dùng tín hiệu để đổi mục tiêu hidden, không đổi cấu trúc.

## Model trung gian, cách chọn tri thức và chọn mẫu

### 10. [Improved Knowledge Distillation via Teacher Assistant](https://arxiv.org/pdf/1902.03393)

arXiv 1902.03393v2, Bảng 1–3

**Cách làm.** Teacher dạy một mạng có dung lượng trung gian rồi mạng này dạy student. Thử các kích thước trung gian, cả nhiều bậc. Mục tiêu xử lý chênh năng lực học.

**Kết quả.** ResNet trên CIFAR-100, KD trực tiếp 61,41%, qua assistant 61,82%. Có cấu hình trung gian không tốt bằng cấu hình khác.

**Hệ quả cho GR2.** 8 KD là assistant có sẵn nhưng V11 vẫn giữ logits F, chỉ thay nguồn h. full_guard và repair_guard cô lập lựa chọn đó với cùng mask.

### 11. [Dynamic Knowledge Distillation for Pre-trained Language Models](https://aclanthology.org/2021.emnlp-main.31.pdf)

EMNLP 2021, §3.1–3.2, Bảng 2

**Cách làm.** Dùng độ bất định của student để chọn cứng hoặc pha tín hiệu hai teacher có kích thước khác nhau, đồng thời nghiên cứu chọn câu theo entropy, biên và độ tin cậy để hạn chế chi phí teacher.

**Kết quả.** Riêng ablation chọn dữ liệu, MNLI-m/mm 81,7/82,0 khi KD thường với 45,1B FLOPs, 81,5/82,0 với entropy và 28,2B. Đây không phải mức tăng do thay teacher.

**Hệ quả cho GR2.** Nhiều nguồn dạy và chọn mẫu đã có. V11 khóa lựa chọn trước khi chạy để tránh việc chính student đang học làm thay đổi nhóm so sánh.

### 12. [Improved Knowledge Distillation for Pre-trained Language Models via Knowledge Selection](https://aclanthology.org/2022.findings-emnlp.464.pdf)

Findings EMNLP 2022, §3 và §5, Bảng 3

**Cách làm.** Tạo state từ đặc trưng teacher và student qua MLP. Actor–critic học hành động cứng hoặc mềm cho bốn nguồn gồm response, feature, relation và nhãn thật. Reward dựa trên thay đổi CE trên development.

**Kết quả.** BERT6 trên MNLI-m/mm, vanilla 82,4/81,6, random-soft 82,2/81,3, hard 82,6/81,8 và soft 83,1/82,1.

**Hệ quả cho GR2.** Chọn knowledge theo bước đã có. Không dùng V11 validation làm reward. Nếu thử policy sau này, phải có split riêng và trả chi phí tối ưu.

### 13. [Selective Knowledge Distillation for Neural Machine Translation](https://aclanthology.org/2021.acl-long.504.pdf)

ACL 2021, Bảng 1 và Thuật toán 1

**Cách làm.** Đưa CE từng từ của student vào hàng đợi. Bật KD trên từ thuộc top r% CE cao, từ khác vẫn học nhãn. So với chọn ngẫu nhiên và nhiều tiêu chí khác.

**Kết quả.** WMT14 En-De, BLEU 28,14 khi distill tất cả, random-half 28,18, chọn Word CE cao 28,42, thấp 27,78 ở bảng tiêu chí.

**Hệ quả cho GR2.** Chọn phần khó để KD có tiền lệ. V11 giữ KD logits mọi câu và chỉ chọn nơi thêm loss đặc trưng. Nhóm hoán vị giúp đối chiếu việc tập trung vào lỗi student.

### 14. [Exploring the Knowledge Transferred by Response-Based Teacher-Student Distillation](https://cse.buffalo.edu/~jsyuan/papers/2023/mmfp2061-song.pdf)

Bản tác giả, Hình 8, §5–6 và Bảng 1

**Cách làm.** So các teacher, nghiên cứu biên quyết định và tác dụng của mẫu teacher sai. Efficient Distillation thay đổi nhiệt độ và nguồn teacher qua hai giai đoạn. Bài kiểm cả cấu hình huấn luyện kéo dài.

**Kết quả.** ImageNet ResNet18, lịch advanced cho 72,30 không KD, 72,90 với KD, 74,07 EffDstl. KD lịch 100 epoch là 70,67. Lịch advanced đổi cả scheduler và số epoch.

**Hệ quả cho GR2.** Không gạt bỏ nhãn thật hay tín hiệu logits trên toàn bộ câu F sai. kd_more là phép so bắt buộc. Kết quả ở ảnh không xác nhận lợi ích trên MNLI.

## Giữ hành vi cũ và hình học giữa các mẫu

### 15. [Darwinian Model Upgrades · Model Evolving with Selective Compatibility](https://arxiv.org/pdf/2210.06954)

arXiv 2210.06954, §3.3, công thức 8–11, Bảng 3

**Cách làm.** Học embedding mới tương thích chọn lọc với classifier cũ. Dùng entropy của đặc trưng cũ qua classifier cũ để đặt trọng số trong batch. Thêm MLP ánh xạ đặc trưng cũ sang không gian mới.

**Kết quả.** GLDv2-test khi tăng dữ liệu 30% lên 100%, M(new,old) từ 21,12 khi đều trọng số lên 22,56 khi theo entropy, M(new,new) từ 24,55 lên 25,00.

**Hệ quả cho GR2.** Bảo vệ đặc trưng có chọn lọc đã có trong retrieval. V11 dùng trạng thái đúng của student cũ ở nhiệm vụ ba nhãn. K vẫn có thể cản gradient có ích.

### 16. [Similarity-Preserving Knowledge Distillation](https://arxiv.org/pdf/1907.09682)

arXiv 1907.09682v2, §3 và Bảng 2

**Cách làm.** Làm phẳng đặc trưng theo mẫu, tính Gram giữa các hàng, chuẩn hóa từng hàng, phạt bình phương chênh lệch hai ma trận. Hai mạng có thể khác chiều, không yêu cầu đồng nhất hệ trục.

**Kết quả.** CIFAR-10, WideResNet-16-1 học từ WideResNet-40-1, median error KD 8,48%, SP 8,13%.

**Hệ quả cho GR2.** Nếu vector lệch hệ tọa độ, đo quan hệ là hướng có cơ sở. Microbatch 4 chỉ tạo 6 cặp không thứ tự, tích lũy 8 lần không tự biến nó thành Gram của 32 mẫu.

### 17. [Relational Knowledge Distillation](https://arxiv.org/pdf/1904.05068)

arXiv 1904.05068v2, phần distance và angle, Bảng 4

**Cách làm.** Chuẩn hóa khoảng cách cặp bằng trung bình, dùng Huber để khớp teacher. Với ba điểm đo cos giữa hai hướng từ một điểm chung và khớp các góc. Kết hợp được với KD logits.

**Kết quả.** CIFAR-100, KD logits 74,26%, KD logits kèm khoảng cách và góc 74,66%. Tiny ImageNet lần lượt 57,65 và 58,15%.

**Hệ quả cho GR2.** Quan hệ giữa các input đã có tiền lệ. Nên khóa cách lấy cặp và kiểm ngân sách trước khi thêm. V11 không giả vờ đang chạy RKD.

### 18. [Positive-Congruent Training · Towards Regression-Free Model Updates](https://arxiv.org/pdf/2011.09161v3)

arXiv 2011.09161v3 · §4, Bảng 1 và 3

**Cách làm.** Cộng loss nhiệm vụ với khoảng cách tới đầu ra cũ, tăng trọng số trên ví dụ model cũ đúng. Dạng trọng số α + β·1[old đúng]. So KL phân bố và bình phương chênh logits. Khi suy luận chỉ dùng bản mới.

**Kết quả.** Đánh giá ảnh trong nhiều kiểu cập nhật. Các ablation thay mức ưu tiên mẫu đúng để đo đồng thời tỷ lệ lỗi và negative flips. Kết quả tái áp dụng trong NLP ở bài SLU kế tiếp.

**Hệ quả cho GR2.** Gated KD theo teacher đúng đã có tiền lệ. Cần so trực tiếp với F đúng, chưa thể xem việc thêm điều kiện đúng là đóng góp.

## Đọc nối từ hồ sơ V10B

### 19. [Debiased Distillation by Transplanting the Last Layer](https://arxiv.org/pdf/2302.11187)

arXiv 2302.11187v1 · §4, công thức 3–5, Bảng 1

**Cách làm.** Lấy teacher học Group DRO. Chép lớp phân loại cuối và đóng băng. Học đặc trưng student gần đặc trưng teacher bằng bình phương khoảng cách, ưu tiên ví dụ một mạng ERM nhận diện sai. Nếu khác chiều, thêm phép chiếu. BERT và DistilBERT trong thí nghiệm văn bản khớp chiều.

**Kết quả.** MultiNLI, trung bình và nhóm tệ nhất. KD α=0,5 đạt 57,5 và 46,2. SimKD 70,7 và 64,1. DeTT 74,8 và 70,2.

**Hệ quả cho GR2.** Một đối chứng để tách chất lượng biểu diễn khỏi biên phân lớp. Teacher F của ta học CE, không thừa hưởng bảo đảm của Group DRO. Cùng chiều 768 cũng chưa chắc cùng hệ tọa độ.

### 20. [Using Early Readouts to Mediate Featural Bias in Distillation](https://arxiv.org/pdf/2310.18590v2)

arXiv 2310.18590v2 · công thức 3–5, Thuật toán 1, Bảng 1

**Cách làm.** Cứ L epoch huấn luyện đầu phụ tại độ sâu d trong R epoch với CE. Lấy cm bằng hiệu hai xác suất lớn nhất. Nếu đầu phụ đúng đặt w=1, nếu sai đặt w=exp(β·cm^α). Loss student là (1−λ)CE + λw·KD. Chỉ nhánh KD được nhân trọng số, không cần đầu phụ khi dự đoán.

**Kết quả.** MultiNLI trong bảng này, DEDIER đạt trung bình 80,1 và tệ nhất 78,9. Dòng DeTT ở đây là 78,9 và 77,9, khác 74,8 và 70,2 trong bản DeTT phía trên. Chưa xác minh nguyên nhân.

**Hệ quả cho GR2.** Đầu phụ có thể hướng dẫn train hoặc quyết định lúc suy luận. Cần đo riêng. Không ghép hai bảng để tuyên bố mức cải thiện. Chưa đối chiếu độc lập PDF WACV.

### 21. [Robustness Challenges in Model Distillation and Pruning for Natural Language Understanding](https://aclanthology.org/2023.eacl-main.129.pdf)

EACL 2023 · §4, công thức 1–3, Bảng 4

**Cách làm.** RMC lấy BERT qua năm mức thưa bằng pruning trọng số lặp. Tính phương sai loss từng mẫu qua năm bản. Co giãn tuyến tính thành d trong [α,1]. Đích teacher mới tỉ lệ p_j^d sau chuẩn hóa. Mẫu dễ được làm mềm nhiều hơn, khó giữ sát teacher. Dùng cùng giám sát nhãn thật.

**Kết quả.** BERT thưa 40%, MNLI dev và HANS. Vanilla 84,0 và 54,7. Distil 84,1 và 56,2. RMC 84,2 và 58,6. BERT gốc 84,2 và 59,8.

**Hệ quả cho GR2.** So sánh nhiều mức nén để chọn tín hiệu KD đã có. Phương sai cao không cho biết lỗi xuất hiện ở độ sâu nào hoặc hướng sửa có phá câu đúng khác. HANS gộp non-entailment nên không đo riêng C/N.

### 22. [Distilling Robustness into Natural Language Inference Models with Domain-Targeted Augmentation](https://arxiv.org/pdf/2305.13067)

arXiv 2305.13067v3 · §2.4, Bảng 1

**Cách làm.** DTA mô tả thể loại đích cho model sinh, tạo premise và hypothesis theo từng nhãn. Vì nhãn sinh không đáng tin, dùng câu như dữ liệu không nhãn cho KD. DMU tăng tần suất các câu student từng sai ngay trong distillation, có bản hợp lỗi nhiều model.

**Kết quả.** BERT 110M sang TinyBERT 4,4M. SNLI-hard và MNLI-m lần lượt là KD 60,02 và 55,82, DMU 65,94 và 54,08, DTA 60,26 và 57,17, cả hai 66,04 và 56,54.

**Hệ quả cho GR2.** Một can thiệp có thể giúp nhóm khó nhưng giảm chuyển miền. Đây là tiền lệ cho lấy mẫu theo lỗi. Không mặc định cứ ghép hai loss là tốt hơn. Chưa đối chiếu PDF ACL.

## PDF còn thiếu

Chỉ có thông tin thư mục hoặc trích đoạn, chưa dùng làm bằng chứng về chi tiết phương pháp hoặc kết quả. Hai bài đầu và bài thứ ba được ưu tiên. Đặt PDF vào .\Paper khi có. Không cần tải để chạy V11.

1. [DDK: Dynamic structure pruning based on differentiable search and recursive knowledge distillation for BERT](https://www.sciencedirect.com/science/article/pii/S0893608024000881) — Đọc trước. Cần kiểm teacher từng vòng, cách tìm cấu trúc và dữ liệu phục hồi.
2. [Joint structured pruning and dense knowledge distillation for efficient transformer model compression](https://www.sciencedirect.com/science/article/pii/S0925231221008390) — Đọc trước. Cần ánh xạ giữa các lớp cắt và lớp teacher, bảng ablation loss.
3. [Teach sample-specific knowledge: Separated distillation based on samples](https://www.sciencedirect.com/science/article/pii/S0952197625027277) — Gần với phân luồng theo đúng sai. Phần công khai nói tới KL xuôi, KL ngược và CE. Cần kiểm cơ chế chọn, có dùng trạng thái student hay không.
4. [Teacher–student complementary sample contrastive distillation](https://www.sciencedirect.com/science/article/pii/S0893608023006597) — Cần kiểm cách chia ví dụ bổ sung giữa hai mạng và xây cặp âm/dương.
5. [Improving post-training structured pruning via two-stage reconstruction](https://www.sciencedirect.com/science/article/pii/S0957417425025473) — Cần đối chiếu tái tạo activation trước và sau cắt cùng cách tích lũy sai số.
6. [Knowledge from the original network: restore a better pruned network with knowledge distillation](https://link.springer.com/content/pdf/10.1007/s40747-020-00248-y.pdf) — Bản Springer. Cần kiểm cách chuyển kiến thức mạng gốc sau pruning.

Bản arXiv có sẵn cho DEDIER và DMU trong hồ sơ cũ, vẫn còn yêu cầu đối chiếu bản nhà xuất bản ở báo cáo trước. Nguồn ScienceDirect được tách khỏi các bài đã đọc ở trên.
