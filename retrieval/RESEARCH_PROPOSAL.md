# GR2 Research Proposal — Version 0.2 (24 October 2026)
## Investigating Knowledge Transfer Mechanisms for Compact Text Embedding Models

**Định hướng tiếng Việt:** Khảo sát cơ chế chuyển giao tri thức khi chưng cất mô hình biểu diễn văn bản nhỏ gọn.

**Phạm vi khoa học:** Knowledge Distillation (KD) methodology. **Experimental setting:** pretrained teacher encoder → compact student text embedding encoder. **Bài đánh giá chính:** semantic retrieval; **bổ sung:** representation geometry, STS, kích thước, chi phí huấn luyện và CPU latency. **Trạng thái:** proposal khảo sát; chưa có gap/method mới đã được chứng minh.

## 1. Tóm tắt

Text embedding models biến văn bản thành các vector được sử dụng trong semantic search, phân loại, clustering và nhiều hệ thống truy xuất. Trong bối cảnh giới hạn bộ nhớ và chi phí suy luận, compact student encoders có ý nghĩa ứng dụng. Knowledge Distillation (KD) cho phép sử dụng tín hiệu từ một teacher mạnh để hướng dẫn quá trình học của student; tuy nhiên hiệu quả chuyển giao không thể suy ra chỉ từ việc teacher lớn hơn. Cấu trúc thông tin của teacher, capacity của student, tập dữ liệu và loss huấn luyện đều có thể ảnh hưởng đến kết quả. Những nghiên cứu như RKD, EMO, TALAS và LEAF đã giải quyết nhiều khía cạnh quan trọng, nên dự án không đặt sẵn một loss mới. Trong GR2, nghiên cứu sẽ khảo sát có kiểm soát **output/score/relational KD**, các baseline không KD và mối liên hệ giữa tín hiệu KD, hình học của embeddings và chất lượng truy xuất. Một giới hạn chỉ được nâng lên thành research gap sau khi có bằng chứng thực nghiệm và đối chiếu trực tiếp với prior art mạnh nhất. Mục tiêu GR2 là một thực nghiệm tái lập được và research question cho ĐATN; không cam kết trước novelty hay kết quả được công bố.

## 2. Motivation: vấn đề trước, KD sau

Một query encoder đủ nhỏ có thể giúp một hệ thống truy xuất tài liệu vận hành với chi phí bộ nhớ và suy luận thấp hơn. Nhưng giảm năng lực mô hình có thể làm suy giảm khả năng phân biệt những tài liệu tương tự và không tương tự về ngữ nghĩa. Câu hỏi mô hình học biểu diễn là: **Làm sao student giới hạn capacity giữ được tri thức hữu ích của teacher để biểu diễn văn bản?**

KD là một họ phương pháp đáng khảo sát vì teacher cung cấp supervision phong phú hơn nhãn cứng: vector đầu ra, điểm similarity, quan hệ giữa mẫu, hidden states và attention. Tuy vậy, các tín hiệu này **không tương đương**, và việc khớp teacher gần hơn trong không gian vector chưa chắc làm task tốt hơn. Một pretrained small model hoặc supervised learning đơn giản có thể đã mạnh; chúng là **đối chứng cần thiết**, không phải phương án thay thế mục tiêu nghiên cứu KD khi pilot chưa tốt.

**Motivation khoa học** của nghiên cứu là hiểu *khi nào, bằng cơ chế gì, và vì sao* việc truyền các dạng thông tin khác nhau cho student compact đạt hoặc không đạt hiệu quả. **Motivation ứng dụng** của nghiên cứu là compact embeddings hữu ích cho retrieval trong môi trường tài nguyên hạn chế. Bản GR2 **không** khẳng định đã xây dựng một hệ thống IoT hoặc đang nghiên cứu pruning/quantization.

## 3. Research problem và giả thuyết thăm dò

### Research problem ở mức khảo sát

Cho teacher T và student S được chọn từ các pretrained text embedding models, có giới hạn về tham số và bộ nhớ của S, nghiên cứu mối tương tác giữa **loại teacher signal**, **capacity student** và **downstream utility** trong quá trình distillation. Đây chưa phải một research gap độc quyền.

### Các research questions

- **RQ0 (feasibility):** Trong setting được chọn, teacher có thật sự có task advantage so với compact pretrained student không? Baseline SFT kiểm soát ra sao?
- **RQ1 (signal):** Khi giữ nguyên student, train examples và optimization budget, output-embedding matching, score distribution matching và relational matching tạo khác biệt nào về quality?
- **RQ2 (mechanism):** Sự khác biệt quality có liên quan đến thay đổi geometry, retrieval ranking, teacher–student disagreements hoặc mô hình/capacity không?
- **RQ3 (gap validation):** Hiện tượng quan sát được còn tồn tại sau strong baselines và những công trình gần nhất như EMO, TALAS, LEAF, RKD, ADAM hay không? Nếu có, điều kiện và nguyên nhân nào đủ hẹp để hình thành research problem ĐATN?

### Những giả thuyết phải được phép bác bỏ

- **H1 (chưa xác nhận):** Không phải mọi loại KD signal đều hữu ích như nhau cho một student hạn chế capacity trong một task retrieval.
- **H2 (chưa xác nhận):** Representation match và downstream retrieval quality có thể không biến thiên đồng nhất.
- **H3 (chưa xác nhận):** Một số nhóm query/document hoặc model-pair conditions gây transfer failure lặp lại dưới nhiều seeds.

Không được dùng H1–H3 làm motivation 'đã chứng minh' trước khi chạy và khảo sát prior art.

## 4. Phạm vi và ranh giới

| Thuộc tính | Quyết định ban đầu | Vì sao / caveat |
|---|---|---|
| Lĩnh vực | Method-driven embedding KD | KD là core nghiên cứu, không chỉ một bước ứng dụng |
| Kiến trúc | Bi-encoder SentenceTransformer cho teacher/student | Dễ truy vết input/output và gradients |
| Teacher pilot | all-mpnet-base-v2 (~base encoder) | Chỉ ứng viên; phải xác nhận chất lượng |
| Student pilot | all-MiniLM-L6-v2 (compact) | Dùng cùng student backbone cho các method |
| Dữ liệu | BEIR SciFact, truy vấn và corpus scientific abstracts | Dataset nhỏ giúp smoke/eval; không đủ để claim generalization |
| Primary metric | nDCG@10, Recall@10 | Phù hợp retrieval thực tế hơn chỉ STS |
| Representation diagnostic | Relation MSE, linear CKA, ranks / errors | Diagnostic, không tự tạo novelty |
| Efficiency | #params, CPU batch=1 p50/p95; GPU memory train | Laptop CPU là proxy, không phải benchmark IoT |
| Không làm trong GR2 | Agent, generative SLM KD, hardware optimization, full reimplementation 100 papers | Giữ scope, chỉ mở nếu có bằng chứng |

**Quan trọng:** số chiều output embedding khác với số tham số encoder; giảm vector dimension không tự động làm encoder chạy nhanh. Một student 22M có thể tốt hoặc yếu tùy task, vì vậy không thể chỉ lấy parameter ratio làm đại diện quality.

## 5. Pipeline chuẩn và chỗ có thể can thiệp

### 5.1. Forward computation (retrieval)

Raw query q → tokenizer T/S → encoder → pooling → normalize → e(q); document d → encoder → e(d); score(q,d) = e(q)^T e(d); xếp hạng documents. Trong pilot symmetric retrieval, cùng một encoder mã hóa query và document. Chỉ student được giữ lại để suy luận sau training.

### 5.2. Training KD

1. Data: lấy các query–positive-document pairs từ **train-fit partition**, không lấy test labels.
2. Frozen teacher: chạy teacher trên cùng query/doc, lấy embeddings e_T(q), e_T(d) và các quan hệ hay scores phù hợp.
3. Trainable student: sinh embeddings e_S(q), e_S(d); nếu dim khác và mục tiêu đòi cùng tọa độ, thêm learned projection W.
4. Supervised loss: in-batch contrastive CE từ query-positive pairs; chú ý khả năng false negatives.
5. KD loss: chọn **một** trong các tín hiệu đơn giản cho comparison. Không gộp tất cả trước khi hiểu tác động của từng phần.
6. Backward: freeze teacher, cập nhật student bằng AdamW; log train steps, seed, times, VRAM.
7. Validation: đánh giá các model trên held-out dev queries; official test không dùng để tune.
8. Diagnosis: quan sát query-level failures và geometry changes; lập hypotheses, so nearest papers.

### 5.3. Toán học — baseline, KHÔNG phải đóng góp mới

Với batch B và biểu diễn chuẩn hóa: E_T^q ∈ R^{B×d_T}, E_S^q ∈ R^{B×d_S}; tương tự cho docs. Nếu d_T≠d_S, projected output S'=norm(WE_S) có cùng số chiều d_T.

- **Task loss:** L_sup = −1/B Σ_i log [exp( e_S(q_i)·e_S(d_i) /τ) / Σ_j exp(e_S(q_i)·e_S(d_j)/τ)] .
- **Output embedding KD:** L_out = ½ MSE(norm(We_S(q)), e_T(q)) + ½ MSE(norm(We_S(d)), e_T(d)).
- **Retrieval score KD:** P_T(i,j) = softmax_j(e_T(q_i)·e_T(d_j)/τ); L_score = (1/B)Σ_i KL(P_T(i,:) || P_S(i,:)).
- **Within-space relational KD (simplified):** R_T^q = E_T^q(E_T^q)^T; R_S^q = E_S^q(E_S^q)^T; L_rel = ½ MSE(R_T^q,R_S^q)+½MSE(R_T^d,R_S^d).
- **Optimization:** L = L_sup + λ L_KD. Thiết kế variants giữ λ, optimizer, data và steps có thể so sánh, nhưng độ lớn loss khác nhau vẫn là confound cần kiểm.

Cần phân biệt score KD, relational MSE và feature matching với loss thật của RKD/EMO/TALAS. Những prototype này KHÔNG phải faithful reimplementation các paper đó.

## 6. Baselines và thí nghiệm tối thiểu

| Condition | Source of supervision | Why run? | Control |
|---|---|---|---|
| Frozen teacher | Không train | Kiểm teacher task advantage | Cùng qrels, corpus, metric |
| Frozen compact student | Không train | Kiểm pretrained ceiling | Cùng eval |
| SFT student | Gold q–positive pairs | Đo lợi ích không KD | Cùng data/steps/student |
| SFT + projection | Gold pairs + extra head | Fair architectural control với output MSE | Cùng parameter head |
| Output-MSE KD | Teacher embeddings + supervised | Kiểm ảnh hưởng bắt chước tọa độ | Dim projection + same data |
| Score-KD | Teacher relevance score distributions | Kiểm transfer ranking behavior | Same candidate set |
| Relation-KD | Teacher intra-batch similarity geometry | Kiểm structural transfer | Same normalized batch |
| BM25 / strong small model | Không KD | Sanity check ứng dụng và ceiling | Không dùng để tự động bỏ KD |

**Bảo vệ phép đo:** SciFact `train` chia ổn định theo hash(query ID) 80% fit/20% dev. Model choice/hyperparameters dựa trên dev. Chỉ chạy official `test` khi protocol đã khóa. Báo cáo nDCG@10, Recall@10, các ví dụ top-k, số tham số, CPU latency, GPU memory, seeds và chi phí teacher supervision. Baseline 20 bước chỉ có ý nghĩa kiểm pipeline, chưa được gọi là kết quả khoa học.

## 7. Nếu KD kém thì làm gì? (không tự động bỏ KD)

**G0: Implementation validity.** Sai data split, loss scale, projection, freeze teacher, tokenizer/pooling, batch false negatives hay learning rate? Nếu có, sửa lỗi và chạy lại.

**G1: Teacher informativeness.** Teacher có tốt hơn student trên task? Nếu không, chuyển sang teacher/student pair phù hợp; vẫn trong KD.

**G2: Signal and capacity analysis.** KD loss giảm nhưng retrieval không cải thiện? Kiểm representation geometry, q–d ranking, student capacity và data quality; so output/score/relation KD.

**G3: Prior-art audit.** RKD/EMO/TALAS/LEAF/ADAM đã giải quyết failure đó chưa? Nếu có, replicate/sử dụng làm baseline mạnh, không nhận là mới.

**G4: Research gate.** Một failure mode chỉ được xem là candidate gap nếu nó có tính lặp lại, có hậu quả task/compute, không được baseline dễ giải quyết và khác prior art rõ ràng. Nếu không, tiếp tục khảo sát **trong KD**, không bịa loss hay tuyên bố paper.

**G5: Mốc ĐATN.** Nếu sau thời gian hợp lý không có gap đáng làm, trao đổi với thầy về đổi bài toán/setting *trong các nhánh KD* hoặc một ĐATN dạng reproduction + systematic analysis; đừng hứa phương pháp mới bằng mọi giá.

## 8. Thư viện đọc và cách dùng các nghiên cứu đã công bố

Bắt đầu 26 papers cốt lõi trong bảng tính, gồm Hinton, FitNets, Sentence-BERT, SimCSE, multilingual sentence embedding KD, RKD, SPKD, BEIR/MTEB, EMO, TALAS, LEAF, MIPIC, SRA/MTA và ADAM. Đọc theo câu hỏi cần trả lời; không phải tuần đầu đọc 100 papers. Bảng `Paper_Comparison` lưu đúng paper claim cùng input/output, teacher/student, tensor shapes, pipeline, loss, optimizer, dữ liệu và ablation. Những chi tiết chưa đọc full text phải để 'Chưa xác minh'.

**Có thể kế thừa có trích dẫn:** ý tưởng, công thức đã công bố, kết quả trong setting gốc, thư viện evaluation, pretrained checkpoints. **Không thể kế thừa như kết quả riêng:** accuracy mới trên cặp model/dataset của bạn, ablation, runtime, failure patterns, hay so sánh matched-budget mà bạn chưa chạy.

## 9. Deliverables và mốc giám sát

- **24–30/10:** hiểu pipeline embedding, download SciFact, chạy frozen teacher/student và toy math, lưu ít nhất một bảng score/latency thật.
- **31/10–06/11:** pilot SFT, output, score và relational KD có split fit/dev; first error-case report; đọc EMO/TALAS/LEAF.
- **07–20/11:** controlled runs, geometry diagnostic, teacher capacity + model pair sanity; không công bố 'gap' chỉ dựa một metric.
- **21/11–11/12:** failure categorization, prior-art collision audit, lựa chọn tối đa 2 RQs; xin thầy phản biện.
- **12/12–07/01:** thử một can thiệp nhỏ nếu có gap và đủ evidence, otherwise diagnostic-reproduction report + ĐATN proposal; hoàn thiện repo, Figures, defense.
- **ĐATN đến khoảng 07/2027 (dự kiến):** chọn RQ, baseline mạnh hơn, đa seed/model/domain, ablation, method và kết quả; nếu có cơ sở, viết paper từ cuối giai đoạn ĐATN và tiếp tục sau tốt nghiệp. Không cam kết acceptance.

## 10. Mẫu weekly research update với thầy

Một trang: (1) Problem/motivation tuần này (2) Read papers: *tác giả đã chứng minh điều gì* (3) Experiment setup: model, data, split, seed, loss, metrics (4) Con số và failure-case mới (5) Các giả thuyết bị bác bỏ và confounds (6) Hai câu hỏi cần thầy phản biện (7) Next-week decision. Mỗi claim phải liên kết với paper+trang hoặc file `results/` thực tế. Không đánh đồng implementation đã xong với research hypothesis đã được xác nhận.

## 11. Hợp đồng phân tích paper cho các lượt sau

Khi có paper mới, làm theo thứ tự: Metadata/source → Motivation (problem vs method) → input/output → teacher/student dataflow → architecture + tensor dimensions → loss chi tiết + gradient → optimization → inference → experiment/datasets/metrics → ablations → limitations → verified prior art → side-by-side pipeline với các paper đã đọc → giả thuyết liên quan GR2. Vẽ sơ đồ tổng thể trước, rồi zoom tới token/embedding geometry theo kiểu 3Blue1Brown, nhưng **mô tả đúng paper chứ không vẽ method khác**.

## 12. Nguồn cốt lõi và giới hạn của bản proposal

- Hinton et al., *Distilling the Knowledge in a Neural Network* (2015). https://arxiv.org/abs/1503.02531
- Reimers & Gurevych, *Sentence-BERT* (EMNLP 2019). https://aclanthology.org/D19-1410/
- Reimers & Gurevych, *Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation* (EMNLP 2020). https://aclanthology.org/2020.emnlp-main.365/
- Park et al., *Relational Knowledge Distillation* (CVPR 2019). https://openaccess.thecvf.com/content_CVPR_2019/html/Park_Relational_Knowledge_Distillation_CVPR_2019_paper.html
- Muennighoff et al., *MTEB* (EACL 2023). https://aclanthology.org/2023.eacl-main.148/
- Thakur et al., *BEIR* (NeurIPS 2021). https://arxiv.org/abs/2104.08663
- Truong et al., *EMO* (EMNLP 2025). https://aclanthology.org/2025.emnlp-main.385/
- Dao et al., *TALAS* (ACL 2026). https://aclanthology.org/2026.acl-long.1509/
- Vujanic & Rückstieß, *LEAF* (ACL 2026). https://aclanthology.org/2026.acl-long.2008/
- Tao et al., *ADAM* (Findings ACL 2024). https://aclanthology.org/2024.findings-acl.692/

**Sự thật chưa có:** chưa chạy real model ở môi trường tạo tài liệu này; chưa có kết quả retrieval thực, method mới hoặc gap đã xác thực. Tất cả outcome và model-pair advantages là câu hỏi cần đo.
