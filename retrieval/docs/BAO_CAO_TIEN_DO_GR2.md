---
title: "BÁO CÁO TIẾN ĐỘ NGHIÊN CỨU GR2"
subtitle: "Khảo sát khả năng truyền tri thức cho mô hình biểu diễn văn bản nhỏ gọn trong truy xuất ngữ nghĩa"
date: "25/10/2026 · Báo cáo giai đoạn khảo sát ban đầu"
lang: vi-VN
---

> **Phạm vi của báo cáo.** Đây là báo cáo **nghiên cứu thăm dò**, dùng các phép đo và mã nguồn trong `GR2_FULL_REVIEW.zip`, không phải báo cáo kết quả phương pháp mới. Thuật ngữ tiếng Anh xuất hiện lần đầu được giải thích bằng tiếng Việt. Các mã tệp trong ngoặc vuông là địa chỉ bằng chứng trong dự án. Đề tài hiện chưa chốt đóng góp mới hay tuyên bố rằng KD tốt hơn SFT.

## Tóm tắt điều hành

Trong các hệ thống tìm kiếm văn bản theo **ý nghĩa** (*semantic retrieval*), thay vì chỉ đối chiếu từ khóa, mỗi câu truy vấn và tài liệu được mã hóa thành một **vector biểu diễn** (*embedding*); độ tương đồng giữa các vector được dùng để xếp hạng tài liệu. Bộ mã hóa lớn có thể có chất lượng cao nhưng đòi hỏi nhiều tham số và chi phí xử lý; bộ mã hóa nhỏ dễ triển khai hơn nhưng có thể đánh đổi chất lượng. Từ đó hình thành câu hỏi nghiên cứu: **Liệu tri thức từ bộ mã hóa lớn hơn có làm một bộ mã hóa nhỏ tìm tài liệu đúng tốt hơn so với chỉ tinh chỉnh bằng dữ liệu có nhãn, và trong điều kiện nào?**

Giai đoạn đầu sử dụng hai mô hình pretrained có sẵn — `all-mpnet-base-v2` (teacher, 109,49 triệu tham số; 768 chiều) và `all-MiniLM-L6-v2` (student, 22,71 triệu tham số; 384 chiều) — cùng bộ SciFact. Chúng tôi tạo **custom development set** gồm 169 truy vấn, giữ lại 640 truy vấn có nhãn để huấn luyện, đánh giá trên 5.183 tài liệu. Trước khi huấn luyện, teacher đạt nDCG@10 **0,6700**, student **0,6534** và baseline từ khóa BM25 **0,6709**. Khoảng cách teacher–student nhỏ và không đồng đều: teacher tốt hơn ở 36 truy vấn, student tốt hơn ở 27, hai bên bằng điểm ở 106.

Từ quan sát đó, chúng tôi thiết lập đối chứng **tinh chỉnh có giám sát (SFT)** và ba hướng **chưng cất tri thức (KD)**: khớp phân phối điểm, khớp quan hệ giữa vector và khớp trực tiếp vector sau tầng chiếu. Mỗi phương pháp mới chỉ chạy **20 bước, batch 4, seed 42**, cùng bộ nhãn train-fit; đây là pilot để kiểm tra khả thi và hình thành giả thuyết. Trong kết quả hiện tại, **chưa phương pháp KD nào tạo được cải thiện rõ ràng so với SFT ghép cặp**. Kiểm toán riêng xác nhận Output MSE KD có thay đổi trọng số nhưng không thay đổi nDCG trên cả 169 truy vấn. Một batch kiểm toán gradient ở checkpoint sau huấn luyện cho thấy Score KD và Relation KD có hướng gradient cạnh tranh với supervised loss; đây là bằng chứng mô tả **tại một batch**, chưa phải nguyên nhân nhân quả đã được chứng minh.

**Kết luận tiến độ:** đã có môi trường, pipeline train/eval, baseline, checkpoint, phân tích query-level và audit. **Nhiệm vụ sắp tới** là củng cố thiết lập thí nghiệm, so teacher phù hợp hơn, tăng ngân sách hợp lý, chạy nhiều seed và đối chiếu sát các paper embedding KD trước khi quyết định có cần cải tiến hàm loss hay cách lấy mẫu dữ liệu hay không.

![Hình 1. Chuỗi lập luận nghiên cứu; mỗi thí nghiệm xuất phát từ một câu hỏi cần trả lời.](figures/story.png){width=3.6in}

## 1. Bối cảnh, động cơ và bài toán

### 1.1. Bài toán ứng dụng ở mức nền tảng

Giả sử người dùng hỏi: “Rapamycin ảnh hưởng như thế nào đến ruồi giấm?”. Hệ thống có một kho hàng nghìn tóm tắt nghiên cứu khoa học và cần **xếp những tài liệu có liên quan lên đầu**. Một cách là so trùng từ khóa (BM25); một cách khác là dùng một mạng học máy chuyển mỗi văn bản thành vector, sau đó tìm các vector gần nhau. Truy xuất ở đây **không phải sinh câu trả lời**, không phải chatbot, cũng chưa phải hệ thống RAG hoàn chỉnh. Nó là một tác vụ cụ thể để huấn luyện và kiểm tra chất lượng vector.

Việc chọn bài toán retrieval phù hợp với hướng **compact text embeddings** bởi chất lượng vector có thể được đo bằng thứ hạng tài liệu đúng, còn chi phí triển khai có thể đo qua kích thước mô hình và thời gian tạo vector. Tuy nhiên, thực nghiệm trên SciFact **chưa chứng minh hệ thống chạy tốt trên IoT/điện thoại**. Mục tiêu dài hạn tiết kiệm tài nguyên chỉ là động cơ; phần đã đo là retrieval trên PC/CPU, chưa phải benchmark thiết bị biên.

### 1.2. Vì sao nghĩ đến Knowledge Distillation?

**Knowledge Distillation (KD — chưng cất tri thức)** là quá trình huấn luyện mô hình học sinh (*student*) bằng những tín hiệu do mô hình giáo viên (*teacher*) tạo ra. Thay vì bắt student chỉ học “tài liệu nào đúng”, KD có thể cho biết teacher **chấm các tài liệu khác nhau ra sao**, **các câu có quan hệ như thế nào**, hoặc **đã tạo ra vector gì** [1, 3, 4]. Cách làm này có cơ sở nghiên cứu trước đó; nhưng việc teacher lớn hơn **không bảo đảm** student sẽ học tốt hơn.

Vì vậy, motivation hợp lý không phải “KD chắc chắn có ích”, mà là **cần kiểm tra có ích không, bằng điều kiện và đối chứng nào**. Một teacher tốt trung bình vẫn có thể mắc lỗi ở một số truy vấn; một student pretrained vốn rất tốt có thể còn ít khoảng trống để cải thiện. Đó là lý do đề tài khởi đầu bằng phép đo teacher/student và SFT trước khi nghĩ tới loss mới.

### 1.3. Mục tiêu và câu hỏi nghiên cứu ở giai đoạn hiện tại

**Mục tiêu chung:** xây dựng và kiểm toán một quy trình nghiên cứu KD trên mô hình biểu diễn câu gọn nhẹ, nhằm xác định điều kiện mà tín hiệu từ teacher có thể cải thiện hiệu quả truy xuất **bổ sung** so với việc dùng nhãn train.

- **RQ1 — Chất lượng ban đầu:** model nhỏ tốt tới đâu; teacher có thực sự hơn student trên cùng tập truy vấn và kho tài liệu? BM25 không sử dụng embedding làm được tới đâu?
- **RQ2 — Sự khác biệt:** khi teacher tốt hơn trung bình, có bao nhiêu truy vấn student lại tốt hơn? Hình học tương đồng giữa các vector có liên hệ gì với kết quả retrieval?
- **RQ3 — Giá trị bổ sung:** huấn luyện student bằng nhãn (SFT) và huấn luyện bằng nhãn + teacher (KD) cho kết quả gì khi được đối chứng đúng cấu trúc?
- **RQ4 — Tín hiệu tối ưu:** nếu KD không hơn SFT trong pilot, đóng góp và hướng của gradient từng loss như thế nào? Cần nghiên cứu thêm yếu tố nào?

**Chưa phải mục tiêu đã hoàn thành:** đề xuất một thuật toán KD hoàn toàn mới, chứng minh teacher gây negative transfer, chứng minh hiệu quả trên thiết bị biên hoặc tuyên bố vượt kết quả của các công trình mới như EMO/TALAS/LEAF.

## 2. Công trình liên quan và nguồn gốc các thành phần

Một số ý tưởng trong code có prior art rất rõ. Bảng sau **không có nghĩa toàn bộ paper đã được người thực hiện đọc kỹ từ đầu tới phụ lục**; đây là bảng đối chiếu nguồn khoa học, tài liệu cần học, và cách code đang kế thừa/simplify chúng. Danh mục `KD_Method_Research_Literature_and_Daily_Tracker.xlsx` có **109 mục để định vị tài liệu**, không được tính là 109 paper đã full-read.

| Nhóm | Công trình gốc/đã công bố | Vai trò trong code và khác biệt quan trọng |
|:--|:--|:--|
| Encoder biểu diễn câu | **Sentence-BERT**, Reimers & Gurevych (2019) [2] | Nền tảng mã hóa câu để so cosine; checkpoint MiniLM/MPNet dùng thư viện Sentence Transformers, không phải tự phát minh Transformer. |
| Chưng cất nói chung | **Distilling the Knowledge in a Neural Network**, Hinton et al. (2015) [1] | Ý tưởng teacher → student và soft targets. Score KD hiện tại so điểm trên tài liệu trong batch, **không phải** KD phân loại gốc. |
| Supervised retrieval | **Dense Passage Retrieval**, Karpukhin et al. (2020) [5] | Nguồn phương pháp cho bi-encoder và phân biệt cặp đúng với các ứng viên khác; `02_train.py` dùng một CE trong batch, không tái lập đầy đủ DPR. |
| Benchmark | **BEIR**, Thakur et al. (2021) [6] | Kho SciFact và ngữ cảnh đánh giá retrieval; split `train` thành fit/dev bằng hash là tự thiết kế, không phải chính thức BEIR. |
| Output matching | **Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation**, Reimers & Gurevych (2020) [3] | Ý tưởng student học vector teacher. Paper gốc dùng cặp ngôn ngữ song song; code dùng query/doc SciFact và projection 384→768. |
| Similarity KD | **Similarity-Preserving KD**, Tung & Mori (2019) [4] | Ý tưởng truyền quan hệ tương đồng; code dùng MSE của Gram query–query và doc–doc, không phải reproduction chính xác. |
| Ranking/score KD | **RocketQAv2**, Ren et al. (2021) [7] | Prior art dùng listwise distillation; code dùng teacher cố định và KL giữa ma trận điểm trên batch, không dynamic joint training. |
| Đo cấu trúc | **CKA**, Kornblith et al. (2019) [8] | Dùng đo sự tương đồng của biểu diễn teacher/student; CKA chỉ là công cụ quan sát, không phải KD loss. |
| Distillation cho retrieval | **ADAM**, Tao et al. (2024) [9] | Cho thấy cách chọn negative examples và adaptive training đã được nghiên cứu; không được coi chọn lọc data/KD là tự động mới. |
| Các công trình gần lab | **EMO** (EMNLP 2025), **TALAS** (ACL 2026), **MIPIC** (ACL 2026) [10–12] | Đã nghiên cứu attention/OT, align theo layer, Matryoshka/self-distillation; phải đọc kỹ trước khi nói có gap ở embedding geometry/layer. |
| Đối thủ gần student nhỏ | **LEAF**, Vujanic & Rückstieß (ACL 2026) [13] | Làm teacher-compatible text embeddings và công bố student retrieval khoảng 23M tham số; rất sát với giả thuyết “student nhỏ cần KD”, cần đối chứng định hướng. |

**Ranh giới nguồn gốc:** các công thức softmax, cosine, CE, MSE, KL và nDCG là toán/metric chuẩn; cài đặt bằng PyTorch là phần kỹ thuật. Những lựa chọn như MPNet/MiniLM, SciFact, hash split, λ = 0,5, τ = 0,1, 20 steps, các thành phần loss kết hợp và cách chiếu 384→768 **là quyết định của pilot này**, chưa được một paper cụ thể chứng minh là tối ưu. Nguồn mapping nằm tại `docs/NGUON_GOC_CONG_THUC.md` và chú thích `scripts/02_train.py`.

## 3. Phạm vi dữ liệu và điều kiện thí nghiệm

### 3.1. SciFact được sử dụng như thế nào?

Nguồn đầu vào là SciFact được đóng gói trong BEIR: `data/scifact/corpus.jsonl`, `queries.jsonl`, `qrels/train.tsv` [S1]. Trong dự án có **5.183 tài liệu**; mỗi tài liệu có ID, tiêu đề và nội dung. Một **query** là câu truy vấn; **qrels** (relevance judgments) là nhãn cho biết những tài liệu nào liên quan tới query.

Trong `scripts/common.py`, `load_scifact()` đọc qrels với `score > 0`, lấy các truy vấn có nhãn, rồi dùng **SHA-256 của query ID**, lấy phép chia dư cho 5 để tạo hai nhóm xác định: `fit` nếu khác 0, `dev` nếu bằng 0. Kiểm tra trên ZIP cho thấy `train.tsv` có **809 query IDs**, chia ra **640 fit / 169 dev**. 169 truy vấn này là **custom dev thuộc SciFact train**, không phải SciFact `dev` chính thức hoặc `test` chính thức. Qrels test chứa 300 truy vấn nhưng **chưa được dùng để kết luận**. Các lượt đánh giá trước đều trên 169 custom-dev queries.

**Huấn luyện:** từ mỗi query fit, code chọn **một** positive document (`sorted(rels)[0]`) → có 640 cặp (query, document đúng). **Đánh giá:** dùng 169 truy vấn custom dev so với **toàn bộ 5.183 tài liệu**, với tất cả tài liệu đúng trong qrels của từng query. Văn bản document có thể được dùng ở cả quá trình học và tìm kiếm; điều này phù hợp với thiết lập retrieval trên cùng corpus, nhưng cần nói rõ đó không phải thí nghiệm generalization sang một kho tài liệu mới.

| Thành phần | Giá trị xác minh từ ZIP | Ý nghĩa |
|:--|--:|:--|
| Corpus | 5.183 documents | Kho được xếp hạng ở mỗi lượt truy vấn |
| SciFact train qrels có positive | 809 queries | Nguồn chia fit/dev riêng |
| Fit (huấn luyện) | 640 queries, 640 cặp chọn một positive | Dùng cho optimizer cập nhật student |
| Custom dev (đánh giá) | 169 queries | Dùng so sánh các phương pháp, **không train trực tiếp** |
| Kết quả cuối trên official test | Chưa chạy | Chỉ thực hiện sau khi ổn định pipeline và hạn chế dev tuning |

### 3.2. Cấu hình mô hình và máy

| Vai trò | Mô hình | Tham số | Chiều đầu ra | Trạng thái |
|:--|:--|--:|--:|:--|
| Teacher (giáo viên) | `sentence-transformers/all-mpnet-base-v2` | 109.486.464 | 768 | Frozen trong KD; không load ở SFT |
| Student (học sinh) | `sentence-transformers/all-MiniLM-L6-v2` | 22.713.216 | 384 | Được cập nhật trong SFT/KD |
| Student có projection | MiniLM + linear Dense không bias | 23.008.128 | 768 | Đối chứng matched cho output MSE KD |

Teacher có khoảng **4,82 lần** số tham số của student gốc. Vì đây là **sentence embedding encoders**, teacher 109M vẫn hợp lý để kiểm pipeline trên RTX 3060, nhưng lợi thế retrieval đo được rất nhỏ nên **chưa thể chọn làm teacher cuối cùng**. Các checkpoint đều là pretrained public models, không tự pretrain từ đầu. Môi trường chạy được báo trong log là RTX 3060 12GB, PyTorch CUDA; hyperparameters chính: **seed 42, 20 steps, batch 4, learning rate 2×10⁻⁵, temperature τ=0,1, KD weight λ=0,5, AdamW, gradient clipping norm 1,0** [S2–S4].

Khi đọc số liệu thời gian và bộ nhớ: `training_time_sec` đo đoạn loop huấn luyện, **không phải toàn bộ thời gian tải model + đánh giá**; `gpu_peak_memory_allocated_bytes` do PyTorch ghi nhận là allocated peak, không đồng nghĩa tổng VRAM hệ thống. CPU p50 được đo batch 1 trên tối đa 32 câu thuộc chính máy này, không được gán là hiệu năng điện thoại hoặc IoT.

## 4. Kiến trúc thực tế: từ văn bản đến vector và xếp hạng

![Hình 2. Luồng train và đánh giá. Teacher chỉ tham gia khi có KD; student được cập nhật.](figures/pipeline.png){width=6.8in}

### 4.1. Đầu vào: chữ, token và tensor

Với một query như “Rapamycin increases the concentration of triacylglycerols in fruit flies”, bước **tokenizer** (bộ tách văn bản thành các đơn vị ký hiệu) chia văn bản thành token/subword và chuyển thành số nguyên `input_ids`; `attention_mask` chỉ vị trí token thật/padding. Token ID như 101 hay 1996 **chỉ là chỉ số tra cứu từ vựng**, chưa phải embedding.

Mỗi model dùng tokenizer riêng. Khi đặt batch gồm B=4 câu (hoặc 4 văn bản tài liệu), tensor token có dạng `[B, L]`, trong đó L là số token sau khi đệm cho bằng độ dài. Bộ mã hóa Transformer dùng self-attention tạo biểu diễn cho từng token, sau đó **pooling** (gộp vector các token) tạo một vector câu; cuối cùng **L2-normalization** (chuẩn hóa vector về độ dài 1) giúp tích vô hướng trở thành cosine similarity.

Gọi bộ mã hóa student là \(f_S\), teacher là \(f_T\). Với cùng văn bản \(x\):

$$
\mathbf z_S(x)=\frac{f_S(x)}{\|f_S(x)\|_2}\in\mathbb R^{384},\qquad
\mathbf z_T(x)=\frac{f_T(x)}{\|f_T(x)\|_2}\in\mathbb R^{768}.
$$

Ví dụ với 4 câu truy vấn và 4 tài liệu được lấy từ fit:

$$
Q_S,D_S\in\mathbb R^{4\times384},\quad Q_T,D_T\in\mathbb R^{4\times768}.
$$

**Ở thời điểm truy xuất**, cùng một mô hình mã hóa *độc lập* mỗi query và mỗi document thành vector chung chiều; hệ thống tính điểm giữa query với tất cả 5.183 documents, lấy 10 documents có điểm cao nhất. **Ở thời điểm train**, chỉ cần ma trận 4×4 trong batch để tính loss, không phải mỗi bước train đều quét toàn corpus.

### 4.2. Tính điểm và thứ hạng

Vì vector đã được chuẩn hóa, điểm tương đồng là:

$$
\operatorname{sim}(q,d)=\mathbf z(q)^\top\mathbf z(d)
=\cos(\angle(\mathbf z(q),\mathbf z(d))).
$$

Trong huấn luyện, ma trận điểm của student trên batch B=4 là:

$$
C_S=\frac{Q_SD_S^\top}{\tau}\in\mathbb R^{4\times4},\qquad \tau=0.1.
$$

Đường chéo \(C_{ii}\) là cặp query–positive document tương ứng; các ô còn lại được xem là candidates **âm trong batch** (*in-batch negatives*). Nhược điểm: một ô ngoài đường chéo vẫn có thể liên quan thật sự tới query (false negative — âm giả). Khi retrieval full corpus, code dùng ma trận tương đồng **không chia τ** để rank; việc chia cùng một hằng số dương không thay đổi thứ hạng.

## 5. Từ SFT đến ba phương pháp KD: mục tiêu toán học và nơi sửa code

### 5.1. SFT — tinh chỉnh có giám sát (đối chứng bắt buộc)

Đây là bước *post-training/fine-tuning*, **không phải pretraining**. Student khởi tạo từ MiniLM pretrained, lấy 4 cặp query–document, tính phân phối xác suất trên 4 tài liệu cho mỗi query. Nhãn đúng của query thứ i là cột thứ i:

$$
p_S(j\mid q_i)=\frac{\exp(C_{S,ij})}{\sum_{k=1}^{B}\exp(C_{S,ik})},\quad
\mathcal L_{\mathrm{SFT}}=-\frac1B\sum_{i=1}^B\log p_S(i\mid q_i).
$$

Loss nhỏ khi student gán điểm tương đối cao cho tài liệu đúng. Sau khi tính loss, `backward()` tính đạo hàm theo tham số student; `AdamW.step()` cập nhật tham số; teacher **không xuất hiện** trong chế độ SFT (`scripts/02_train.py`, dòng 49–53, 84–101, 148–173).

### 5.2. Score KD — truyền phân phối điểm cho các tài liệu

Teacher mã hóa cùng 4 queries/documents nhưng tạo embedding 768 chiều, và ma trận điểm \(C_T=Q_TD_T^\top/\tau\). Teacher tạo phân phối xác suất \(p_T(j\mid q_i)\) giống công thức softmax ở trên. Student được phạt nếu phân phối điểm của nó khác teacher:

$$
\mathcal L_{\mathrm{score}}=\frac1B\sum_{i=1}^B D_{\mathrm{KL}}\bigl(p_T(\cdot\mid q_i)\;\|\;p_S(\cdot\mid q_i)\bigr).
$$

Trong code: `F.kl_div(F.log_softmax(score,...), F.softmax(t_scores,...), reduction='batchmean')` (`02_train.py`, dòng 118–123). **Đây không phải RocketQAv2 nguyên bản**; teacher cố định và không có hệ thống dynamic reranker. Code cũng **không nhân τ²** ở loss KD, nên thay τ sẽ thay độ mạnh tương đối của tín hiệu.

### 5.3. Relation KD — truyền cấu trúc tương đồng nội bộ

Không bắt 384 số của student bằng 768 số của teacher. Thay vào đó, mỗi mô hình tạo **ma trận quan hệ** giữa 4 queries, và một ma trận giữa 4 documents:

$$
R_S^Q=Q_SQ_S^\top\in\mathbb R^{4\times4},\quad
R_T^Q=Q_TQ_T^\top\in\mathbb R^{4\times4},
$$

với \(R_S^D,R_T^D\) được định nghĩa tương tự cho documents. Hàm mất mát:

$$
\mathcal L_{\mathrm{relation}}=\frac{1}{2}\left(\operatorname{MSE}(R_S^Q,R_T^Q)+\operatorname{MSE}(R_S^D,R_T^D)\right).
$$

Vì so **mối quan hệ** chứ không so tọa độ vector trực tiếp, hai model không cần cùng embedding dimension (`02_train.py`, dòng 125–130). Đây là một baseline giáo dục thuộc họ similarity-preserving KD, không phải reproduction của SPKD/RKD gốc.

### 5.4. Output MSE KD — truyền trực tiếp vị trí vector

Hai embedding có chiều khác nhau, nên code thêm một lớp tuyến tính **không bias**: \(W\in\mathbb R^{768\times384}\), biến student từ 384 lên 768 chiều. Vector được chuẩn hóa và đối chiếu trực tiếp với teacher:

$$
\tilde{\mathbf z}_S(x)=\frac{W\mathbf z_S(x)}{\|W\mathbf z_S(x)\|_2},\quad
\mathcal L_{\mathrm{output}}=\tfrac12\left[\operatorname{MSE}(Q_S',Q_T)+\operatorname{MSE}(D_S',D_T)\right].
$$

Trong thiết lập này, projection thêm **294.912 tham số**, và output student thành **768 chiều**. Vì vậy phải đối chứng với **SFT + projection** có cùng kiến trúc, không chỉ với SFT 384 chiều. Một điểm cần giữ trong báo cáo: student sau projection vẫn ít tham số hơn teacher, nhưng **kích thước embedding đầu ra tăng gấp đôi** so với student gốc; không được nói mọi loại chi phí đều giảm.

### 5.5. Tổng loss và cập nhật

Cả ba phương pháp KD kết hợp thêm supervised CE:

$$
\boxed{\mathcal L_{\mathrm{total}}=\mathcal L_{\mathrm{SFT}}+\lambda\mathcal L_{\mathrm{KD}},\qquad\lambda=0.5.}
$$

Teacher được chạy trong `torch.no_grad()` và `requires_grad=False`; chỉ tham số student được optimizer cập nhật. Có gradient clipping norm 1,0, optimizer AdamW, learning rate 2×10⁻⁵. **λ=0,5 là lựa chọn pilot, chưa được tune**, và mức ảnh hưởng không thể đánh giá chỉ từ loss số học vì các loss có gradient khác nhau.

![Hình 3. Ma trận phép đối chứng: mọi nhánh xuất phát từ pretrained MiniLM và đánh giá cùng custom dev.](figures/experiment.png){width=6.8in}

## 6. Cách đánh giá và lý do chọn chỉ số

Sau huấn luyện, checkpoint student được dùng để mã hóa **toàn bộ 5.183 documents** và 169 queries, xếp hạng theo cosine. Tập nhãn `qrels` cho biết những tài liệu nào được tính đúng cho mỗi query. Chúng tôi đo:

**Recall@10 — tỷ lệ tài liệu đúng xuất hiện trong 10 kết quả đầu**:

$$
\operatorname{Recall@10}(q)=\frac{|\operatorname{Top}_{10}(q)\cap G(q)|}{|G(q)|},
$$

với \(G(q)\) là tập tài liệu liên quan theo qrels. Recall không xét thứ tự trong 10 kết quả. Ví dụ có 2 tài liệu đúng và tìm được 1 trong top-10 thì Recall@10 = 0,5.

**nDCG@10 — chất lượng xếp hạng có thưởng tài liệu đúng ở vị trí cao**:

$$
\operatorname{DCG@10}=\sum_{r=1}^{10}\frac{\operatorname{rel}_r}{\log_2(r+1)},\quad
\operatorname{nDCG@10}=\frac{\operatorname{DCG@10}}{\operatorname{IDCG@10}}.
$$

Ở đây `rel_r=1` nếu tài liệu tại hạng r thuộc qrels positive, bằng 0 nếu không; IDCG là điểm lý tưởng nếu sắp các tài liệu đúng lên đầu. Chẳng hạn, một tài liệu đúng ở hạng 1 có điểm cao hơn ở hạng 10. Giá trị báo cáo là **trung bình qua 169 truy vấn**, không phải độ chính xác trực tiếp của mô hình sinh câu trả lời. Các công thức được cài trong `scripts/common.py`, dòng 64–86.

Để biết một chênh lệch có nhất quán giữa các query, chương trình `13_compare_sft_kd.py` còn ghép đúng query IDs và thực hiện **paired bootstrap**: lấy mẫu lại các query nhiều lần để ước lượng khoảng biến động của hiệu số điểm. **Khoảng 95% chứa 0** nghĩa là dữ liệu chưa đủ mạnh để khẳng định chênh lệch trung bình khác 0 ở mức thông thường; nó không chứng minh hai phương pháp tương đương.

## 7. Những mốc thực nghiệm đáng đưa vào báo cáo

Không cần đưa mọi ngày và log dài vào phần chính. Dưới đây là **các phép đo quyết định**, vì mỗi phép đo dẫn đến một câu hỏi tiếp theo.

### 7.1. Mốc A — Frozen teacher/student và BM25 (chưa có KD)

| Baseline chưa train thêm | nDCG@10 ↑ | Recall@10 ↑ | Số tham số | CPU p50/ms† |
|:--|--:|--:|--:|--:|
| MPNet (teacher) | **0,669979** | **0,810651** | 109,49M | 35,69 |
| MiniLM (student) | 0,653354 | 0,795858 | 22,71M | 7,60 |
| BM25 regex-lowercase prototype | **0,670893** | 0,809665 | Không áp dụng | Không đo |

*† Độ trễ CPU là số đo batch 1 trên PC thực nghiệm, không chuyển thẳng thành kết luận về IoT hoặc tất cả loại CPU. BM25 là bản tokenization nguyên mẫu, không so sánh với hệ BM25 production được tối ưu.*

**Diễn giải:** teacher hơn student nDCG khoảng 0,0166 tuyệt đối, nhưng BM25 prototype gần bằng teacher. Không thể dùng kết quả này để khẳng định embedding bao giờ cũng vượt tìm kiếm từ khóa hoặc teacher đã đủ mạnh. Ngược lại, chính vì khoảng cách nhỏ, cần kiểm tra trường hợp teacher và student thắng/thua từng query [S5, S6].

### 7.2. Mốc B — Phân tích thất bại theo từng truy vấn và hình học

Trên 169 queries, **36** có teacher nDCG cao hơn, **27** có student cao hơn, **106** bằng nhau. Điểm bằng nhau không đồng nghĩa danh sách top-10 giống hệt. Ví dụ query ID `1215`, MPNet xếp tài liệu đúng thứ 1, MiniLM xếp thứ 10; query ID `955`, MiniLM tìm được tài liệu đúng trong top-10 còn MPNet không. Những ví dụ này là lý do phải xem **teacher errors** trước khi ép student bắt chước mọi kết quả teacher [S7].

`05_geometry_probe.py` đo trên **169 câu truy vấn custom dev**, không huấn luyện:

| Phép đo cấu trúc | Giá trị | Ý nghĩa giới hạn |
|:--|--:|:--|
| Linear CKA teacher–student | 0,839456 | Hai bộ biểu diễn có cấu trúc tuyến tính tương đồng tương đối cao trên mẫu này |
| MSE giữa các cosine quan hệ | 0,005542 | Quan hệ từng cặp query không hoàn toàn giống nhau |
| Spearman trên thứ hạng similarity pairwise | 0,739081 | Các quan hệ có độ nhất quán thứ hạng đáng kể nhưng chưa hoàn toàn |

**Không được suy ra:** CKA cao/thấp tự nó làm KD tăng/giảm chất lượng truy xuất Q–D; hình học trên các câu Q–Q chỉ là quan sát khám phá [S8].

### 7.3. Mốc C — SFT: câu trả lời nếu không dùng teacher?

**SFT 20 steps** đạt nDCG **0,653534**, Recall **0,784024**, gần như không khác frozen MiniLM (nDCG tăng 0,000179, Recall giảm). **SFT + projection** đạt nDCG **0,627376**, Recall **0,792899**; việc thêm projection khởi tạo ngẫu nhiên có thể làm khác không gian biểu diễn ngay khi bắt đầu, nên chưa thể quy suy giảm toàn bộ cho supervised training.

Đây là một đối chứng cực kỳ cần thiết: nếu KD hơn MiniLM frozen nhưng cũng **không hơn SFT**, chưa có bằng chứng teacher tạo lợi ích bổ sung. Với 20 steps × batch 4 = **80 lượt cặp được lấy mẫu**, ít hơn 640 query pairs fit (có thể lặp), nên đây chỉ là smoke/pilot training, chưa phải một chương trình huấn luyện đầy đủ.

### 7.4. Mốc D — Ba phương pháp KD so với SFT ghép cặp

| Mô hình sau 20 bước | nDCG@10 | Recall@10 | Đối chứng phù hợp | Hiệu KD − đối chứng |
|:--|--:|--:|:--|--:|
| SFT | 0,653534 | 0,784024 | — | — |
| **Score KD** | 0,642735 | 0,792899 | SFT | **−0,010799** |
| **Relation KD** | 0,653890 | 0,784024 | SFT | **+0,000356** |
| SFT + projection | 0,627376 | 0,792899 | — | — |
| **Output MSE KD** | 0,627376 | 0,792899 | SFT + projection | **0,000000** |

**Paired bootstrap 95% cho KD − SFT (trên 169 custom-dev queries):** Score KD khoảng **[−0,0236; +0,0009]**; Relation KD **[−0,0013; +0,0025]**; Output MSE với SFT+projection **[0; 0]** theo nDCG. Các khoảng này không chứng minh lợi ích KD ổn định. Score KD giảm nDCG trung bình nhưng khoảng 95% vẫn chứa 0. Relation KD tăng điểm quá nhỏ để xem là thành công. Output MSE không đổi nDCG nhưng không có nghĩa trọng số giống nhau [S9, S10].

### 7.5. Mốc E — Kiểm toán hai nghi vấn sau KD

**Output MSE và SFT + projection có thực sự giống nhau?** `14_audit_checkpoints.py` so checkpoint trực tiếp: **102/104 tensors** của state khác nhau, khác biệt trọng số lớn nhất khoảng **0,0001984**, RMSE embedding query trên mẫu 12 câu khoảng **1,71×10⁻⁵**. Trong full 169 queries, **2 query đổi thứ tự top-10, 0 query đổi tập thành viên top-10, 0 query đổi nDCG**. Vì thế không thể kết luận KD code “không chạy”; chính xác hơn, **có thay đổi vector/trọng số nhưng chưa tạo khác biệt về nDCG** [S11].

**Gradient KD có ảnh hưởng không?** `15_audit_kd_gradients.py` lấy **một batch 4 cặp ở tập fit**, đo tại checkpoint đã train 20 bước, tách gradient của SFT và KD mà **không optimizer step**. Tỷ số độ lớn:

$$
r=\frac{\|\lambda\nabla_\theta\mathcal L_{\mathrm{KD}}\|_2}{\|\nabla_\theta\mathcal L_{\mathrm{SFT}}\|_2};\qquad
c=\frac{\langle\nabla\mathcal L_{\mathrm{SFT}},\nabla\mathcal L_{\mathrm{KD}}\rangle}{\|\nabla\mathcal L_{\mathrm{SFT}}\|_2\,\|\nabla\mathcal L_{\mathrm{KD}}\|_2}.
$$

| Checkpoint | r: norm KD/SFT | c: cosine gradient | Giải thích **chỉ tại batch kiểm toán** |
|:--|--:|--:|:--|
| Score KD | **1,6545** | **−0,9820** | KD mạnh hơn về norm và gần ngược hướng supervised |
| Relation KD | **5,5292** | **−0,6150** | KD mạnh và có thành phần hướng trái với supervised |
| Output MSE KD | **0,0321** | **+0,0681** | KD yếu về norm, gần vuông góc supervised |

**Ý nghĩa:** giá trị cosine âm là hai gradient đang cạnh tranh trong batch đo; nó **không trực tiếp chứng minh KD làm retrieval kém đi**. Hơn nữa, audit làm ở checkpoint sau huấn luyện, có dropout và chỉ một batch; chưa biết tín hiệu ở mọi bước train. Các số này giúp ưu tiên thí nghiệm tiếp theo, không phải causal explanation đã xác nhận [S12].

## 8. Nhận xét tổng hợp: đã chứng minh được gì, chưa chứng minh được gì?

| Kết luận | Mức độ bằng chứng | Điều cần tránh |
|:--|:--|:--|
| Pipeline SciFact → encoder → ranking → metric chạy được | **Đã kiểm chứng** từ scripts và JSON | Không nhầm retrieval thành sinh câu trả lời |
| Teacher/Student tốt ở mức gần nhau, có query thắng/thua khác nhau | **Đã quan sát** trên custom dev | Không nói “teacher luôn đúng hơn” |
| Ba loại KD có thể backprop, lưu checkpoint | **Đã xác nhận** bằng log train | Không nói “KD đã thành công về quality” |
| KD 20-step chưa vượt SFT một cách thuyết phục | **Đã quan sát** trên custom dev, một seed | Không nói “KD nói chung không hiệu quả” |
| Gradient KD và SFT có thể mâu thuẫn / khác cường độ | **Đã đo** ở một batch sau train | Không nói xung đột là nguyên nhân đã được chứng minh |
| Tồn tại khoảng trống mới về selective KD/gradient alignment | **Chưa chứng minh** | Prior art dày, nhất là EMO, TALAS, ADAM, LEAF |

### 8.1. Những hạn chế phải nêu minh bạch

(1) **Độ mạnh của teacher:** MPNet chỉ nhỉnh hơn MiniLM một ít trong setting này, và thua rất nhẹ BM25 prototype; cần khảo sát teacher mạnh, teacher task-fit hơn.

(2) **Ngân sách train:** 20 bước, batch 4, seed 42 chỉ kiểm tra khả thi và cơ chế; phải thử ngân sách đủ lớn, theo dõi dev learning curves, ≥3 seeds nếu muốn nêu độ ổn định.

(3) **Negative sampling:** code chỉ lấy một positive/query; off-diagonal documents mặc định negative có thể chứa false negatives. Chưa thử hard negatives, multiple positives hoặc teacher confidence selection.

(4) **Phương pháp/đối chứng:** λ và τ chưa tối ưu; scale của MSE có thể rất nhỏ do lấy trung bình trên 768 chiều. SFT + projection cần bước-0 control vì random projection có thể làm giảm nDCG độc lập với KD.

(5) **Phạm vi benchmark:** hiện chỉ SciFact, custom split train/holdout. Liên tục phân tích cùng 169 dev queries dễ tạo bias theo dev; cần khóa giao thức rồi giữ official test làm đánh giá cuối và thêm dataset/domain khi khả thi.

(6) **Tài nguyên thật:** số tham số và CPU p50 là phép đo tại PC; chưa có throughput, model disk size, RAM và hệ thống thiết bị biên hoàn chỉnh. Output 768D không phải embedding nhỏ hơn 384D.

(7) **Độ mới:** các phương pháp loss là simplified baselines. Tracker có hơn 100 mục nhưng điều đó không tương đương một systematic literature review đã hoàn tất.

### 8.2. Câu hỏi gửi người hướng dẫn

Một câu hỏi phù hợp trong buổi báo cáo: “Với mức chênh teacher–student nhỏ trên SciFact và việc KD chưa cải thiện so với SFT 20-step, em nên ưu tiên **chọn teacher tốt hơn / kiểm tra dữ liệu, negative sampling** trước, hay khảo sát sâu **xung đột gradient trong KD**? Em chưa chốt phương pháp mới vì muốn đảm bảo vấn đề có bằng chứng và không trùng prior art.”

## 9. Kế hoạch tuần tới — những việc có tiêu chí quyết định

| Thứ tự | Việc thực hiện | Bằng chứng cần tạo | Điều kiện chuyển bước |
|:--|:--|:--|:--|
| 1 | **Kiểm toán train/eval protocol**: xác nhận hash split, positive labels, qrels, query ID overlap, cache, metric tests | Bảng protocol và các unit tests | Không có leakage, mapping nhất quán |
| 2 | **Khảo sát teacher/cặp model** (giữ custom dev để screening; không mở test) | Bảng frozen teacher mới vs MiniLM/BM25, params/CPU/embedding dims | Teacher có lợi thế đủ rõ ở cùng setting mới tiếp tục KD |
| 3 | **Đối chứng huấn luyện hợp lý hơn**: SFT 384D, SFT 768D bước 0, SFT+projection; train đủ steps, nhiều seed | Learning curve train/dev, bảng seed mean ± sd; fairness compute | SFT đã có điểm mốc ổn định để so KD |
| 4 | **Phân tích gradient nhiều batch/checkpoints** trước khi đề xuất loss balancing | Phân phối norm ratio, gradient cosine và liên hệ đến metric | Hiện tượng lặp lại, không chỉ một batch |
| 5 | **Đọc sát prior art** LEAF → TALAS/EMO → ADAM/MIPIC và lập bảng trùng lặp | Mỗi paper: bài toán, input/output, mô hình, loss, benchmark, ablation, limitation | Chỉ đề xuất đóng góp nếu chỉ ra khác biệt có giá trị |
| 6 | **Đánh giá cuối** sau khi khóa lựa chọn trên dev | Official SciFact test và thêm BEIR domain nếu đủ nguồn lực | Không chọn mô hình theo test rồi báo test như hold-out sạch |

Không chạy hàng loạt mô hình/loss chỉ để săn một số cao hơn. Nếu baseline được thiết kế lại rồi vẫn không xuất hiện vấn đề đáng nghiên cứu, cần thu hẹp hoặc điều chỉnh câu hỏi thay vì cố tạo novelty.

## 10. Kết luận và trạng thái hiện tại

Đến ngày 25/10/2026, các thành phần nền đã có thật: bộ tải SciFact và chia fit/dev, encoder frozen, BM25 prototype, geometry probe, query-level ranking diagnostics, SFT và ba bản KD, đối chứng paired, kiểm toán checkpoint và gradient. Các kết quả giúp kiểm chứng rằng một pipeline KD cho compact sentence embedding trên GPU 12GB **khả thi về mặt triển khai**, đồng thời cho thấy **không được mặc định KD có lợi khi teacher chưa đủ vượt trội hoặc hai mục tiêu tối ưu khác nhau**. Những hiện tượng này là điểm xuất phát để đặt câu hỏi; **chưa phải research gap được xác nhận hoặc kết quả paper**.

---

## Tài liệu tham khảo — nguồn công trình và tình trạng sử dụng

**Ký hiệu:** [1–13] là công trình có đường dẫn công bố/abstract được đối chiếu; không tự nhận người thực hiện đã hoàn thành full-read tất cả. Cần đọc Section Method, Experiments và Appendix trước khi nêu claim chi tiết về thuật toán/hạn chế.

1. Hinton, Vinyals & Dean (2015), *Distilling the Knowledge in a Neural Network*. https://arxiv.org/abs/1503.02531
2. Reimers & Gurevych (2019), *Sentence-BERT*. https://aclanthology.org/D19-1410/
3. Reimers & Gurevych (2020), *Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation*. https://aclanthology.org/2020.emnlp-main.365/
4. Tung & Mori (2019), *Similarity-Preserving Knowledge Distillation*. https://openaccess.thecvf.com/content_ICCV_2019/html/Tung_Similarity-Preserving_Knowledge_Distillation_ICCV_2019_paper.html
5. Karpukhin et al. (2020), *Dense Passage Retrieval for Open-Domain Question Answering*. https://aclanthology.org/2020.emnlp-main.550/
6. Thakur et al. (2021), *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval*. https://arxiv.org/abs/2104.08663
7. Ren et al. (2021), *RocketQAv2*. https://aclanthology.org/2021.emnlp-main.224/
8. Kornblith et al. (2019), *Similarity of Neural Network Representations Revisited*. https://proceedings.mlr.press/v97/kornblith19a.html
9. Tao et al. (2024), *ADAM: Dense Retrieval Distillation with Adaptive Dark Examples*. https://aclanthology.org/2024.findings-acl.692/
10. Truong et al. (2025), *EMO: Embedding Model Distillation via Intra-Model Relation and Optimal Transport Alignments*. https://aclanthology.org/2025.emnlp-main.385/
11. Dao et al. (2026), *TALAS: Teacher-Anchored Layer Alignment with Adaptive Sharpness-Aware Minimization for Embedding Distillation*. https://aclanthology.org/2026.acl-long.1509/
12. Huy et al. (2026), *MIPIC: Matryoshka Representation Learning via Self-Distilled Intra-Relational and Progressive Information Chaining*. https://aclanthology.org/2026.findings-acl.676/
13. Vujanic & Rückstieß (2026), *LEAF: Knowledge Distillation of Text Embedding Models with Teacher-Aligned Representations*. https://aclanthology.org/2026.acl-long.2008/

## Phụ lục A. Sổ cái nguồn bằng chứng trong ZIP

- [S1] `scripts/common.py`; `data/scifact/corpus.jsonl`; `data/scifact/queries.jsonl`; `data/scifact/qrels/train.tsv` — tải, chia dữ liệu, qrels, định nghĩa metric.
- [S2] `scripts/02_train.py` — student forward, projection, 4 loss, teacher frozen, optimizer; `results/*/run.json`, `train_log.json` — cấu hình và huấn luyện thực tế.
- [S3] `scripts/01_frozen.py` — mã hóa toàn corpus, tính cosine, xếp hạng, đo timing; `scripts/03_bm25.py` — BM25 baseline.
- [S4] `results/logs/TRAIN_D07_sft20.txt`, `TRAIN_W2_*.txt`; `results/logs/EVAL_*.txt` — log các mốc pilot.
- [S5] `results/D03_frozen_full_dev.json` — 2 frozen encoders.
- [S6] `results/D04_bm25_full_dev.json` — lexical baseline.
- [S7] `results/D06_teacher_student_analysis.csv`, `.md` — nhóm query thắng/thua.
- [S8] `results/D05_geometry_500.json` — geometry 169 queries.
- [S9] `results/D07_sft20.json`, `results/W2_kd20.json` — retrieval quality các checkpoint.
- [S10] `results/GR2_SFT_KD_SO_SANH_20steps_seed42.md`, `..._vs_sft.csv` — đối chứng matched SFT/KD.
- [S11] `results/D08_AUDIT_output_mse.json`, `.md` — weights/embeddings/ranking.
- [S12] `results/D08_GRAD_{score_kd,relation_kd,output_mse}.json` — một-batch gradient audit.
- `docs/NGUON_GOC_CONG_THUC.md` — bản kê nguồn gốc phương pháp, cần tiếp tục kiểm chứng full paper.

## Phụ lục B. Thuật ngữ Anh–Việt tối thiểu

| Thuật ngữ | Nghĩa tiếng Việt và cách hiểu |
|:--|:--|
| Embedding | Vector biểu diễn câu/tài liệu: dãy số thực để so độ tương đồng. |
| Encoder | Bộ mã hóa biến văn bản thành vector (ở đây Transformer + pooling). |
| Corpus | Kho tài liệu được truy xuất; SciFact có 5.183 tài liệu. |
| Query | Câu truy vấn đem đi tìm tài liệu liên quan. |
| Qrels / positives | Nhãn tài liệu đúng cho từng query. |
| Tokenizer / token IDs | Chuyển văn bản thành ký hiệu và mã số nguyên để encoder đọc. |
| Pooling | Gộp các vector token thành một vector cho cả câu. |
| In-batch negatives | Các documents đúng của query khác trong batch được tạm xem là negative. |
| Frozen | Tham số không được optimizer cập nhật. |
| Pretrained / pretraining | Mô hình/trọng số đã học từ trước; quá trình học nền với dữ liệu lớn. |
| Fine-tuning / post-training | Tinh chỉnh trọng số pretrained theo một tác vụ/dữ liệu mới. |
| SFT | Huấn luyện/tinh chỉnh student bằng nhãn đúng mà không cần teacher. |
| KD | Tinh chỉnh student đồng thời sử dụng tín hiệu teacher. |
| Projection head | Tầng biến chiều vector 384 → 768 để so với teacher. |
| Softmax, KL, MSE, CE | Hàm biến score thành xác suất; đo lệch phân phối; bình phương sai số; mất mát phân loại. |
| Gradient | Đạo hàm của loss theo trọng số — chỉ đường cập nhật mô hình. |
| nDCG@10 | Điểm xếp hạng thưởng tài liệu đúng được đưa lên sớm trong top-10. |
| Recall@10 | Tỷ lệ tài liệu đúng được tìm thấy trong top-10. |
| Pilot, baseline, control | Thử nghiệm nhỏ; mốc chất lượng; phép đối chứng để cô lập tác dụng teacher. |
| Prior art / research gap | Công trình đi trước / khoảng trống chưa được giải quyết sau khi khảo sát đầy đủ. |
