# TỪ ĐIỂN 60+ KHÁI NIỆM TRONG DỰ ÁN KD — CÓ VÍ DỤ, ĐẦU VÀO VÀ ĐẦU RA

Tất cả ví dụ do người biên soạn tự xây dựng để giảng giải, không phải số liệu của SciFact hoặc trích nguyên văn một paper.

| Thuật ngữ | Nghĩa tiếng Việt | Đúng trong dự án này | Ví dụ đơn giản |
|---|---|---|---|
| **Corpus** | Kho/ngữ liệu văn bản; tập tài liệu có thể tìm kiếm | `corpus.jsonl` chứa `_id`, `title`, `text` | 5.000 bài báo trong kho; không phải 5.000 query |
| **Document** | Một tài liệu trong corpus | `docs[doc_id]` là chuỗi title + text | Một abstract khoa học |
| **Query** | Truy vấn/câu để tìm tài liệu liên quan | `queries[query_id]` | 'Is X associated with Y?' |
| **Claim** | Một khẳng định cần tìm chứng cứ | Truy vấn của SciFact thường là claim khoa học | 'X increases Y' |
| **Qrels** | Danh sách nhãn relevance: truy vấn nào liên quan tài liệu nào | `qrels[qid]={relevant_doc_ids}` | `q17 -> {d23,d90}` |
| **Relevance** | Mức liên quan giữa query và document | Score nhãn `>0` được xem relevant | d23 giúp giải đáp q17 |
| **Ground truth** | Đáp án/nhãn đối chiếu được cung cấp trong dữ liệu | qrels, không phải model predicted scores | qrels nêu d23 đúng |
| **Sample** | Một mẫu dữ liệu | Training sample = (query, positive doc) | `(q17,d23)` |
| **Positive** | Cặp được coi đúng/có liên quan | Query cùng relevant document | `(q17,d23)` |
| **Negative** | Cặp được coi sai/không liên quan | Các documents ngoài đường chéo trong batch prototype | `(q17,d99)` nếu d99 không liên quan |
| **False negative** | Mẫu thật sự liên quan nhưng bị coi là negative | Nguy cơ in-batch contrastive loss | d99 cũng relevant q17 nhưng bị phạt |
| **Dataset** | Bộ dữ liệu để học/đánh giá | SciFact chứa corpus, queries, qrels | `data/scifact/` |
| **Benchmark** | Dataset kèm quy tắc metric đánh giá để so phương pháp | BEIR cung cấp nhiều retrieval datasets | SciFact trong BEIR |
| **BEIR** | Bộ benchmark retrieval đa nguồn/nhiệm vụ | Dùng SciFact làm pilot | Không phải KD method |
| **Train split** | Phần nhãn dùng cho học | Official SciFact train; chia thành fit/dev *tự tạo* | `--subset fit` |
| **Fit** | Tập query labeled cho optimizer cập nhật student | 80% từ train qrels do mã chia bằng hash | Chỉ fit dùng training loss |
| **Development / Dev** | Tập nhãn giữ riêng để lựa chọn, kiểm method | 20% từ train qrels (tự tạo) | `--subset dev` |
| **Test** | Tập đánh giá cuối cùng chưa dùng để tune | Official SciFact test | Chỉ mở sau khi khóa method |
| **Data leakage** | Nhìn nhãn dev/test trong train hoặc tuning không đúng | Không được dùng qrels test để chọn KD loss | Test nDCG tốt do xem đáp án trước là sai |
| **Text encoder** | Model biến chuỗi văn bản thành vector | MPNet/MiniLM SentenceTransformer | `S(query)->R^384` |
| **Tokenizer** | Bộ tách text thành tokens theo vocabulary | WordPiece/other subword tokenizer tùy model | 'playing' có thể tách nhiều subwords |
| **Token** | Đơn vị văn bản đầu vào model | Từ, subword, ký hiệu đặc biệt | `[CLS]`, `know`, `##ledge` ví dụ minh họa |
| **Vocabulary** | Tập token với chỉ số ID | `model.tokenizer` | `model:1204` (ví dụ) |
| **Token ID** | Số nguyên đại diện một token | `input_ids` `[B,L]` | `[101, ..., 102]` với một số tokenizer |
| **Padding** | Thêm tokens trống để cùng chiều dài batch | `[PAD]`; IDs thêm vào cuối | Ba câu dài 4, 7, 5 → L=7 |
| **Attention mask** | Mặt nạ chỉ token thật và token padding | `attention_mask` `1` vs `0` | `[1,1,1,0,0]` |
| **Transformer** | Kiến trúc nhiều lớp attention/FFN | Backbone của MPNet/MiniLM | Nhận `[B,L]` IDs, trả token features `[B,L,H]` |
| **Self-attention** | Cơ chế tính ảnh hưởng token lẫn nhau | Bên trong Transformer | 'bank' phụ thuộc ngữ cảnh xung quanh |
| **Hidden state** | Biểu diễn trung gian của một layer | `token_embeddings` `[B,L,H]` | Token thứ 3 thành vector H chiều |
| **Pooling** | Gộp nhiều token vectors thành sentence vector | SentenceTransformer Pooling module | Masked mean của token embeddings |
| **Sentence embedding** | Vector biểu diễn cả câu/đoạn | `sentence_embedding` `[B,D]` | Query có 384 chiều |
| **Embedding dimension** | Số chiều của output vector | MPNet 768, MiniLM 384 trong candidates | Vector có 384 số thực |
| **Model parameters** | Các trọng số học được trong network | `sum(p.numel())` | Không phải embedding dimension |
| **Representation** | Biểu diễn toán học của một đầu vào | Vector/token hidden states | Các query liên quan có vector gần nhau |
| **L2 norm** | Độ dài Euclidean của vector | `torch.linalg.norm` | norm([3,4])=5 |
| **Normalize** | Đưa vector về độ dài 1 | `F.normalize(...,p=2)` | [3,4]→[0.6,0.8] |
| **Cosine similarity** | Tích vô hướng của 2 vector đã chuẩn hóa | score retrieval | Góc nhỏ → điểm gần 1 |
| **Dot product** | Tổng tích từng tọa độ | `sq @ sd.T` | `[1,2]·[3,4]=11` |
| **Matrix multiplication** | Nhân ma trận có điều kiện shape hợp lệ | `[B,D] @ [D,B] -> [B,B]` | 8 query vs 8 documents |
| **Score matrix** | Ma trận điểm query–document | `score` `[B,B]` | `score[i,j]` là độ hợp q_i-d_j |
| **Ranking** | Sắp tài liệu theo score | `argsort` điểm giảm dần | [d23,d90,d99] |
| **Top-k** | k tài liệu có điểm cao nhất | Top-10 khi đánh giá | Một query → 10 doc IDs |
| **Recall@10** | Tỷ lệ tài liệu đúng nằm trong 10 kết quả | `relevant_retrieved/relevant_total` | 2/4=0.5 |
| **DCG** | Điểm xếp hạng có discount theo vị trí | Σ rel/log2(rank+1) | Tài liệu đúng rank1 giá trị cao hơn rank3 |
| **nDCG@10** | DCG@10 chia DCG lý tưởng trên 10 vị trí | Metric retrieval chính | 1 là lý tưởng theo nhãn nhị phân |
| **Teacher** | Mô hình cung cấp supervision để student học | MPNet-base candidate | Teacher thường lớn, không bảo đảm tốt hơn |
| **Student** | Mô hình học tri thức, mục tiêu compact | MiniLM-L6 candidate | Sau train là mô hình inference |
| **Pretrained checkpoint** | Weights đã được tác giả mô hình huấn luyện trước | `SentenceTransformer(model_name)` | Tải MPNet từ nguồn pretrained |
| **Frozen** | Không cho trọng số model cập nhật | `requires_grad=False` / không optimizer | Teacher ở KD training; cả hai ở frozen eval |
| **`eval()`** | Chuyển mode inference, ví dụ tắt dropout | KHÔNG tự freeze parameters | `teacher.eval()` |
| **`train()`** | Chuyển sang training mode (dropout, v.v.) | KHÔNG tự optimizer step | `student.train()` |
| **`torch.no_grad()`** | Không dựng computational graph cho block | Dùng teacher forward, tiết kiệm VRAM | Không có gradient qua teacher forward |
| **Forward pass** | Chạy input qua network để lấy output | `model(tokens)` | Query→embedding |
| **Loss** | Hàm số đo mức sai/lệch trong training | CE + λ KD | Lower train loss không bảo đảm dev quality |
| **Cross entropy (CE)** | Loss phạt phân phối dự đoán sai nhãn | In-batch query/doc retrieval | Đẩy diagonal score cao hơn hàng khác |
| **Contrastive learning** | Học từ positives và negatives | SFT retrieval trong pilot | Query gần positive, xa negatives |
| **Temperature τ** | Số chia scores trước softmax để điều chỉnh độ sắc | `score/τ`, default `0.1` | τ thấp -> distribution dễ rất nhọn |
| **Softmax** | Đổi điểm thực thành xác suất tổng bằng 1 | Từng hàng `[B]` thành distribution | [2,0]→[0.881,0.119] |
| **Soft targets** | Phân phối xác suất mềm từ teacher | Score-KD teacher probabilities | Teacher nói d1=0.7,d2=0.3 |
| **Knowledge Distillation** | Dùng thông tin teacher hướng student | Output/score/relation losses | Không đồng nghĩa model parameter compression bằng quant |
| **KL divergence** | Độ lệch từ phân phối P đến Q, có hướng | `KL(P_teacher||P_student)` | Không đối xứng; không phải Euclidean MSE |
| **MSE** | Trung bình bình phương sai lệch từng phần tử | `F.mse_loss` | Giá trị bị chia theo số elements mặc định |
| **Output-level KD** | Khớp vector output của teacher | `output_mse` với head W | Student 384→projection 768 |
| **Score-level KD** | Khớp phân phối điểm relevance của teacher | `score_kd` B×B KL | Không đòi teacher/student cùng D |
| **Relational KD** | Khớp quan hệ giữa các examples | `relation_kd` MSE 2 Gram matrices | Không phải exact RKD angle/distance |
| **Gram matrix** | Ma trận tích vô hướng từng cặp vector | `E @ E.T` | Shape `[B,B]` |
| **CKA** | Chỉ số so sánh cấu trúc hai representations | `05_geometry_probe.py` | Diagnostic, không phải loss trong pilot |
| **Spearman** | Tương quan thứ hạng giữa hai dãy | So cặp điểm similarity | Cùng thứ tự có Spearman gần 1 |
| **Projection head** | Phép biến đổi trainable từ D_s→D_t | 384→768 cho output MSE | Tăng tham số và chi phí; phải đối chứng |
| **Batch** | Một nhóm mẫu xử lý một lượt | `--batch 8` | 8 query/positive doc pairs |
| **Step** | Một lượt optimizer cập nhật trọng số | `optim.step()` | 20 steps ≠ 20 epochs |
| **Epoch** | Đi qua toàn bộ training data một lượt | Pilot lấy ngẫu nhiên, không theo epoch chuẩn | Một epoch ≠ một gradient step |
| **Gradient** | Đạo hàm loss theo tham số | `.grad` sau `loss.backward()` | Gradient chỉ tới student trong KD |
| **Backpropagation** | Tính gradient ngược qua operations | `loss.backward()` | Không tự thay đổi weights |
| **Optimizer / AdamW** | Thuật toán dùng gradients để đổi weights | `optim.step()` | Thay đổi tham số có thể kiểm bằng Δnorm |
| **Learning rate** | Cường độ update do optimizer quyết định | `--lr 2e-5` | Học quá nhanh/ chậm đều rủi ro |
| **Gradient clipping** | Giới hạn gradient norm để ổn định train | `clip_grad_norm_(...,1.0)` | Đây là kỹ thuật tối ưu thông thường |
| **Checkpoint** | File lưu weights và model config tại thời điểm train | `results/sft_seed42/student` | Cần đúng checkpoint để evaluate |
| **VRAM** | Bộ nhớ đồ họa trên GPU | NVIDIA 12 GB | Dùng weights/activations/optimizer states |
| **RAM** | Bộ nhớ máy tính chính | Laptop CPU dùng RAM | GPU memory khác với RAM |
| **CPU latency** | Thời gian CPU xử lý một query | Đo p50/p95 ms | Không tự bằng hiệu năng trên điện thoại |
| **Inference** | Dùng weights đã học để dự đoán, không học thêm | Encode query và documents → top-k | Teacher không cần thiết sau KD đối xứng |
| **Smoke test** | Chạy cực ngắn để kiểm implementation không lỗi | 20 optimizer steps | Không đủ khẳng định phương pháp tốt |
| **Baseline** | Mốc đối chứng để biết điều gì gây cải thiện | Frozen S, SFT, SFT+projection | Không phải mục tiêu nghiên cứu thay thế KD |
| **Ablation** | Bỏ/thay riêng một thành phần để đo vai trò nó | Có/không KD loss, cùng S | Muốn causal claim cần kiểm soát confounds |
| **Prior art** | Công trình đã công bố trước có liên quan | Hinton, Reimers, DPR, SPKD, RocketQAv2 | Cần phân biệt method family vs exact reproduction |
| **Research gap** | Vấn đề có ý nghĩa chưa được giải quyết thỏa đáng | Chưa xác nhận trong code hiện tại | Cần paper comparison và lặp lại experiments |
| **Reproducibility** | Có thể chạy lại đúng và ra kết quả tương tự | Lưu seed/data revision/args/model/hardware | Chỉ JSON điểm mà thiếu config chưa đủ |
