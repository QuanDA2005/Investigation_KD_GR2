# GR2 — KHUNG BÁO CÁO NGHIÊN CỨU SAU KHI NHẬN ZIP ĐẦY ĐỦ

**Tính chất:** dàn ý biên tập và tiêu chuẩn kiểm chứng, **chưa phải báo cáo cuối cùng**. Chỉ ghi **đã làm/đã đọc** những mục thật sự kiểm chứng được từ source, tài liệu đọc và log. Không tự biến câu hỏi nghiên cứu thành kết luận hoặc research gap.

## I. Tên đề tài làm việc

**Khảo sát hiệu quả truyền tri thức cho mô hình biểu diễn văn bản gọn nhẹ trong truy xuất ngữ nghĩa**  
(Exploring Knowledge Distillation for Compact Sentence Embeddings in Semantic Retrieval)

Tên này chỉ mô tả phạm vi khảo sát, **không ngụ ý đã có phương pháp mới**.

## II. Cách dẫn chuyện tự nhiên — từ bài toán đến thí nghiệm

> Với bài toán truy xuất văn bản theo ngữ nghĩa, mỗi câu truy vấn và tài liệu được biến thành vector biểu diễn, sau đó hệ thống so sánh độ tương đồng để xếp hạng tài liệu liên quan. Bộ mã hóa có năng lực biểu diễn lớn thường đòi hỏi chi phí tính toán và lưu trữ cao hơn, trong khi bộ mã hóa nhỏ thuận lợi hơn cho triển khai. Vì vậy, câu hỏi đặt ra không chỉ là mô hình nhỏ đạt chất lượng bao nhiêu, mà còn là liệu ta có thể cải thiện nó thông qua tín hiệu từ một mô hình lớn hơn mà vẫn giữ được lợi thế về chi phí hay không. Knowledge distillation là một hướng tiếp cận đã được nghiên cứu cho vấn đề truyền tín hiệu từ mô hình teacher sang student. Tuy nhiên, trước khi đề xuất cải tiến, cần kiểm tra ngay trong thiết lập cụ thể này rằng teacher có đủ mạnh, student còn khoảng trống cải thiện, và tín hiệu KD đem lại giá trị bổ sung so với supervised fine-tuning thông thường.

Phần này là **motivation nghiên cứu ở mức vấn đề**, không viết: “KD chắc chắn hơn SFT”, “MPNet là teacher mạnh vượt trội”, hoặc “chúng em đã tìm được gap”.

## III. Chuỗi lập luận dẫn đến thiết kế thực nghiệm

1. **Bài toán:** compact sentence embedding và semantic retrieval, không phải xây chatbot, RAG hoàn chỉnh hoặc thiết bị IoT.
2. **Câu hỏi RQ1:** pretrained MPNet, MiniLM và BM25 so sánh thế nào về retrieval và chi phí trên cùng SciFact?
3. **RQ2:** student có kém teacher nhất quán hay có trường hợp ngược lại? Hai không gian embedding giống nhau tới đâu?
4. **RQ3:** với cùng thiết lập train-fit, SFT khác KD ở đâu, KD tạo lợi ích **bổ sung** so với SFT hay không?
5. **RQ4:** nếu KD không tốt hơn, nguyên nhân khả dĩ là teacher, loss, gradient, projection, ngân sách steps, dữ liệu/false negatives hay nhiễu đo lường? Phải kiểm tra có bằng chứng, không suy đoán như kết luận.
6. **Hạn chế và định hướng:** nếu có tín hiệu đáng tin thì tiếp tục teacher screening, ngân sách đa seed, tập test tách biệt, nghiên cứu literature/prior art; nếu không có thì điều chỉnh giả thuyết chứ không ép kết quả.

## IV. Khung nội dung báo cáo chính thức

1. **Trang bìa và thông tin tuần báo cáo** — GR2, tiêu đề, ngày, giai đoạn khảo sát.
2. **Bối cảnh và động cơ** — retrieval biểu diễn vector là gì; tốc độ–kích thước–chất lượng; vì sao đặt câu hỏi KD.
3. **Mục tiêu, câu hỏi nghiên cứu, phạm vi** — kiểm chứng feasibility/benefit của compact embedding KD; không tuyên bố novelty.
4. **Cơ sở kiến thức và prior art** — encoder, tokenization, pooling, normalization, bi-encoder, teacher/student, SFT, KD; định nghĩa song ngữ; bảng paper: đã làm gì / mình dùng ở đâu / khác gì / có đọc kỹ chưa.
5. **Thiết lập thí nghiệm và ranh giới dữ liệu** — SciFact thuộc BEIR; `train` SHA256 split fit và custom dev 169 queries; 5.183 docs; qrels; batch, seed, LR, GPU, checkpoint, metric; ghi rõ KHÔNG phải official dev/test.
6. **Kiến trúc teacher/student** — MPNet 109.5M/768D, MiniLM-L6 22.7M/384D; tokenizer → token IDs → encoder → pooling → L2-normalize → query/document cosine → rank. Thêm diagram và shape minh họa dựa code/log thật.
7. **Methodology — các đối chứng và vì sao cần chúng** — frozen models, BM25 lexical control, supervised baseline, projection-matched SFT, 3 KD variants; matching dataset/seed/steps và các giới hạn fairness.
8. **Loss/training pipeline chi tiết** — cặp query–positive, in-batch negatives, B×B similarity/temperature, CE, score KD/KL, relational Gram MSE, output MSE 384→768; autograd → gradient clipping → AdamW → checkpoint. Các công thức, giải nghĩa biến và trace kích thước thật.
9. **Kết quả chọn lọc theo mốc lập luận, KHÔNG trình bày tất cả dòng lịch** — frozen/BM25 → geometry/paired failures → SFT20 → KD20 vs SFT → hai audit cuối; bảng kết quả + câu hỏi dẫn sang phép thử tiếp theo.
10. **Nhận xét và giới hạn kết luận** — teacher lợi thế nhỏ, 20 steps pilot, batch4, in-batch false negatives, loss scale, projection cost, single seed, custom dev; không quy tổn thất sau training hoàn toàn cho KD vì SFT cũng có thể giảm.
11. **Đã hoàn thành, phần chưa hoàn thành, việc tuần tới** — teacher screening, kiểm tra method fidelity, huấn luyện dài hơn/đa seed/đối chứng, literature đầy đủ, đánh giá cuối.
12. **Phụ lục tái lập** — lệnh CMD thực chạy, source/file/output map, JSON/checkpoint hash khi có, glossary song ngữ, bảng paper và nguồn trực tiếp.

## V. Sơ đồ khung logic

```text
BÀI TOÁN: sentence embeddings hữu ích cho retrieval nhưng có trade-off chi phí
             │
             v
CÂU HỎI: model nhỏ đã mạnh tới đâu? teacher có đủ tốt?
             │
             v
PRETRAINED FROZEN MPNet / MiniLM + BM25
             │
             +-- gần điểm nhau → kiểm tra query failures + geometry
             │
             v
ĐỐI CHỨNG PHẢI CÓ: SFT cùng dữ liệu train-fit, không teacher
             │
             v
KD: score / relation / output matching
             │
             v
SO KD − SFT (projection-matched nếu cần)
             │
             +-- không tăng rõ trong pilot → KHÔNG kết luận KD vô ích
             │
             v
AUDIT: weights/rank/gradient + source/loss fidelity
             │
             v
NEXT: chọn teacher, nâng ngân sách huấn luyện, đa seed, literature, test
```

## VI. Sơ đồ dữ liệu và tensor cần minh họa trong báo cáo

```text
Data: (query ID, query text, positive document ID, document text)
                |
                v
Batch B=4 cặp ─────────────── 4 query / 4 doc
                |
       student tokenizer
                v
(input_ids, attention_mask) [B, length]
                |
       MiniLM transformer + pooling
                v
query and document embedding [B,384]
                |
       L2 normalize; Q @ Dᵀ / temperature
                v
score matrix [B,B] = [4,4]
                |
      supervised CE (đường chéo là positive)
                |
  teacher MPNet [B,768] + KD method nếu bật
                |
         L_total = Lsup + lambda Lkd
                |
       backward → optimizer → student checkpoint
                |
 dev full corpus embeddings → retrieve top10 → nDCG@10/Recall@10
```

Với output MSE có projection 384→768 trước khi match teacher. Với relational KD dùng query-query/document-document Gram; score KD so phân phối score query-doc. Đối chiếu chính xác source ZIP trước khi vẽ sơ đồ cuối.

## VII. Bảng paper tối thiểu để ĐỌC KỸ — không tự nhận đã đọc

| Công trình | Kiến thức/method có thể kế thừa | Câu hỏi kiểm tra khi đọc | Trạng thái hiện tại |
|---|---|---|---|
| Sentence-BERT — Reimers & Gurevych, 2019 | sentence encoder / pooling / cosine retrieval | Bi-encoder là gì, loss gốc khác gì script? | Đã xác minh nguồn/abstract; cần ghi chú đầy đủ từ full paper |
| BEIR — Thakur và cộng sự, 2021 | benchmark truy xuất, SciFact, lexical/dense evaluation | Split SciFact của mình khác benchmark tiêu chuẩn ở đâu? | Đã xác minh nguồn/abstract; đọc protocol đầy đủ |
| DPR — Karpukhin và cộng sự, 2020 | dual encoder, in-batch negative CE | Tại sao dùng B×B, false negatives phát sinh thế nào? | Đã xác minh nguồn/abstract; đọc method kỹ |
| Similarity-Preserving KD — Tung & Mori, ICCV 2019 | pairwise similarity / relation transfer | Code hiện tại chỉ mượn họ loss hay tái lập paper? | Đã xác minh abstract; chưa được phép gọi reproduction |
| RocketQAv2 — Ren và cộng sự, EMNLP 2021 | listwise distillation cho retrieval | Code KL tĩnh của mình khác dynamic listwise KD thế nào? | Đã xác minh abstract; chưa được phép gọi reproduction |
| Knowledge Distillation — Hinton và cộng sự, 2015 | soft targets / temperature / teacher student | Temperature và λ xuất hiện ở đâu, KD score của mình khác Hinton ra sao? | Cần đọc và xác minh |
| CKA — Kornblith và cộng sự, 2019 | đo similarity giữa representations | Vì sao CKA không trực tiếp suy ra retrieval gain? | Cần đọc và xác minh |
| Các paper compact embedding KD gần nhất (trong tracker lab) | kiểm tra novelty/gap | Họ đã giải quyết gì? Có trùng selective KD? | Chỉ bổ sung sau khi đọc và xác minh toàn văn |

**Phân biệt rõ các loại nguồn:** (a) lý thuyết từ paper, (b) kiến trúc/checkpoint pretrained từ trang model, (c) công thức thực thi trong `02_train.py` (bản đơn giản hóa), (d) dữ liệu SciFact, (e) log kết quả tự đo. Không ghi rằng code “lấy nguyên từ RKD/RocketQAv2” nếu chỉ cùng họ ý tưởng.

## VIII. Thuật ngữ song ngữ bắt buộc chú giải

- **Embedding (vector biểu diễn):** dãy số thực mô tả nội dung câu/tài liệu trong không gian vector.
- **Encoder (bộ mã hóa):** mô hình ánh xạ văn bản sang biểu diễn vector.
- **Bi-encoder / dual encoder (mô hình hai nhánh mã hóa):** mã hóa query và document độc lập rồi so độ tương đồng.
- **Tokenizer (bộ tách văn bản thành đơn vị token):** chuyển chữ thành token IDs, attention mask; ID không phải vector embedding.
- **Pooling (phép tổng hợp biểu diễn token):** gộp vectors token thành một vector câu.
- **L2-normalization (chuẩn hóa độ dài Euclid):** biến vector thành chuẩn 1 để tích vô hướng bằng cosine similarity.
- **Retrieval (truy xuất):** chọn/xếp hạng tài liệu ứng với một truy vấn.
- **Ground-truth / qrels (nhãn liên quan):** ánh xạ query và các document đúng do dataset cung cấp.
- **nDCG@10 (độ lợi tích lũy chiết khấu được chuẩn hóa ở 10 kết quả):** ưu tiên tài liệu đúng xuất hiện ở thứ hạng cao.
- **Recall@10 (độ bao phủ ở 10 kết quả):** tỷ lệ tài liệu đúng xuất hiện trong top 10.
- **Frozen (đóng băng tham số):** không cập nhật trọng số.
- **SFT (tinh chỉnh có giám sát):** học từ dữ liệu gán nhãn mà không cần teacher.
- **KD / knowledge distillation (chưng cất tri thức):** dùng tín hiệu teacher hướng dẫn student khi train.
- **Projection head (tầng chiếu):** biến kích thước vector student, ở đây 384→768.
- **Cross-entropy (mất mát entropy chéo):** đo sự sai lệch của phân phối dự đoán với nhãn positive.
- **KL divergence (độ phân kỳ Kullback–Leibler):** độ lệch giữa hai phân phối xác suất.
- **Gram matrix (ma trận quan hệ/tích vô hướng):** biểu diễn tương đồng giữa các mẫu trong batch.
- **Gradient (đạo hàm của loss theo tham số):** tín hiệu cập nhật từ backpropagation.
- **Checkpoint (bản lưu tham số mô hình):** trạng thái student sau một số bước train.
- **Baseline / control (mốc/phép đối chứng):** phương pháp đơn giản mà method mới phải vượt qua một cách công bằng.
- **Pilot / smoke test (thử nghiệm thăm dò/kiểm tra quy trình):** test nhỏ chưa đủ để kết luận tổng quát.
- **Research gap (khoảng trống nghiên cứu):** vấn đề quan trọng còn chưa được giải quyết trong literature; không phải là một metric thấp.

## IX. Kết quả đã có — đưa vào bản chính sau khi audit ZIP

Dữ liệu lịch sử: frozen MPNet nDCG=0.669979, MiniLM=0.653354, BM25=0.670893, SFT20=0.653534, relationKD20=0.653890, scoreKD20=0.642735, projected SFT20 và outputMSE20 cùng nDCG=0.627376. Đây là các điểm đo trên **169 custom-dev queries**, chưa phải test. Trong bản cuối phải kiểm tra lại từ file JSON ZIP, không chỉ chép lại con số từ chat.

**Lưu ý về phương pháp luận:** báo cáo tiến độ có thể thành thật nói: “Em chưa xác lập được research gap và đang kiểm tra vì sao KD chưa tốt hơn đối chứng”. Cách kể chuyện này hợp lý hơn việc tạo động cơ giả sau khi thấy kết quả.
