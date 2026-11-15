# GR2 · Research gaps cho embedding KD và retrieval compression

15/11/2026 · Bản khảo sát và thiết kế thí nghiệm

## Điểm xuất phát từ SciFact GR2

GR2 chia **BEIR SciFact train** theo SHA256 của query ID thành **640 fit và 169 custom-dev**, tìm kiếm trên **5.183 abstracts**. BEIR test có 300 queries và dành cho lần kiểm tra sau khi khóa cấu hình. MPNet 109,5M tham số xuất 768D, MiniLM 22,7M xuất 384D. Hai trục chi phí cần đo riêng là encoder chạy online và vector/index lưu offline. Projection 384→768 cho output MSE làm payload float32 tăng từ 1.536 lên 3.072 byte/document, dù encoder vẫn nhỏ. [BEIR](https://arxiv.org/abs/2104.08663) · [SciFact](https://aclanthology.org/2020.emnlp-main.609/)

### Đã xác minh từ artifacts của GR2

| Cấu hình | nDCG@10 custom-dev | Recall@10 | Đọc kết quả |
|---|---:|---:|---|
| Frozen MiniLM | 0,65335 | 0,79586 | Baseline 384D |
| Frozen MPNet | 0,66998 | 0,81065 | +0,01662 so với MiniLM, CI theo query chứa 0 |
| BM25 | 0,67089 | 0,80966 | Baseline lexical đã có |
| SFT | 0,65353 | 0,7840 | 20 steps, batch 4, seed 42 |
| Score KD | 0,64274 | 0,7929 | Δ với SFT −0,0108, CI [−0,0236; +0,0009] |
| Relation KD | 0,65389 | 0,7840 | Δ với SFT +0,0004, CI [−0,0013; +0,0025] |
| SFT + projection / Output MSE KD | 0,62738 cả hai | 0,7929 cả hai | Cùng đối chứng 768D, nDCG từng query trùng nhau |

Code gốc tạo hàng điểm cosine Q–D trên in-batch positives, chia temperature 0,1, rồi tối ưu CE với positive trên đường chéo. Score KD thêm KL teacher→student trên từng hàng. Relation KD thêm trung bình MSE của hai Gram Q–Q và D–D. Output MSE thêm trung bình MSE Q/D giữa vector projected student và teacher đã chuẩn hóa. Hệ số KD mặc định 0,5. Audit checkpoint output MSE ghi 102/104 tensors có thay đổi, hai query đổi thứ tự top-10 và không có thay đổi membership. Audit gradient đo cosine CE–KD −0,982 cho score KD và −0,615 cho relation KD trên **một batch fit, một checkpoint**. Các số này giúp đặt giả thuyết và chưa định danh nguyên nhân. Hai ZIP vòng sau có hard negatives, selective KL/pairwise và gradient projection. Các kết quả train 100–300 steps hoặc nhiều seed chưa xuất hiện trong artifacts tôi đọc. [Bảng pilot GR2](<archives/GR2_SFT_KD_SO_SANH_20steps_seed42.md>)

### Phân tích mới từ ranking đã lưu

Tôi chạy RRF với hằng số 60, dùng đúng top 10 đã lưu của từng hệ và ghép theo 169 query IDs. MiniLM + BM25 đạt **0,70507 nDCG@10 / 0,85404 Recall@10**, tăng **+0,05171** nDCG so với MiniLM, paired bootstrap 95% **[+0,02009; +0,08334]**. Thêm MPNet đạt **0,72049 / 0,85700**, tăng **+0,01543** so với fusion hai nguồn, CI **[−0,00655; +0,03862]**. BM25 thêm ít nhất một gold document ngoài top 10 MiniLM ở **16 queries**, MPNet ở **10 queries**, và MPNet bổ sung ngoài cả hai nguồn ở **4 queries**. Có **14 queries** mà hợp top 10 của ba hệ không có gold. Đây là phân tích khám phá trên custom-dev, với ranking cắt sẵn ở 10 và bootstrap lấy mẫu query chứ chưa có biến thiên training seed. [RRF gốc](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf) · [Kết quả tính lại](./audit_scifact_rankings.json)

## Sáu paper đặt tín hiệu KD ở đâu

| Paper | Flow và loss đã xác minh | Điều có thể kiểm tra trên GR2 |
|---|---|---|
| **PGA-KD**, EMNLP 2026, §§3–5 | InfoNCE + projected MSE làm base. Teacher Gram của query–positive embeddings được phân rã phổ, giữ eigenpairs đủ ngưỡng năng lượng η, rồi align bằng centered CKA. SCL dùng attention pooling và bốn đường InfoNCE trong/giữa ảnh và text. Table 5, FastVLM, mean 54,0 ở η=0,85, 52,7 ở η=1, 50,0 ở η=0,50. Silhouette tăng 0,074→0,114 trên pseudo-label K-means. | Đo trực tiếp xem phần phổ bị bỏ có đẩy bằng chứng qua hạng 10 hay không. MMEB là multimodal và dùng protocol khác SciFact. |
| **HieRD**, ICML 2026, §§3.2–3.4 | Teacher visual tokens được group bằng DBSCAN với khoảng cách feature–spatial, ánh xạ sang patch student qua vùng ảnh. Text group dựa trên span ngôn ngữ. Intra-modal loss giữ quan hệ nội bộ group, cross-modal loss giữ cosine image–text có trọng số teacher, hidden loss chiếu student lên không gian teacher và align cặp group. Eq.15 dùng base + λstruct(intra+cross) + λhid hidden. | Học từ sentence/rationale-level targets lúc train, giữ một vector/abstract lúc serve. Cần kiểm chứng phần đóng góp của đúng đoạn bằng chứng. |
| **SUGAR**, EMNLP 2026, §3, Tables 3–4 | Distill từ teacher Matryoshka ở mỗi prefix width qua cosine point-wise, L1 của effective rank chia cho width, khoảng cách chordal giữa subspaces lấy từ QR. Thêm phạt tương quan giữa prefix và phần chiều nối thêm. eRank là exp entropy của phổ chuẩn hóa. | Đo nDCG và Recall ở từng ngân sách. eRank là chỉ báo phổ. Khi cả hai subspaces phủ toàn bộ không gian cùng chiều, khoảng cách Grassmann có thể bằng 0 dù ranking khác. Kiểm tra rank hữu hiệu và batch size trước khi mang nguyên loss sang GR2. |
| **MIPIC**, Findings ACL 2026, §§3–5 | SIA tự distill full-width→prefix bằng KL attention và CKA trên tập top-k token theo salience. PIC dùng InfoNCE qua các checkpoint kề nhau trên lộ trình layer–width với projector phi tuyến. Objective kết hợp MRL, SIA và PIC. Table 5 BERT-base ghi 2,88 it/s so với 7,61 it/s của MRL. | Dùng làm nguồn ý tưởng cho depth × width. So sánh ở cùng train budget và đo retrieval toàn corpus. Top-k ở SIA là token, còn top-k của PGA là thành phần phổ. |
| **TALAS**, ACL 2026, Eqs.3–7, Tables 2–3 | Cache embedding cuối teacher. TAMD align cosine từ các tầng trên của student sau projection, LASD match cosine Gram giữa tầng student kề nhau và detach target tầng sâu hơn. Kết hợp SimCSE dropout contrastive, tối ưu bằng ASAM. Báo 195→375 ms/step khi bật ASAM trong một thiết lập Qwen3-4B→BERT-base. | Có thể triển khai teacher-anchored layer ablation từ cache có sẵn. Muốn tách tác động của layer loss và ASAM thì cần đối chứng chéo và đo wall time. |
| **EMO**, EMNLP 2025, Eqs.14–22 | MinED ghép token qua tokenizer. IRA match attention rows salient với 1−sqrt(CKA). OTIS dùng hidden states tầng cuối, cosine sau projection và entropic OT với mass theo salience. Cuối cùng αCE+(1−α)(IRA+OTIS). | Test một biến thể theo span khi có token cache và tokenizer mapping. Cache vector cuối chỉ cho phép làm đối chứng mức embedding. Giấy này và TALAS chủ yếu kiểm tra classification/pair classification/STS, khác phép đo retrieval SciFact. |

[PGA-KD](https://aclanthology.org/2026.emnlp-main.257.pdf) · [HieRD](https://proceedings.mlr.press/v306/le26b.html) · [SUGAR](https://aclanthology.org/2026.emnlp-main.228.pdf) · [MIPIC](https://aclanthology.org/2026.findings-acl.676.pdf) · [TALAS](https://aclanthology.org/2026.acl-long.1509.pdf) · [EMO](https://aclanthology.org/2025.emnlp-main.385.pdf)

Ở repo PGA-KD, stack query và positive nằm trong batch local cho Gram. Code phân rã **Gram chưa center** ở FP32, lọc teacher theo cumulative eigenvalue mass rồi center để tính CKA. Base MSE dùng teacher query chiếu về student; code trung bình bốn hạng SCL. Entrypoint, projectors, VLM backbones và MMEB pipeline phục vụ thiết lập Qwen2-VL-2B→FastVLM/LLaVA 0,5B. Bước chuyển sang SciFact phù hợp để khảo sát là giữ kiểm định spectral, xây riêng candidate pool văn bản và đo theo qrels. [PGA-KD criterion](https://github.com/theanh-ktmt/PGA-KD/blob/main/src/criterions/pga.py#L90-L238) · [Cấu hình và cách chạy](https://github.com/theanh-ktmt/PGA-KD)

## Prior work đặt giới hạn cho tuyên bố novelty

- **Score/pairwise KD.** MarginMSE, GPL, RocketQAv2, RankDistil và PairDistill đã chuyển margin, listwise distribution hoặc top ranks. *Score-Only Distillation* đã dùng SciFact/NFCorpus/FiQA làm nguồn train rows, thử row-centered MSE tương đương average all-pairs margin MSE tới hệ số, thêm rank-weighted PairMSE và mining bằng chênh lệch teacher–student margin. Rank weighting giảm điểm trong phép so sánh Table 2 của họ, transfer ngoài panel có cả giảm. Adaptive KL và ADAM đã chọn mức KD hoặc example theo độ tin cậy. [MarginMSE](https://arxiv.org/abs/2010.02666) · [GPL](https://aclanthology.org/2022.naacl-main.168/) · [RocketQAv2](https://aclanthology.org/2021.emnlp-main.224/) · [RankDistil](https://proceedings.mlr.press/v130/reddi21a.html) · [PairDistill](https://aclanthology.org/2024.emnlp-main.1013/) · [Score-Only Distillation](https://arxiv.org/html/2607.11465v1) · [Adaptive KL](https://sites.cs.ucsb.edu/~tyang/papers/tir24.pdf) · [ADAM](https://aclanthology.org/2024.findings-acl.692/)
- **Nén vector và index.** MRL, SMEC và 2D Matryoshka IR đã học nhiều width hoặc depth; AdANNS và AdaWidth tối ưu thích ứng theo budget. PCA text retrieval đã báo cáo SciFact. SpecTemp và RRC điều chỉnh trục phổ, RRC dùng relevance margin và cũng so ở cùng storage budget. JPQ, Distill-VQ và CrossQ trực tiếp bảo toàn ranking dưới index compression, CrossQ còn dùng hard-negative margin cho late interaction. [MRL](https://arxiv.org/abs/2205.13147) · [SMEC](https://arxiv.org/abs/2510.12474) · [2D Matryoshka IR](https://arxiv.org/html/2411.17299) · [AdANNS](https://arxiv.org/abs/2305.19435) · [AdaWidth](https://arxiv.org/html/2608.23862v1) · [PCA trên SciFact](https://arxiv.org/html/2601.13525v2) · [SpecTemp](https://arxiv.org/html/2603.19339) · [RRC](https://arxiv.org/html/2610.37707) · [JPQ](https://arxiv.org/abs/2108.00644) · [Distill-VQ](https://arxiv.org/abs/2204.00185) · [CrossQ](https://arxiv.org/html/2608.19204)
- **Transfer fine-grained và asymmetric.** TCT-ColBERT đã distill late interaction thành dot-product single vector, ColBERTv2 đã nén token index. EmbedDistill và LEAF đã train query encoder nhỏ tương thích với teacher index. Nên ghi rõ liệu hệ thống chỉ nén query encoding, hay có thêm lợi ích khi thay document representation. [TCT-ColBERT](https://arxiv.org/abs/2010.11386) · [ColBERTv2](https://aclanthology.org/2022.naacl-main.272/) · [EmbedDistill](https://arxiv.org/abs/2301.12005) · [LEAF](https://aclanthology.org/2026.acl-long.2008/)

## Bốn giả thuyết có thể chọn

Novelty dưới đây là ước lượng sau khảo sát nguồn công khai, dựa trên phần cơ chế còn phân biệt được với các work gần nhất.

### 1. Dùng các cặp bị đảo hạng do nén để học projection

**Novelty dự kiến trung bình, khả thi cao.** Khoảng trống cụ thể là liệu đánh trọng số theo **lỗi đảo hạng đo được sau một compressor chuẩn** có cải thiện index dense single-vector ở cùng budget so với pair weighting theo rank đơn thuần. Xét SciFact trước vì có thể exact search để loại nhiễu từ ANN. RankDistil, Score-Only và CrossQ làm cho các tuyên bố rộng hơn về top-k, PairMSE hoặc ranking-aware compression có độ mới thấp. [RankDistil](https://proceedings.mlr.press/v130/reddi21a.html) · [Score-Only](https://arxiv.org/html/2607.11465v1) · [CrossQ](https://arxiv.org/html/2608.19204)

**Bước thực hiện.** Freeze MiniLM → cache vector full 384D → fit PCA trên corpus index → lấy top 32 theo full MiniLM cho mỗi fit query rồi bổ sung gold còn thiếu → tạo cặp giữa hạng 8–10 và 11–13 → đo margin sau PCA → học một phép chiếu dùng chung cho query và document, khởi tạo từ PCA → full-corpus exact search. Trong pilot, full-width MiniLM là reference để giữ encoder cố định. Corpus dùng để fit PCA không cần qrels. Qrels fit chỉ đi vào CE và candidate inclusion.

Với Δ(q,i,j)=s(q,i)−s(q,j), đặt w=1+β·1[ΔPCA≤0]. Loss là CE nhiều positives cộng λ·mean theo query của mean có trọng số của (Δstudent−Δfull)². Code dùng β=3, λ=5, cosine temperature CE=0,1, 5 epochs, seed 42 và 64D làm điểm khởi đầu. Hạng centered-MSE tính residual score sau khi bỏ mean từng hàng. Mọi arm học dùng cùng pool, PCA init, CE, seed và số epoch. Các hệ số là lựa chọn pilot, chưa tối ưu.

**Ablation và tiêu chí.** Full 384D, truncate, random orthogonal, PCA, CE, CE+row-centered MSE, CE+pair MSE sát biên, CE+pair MSE có trọng số flip. So **flip với boundary** để đo phần đóng góp của weighting. Sau pilot thêm matched rank-only/gradient scale và side-by-side SpecTemp+RRC, INT8, PQ ở cùng payload thực. Báo nDCG@10, Recall@10 và top-10 fidelity riêng. Nếu fidelity tăng nhưng nDCG/Recall giảm, kết quả hỗ trợ preservation chứ chưa hỗ trợ relevance. Nếu flip không hơn boundary sau nhiều seed và width, hạ ưu tiên weighting.

### 2. Dạy từ câu bằng chứng rồi truy hồi bằng một vector mỗi abstract

**Novelty dự kiến trung bình, khả thi trung bình.** HieRD và EMO đưa cấu trúc fine-grained vào KD. TCT-ColBERT đã chuyển late interaction về một vector. Phép kiểm tra riêng ở đây là ích lợi của **gold scientific rationale** sau khi giữ teacher, số câu, độ dài/vị trí câu, candidate pool và kích thước index cố định. SciFact gốc có chỉ số câu theo abstract. BEIR SciFact chỉ có qrels cấp abstract. [HieRD](https://proceedings.mlr.press/v306/le26b.html) · [EMO](https://aclanthology.org/2025.emnlp-main.385.pdf) · [TCT-ColBERT](https://arxiv.org/abs/2010.11386) · [SciFact data format](https://github.com/allenai/scifact/blob/master/doc/data.md)

**Bước thực hiện.** Join SciFact gốc theo claim/document ID, kiểm tra sentence indices → chỉ cache sentence teacher scores trên fit → tạo danh sách ứng viên giống nhau cho các arm → gộp điểm câu bằng log-mean-exp vào điểm abstract với α cố định hoặc chọn trên dev → train MiniLM/adapter trên điểm Q–abstract → đánh giá full-corpus bằng một vector/abstract.

Đặt t_doc là score teacher toàn abstract và t_sent là pooling score của câu. Dùng t*=(1−α)t_doc+αt_sent. Tối ưu CE + λ·KL(softmax(t*/τ) ∥ softmax(s/τ)). Gold sentence chỉ dùng trong supervision fit. So matched-random sentence từ chính positive document, cùng số câu/vị trí/độ dài, để tách việc crop dễ hơn khỏi đúng câu bằng chứng. Giữ cùng quy tắc lấy câu trên unjudged candidates giữa các arm. Cả SUPPORT và CONTRADICT đều là relevant cho retrieval; classification polarity cần metric riêng.

**Ablation và tiêu chí.** CE, doc-only KD, all-sentence pooling, top-sentence pooling theo teacher, matched-random sentence, rationale KD. Báo nDCG, Recall và số query có ít nhất một evidence-bearing abstract trong top k theo support/refute, số, phủ định, abstract dài. Khi slice nhỏ, ghi n và CI. Nếu rationale tương đương matched-random hoặc chỉ cải thiện khi inference được biết rationale, bằng chứng cho cơ chế còn yếu.

### 3. Kiểm tra thành phần phổ năng lượng thấp có vai trò ở biên top-k

**Novelty dự kiến trung bình, khả thi cao cho audit và trung bình cho training.** PGA ưu tiên tổng eigenvalue. SpecTemp và RRC đã điều chỉnh các trục phổ toàn corpus để nén retrieval. Hypothesis hẹp là một số eigenpair nhỏ trong **teacher Gram theo từng query–candidate group** đóng góp đủ mạnh để giữ margin của tài liệu sát cutoff. Đây là test về geometric supervision trong batch, với RRC là đối chứng toàn corpus gần nhất. [PGA-KD](https://aclanthology.org/2026.emnlp-main.257.pdf) · [SpecTemp](https://arxiv.org/html/2603.19339) · [RRC](https://arxiv.org/html/2610.37707)

**Bước thực hiện.** Cache MPNet Q và D → tạo group gồm query ở hàng 0 và 32 documents trong fit → phân rã Gram G=UΛUᵀ → đo thay đổi thứ tự khi giữ 50%, 85%, 95% hoặc 100% eigenvalue mass → khi có tín hiệu, dựng target Gram bằng các eigenpair có đóng góp margin lớn ở cùng rank budget → train CE + λ(1−CKA(Gstudent,Gselected)). CKA center hai Gram sau khi dựng target. Với cặp i,j, đóng góp từng eigenpair vào raw cosine margin là λₐuₐ[0](uₐ[i]−uₐ[j]). Các thành phần cộng đúng thành G[0,i]−G[0,j]. Chọn theo trung bình |đóng góp| trên cặp sát cutoff và cache teacher target cho từng group. Rank cap bằng fixed-η control để kiểm tra hiệu ứng chọn thành phần.

**Ablation và tiêu chí.** CE, Q–D score KL, GR2 Q–Q/D–D relation KD, full CKA, fixed-η CKA, cùng rank nhưng chọn tail ngẫu nhiên, margin-guided CKA, margin-weighted score KD. Đo flip trên cặp có một qrel positive và trên tất cả cặp sát biên. Dùng batch/group cố định giữa arms, log rank và số lần Gram gần suy biến. Nếu flip hiếm ở η=0,85 hoặc margin-guided CKA không thắng score-only ở cùng compute, có thể dừng ở audit.

### 4. Học khi nào tín hiệu lexical bổ sung cho dense teacher

**Novelty dự kiến thấp–trung bình, khả thi cao.** Fusion, adaptive KD, hard negatives và confidence weighting đã có nhiều prior work. Giả thuyết phân biệt được là lợi ích của **chọn nguồn theo truy vấn từ tín hiệu độc lập** sau khi kiểm soát candidate coverage và tổng lượng KD. Fusion audit trên GR2 cho lý do để thử điều này, nhưng mức tăng biên khi thêm MPNet còn bất định. [RRF](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf) · [Adaptive KL](https://sites.cs.ucsb.edu/~tyang/papers/tir24.pdf) · [ADAM](https://aclanthology.org/2024.findings-acl.692/) · [Score-Only Distillation](https://arxiv.org/html/2607.11465v1)

**Bước thực hiện.** Cố định pool hợp BM25, frozen MiniLM và MPNet trên fit; score mọi ứng viên bằng từng nguồn. Chuẩn hóa score theo query hoặc chuyển sang rank-based distribution để cân thang đo. Dùng tín hiệu qrel fit cùng out-of-fold calibration để học α(q) từ agreement giữa nguồn, score gaps và lexical overlap. Đặt p*=α(q)pMPNet+(1−α(q))pBM25, tối ưu CE + λ·KL(p*∥pstudent). Có thể hạ λ(q) khi cả hai nguồn kém, với ablation tách gating theo nguồn và gating theo độ tin cậy. Khi inference dùng single dense student; RRF full là đối chứng ngoài cùng online compute.

**Ablation và tiêu chí.** Cùng candidate pool cho CE, MPNet-only, BM25-only, fixed fusion, randomized gate cùng phân phối α, learned gate, và qrels oracle để tham chiếu. So cùng số candidates, temperature và loss scaling. So fixed gate trên test khóa cấu hình, theo nhóm teacher/student disagreement. Nếu CE với pool hợp đạt gần hết lợi ích, kết quả nghiêng về candidate coverage. Nếu gate chỉ đổi top-10 overlap mà nDCG và Recall không tăng, chưa có lợi ích relevance.

## Cách chạy trên PC

### 1. Tái tạo audit từ ZIP đã có

Python chuẩn đủ chạy audit. Có thể thay đường dẫn ZIP với bản sao trên PC đang dùng.

```powershell
Set-Location '.'
python .\audit_scifact_rankings.py --archive "$env:USERPROFILE\Downloads\GR2_TAT_CA_FILE_DANG_TRUY_CAP_2026-11-14.zip"
```

### 2. Pilot 64D từ model GR2

Dùng Python environment của GR2 có NumPy, PyTorch và sentence-transformers. Chỉ lúc tạo cache cần sentence-transformers và model weights đã có hoặc tải được từ Hugging Face. Chỉ định thư mục chứa trực tiếp `corpus.jsonl`, `queries.jsonl`, `qrels\train.tsv` và `qrels\test.tsv`; có thể lấy thư mục đó trong ZIP dưới `03_DU_AN_GR2_GIAI_NEN\data\scifact`. Thay đường dẫn ví dụ bằng thư mục SciFact trên PC.

```powershell
Set-Location '.'
$gr2SciFact = '.\retrieval\data\scifact'
python .\scifact_compression.py --data $gr2SciFact --cache .\scifact_minilm_frozen.npz --out .\runs\width64_seed42_dev.json --width 64 --seed 42 --device cpu
```

Thêm `--device cuda` trong môi trường RTX nếu PyTorch báo CUDA khả dụng. GPU chỉ dùng để tạo cache encoder. Fit projection và exact retrieval chạy CPU. JSON ghi metrics, paired CI, số query, tỷ lệ PCA đảo/tie ở vùng biên trên fit và tỷ lệ đảo/tie của từng arm trên tập đánh giá. Mẫu số trên tập đánh giá chỉ gồm các cặp có full-width margin dương. 64D là **256 byte/document**, so với **1.536 byte/document** ở 384D. Đây là kích thước payload tính theo công thức, chưa gồm transform, metadata hoặc ANN index. Pilot không benchmark latency hay lưu projection để deploy.

### 3. Ma trận chạy và cách quyết định

| Lượt | Chạy | Quyết định |
|---|---|---|
| Kiểm tra dữ liệu | Audit đã chạy. Pilot dev 64D seed 42, đối chiếu full 384D với frozen MiniLM đã lưu. | Kiểm tra số query/doc, text preprocessing, khả năng hội tụ và tỷ lệ flip. |
| Đối chứng chính | Width 64 và 128, seed 42/43/44 với cùng cache; giữ CE, centered, boundary, flip, PCA. | Xem Δ flip−boundary, Δ flip−PCA, nDCG/Recall và fidelity. Báo từng seed và khoảng paired query, dùng cùng seed giữa arms. |
| Kiểm tra ngoài dev | Khóa width, λ, β, temperature, epochs rồi chạy lại với `--eval test` và file JSON mới. Thử chuyển cấu hình sang NFCorpus nếu phù hợp. | Báo độ bền và chi phí. Nếu đánh giá ANN, cố định kiểu index/mục tiêu recall và đo riêng p50/p95 query encode, projection và search. |

Nếu muốn nghiên cứu **encoder latency**, ưu tiên một lộ trình TALAS/MIPIC với exit sớm và chung document index. Khi đó cần đối chứng 2D Matryoshka IR, LEAF, layer-drop frozen, cache cost, static shallow và budget-matched routing. Pilot hiện tại giải quyết storage/search payload của vectors. [2D Matryoshka IR](https://arxiv.org/html/2411.17299) · [LEAF](https://aclanthology.org/2026.acl-long.2008/)

**Trạng thái thực nghiệm.** Audit ranking là số đo trên artifacts thật. Bảy arm compression đã qua kiểm thử CPU với embeddings tổng hợp, đúng 640 fit / 169 dev / 300 test và 5.183 docs, cùng các kiểm tra score shift và flip detection. Phiên này có PyTorch CPU và thiếu sentence-transformers cùng model cache, nên chưa có điểm retrieval mới từ MiniLM thật, huấn luyện GPU hoặc báo cáo latency mới. Nhánh 1 được chọn để làm pilot kiểm định trên PC, các nhánh 2–4 vẫn là lựa chọn nghiên cứu.
