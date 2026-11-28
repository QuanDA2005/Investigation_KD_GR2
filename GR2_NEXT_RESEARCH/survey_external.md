# Khảo sát ngoài lab cho GR2 — kiểm tra mới ngày 28/11/2026

## Kết luận để dùng ngay

**Chưa có cơ sở chốt một loss mới cho GR2.** Ba prior quan trọng được mở lại từ nguồn sơ cấp, độc lập với báo cáo cũ: Score-Only **v3**, RRC **v1**, CrossQ **v1** đều trả về metadata và toàn văn HTML trong phiên này. Không gặp tình huống “bài ở tương lai nên không truy cập được”: ngày môi trường là 28/11/2026. Tuy vậy, việc web trả nội dung chỉ xác nhận nguồn đã truy cập; không xác nhận đã tái lập kết quả hay nguồn không có lỗi metadata.

Thay đổi quan trọng nhất là Score-Only v3. Nó đòi hỏi tách **candidate selection**, **supervised label** và **teacher scores**. Nếu teacher chọn negatives rồi student học tốt hơn, chưa đủ để kết luận KD truyền thêm kiến thức. Hai nhánh còn đáng khảo sát là lỗi nén ở cùng ngân sách byte, và lexical/dense rescue ở cùng candidate pool. Đây là **câu hỏi cần kiểm chứng**, chưa phải novelty đã được xác lập.

**Simple English:** first count a repeatable failure. Then change one cause at a time. A better candidate set is not, by itself, evidence that teacher scores help.

## Phạm vi, cách đọc và giới hạn

Đã đọc các tài liệu đầu vào `GR2_Work/docs/MATRIX_EXTERNAL.md`, `GR2_Work/docs/EXTERNAL.md`, `GR2_DOI_CHIEU_WORK1_WORK2_2026-11-28.md`. Các nội dung cũ là đầu mối tìm kiếm, không được tự động nâng thành chứng cứ mới. Chỉ tạo hai file mới trong `GR2_NEXT_RESEARCH`; không sửa dữ liệu, source, model hay báo cáo cũ. Không đọc đường dẫn máy khác ngoài `.`.

- **M+F:** metadata + full text truy cập được; đọc các phần được chỉ rõ, không có nghĩa đọc từng dòng hay reproduce.
- **F:** toàn văn truy cập được và phần cơ chế được kiểm tra; metadata có thể dựa vào đầu trang PDF/HTML.
- **M/A:** chỉ kiểm tra metadata/abstract; không dùng để khẳng định loss, gradient hoặc số bảng chưa đọc.
- **I:** suy luận của khảo sát khi chuyển sang GR2.
- **U:** chưa kiểm tra/không đủ chứng cứ. Các con số ngoài lab là **tác giả báo cáo**, không phải kết quả GR2.

Mốc bao phủ là tài liệu công khai được tìm đến **28/11/2026**. Đây là khảo sát có search log và truy vết cơ chế, không phải systematic review đủ điều kiện PRISMA: không có complete database export, không có số lượng hit đầy đủ, không bảo đảm mọi paper tháng 11 đã được index. File `sources_external.json` lưu URL, version, phần đã đọc và lỗi truy cập.

## 1. Kiểm tra ba nguồn ưu tiên

### 1.1 Score-Only v3 — thay cách hiểu teacher transfer

**M+F.** [Metadata v3](https://arxiv.org/abs/2607.11465v3) ghi *What Score Distillation Transfers to Compact Dense Retrievers*, 11/11/2026; v1 ngày 13/07, v2 ngày 19/08. [Full text v3, §§3–5, Tables 1–2](https://arxiv.org/html/2607.11465v3).

Input: query + 32 documents; teacher/student cosine scores `T,S[B,32]`. LoRA updates student, teacher fixed. Centered MSE matches pair differences; Pearson removes row shift and positive scale. Teacher-mined rows filter candidates above 95% of positive score. Three-seed target nDCG gains:

| Same mined rows | Qwen 0.6B | E5-large |
|---|---:|---:|
| PairMSE | +.006 | +.023 |
| Pearson, teacher target | +.030 | +.037 |
| Pearson, one-hot label | +.034 | +.040 |

TF-IDF rows behave differently: teacher scores add useful information. Limits: two students, three target collections; some controls one seed; PairMSE learning rate not retuned. Output: standalone student, not reduced vector width.

**I / Tiếng Việt dễ hiểu:** teacher có thể hữu ích ở bước chọn bài để luyện. Phải so cùng bài/cùng loss trước khi nói điểm teacher giúp thêm. **Simple English:** hold the rows fixed; replace scores with labels. Không dùng bảng v1 làm đại diện v3.

### 1.2 RRC — relevance đã được dùng để chỉnh spectral compression

**M+F.** [Metadata v1](https://arxiv.org/abs/2610.37707v1), 26/10/2026, “Under Review”; [full text §§3–4, Algorithm 1, Tables 3–4](https://arxiv.org/html/2610.37707v1).

Frozen `X[N,D] → U[D,k] → coordinates[P,k]`; triplet contribution `z_i=c_i(q)(c_i(d+)−c_i(d−))`. Query-balanced means/variances give `e_i∝max(mean_i,0)/var_i`. Remove fitted log-eigenvalue trend, transfer residual to spectral prior; output one shared transform. Closed form, no backprop. Three encoders, nine datasets, query cross-fitting. BRIGHT mean at 768D: SpecTemp 30.19 → RRC 32.53 (nDCG×100); SQ8 RRC 32.49 at 768 B/document, original SQ8 32.02 at average 3,413 B/document. These are group means, not SciFact/MiniLM claims.

**I:** “dùng gold để sửa PCA” đã quá rộng để làm novelty. GR2 chỉ còn câu hỏi hẹp về cách chọn sự kiện/cặp, cần so supervised projection và RRC. **Simple English:** RRC changes coordinate weights; GR2 proposes selecting damaged pairs. Different operation does not establish a benefit.

### 1.3 CrossQ — compression-aware rank preservation đã có

**M+F.** [Metadata v1](https://arxiv.org/abs/2608.19204v1) và [full text §§3–8, Appendix B](https://arxiv.org/html/2608.19204v1) truy cập được. **Metadata anomaly:** ID bắt đầu `2608` nhưng trang lịch sử và HTML ghi 10/06/2026. Không tự sửa ngày; chronology chi tiết cần kiểm thêm PDF/source hoặc tác giả.

Input query tokens `[m,D]`, document tokens `[n,D]`. Document context conditions additive code assignments; soft assignments/optional STE pass gradients into codebooks/assignment network. Teacher full-precision MaxSim and compressed student produce `[B,C]` scores. Loss: listwise KL + positive/negative softplus + optional reconstruction. Output: hard document token codes, context discarded. Reported MS MARCO 2 B/token MRR@10 .369 vs .359 matched quantizer; at 4 B/token removal of KL gives .386→.377. Main limitation: ColBERT/MaxSim, extra indexing cost, multi-vector bytes/token.

**I:** ranking-aware compression hoặc near-tie protection không mới. **Simple English:** this is token quantization, while GR2 uses one vector per document. Compare mechanisms; do not compare raw numbers across protocols.

## 2. Các prior gần và đối chứng cần giữ

Mỗi mô tả dưới đây giữ phạm vi của phần đã đọc. Shape là ký hiệu quy ước để giải thích, không phải tên tensor trong mã tác giả.

### 2.1 Candidate pool, mining, supervision và KD

**Beyond Hard Negatives — v2, 28/04/2026 (F).** [§3, Table 2](https://arxiv.org/html/2604.04734v2): fixed pool 100 retrieved + 100 random negatives/query, cross-encoder scores all 201 including positive; choose 8 negatives across score quantiles. Student `[B,9]` scores; KL or MarginMSE updates retriever; candidate sampling itself has no gradient. For BERT/KL, reported BEIR-13 .314 stratified vs .217 retriever-top. Limits: MS MARCO training, particular teachers/losses. **I:** pool diversity is a strong control for rescue/distillation. A narrow hard-negative set can change score scale. **Simple English:** sample across difficulty, not only from the hardest tail.

**MarginMSE — v2, 22/01/2021 (F).** [§§3–6](https://arxiv.org/html/2010.02666v2): cached teacher triplet scores → teacher margin `[B]`; student scores `[B,2]` → margin MSE → update efficient ranker → serve student. Transfers score differences while allowing offset changes; it still depends on scale. Reports improved reranking and BERT-dot retrieval; its multiple architectures are not an index-width intervention. **I:** basic pair-MSE is an established control, and negative teacher margin can oppose a positive qrel. **Simple English:** check whether teacher order agrees with the label.

**PairDistill — EMNLP 2024 (F).** [§4, Table 1](https://aclanthology.org/2024.emnlp-main.1013.pdf): retrieve→pointwise rerank→pairs with rank distance `<δ`→pairwise teacher probabilities; student pair logits `[B,P,2]`; pairwise KL plus pointwise KD and contrastive loss. Gradients update retriever; candidate refresh occurs between iterations. Table 1 reports MS MARCO RR@10 40.7 and R@1K 98.5 for the listed PairDistill system. Limits: teacher/candidate/training changes; DPR and ColBERT variants. **I:** selecting nearby ranks is prior art; compare GR2’s flip mask against equal-count rank-only and qrel-matched masks.

**RankDistil — AISTATS 2021 (F).** [Method, Algorithm 1](https://proceedings.mlr.press/v130/reddi21a/reddi21a.pdf): teacher prefix plus sampled/student-hard tail → order and inter-group losses → update ranker. Score vector can be written `[B,p+n]`; sampling/order targets fixed during gradient step. Reports ranking benchmark improvements, not SciFact compression. **I:** top-k teacher fidelity is established. **Simple English:** keeping the teacher’s top list is not a new objective by itself.

**GPL — NAACL 2022 (F).** [§§1–3](https://aclanthology.org/2022.naacl-main.168.pdf): target documents→generated queries→mined negatives→cross-encoder pseudo margins→MarginMSE student training→dense retrieval. Shapes `[B,2]→[B]`; gradient goes to bi-encoder. Authors report gains up to 9.3 nDCG points on six adaptation datasets. Limits: synthetic queries and teacher costs. **I:** generated data, candidate mining and KD are separate interventions; adding them together cannot identify which caused a gain.

**RocketQAv2 — EMNLP 2021 (F, selected sections).** [§§1–3](https://aclanthology.org/2021.emnlp-main.224.pdf): candidate lists→dense/cross-encoder `[B,C]` distributions→dynamic listwise distillation plus reranker supervision; both models learn. Reports evaluation on MS MARCO/NQ. Exact table gains were not extracted in this pass. **I:** listwise KL and mutual training are established; GR2’s frozen-teacher controls should keep the optimizer budget equal.

### 2.2 Width, precision và single-vector compression

**JPQ — arXiv v2 / CIKM 2021 (F).** [§3, §5](https://arxiv.org/html/2108.00644v2): PQ codes `[N,M]` reconstruct documents `[N,D]`; query encoder and PQ centroids optimize ranking scores from compressed vectors. Code assignments are initialized/fixed; gradients update selected centroids and query encoder. Negatives come from the current compressed index. Reports about 30× index reduction and CPU/GPU latency improvements in its setup. [Author repo](https://github.com/jingtaozhan/JPQ). Limits: trained encoder and ANN pipeline, not post-hoc fixed MiniLM/PCA. **I:** trainable compressed-index mining/ranking is old; count codebooks, IDs and ANN overhead.

**Distill-VQ — v2 / SIGIR 2022 (F).** [§3, §4](https://arxiv.org/html/2204.00185v2): frozen dense teacher scores `[B,C]` supervise IVF/PQ modules; optimize relevance/ranking instead of pure reconstruction; output compact ANN codes. Gradients enter quantizer parameters, teacher frozen. Experiments compare score/rank losses and candidate choices on MS MARCO/NQ; reports improvements over tested VQ baselines. No fresh numerical table transcription here. **I:** teacher ranking→compressed single-vector index already exists. A new GR2 selection rule needs same-pool KD and reconstruction baselines.

**Matryoshka-Adaptor — EMNLP 2024 (F).** [§§3–5](https://aclanthology.org/2024.emnlp-main.576.pdf): frozen `[N,D]`→residual adaptor→prefixes `[N,k]`; random-pair and nearest-neighbor cosine L1, reconstruction, optional supervised ranking. Gradients update adaptor, not encoder. Reports 2–12× dimensional reduction across selected embedding APIs/tasks. Limits: custom splits/models; published SciFact numbers must not be compared directly with GR2’s custom dev. **I:** neighbor-preserving post-hoc training is prior art. **Simple English:** preserve nearby geometry is already a known method.

**SpecTemp — v2 / SIGIR 2026 (F).** [§3, §4](https://arxiv.org/html/2603.19339v2): corpus covariance→spectral basis/eigenvalues→SNR-derived exponent `γ(k)`→weighted projection `[D,k]`→cosine. No labels, loss or gradient during fit. Reports near grid-search-oracle spectral scaling in tested settings. Limits: corpus spectrum does not directly encode relevance. **I:** cheap stronger alternative to PCA; high PCA flip counts alone do not establish a general compression failure.

**DIVE — v2, 14/07/2026 (F).** [§3, Table 3, §4.6](https://arxiv.org/html/2605.20689v2): frozen triplets→residual adaptor→views `[3B,H,k]`; head-1 hinge + geometry SmoothL1 + head-wise contrastive; deploy head 1. Hinge gradient stops after margin satisfaction, other losses continue. Table 3 validation mean at 128D .4093 vs .2793 replacing hinge with softplus. Limits: LLM2Vec backbones, custom query-disjoint protocol, validation ablation. **I:** margin gating is established; static PCA-attributed selection must outperform matched current-margin gating.

**Dimension vs. Precision — v2, 18/11/2025 (M+F).** [Metadata](https://arxiv.org/abs/2511.13057v2), [PDF §3](https://arxiv.org/pdf/2511.13057v2). MiniLM384 SciFact; AE MSE reconstruction vs FP16/INT8/binary. Important detail: retrieval uses **decoded 384D reconstructions**, not cosine in the latent space. Shapes `[N,384]→[N,k]→[N,384]`; Adam trains AE. Authors describe INT8 ~4× payload with ~1–2% nDCG@10 reduction. **I:** does not itself prove compact-index scan speed at the latent width; decode/storage implementation and corpus split need auditing. This corrects the old abstract-only reading. **Simple English:** a small code is not the same as a small scoring vector.

**What Limits Does Quantization Place… — v1, 10/06/2026 (F).** [§§3–8](https://arxiv.org/html/2606.11780v1): finite alphabet and top-k set counting; no training pipeline/gradient. Necessary capacity condition `Bd=Ω(k ln N)` under its universal-realizability setup; additional claims use normalized uniform SQ assumptions. **I:** explains why width and bits both matter; does not predict a SciFact threshold or say every real query needs such dimension. Distinguish existence, learnability, fixed corpus and arbitrary relevance sets.

### 2.3 Lexical/dense complementarity và evidence

**CLEAR — ECIR 2021 (F).** [§3, Eqs.5–7](https://www.cs.cmu.edu/~callan/Papers/ecir21-Luyu-Gao-a.pdf): BM25 errors supply negatives; lexical residual defines hinge margin; `[B,2]` dense scores receive gradient when residual constraint fails. Output is hybrid lexical+dense retrieval. Reports improvements over lexical, dense and independently trained fusion baselines; no numerical claim reused here. **I:** “learn what BM25 misses” is established. Reverse-direction lexical rescue into a dense student still needs fixed-union and label-only controls. **Simple English:** complementary retrieval is not automatically complementary knowledge transfer.

**The Fusion Tax — v1, 22/10/2026 (F).** [§§III–V](https://arxiv.org/html/2610.30612v1): sparse/dense `[B,C]` score/rank lists→RRF/interpolation→per-query gain/harm; fusion itself no gradient. Seven BEIR datasets; best interpolation still below deployable dense-only on 8–21% queries in reported setup. Routing transfers unreliably. **I:** agreement, per-query harm and retrieval routing have prior art. Measure new gold coverage before interpreting score disagreement. Full-depth union and deterministic ties are required for a GR2 fusion diagnostic.

**Lost in a Single Vector / DICE — v1, 17/06/2026 (F).** [§§2–4](https://arxiv.org/html/2606.18781v1): frozen document chunks `[J,D]` aggregate to `[D]`, query unchanged; no training gradient. Evidence Dilution Index compares whole-document score with strongest chunk evidence. Reports lower EDI in 92.8% of 12,779 filtered samples and long-document gains. Limits: long-context benchmark and extra offline encoding; configuration task-dependent. **I:** evidence dilution and chunk→single-vector aggregation already exist. SciFact rationales require an independent diagnostic, not transfer by analogy from >4k-token tasks.

**On the Theoretical Limitations… — v2 / ICLR 2026 (M+F).** [Metadata](https://arxiv.org/abs/2508.21038v2), [§§3–5](https://arxiv.org/html/2508.21038v2): fixed-dimensional dot-product retrieval has limits on jointly realizable rankings; free embedding optimization and LIMIT stress tests separate capacity from encoder learning. No proposed compressor loss. **I:** this motivates checking limits; it does not prove SciFact64 cannot retrieve its qrels. Universal statements depend on precision/margin assumptions; see quantization paper above. **Simple English:** a stress test is not a diagnosis of this dataset.

**SciFact — EMNLP 2020 (M/A).** [Primary record](https://aclanthology.org/2020.emnlp-main.609/): abstracts with SUPPORTS/REFUTES labels and sentence rationales for 1.4K claims. **I:** retrieving the right abstract, finding the right sentence, and predicting stance are three different outputs. A rationale-aware claim needs rationale evaluation; abstract nDCG alone cannot demonstrate evidence transfer. Missing qrel means unjudged, not proven false.

### 2.4 Encoder compression: tham số khác index width

**LEAF — ACL 2026 (F).** [§3 Eq.3, Fig.1, Appendix B](https://aclanthology.org/2026.acl-long.2008.pdf): texts→small backbone/mean pooling/output map→student `[B,D]`, cached teacher `[B,D]`; objective is **L2 norm `||s−t||₂`**, as printed, not automatically squared MSE. Gradient through student/map; teacher fixed. Output student compatible with teacher index. Reports 23M vs 109M teacher and asymmetric retrieval. Limits: width can stay teacher-sized; model throughput is not index compression. **I:** correct old explanation if reproducing exact loss. A squared-MSE example is a different objective. **Simple English:** fewer model weights do not imply fewer bytes per document.

**Jasper-Flash — EMNLP 2026 (M/A).** [Primary record](https://aclanthology.org/2026.emnlp-main.1125/): elastic token compression and progressive multi-teacher distillation for embedding inference. Full PDF not read here; exact tensors/loss/gradient/results remain **U**. **I:** encoder token/depth efficiency has active prior work; do not claim this broad direction is empty.

**Label-Free Post-hoc Alignment / NCWP — EMNLP 2026 (M/A).** [Primary record](https://aclanthology.org/2026.emnlp-main.2323/): corpus normalization/whitening/PCA-related frozen-state alignment for similarity retrieval; abstract reports STS/Quora gains. Full equations/results not checked. **I:** candidate for deeper reading if GR2 shifts to post-hoc unsupervised geometry; not a validated baseline implementation yet.

**Where PTQ Breaks Text Embedders — v1, 14/09/2026 (F).** [§4.4, Tables 7–8](https://arxiv.org/html/2609.16391v1): full/weight-quantized encoder→`Q[B,D],X[N,D]`→rankings→overlap, boundary eviction and relevance audit. Diagnostic no gradient. INT4/g16 changes 13–22% top-10 while mean nDCG often barely changes. Limits: weight precision/families, fake quantization does not establish kernel speed. **I:** rank fidelity and gold retention must be reported separately; many flips can be irrelevant to the judged retrieval task.

## 3. Pipeline và gradient: giải thích chung cho người mới

Phần này là phép tính minh họa/thiết kế kiểm tra của khảo sát, không chép số thí nghiệm từ paper.

Một encoder biến claim thành `q[D]`, abstracts thành `X[N,D]`. Với batch `Q[B,D]`, bảng điểm full corpus là `QXᵀ[B,N]`. Một compressor chung `W[D,k]` cho `Q′[B,k],X′[N,k]`; chuẩn hóa rồi cosine. Nếu encoder frozen, gradient chỉ đi vào `W`; số tầng encoder không giảm. **English:** width compression shrinks the index; encoder compression shrinks the model.

### 3.1 Bốn bước thường bị gộp

| Bước | Ví dụ dễ hiểu | Biến cần khóa khi so sánh |
|---|---|---|
| Candidate pool | Lấy 100 bài dense + 100 bài BM25 | Cùng IDs, depth, union, duplicate rule |
| Mining/selection | Chọn 8 bài khó hoặc 8 bài nhiều mức độ | Cùng số lượng, qrel mix, teacher-call budget |
| Supervision | Gold=1, unjudged=0; hoặc pseudo label | Nhãn quan sát được và false-negative policy |
| KD target/loss | Điểm teacher, margin, distribution | Cùng init, row, optimizer steps, tuning budget |

Ví dụ `C_union` tốt hơn vì chứa thêm gold. Student luyện trên nó tốt hơn student luyện trên `C_dense`. Kết quả đó chỉ chứng minh can thiệp **pool + training** có ích. Muốn nói teacher scores giúp, train label-only và KD trên **chính `C_union`**; muốn nói selection giúp, giữ target/loss rồi đổi selection.

### 3.2 Các loss và gradient đúng đơn vị

Cho một row `s,t[C]`, teacher `t` detach, `P=I−11ᵀ/C`:

- Centered MSE `L=||P(s−t)||²/C`; `∂L/∂s=2P(s−t)/C`. Copy chênh lệch, không copy offset. Uniform ordered all-pairs MSE bằng `2L`.
- Pearson: `u=Ps/||Ps||`, `v=Pt/||Pt||`, `ρ=uᵀv`; `L=2(1−ρ)/C`. Khi norm khác 0, `∂L/∂s=−2P(v−ρu)/(C||Ps||)`. Cần epsilon và quy tắc cho row constant; không giả định ổn định số tự nhiên có sẵn.
- MarginMSE `L=(Δs−Δt)²`; đạo hàm theo margin `2(Δs−Δt)`. Nếu teacher margin âm, descent có thể hạ gold tương đối.
- KL với cùng temperature `τ`, `pT=softmax(t/τ),pS=softmax(s/τ)`: `∂KL/∂s=(pS−pT)/τ`, trước hệ số mean/`τ²` nếu implementation dùng. Gold CE thay `pT` bằng one-hot: cùng hình học, khác target.
- Hinge `max(0,m−Δs)` có đạo hàm `−1` khi thiếu margin, `0` khi đủ; softplus `log(1+exp(γ(s−−s+)))` có đạo hàm theo gap `γ sigmoid(γ gap)`.
- Với L2 vector norm `||s−t||₂`, gradient `(s−t)/||s−t||₂` khi hiệu khác 0. Squared L2 có gradient `2(s−t)`. Hai loss không đồng nhất.

Output sau train có thể là encoder, ma trận projection, adaptor hoặc codebook. Phải ghi chính xác cái nào thay đổi; đừng gọi mọi run là “fine-tune encoder”.

## 4. Matched byte budget: thiết kế cần thiết, novelty vẫn hẹp

Arithmetic cho MiniLM384, chưa tính overhead:

| Representation | Bytes/document | Ý nghĩa |
|---|---:|---|
| 384D FP32 | 1,536 | full-vector payload |
| 384D FP16 | 768 | giữ width, giảm precision |
| 384D INT8 | 384 | thêm quantization parameters tùy codec |
| 96D FP32 | 384 | cùng payload với full-width INT8 |
| 64D FP32 | 256 | so cùng payload với 256D INT8 |
| 384 sign bits | 48 | cần scoring/binarization thích hợp |
| PQ, M subquantizers, 8 bits/code | M | cộng codebooks/IDs/routing |

Đây là số **tính từ kiểu dữ liệu**, không phải file size đã đo. Cần byte ledger thực: vector/code payload, scale/zero point, transform, mean, codebook, IDs, ANN/routing metadata và model weights tách riêng. Báo cả tổng byte và phần amortized mỗi document. Không gọi “matched memory” khi chỉ khớp payload.

Một diagnostic có ích cho GR2: cùng encoder/corpus/split/search mode, ở mỗi byte tier đo nDCG/Recall, số query mất toàn bộ gold, gold bị đẩy khỏi cutoff, gold được cứu, tác động theo margin và qrel completeness. So PCA, SpecTemp, supervised projection, quantization và kết hợp width×precision. Đo exact-search trước để không gộp ANN routing error; ANN là thí nghiệm riêng. Không thay metric fidelity cho relevance. **English:** compare equal storage and count judged failures, then decide whether learning is needed.

**Novelty assessment (I):** “dimension vs precision”, “ranking-aware quantization” và “spectral relevance calibration” đều đã có. Một contribution có thể là audited failure taxonomy + controlled empirical finding trên scientific evidence retrieval, nếu có đủ support và nhiều encoder/dataset; chưa thể hứa một compressor mới từ vài cặp hiếm.

## 5. Chốt overlap và điều kiện để mở nhánh mới

| Nhánh | Đã có trước | Điều còn phải chứng minh trong GR2 |
|---|---|---|
| PCA gold-flip weighting | boundary audit, near-rank pairs, gating, score KD | flip thêm giá trị ngoài qrel/near-margin controls; support đủ query |
| Same-byte compression | dimension/precision, JPQ, Distill-VQ, RRC | lỗi relevance mới/ổn định; hiệu quả trên stronger compressor, không chỉ PCA |
| BM25/dense rescue KD | CLEAR, fusion diagnostics, candidate KD | same-union label-only vs KD; lexical-only unique gold có chuyển được vào một vector không |
| Evidence/span KD | SciFact rationales, DICE, multi-vector→dense KD antecedents | evidence-sensitive error thường gặp; same-pool/same-label rationale control; đánh giá rationale |
| Encoder depth/token compression | LEAF, Jasper-Flash và nhiều KD antecedents | latency/throughput thật, same index budget, qrel quality; không chỉ parameter count |

Theo báo cáo đối chiếu nội bộ đã đọc, pilot gold-flip hiếm và gần như trùng near-margin; đây là **bằng chứng nội bộ được kế thừa**, không phải số khảo sát web tái chạy. Nó không đủ biện minh mở rộng loss. Ưu tiên fit-only diagnostic rẻ, khóa scope trước official test, rồi mới chọn đề tài. Negative finding có thể bảo vệ nếu thiết kế đối chứng, artifact và giới hạn rõ.

## 6. Search log mới — exact queries và truy vết

Ngày truy cập: 28/11/2026 theo môi trường; web có crawl dates tương đối, không dùng thay publication date. Dùng primary full text để lập luận; search snippets/mirrors chỉ để phát hiện ứng viên.

| Lượt | Exact query / direct check | Kết quả đưa vào khảo sát |
|---|---|---|
| P1 | Direct `arxiv.org/abs/2607.11465v3`, `/2610.37707`, `/2608.19204` | Cả ba có metadata; mở HTML versioned, đọc method/results; CrossQ date anomaly |
| S1 | `dense retrieval compression matched storage budget dimension scalar quantization JPQ joint product quantization` | score-distillation, quantization theory leads; không có coverage count đầy đủ |
| S2 | `dense retrieval distillation candidate selection negative mining labels teacher scores 2026` | Beyond Hard Negatives; mở v2 fulltext |
| S3 | `dense lexical retrieval complementarity knowledge distillation single vector evidence retrieval limitation` | CLEAR; mở author PDF |
| S4 | `"JPQ" "Dense Retrieval" Zhan 2021 arxiv` | JPQ paper v2 + author repo |
| S5 | `"On the Theoretical Limitations of Embedding-Based Retrieval" arxiv` | Metadata xác nhận v2, ICLR26; mở correct v2 |
| S6 | `"Complement Lexical Retrieval Model" CLEAR 2021 arxiv` | Author PDF for CLEAR |
| S7 | `"LEAF" "Teacher-Aligned" embedding 2026` | ACL primary record + full PDF; Eq.3 norm correction |
| S8 | `site:arxiv.org/abs/2611 dense retrieval embedding compression distillation` | Không thu được thêm exact November nearest-work chắc chắn trong batch này; không diễn giải là không tồn tại |
| S9 | `site:aclanthology.org/2026.emnlp-main dense retrieval compression distillation dimension` | Jasper-Flash, NCWP metadata; nhiều LLM/RAG compression hits ngoài scope |
| S10 | `"Dimension vs. Precision" "2511.13057"` | Direct arXiv check + PDF; HTML v2 404 |
| S11 | `"Lost in a Single Vector" "2606.18781"` | Search mirror discovery, sau đó arXiv v1 fulltext |
| Snowball | Score-Only references→MarginMSE, PairDistill, GPL, RocketQAv2, Beyond Hard Negatives; RRC→SpecTemp/Matryoshka; old matrix→DIVE/PTQ/Fusion Tax | Đọc primary links ghi ở từng mục; không dùng citation count để xếp novelty |

**Failed accesses:** `2508.21038v3` HTML 404 (metadata chỉ có v2; đã chuyển v2); `2509.12539v3` HTML 404 (không suy ra paper LEAF không có thật; dùng ACL PDF); `2511.13057v2` HTML 404 (PDF truy cập được). Code repos là link tác giả/chủ dự án; không clone, không chạy code, không xác nhận reproducibility ngoài lab.

## 7. Bổ sung kiểm tra và đối chiếu đủ 34 dòng cũ

**Balancing hierarchical representation and quantization — v1 (M+F).** [Metadata](https://arxiv.org/abs/2611.06859v1), [Method §3](https://arxiv.org/html/2611.06859v1). Public arXiv date 04/11/2026; journal issue 2027, author page says online 08/10/2026. Frozen encoders/layers produce `[N,D]`, prefix `[N,m]`, then FP32/INT8/binary. No compressor training or gradient. Four models, 38 MTEB tasks; authors report 32x theoretical payload reduction with 94.4% aggregate baseline effectiveness for 8x width reduction plus INT8. Retrieval is more sensitive than other categories. Limits: analytic payload rather than resident memory; one-run times; no controlled alternative compressor baseline. **I:** cannot claim width x bits or layer x width as new by itself. **English:** measure search and encoding separately.

**TCT-ColBERT — v1 (F).** [§3](https://arxiv.org/html/2010.11386v1): frozen teacher token matrices `[m,h],[n,h]` produce MaxSim; mean-pooled student query/document vectors `[768]` produce dot product. In-batch candidates -> label CE + teacher KL -> student encoder gradients -> single-vector ANN. Sparse-expanded fusion is separate. Reports latency/storage advantages with modest effectiveness sacrifice; exact table values not transcribed here. **I:** multi-vector teacher to single-vector student is established; annotated evidence-span transfer requires a different, directly measured claim. **English:** matching scores does not prove that the student learned the right evidence sentence.

Bảng sau kiểm đủ **34 dòng** của matrix cũ, kể cả dòng gộp SciFact + BEIR. `inherited-unverified` nghĩa chỉ kiểm kê từ file cũ, **không** xác minh lại paper/version/results qua web trong lượt này và **không** dùng làm chứng cứ độc lập. Với dòng SciFact+BEIR, chỉ SciFact record được mở mới; BEIR giữ trạng thái inherited-unverified. Các mục rechecked có độ sâu cụ thể trong JSON; F cũng chỉ là các phần được chỉ rõ, không phải từng trang.

| Dòng cũ | Công trình | Trạng thái lượt này |
|---:|---|---|
| 1 | Where Post-Training Quantization Breaks Text Embedders | rechecked: F |
| 2 | Score-Only Distillation for Compact Dense Retrieval | rechecked: M+F |
| 3 | DIVE — Embedding Compression via Self-Limiting Gradient Updates | rechecked: F |
| 4 | Matryoshka-Adaptor: Unsupervised and Supervised Tuning for Smaller Embedding Dimensions | rechecked: M+F |
| 5 | Relevance-Guided Residual Calibration for Spectral Compression of Dense Retrieval Embeddings | rechecked: M+F |
| 6 | PairDistill — Pairwise Relevance Distillation for Dense Retrieval | rechecked: M+F |
| 7 | CrossQ — Task-Aligned Cross-Token Conditional Quantization for Late Interaction Retrieval | rechecked: M+F |
| 8 | Distill-VQ — Learning Retrieval Oriented Vector Quantization by Distilling Knowledge from Dense Embeddings | rechecked: F |
| 9 | Learn to Pool — Lightweight Fine-Tuning for Flexible Multi-Vector Compression | inherited-unverified |
| 10 | Training-Free Binary Projection Filtering for Dense Retrieval | inherited-unverified |
| 11 | More Than Efficiency: Embedding Compression Improves Domain Adaptation in Dense Retrieval | inherited-unverified |
| 12 | The Fusion Tax — A Diagnostic Analysis of When Hybrid Retrieval Hurts | rechecked: F |
| 13 | Balancing hierarchical representation and quantization — A performance trade-off in text embeddings | rechecked: M+F |
| 14 | Improving Efficient Neural Ranking Models with Cross-Architecture Knowledge Distillation | rechecked: F |
| 15 | RankDistil — Knowledge Distillation for Ranking | rechecked: F |
| 16 | RD-Suite — A Benchmark for Ranking Distillation | inherited-unverified |
| 17 | GPL — Generative Pseudo Labeling for Unsupervised Domain Adaptation of Dense Retrieval | rechecked: F |
| 18 | RocketQAv2 — A Joint Training Method for Dense Passage Retrieval and Passage Re-ranking | rechecked: F-selected |
| 19 | ADAM — Dense Retrieval Distillation with Adaptive Dark Examples | inherited-unverified |
| 20 | On Adaptive Knowledge Distillation with Generalized KL-Divergence Loss for Ranking Model Refinement | inherited-unverified |
| 21 | EmbedDistill — A Geometric Knowledge Distillation for Information Retrieval | inherited-unverified |
| 22 | Align Then Adapt: Label-Efficient Adapter Learning for Asymmetric Dense Retrieval | inherited-unverified |
| 23 | LEAF — Knowledge Distillation of Text Embedding Models with Teacher-Aligned Representations | rechecked: M+F |
| 24 | Distilling Dense Representations for Ranking using Tightly-Coupled Teachers | rechecked: F |
| 25 | Lost in a Single Vector: Improving Long-Document Retrieval with Chunk Evidence Aggregation | rechecked: F |
| 26 | Distilling Large Embeddings via Hyperspherical Householder Quantization | inherited-unverified |
| 27 | Joint Optimization of Query Encoder and Product Quantization to Improve Retrieval Performance | rechecked: F |
| 28 | Spectral Tempering for Embedding Compression in Dense Passage Retrieval | rechecked: F |
| 29 | SMEC — Rethinking Matryoshka Representation Learning for Retrieval | inherited-unverified |
| 30 | Matryoshka Representation Learning | inherited-unverified |
| 31 | Dimension vs. Precision — A Comparative Analysis of Autoencoders and Quantization for Efficient Vector Retrieval on BEIR SciFact | rechecked: M+F |
| 32 | What Limits Does Quantization Place on Dense Top-k Retrieval? A Theoretical Study | rechecked: F |
| 33 | Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods | inherited-unverified |
| 34 | Fact or Fiction — Verifying Scientific Claims + BEIR | rechecked: M/A |

**Inclusion:** prior thay đổi novelty, baseline hoặc diễn giải của GR2; nguồn sơ cấp công khai trước cutoff. **Exclusion:** generic LLM generation/KV/prompt compression không liên quan retrieval mechanism; mirror không làm bằng chứng cuối; version chưa xác minh. Các mục inherited có thể quan trọng và cần đọc sâu trước khi chốt nhánh tương ứng; bảng này không xếp chúng thành ít liên quan chỉ vì chưa đọc lại.

