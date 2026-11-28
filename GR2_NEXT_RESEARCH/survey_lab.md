# Khảo sát độc lập: embedding KD / compression quanh Linh Ngo Van

Ngày kiểm tra: **2026-11-28**. Phạm vi thời gian yêu cầu đến ngày này; chỉ ghi những gì công khai truy cập được trong phiên. Đây là khảo sát có log tìm kiếm, không phải chứng minh đã tìm hết mọi bài của một lab.

## Kết quả cần sửa trong cách dùng tài liệu

1. Sáu tên TALAS, EMO, PGA-KD, HieRD, SUGAR, MIPIC **đều có nguồn proceedings công khai khớp tên và đồng tác giả Linh Ngo Van**. Không có căn cứ gọi chúng là bịa. Nhưng có bài chỉ mở được metadata trong phiên, và không phải mọi chi tiết bản cũ đều còn đúng ở bản công bố.
2. **MIPIC và SRA có arXiv v2, cùng sửa ngày 2026-06-02**. Ma trận cũ dùng SRA v1. Các bản proceedings vẫn là nguồn ưu tiên khi trích bảng.
3. **SUGAR Eq.15 khác giữa bản text local và PDF proceedings hiện mở được**: local đặt `L_ortho` trong hệ số `(1−α)`; PDF ACL hiện tại hiển thị `α L_MRL + (1−α)(L_point + L_erank + L_grass) + L_ortho`. Cần kiểm tra bản PDF khi tái hiện. Không gộp hai phiên bản.
4. Ba bài đáng bổ sung so với MATRIX_LAB cũ: **M-VLM2Vec**, **Complementary Lattice Correction (CLC)**, **DISCORD**. Octopus đã có trong ma trận cũ, không phải phát hiện thiếu mới.
5. SAMD chỉ xác minh được **publisher preview + README tác giả**; MoL chỉ **publisher search-index preview/snippets**, vì mở trực tiếp bị 403. Không được gọi hai bài này là đã đọc full paper hoặc đã kiểm toàn bộ code.
6. Danh mục có lỗi thư mục tham khảo: M-VLM2Vec ghi SWIFT/Token-Level Self-Play là 2026, nhưng proceedings NeurIPS ghi **2025**; nó ghi EMO pp.7605–7617, nhưng EMO primary ACL/PDF là **7594–7606**. Một reference list không đủ để xác nhận metadata của bài được trích.

Nguồn: [SUGAR published PDF](https://aclanthology.org/2026.emnlp-main.228.pdf), [MIPIC version history](https://arxiv.org/abs/2604.24374), [SRA version history](https://arxiv.org/abs/2605.01205), [M-VLM2Vec references](https://aclanthology.org/2026.findings-emnlp.308.pdf), [SWIFT proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/aec7c15af9de0979b7c138e46d057c80-Abstract-Conference.html), [EMO proceedings](https://aclanthology.org/2025.emnlp-main.385/).

## Tên người và tiêu chuẩn đưa vào

[Homepage HUST](https://users.soict.hust.edu.vn/linhnv/) xác nhận Linh Ngo Van, lecturer SoICT/HUST và công bố SAMD/MoL/TALAS/HieRD/MIPIC. [ACL author index](https://aclanthology.org/people/linh-ngo/) nói Linh Ngo cũng xuất bản tên Linh Ngo Van. [DBLP](https://dblp.org/pid/125/3578.html) nối Ngo Van Linh 0001 / Linh Ngo Van 0001 / Linh Van Ngo 0001, affiliation HUST, ORCID 0000-0002-0011-5137. Đây là kiểm tra nhận dạng tác giả, **không phải roster chính thức của lab**.

Tập khảo sát chính dùng đồng tác giả đã nhận dạng này; đồng tác giả một bài không tự động thành thành viên lab hiện tại. Nhánh embedding gần có Minh-Phuc Truong, Hai An Vu, Phung Gia Huy, Thang Duc Tran; nhánh layer/span có Quoc Phong Dao, Hoang Son Nguyen, Pham Khanh Chi; nhánh VLM có Vinh Le, Nguyen Hong Dang, Duc Anh Nguyen, The-Anh Tran. Các tên này được thấy trên trang bài cụ thể; không suy diễn vai trò hướng dẫn hay thời gian gia nhập.

## Hồ sơ phiên bản và mức đọc

| ID | Bản dùng / ngày nguồn ghi | Mức truy cập trong vòng này |
|---|---|---|
| TALAS | ACL 2026 long.1509, pp32705–32723, PDF 19 trang; arXiv 2606.21851v1, 20 Jun 2026 | Online full-text PDF; đọc method/algorithm/results/ablation. Có local extraction hỗ trợ. |
| EMO | EMNLP 2025 main.385, pp7594–7606, 4–9 Nov 2025, PDF 13 trang | Online full-text PDF; method/experiments; local extraction hỗ trợ. Không tìm ra arXiv chính xác trong các query đã chạy. |
| PGA-KD | EMNLP 2026 main.257, pp5827–5847, 24–29 Oct 2026, PDF 21 trang | Online full-text PDF; method, Table5, appendix setup; local extraction hỗ trợ. |
| HieRD | ICML 2026, PMLR306 pp63008–63032, 6–11 Jul 2026 | Online venue metadata/abstract. Raw PDF lỗi octet-stream; OpenReview challenge. Method/results đọc từ local text 25 trang; chưa chứng minh byte-equivalent PDF hiện tại. |
| SUGAR | EMNLP 2026 main.228, pp5257–5271, 24–29 Oct 2026, PDF15 trang | Online full-text PDF; Eq7–15/results; local Eq15 khác, ghi riêng. |
| MIPIC | Findings ACL 2026 .676, pp13824–13838, PDF15 trang; arXiv2604.24374v2, 2 Jun 2026 | Online full-text PDF + v2 HTML; method/results/limitations; local extraction hỗ trợ. |
| SRA | ACL2026 long.1522, pp32961–32975, PDF15 trang; arXiv2605.01205v2, 2 Jun2026 | Online full-text v2 HTML method Eq2–12; proceedings PDF mở được. |
| SAMD | Machine Learning115 article143; published5 Jun2026; DOI10.1007/s10994-026-07076-0 | Preview publisher + author README; full published tables/loss derivation unavailable. Không kiểm implementation/commit. |
| MoL | KBS343 article116001 (2026); DOI10.1016/j.knosys.2026.116001 | Publisher indexed preview/snippets; direct403. Chưa xác minh ngày online chính xác/full loss/code. |
| M-VLM2Vec | Findings EMNLP2026 .308, pp6515–6537, PDF23 trang | Online full-text method Eq1–3 + experiments/refs; không chạy code. |
| CLC | Findings EMNLP2026 .158, pp3309–3334 | Metadata/abstract; PDF timeout lặp lại; chưa đọc method fulltext. |
| DISCORD | KBS351 PartA, article116606; issue date9 Oct2026; DOI10.1016/j.knosys.2026.116606 | Publisher indexed preview; direct403; không fulltext. |

Local provenance: đọc `GR2_Work/docs/MATRIX_LAB.md`, `LAB.md`, `GR2_AUDIT.md` làm đối tượng kiểm tra, không làm chứng cứ xác minh paper. Các `.paper_scratch/{talas,emo,pga,hie,sugar,mipic}.txt` là text extraction cũ, không kèm PDF gốc trong scope vòng này. Hash ghi trong sources_lab.json. Chỉ kiểm tra các phần liên quan; không tuyên bố line-by-line đọc hết mọi phụ lục hay kiểm mọi bảng.

## Đọc cho người mới: chín bài gần nhất

Ký hiệu dùng chung: B=batch; T/S=số token teacher/student; D_t/D_s=chiều hidden; d=prefix; M=số span. Shapes diễn đạt lại để hiểu phương trình; không phải cam kết API code. Gradient mô tả đường khả vi theo paper; nơi stop-gradient chưa có code kiểm thì để unknown.

### TALAS — dạy layer trên, truyền cấu trúc xuống

Câu → teacher embedding cache [B,D_t]; từng student layer [B,D_s] → projection → cosine target. LASD so cosine-Gram [B,B] giữa layer kề; SimCSE dùng hai dropout views; tổng loss có trọng số, ASAM perturb rồi tính gradient lần hai. Teacher không cập nhật; student/projectors học; detach LASD chưa kiểm. Output là encoder nhỏ. Báo cáo Table7: Qwen3-0.6B→MiniLMv2, hai layer teacher-anchored đạt Avg74.79; một layer74.05. Giới hạn: train hai pass và lựa chọn layer. **Suy luận gap:** layer alignment không tự bảo đảm tài liệu relevant vượt top-k boundary.

**Simple English:** Cache teacher sentence vectors. Project upper student layers, match cosine targets, align adjacent batch relations, add dropout contrastive loss, update student with ASAM. [Full text §3, Algorithm1, Table7](https://aclanthology.org/2026.acl-long.1509.pdf)

### EMO — khác cách tách token vẫn học quan hệ

Cùng câu → MinED lấy cặp token1–1 → top-m attention rows [m,S]/[m,T] → CKA trên Gram[m,m]. Nhánh OTIS dùng final hidden[S,D_s]/[T,D_t], projection teacher→student, cost[S,T], attention-derived masses và entropy OT. Tổng `α CE+(1−α)(IRA+OTIS)`. Student/projector có gradient; teacher làm target, OT solver detach chưa kiểm. Output embedding encoder. Table1: Patent accuracy66.5 so student63.1; SciTail90.9 so88.1. Không phải SciFact retrieval. Giới hạn: IRA loại tokens không match; OT tốn chi phí. **Suy luận gap:** salience token không phải độ tin cậy teacher trên candidate documents.

**Simple English:** Match reliable token pairs, compare attention relations, and transport final token features. Train the student with task and alignment losses. [Full text §3–5, Tables1–2](https://aclanthology.org/2025.emnlp-main.385.pdf)

### PGA-KD — chỉ học phần phổ teacher chọn

Ảnh/chữ → teacher/student embedding[B,D] → teacher Gram[B,B] → eigencomponents giữ energy η → CKA với student. Attention pooling theo modality tạo image/text features; bốn InfoNCE paths cộng base InfoNCE+MSE. Gradient về student/LoRA và projection; teacher target. Output VLM embedding. Table5: η=.85 AvgVQA54.0, η=1 đạt52.7; DocVQA tốt hơn ởη=.95 (75.3 so74.6). Giới hạn: filtering có tradeoff chi tiết tài liệu; setup8×A10080GB. **Suy luận gap:** low variance không đồng nghĩa evidence không hữu ích; cần kiểm rank relevance tại budget.

**Simple English:** Filter teacher batch geometry by eigenvalue energy. Align student relations and image/text dependencies. Return a compact multimodal encoder. [Full text §3, Table5, AppendixC](https://aclanthology.org/2026.emnlp-main.257.pdf)

### HieRD — nhóm patch và cụm từ trước khi dạy

Ảnh/chữ → teacher patches gom bằng semantic+spatial DBSCAN, text thành words/phrases theo layer → map teacher groups sang student → attention pooling [groups,D]. Loss giữ quan hệ trong modality, giữa modalities, và projected hidden cosine, cộng base objective; student/LoRA/projector nhận gradient. Output VLM encoder. Local Table18 teacher7B→FastVLM0.5B báo CLS Avg67.02±.05, SFT64.93±.16 (ba runs). **Giới hạn chứng cứ:** số này từ extraction local, chưa đối chiếu PDF online; parser/clustering cần lựa chọn. **Suy luận gap:** grouped distillation đã có; nhóm evidence documents cần định nghĩa đối tượng/labels và comparator riêng.

**Simple English:** Pool meaningful visual and text groups, preserve within- and cross-modal relations, and train a smaller encoder. [Venue confirmation](https://proceedings.mlr.press/v306/le26b.html); method/results: local `.paper_scratch/hie.txt`, không coi venue abstract là fulltext.

### SUGAR — teacher có vector cắt được ở nhiều chiều

Câu → frozen MRL teacher[B,D_t]; student[B,D_s]→linear projection[B,D_t]→prefixes[B,d]. So cosine từng câu, L1 normalized effective-rank, QR subspaces qua Grassmann chordal loss; phạt correlation giữa prefix và band mới. Train MRL+KD, gradient student/projector; output prefix encoder. Published Eq15 đặt ortho ngoài(1−α). Table1: BERT Banking77 d16, ESE45.86, SUGAR4B50.34; không thắng mọi ô. Giới hạn: QR/spectral overhead; setup đòi MRL teacher. **Suy luận gap:** giảm chiều + geometry đã có; cần mục tiêu rank/relevance và phép đo deployment riêng.

**Simple English:** At every prefix size, match sentence vectors, effective rank and subspaces, while reducing redundant new dimensions. [Published full text §3, Table1](https://aclanthology.org/2026.emnlp-main.228.pdf)

### MIPIC — một model tự dạy prefix và layer sớm

Câu → một encoder; full token hidden[T,D] dạy prefix[T,d] bằng CLS-token score KL và top-k CKA[k,k]. PIC ghép checkpoints(layer,d): projected CLS[B,d_next] so checkpoint kế bằng InfoNCE[B,B]. `α MRL+(1−α)(SIA+PIC)`; AdamW; output encoder/prefix. Gradient qua nhánh khả vi; hard top-k indices không khả vi; detach full view chưa kiểm code. Table1 Banking77 BERT d16: MIPIC54.65, ESE45.86; d768 MIPIC89.45 <ESE89.83. Giới hạn: train overhead/checkpoint tuning. **Suy luận gap:** width+depth self-distillation đã có, không thể gọi chung là novelty mới.

**Simple English:** Teach short prefixes using full token relations; link early-small and later-large checkpoints with contrastive learning. [Full text v2](https://arxiv.org/html/2604.24374v2), [published PDF](https://aclanthology.org/2026.findings-acl.676.pdf)

### SAMD — ghép theo đoạn ký tự và nhiều prefix

Cùng text → offsets teacher/student → character-overlap span mapping → teacher attention trong student token space → Span-CKA; đồng thời multi-resolution teacher/student prefixes[B,d]. README: task + weighted(prefixKD+attentionKD), có ramp và attention mỗi N steps. Student học, teacher frozen theo README; chi tiết gradient/projector phải kiểm notebook. Output prefix encoder. Publisher báo cải thiện classification/pair/STS; **chưa kiểm số bảng công bố**. Giới hạn: full paper subscription; README hiện tại không có commit lock và không thay thế published method. **Suy luận gap:** cross-tokenizer + prefix KD đã rất gần ý tưởng chỉ ghép hai thành phần này.

**Simple English:** Use character spans to align token relations and teach embeddings at multiple dimensions. Exact published loss details remain unavailable. [Publisher preview](https://link.springer.com/article/10.1007/s10994-026-07076-0), [author README](https://github.com/Thang1703hrsh/SAMD)

### MoL — nhiều teacher layers làm một target mềm

Câu qua hai tokenizer → align representations → mỗi student layer nhận weighted mixture teacher layers theo CKA. Shapes minh họa: K teacher blocks đã map[S,D], weights[K] tạo target[S,D]. Preview xác nhận dynamic layer mixing, LLM2Vec/BGE-M3/Qwen3→TinyBERT/BERT, chín datasets; tác giả báo1–2% improvements nhưng không có đủ bảng để diễn giải là absolute/relative. Full loss, optimizer và gradient qua weights/projector **unknown**. Output encoder nhỏ. Giới hạn: direct403/paywall. **Suy luận gap:** adaptive target bên trong model đã có; muốn khác phải chỉ rõ target là query-document ranks và cách chọn tín hiệu.

**Simple English:** Combine teacher layers according to representation similarity. This softens student targets. The exact gradient path is unverified. [Publisher indexed preview](https://www.sciencedirect.com/science/article/pii/S0950705126007276), [method snippets](https://www.sciencedirect.com/science/article/abs/pii/S0950705126007276)

### SRA — dùng span chung thay token

Prompt/response → LCS trên offsets → aligned spans; attention-weighted sums[M,D_s]/[M,D_t]. Loss cosine sau projection + pairwise span geometry[M,M] + span logits KL trên vocab giao[M,|V∩|] + CE. Gradient về student hidden/head/projector; teacher target; detach chi tiết chưa kiểm code. Output causal LLM. V2 đánh giá instruction generation/Dolly và ROUGE-L trên nhiều datasets, báo hơn CTKD comparators; không chuyển số sang retrieval. Giới hạn: vocab overlap và không phải fixed-budget corpus retrieval. **Suy luận gap:** đổi đơn vị distillation sang span không mới tự thân.

**Simple English:** Align common spans, pool token features, then match span vectors, relations and shared-vocabulary logits. Train a compact generator. [V2 method Eq2–12](https://arxiv.org/html/2605.01205v2), [published PDF](https://aclanthology.org/2026.acl-long.1522.pdf)

## Bổ sung quan trọng và sàng lọc rộng hơn

**M-VLM2Vec — fulltext.** Một VLM tạo prefixes[B,d]. Với hai kích thước kề, cosine graph[B,B]→zero diagonal exponential affinity→normalized Laplacian→sorted eigenvalue PMFs; symmetric KL giữ phổ. Projection P[d_small,d_large] với PPᵀ=I hỗ trợ hai cross-dimensional InfoNCE; L1 giữa hai loss cộng contrastive mỗi chiều. Gradient vào cùng encoder và projection; output nested multimodal embeddings. Báo lợi ích trên MMEB CLS/VQA, nhất là d nhỏ. Giới hạn tự nêu: graph từ batch là approximation; spectrum không xác định đầy đủ graph. **Suy luận gap:** geometry/spectral preservation xuyên budget đã có; spectral loss thấp chưa chứng minh relevant top-k được giữ. **Simple English:** Align graph spectra and cross-scale contrastive behavior inside one multimodal encoder. [Fulltext §3–5](https://aclanthology.org/2026.findings-emnlp.308.pdf).

**CLC — preview.** Weight PTQ đưa W vào integer lattice, greedy flips sang lattice levels kề dưới budget để giảm first-moment output error. Output là quantized weights. Abstract báo cải thiện perplexity/accuracy; không xác minh số hay full algorithm vì PDF timeout. Không phải vector index INT8. Gradient/backprop không xác nhận từ fulltext. **Simple English:** Correct quantized model weights with budgeted discrete changes. **Suy luận:** là prior model quantization, không trực tiếp là index compression. [Primary abstract](https://aclanthology.org/2026.findings-emnlp.158/).

**DISCORD — preview.** Publisher xác nhận cross-tokenizer generative KD dùng CoT augmentation/Cross-CoT alignment và OT. Full objective, tensor shapes, gradient, numeric results chưa truy cập; không điền từ tên bài. **Simple English:** It transfers reasoning across tokenizers with chain-of-thought and transport alignment; full implementation details remain unverified. [Publisher](https://www.sciencedirect.com/science/article/pii/S0950705126013328). **Suy luận:** thêm prior cross-tokenizer alignment, khác evidence-document ranking.

Các mục sau được kiểm lại nguồn primary ở mức **metadata/abstract**, không dùng như đã đọc method đầy đủ trong vòng này:

| Bài | Lý do giữ / loại khỏi nhóm so sánh trực tiếp |
|---|---|
| [DWA-KD, FindingsEACL2026 .181](https://aclanthology.org/2026.findings-eacl.181/) | Entropy weighting + Soft-DTW; tránh claim “confidence-weighted KD chưa có”. Generative/token task. |
| [MTA, ACL2026 .1507](https://aclanthology.org/2026.acl-long.1507/) | Words→phrases theo depth; prior multi-granularity/layer relations. |
| [EventKD, FindingsEMNLP2026 .154](https://aclanthology.org/2026.findings-emnlp.154/) | Event span weighting + geometry; importance-aware units đã có. |
| [VLM KD Survey, FindingsEMNLP2026 .180](https://aclanthology.org/2026.findings-emnlp.180/) | Taxonomy/source discovery; không phải baseline loss riêng. |
| [Octopus, ACL2026 .1631](https://aclanthology.org/2026.acl-long.1631/) | KV-cache bounded generation; khác nén bi-encoder/index. |
| [CRISP, EMNLP2026 .184](https://aclanthology.org/2026.emnlp-main.184/) | Sparse prefill routing; resource efficiency nhưng khác output GR2. |
| [Vietnamese-English retrieval, NAACL2025 short.12](https://aclanthology.org/2025.naacl-short.12/) | Query-document supervision/auxiliary alignment; prior retrieval của nhóm. |
| [SWIFT, NeurIPS2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/aec7c15af9de0979b7c138e46d057c80-Abstract-Conference.html) | Teacher-guided token weights/self-play, không mặc định teacher logits imitation. |
| [AQS-IDETR, IVC173:106097](https://www.sciencedirect.com/science/article/pii/S0262885626002040) | Indexed publisher preview xác nhận inference query pruning trong detection; ngoài embedding KD. |
| [MCW-KD AAAI page](https://ojs.aaai.org/index.php/AAAI/article/view/40619), [CTPD AAAI page](https://ojs.aaai.org/index.php/AAAI/article/view/41114) | Direct pages bot-blocked; không kết luận nonexistent. [CTPD arXiv2601.11865v1](https://arxiv.org/abs/2601.11865) xác nhận title/authors/abstract và ngày17Jan2026; chưa đọc fulltext. MCW-KD fulltext vẫn chờ kiểm. |

[MIC arXiv2605.29987v2](https://arxiv.org/abs/2605.29987) được reference chasing từ M-VLM2Vec: danh sách tác giả công khai không có Linh Ngo Van, nên **ngoài proxy lab**, nhưng geometric prefix redundancy/isotropy là nearest external lead. Không tự kéo tất cả công việc đồng tác giả thành lab.

## Citation không hỗ trợ / không được suy diễn

- Không tìm thấy citation core nào “không tồn tại”. Không tìm ra fulltext, bị403, bot-block hay search không trả kết quả **không phải bằng chứng không tồn tại**.
- Không dùng arXiv2503.04874 cho EMO: đã mở, đó là *Memory Is All You Need: Testing How Model Memory Affects LLM Performance in Annotation Tasks*, hai tác giả khác. Search snippets cạnh nhau dễ ghép nhầm.
- “V local PDF” trong ma trận cũ không tự biến thành “đã đọc online published PDF”. HieRD vẫn cần published-byte/version confirmation. Local ghi appendix E cho additional experiments, ma trận cũ nói Appendix F: nên trích **tên bảng + phiên bản**, không chỉ chữ appendix.
- Current SUGAR published total loss khác local; gradient qua teacher-derived quantities, top-k selectors và self-distillation target detach không được suy từ prose “guide/frozen anchor”.
- Claims như “first”, “new”, “all methods”, “guarantees retrieval” trong abstract là lời tác giả. Vòng này không xác nhận novelty toàn ngành hoặc proof correctness.
- Các số paper là **reported results**, chưa tái lập, không đại diện SciFact hay phần cứng người dùng.

## Kết luận nghiên cứu có thể bảo vệ ở mức bằng chứng này

**Suy luận của người khảo sát:** Lab đã có nhiều biến thể *cách chuyển representation* (layer/token/span/group), *cách chọn tín hiệu* (salience/spectrum/entropy), và *nhiều budget prefix*. Vì vậy “thêm geometry loss”, “nén width+depth”, “adaptive/important teacher knowledge”, “span-aware MRL” đều quá rộng để thành novelty.

Một câu hỏi hẹp còn cần kiểm bằng tài liệu ngoài lab là: tại **cùng student, cùng candidate pool, cùng index budget**, target nào giữ/cải thiện **thứ hạng tài liệu relevant** khi teacher có thể sai theo từng query? Phải phân biệt fidelity với teacher, relevance theo qrels và chi phí triển khai. Khảo sát lab này chưa chứng minh câu hỏi đó chưa có ai giải, cũng chưa kết luận nên chọn method nào.


## Kiểm kê riêng 24 mục cũ (Octopus và CRISP tính hai mục)

“Inherited” nghĩa là chi tiết method cũ không được kiểm lại fulltext trong vòng này; xác nhận abstract không nâng toàn bộ hàng cũ lên fulltext-verified.

| # | Mục cũ | Kiểm mới trong vòng này | Phần kế thừa / chưa kiểm |
|---|---|---|---|
| 1 | TALAS | Published PDF, method/algorithm/ablation; arXivv1 | Code/detach, mọi bảng còn lại |
| 2 | EMO | Published PDF, method/results | Solver code/detach |
| 3 | PGA-KD | Published PDF, method/Table5/setup | Chạy flags/code và replication |
| 4 | HieRD | PMLR metadata; local method/results | Published online PDF bị lỗi; local-version equivalence unknown |
| 5 | SUGAR | Published PDF, method/Eq15/Table1 | Code; local/published total-loss khác |
| 6 | MIPIC | Published PDF + arXivv2 method/results | Code/detach |
| 7 | MoL | Publisher indexed preview/snippets | Fulltext loss/optimizer/results tables inherited chưa xác minh |
| 8 | SAMD | Publisher preview + README | Notebook implementation và published fulltext chưa kiểm |
| 9 | DWA-KD | Primary ACL title/authors/abstract | Old v1 fulltext details inherited |
| 10 | SRA | ArXivv2 fulltext method + current published PDF | Code và mọi bảng chưa audit |
| 11 | MTA | Primary ACL title/authors/abstract | Old v1 method details inherited |
| 12 | MCW-KD | Direct AAAI attempt bot-blocked; M-VLM2Vec reference lead | Fulltext claim cũ inherited; không kết luận đã xác minh publication bằng blocked page |
| 13 | CTPD | ArXiv2601.11865v1, 17Jan2026 title/authors/abstract; AAAI bot-blocked | V1 fulltext details cũ inherited |
| 14 | EventKD | Primary ACL title/authors/abstract | Method/optimizer exact chưa đọc |
| 15 | VLM KD Survey | Primary ACL metadata/abstract | Full taxonomy/reference list chưa đọc |
| 16 | Vietnamese-English retrieval | Primary ACL metadata/abstract | Auxiliary-loss equations cũ inherited |
| 17 | Align-SAM | [Primary ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4b7db8c3de6bf80d549e5831fed5f1c0-Abstract-Conference.html) title/authors/abstract | Full method/code chưa đọc |
| 18 | Sharpness-Aware Minimization for Topic Models with High-Quality Document Representations | [Primary NAACL2025 long.231](https://aclanthology.org/2025.naacl-long.231/), pp4507–4524 title/authors/abstract | Fulltext optimizer/baselines chưa đọc |
| 19 | A framework for cross-lingual topic modeling using global context spaces and unified decoding with semantic knowledge distillation | [Publisher URL](https://www.sciencedirect.com/science/article/pii/S0925231226016760) direct403 | Title/Neurocomputing698 từ old matrix, chưa xác minh độc lập trong vòng này |
| 20 | Beyond Coherence: Improving Temporal Consistency and Interpretability in Dynamic Topic Models | [Primary FindingsEACL2026 .187](https://aclanthology.org/2026.findings-eacl.187/), pp3609–3629 title/authors/abstract | Full equations chưa đọc |
| 21 | MemORAI | ACL author index confirms title/authors/abstract; [direct article](https://aclanthology.org/2026.findings-acl.1408/) timeout | Fulltext details inherited |
| 22 | HyperProve | [Primary EMNLP2026 .212](https://aclanthology.org/2026.emnlp-main.212/), pp4867–4882 title/authors/abstract | Full retrieval algorithm chưa đọc |
| 23 | Octopus | Primary ACL metadata/abstract | Fulltext method chưa đọc |
| 24 | CRISP | Primary ACL metadata/abstract | Fulltext method chưa đọc |

Bốn mục bổ sung có hồ sơ riêng: M-VLM2Vec(fulltext), CLC(preview), DISCORD(publisher indexed preview), SWIFT(NeurIPS2025 metadata/abstract; không phải chứng minh ma trận cũ hoàn toàn bỏ qua vì nó có tên trong danh mục sàng lọc). AQS-IDETR và MIC là lead ngoài nhóm comparator chính.

Các file local extraction sáu core đã mở/đọc các phần liên quan như ghi trên; **không gắn nhãn đã đọc trọn từng dòng toàn bộ sáu file**. Việc file có fulltext không đồng nghĩa toàn bộ nội dung đã được review. Phiên này ưu tiên chín bài gần và corrections phiên bản, giữ rõ phần kế thừa. Historical experiment metrics trong GR2_AUDIT không được thay bằng reported literature results.

## Search log và giới hạn bao phủ

Lượt1: mở homepage HUST, ACL author index và DBLP; đối chiếu alias/affiliation. Lượt2: mở exact venue IDs sáu core; mở PDF primary; lấy version history TALAS/MIPIC/SRA. Lượt3: exact-title queries HieRD/TALAS/SUGAR/EMO/PGA-KD/MoL; thêm `site:arxiv.org`; lọc nguồn primary, không dùng các mirror lạ hoặc paper-note sites làm bằng chứng. Lượt4: kiểm SAMD Springer/README, MoL publisher snippets; thử HieRD raw/PMLR/OpenReview. Lượt5: chase M-VLM2Vec references, DISCORD/MIC/SWIFT/AQS; kiểm các mục lân cận cũ theo exact venue URLs.

Query groups thực chạy: `"HieRD" "arxiv"`; `"TALAS" "embedding" "arxiv"`; `"SUGAR" "Matryoshka" arxiv`; `"MoL: Mixture of Layers"`; exact full titles + `site:arxiv.org`; `"Linh Ngo Van" "distillation" embedding 2026 November`; `"Linh Ngo Van" compression quantization 2026`; `"SAMD" "Span-Aware" arxiv`; `"EMO" "Truong" "arxiv.org/abs"`; `"DISCORD" "Ngo Van" distillation`; `"Token-level self-play" "importance-aware"`; `"AQS-IDETR"`; `"MIC: Maximizing Informational Capacity"`; exact DOIs116001/116606.

Không truy cập được thư viện trả phí/tài khoản cá nhân, không có official lab roster, không có bảo đảm search engines đã index đến đúng cutoff. Không kiểm toàn bộ GoogleScholar/SemanticScholar cited-by graph hay toàn bộ công bố tất cả đồng tác giả; không tải/chạy experiments. Một vài search kết quả gộp trả empty dù URL trực tiếp tồn tại, nên có thêm direct checks. Không dùng crawler-relative dates làm ngày publication. Chưa làm source-level code audit cho chín methods, chưa khóa commit repo. Các hạn chế này ngăn tuyên bố “exhaustive toàn bộ lab”. Chỉ tạo hai file mới trong GR2_NEXT_RESEARCH; không sửa tài liệu lịch sử.

