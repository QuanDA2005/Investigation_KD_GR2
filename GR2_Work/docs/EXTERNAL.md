# Đọc các công trình gần nhất ngoài lab

Mốc xuất bản được sàng lọc là **15/11/2026**. Tài liệu này giải thích các công trình dùng trực tiếp trong lập luận về GR2. [Literature matrix](MATRIX_EXTERNAL.md) mở rộng sang các nhánh có thể làm giảm novelty. Ký hiệu `V` là thông tin đọc được trong nguồn sơ cấp công khai, `I` là suy luận khi chuyển về GR2 và `U` là phần chưa xác minh. Ví dụ số dưới đây do mình dựng để giải thích phép tính.

## Cách tìm và kiểm tra

1. Tìm theo năm và theo cơ chế, trên web, giới hạn một lượt tìm vào 3–4 truy vấn. Ưu tiên ACL Anthology, PMLR, ACM/IEEE, arXiv, OpenReview, trang tác giả hoặc repo chính chủ. Nhóm từ khóa gồm `dense retrieval + embedding compression + teacher/student`, `compression + rank reversal + PCA + cutoff/top-k`, `retrieval + pair margin + near-tie + distillation`, `SciFact + index + projection/quantization`, `query reliability + dense/BM25 + agreement/fusion`.
2. Mở full text và kiểm tra §§Method, Experiments, ablation và giới hạn. Đối chiếu metadata ở trang proceedings/DOI hoặc lịch sử arXiv, gồm ngày xuất hiện của bản November và bản v2 DIVE. Chỉ dùng bản công khai trước hoặc vào mốc trên. Một paper có cả arXiv/PDF/DOI chỉ chiếm một dòng.
3. Lần reference theo cơ chế và tìm bài dẫn lại bằng title + phương pháp. Các đường kiểm tra chính là MarginMSE → GPL/Score-Only, RankDistil → PairDistill, JPQ → Distill-VQ/CrossQ, MRL → Matryoshka-Adaptor/DIVE/SMEC, SpecTemp → RRC, và RRF → phân tích Fusion Tax. Các mũi tên ở đây hướng dẫn tìm kiếm các công trình liên quan theo thời gian. Matrix đánh dấu độ sâu kiểm tra và repo có link.
4. Sàng lọc để giữ tác phẩm thay đổi được thiết kế hoặc novelty của GR2. Có ba tầng bằng chứng gồm trực tiếp dùng SciFact hoặc compressor scoring, gần về loss/selection, và nền tảng để giải thích. Một bài mới cần vượt được các đối chứng ở tầng gần nhất. Bản khảo sát không có toàn bộ kết quả thô của các chỉ mục, số bài total hay danh sách citation graph hoàn chỉnh. Coverage là các kết quả công khai đã tìm được và kiểm tra, gồm tài liệu tháng 11/2026. Những mục mới chưa được index, full text bị chặn hoặc metadata chưa đối chiếu vẫn là `U`.

Có thể lặp lại các truy vấn sau để tìm ứng viên mới và kiểm tra cơ chế cạnh tranh. Tìm metadata bằng exact title và source domain sau khi kết quả trả về.

```text
dense retrieval knowledge distillation pairwise rank margin MSE retrieval embeddings
retrieval ranking distortion compression exact top-k rank reversal optimizing compressed projection
ranking preservation projected embeddings optimization pair inversion PCA metric learning
dense embeddings ranking distortion projection near-tie gold cutoff
SciFact BEIR efficient dimensionality knowledge distillation embedding Matryoshka
site:arxiv.org/abs/2611 dense retrieval embedding quantization rank stability joint projection training
site:aclanthology.org/2026.emnlp-main compact embedding dense retrieval dimension quantization rank
dense retrieval multi teacher disagreement candidate teacher reliability teacher student ranking BM25
```

## Đọc từ đầu

Một **claim** là câu như “thuốc A làm giảm mức B”. Abstract A nói về thuốc nhưng thiếu kết quả cần tìm. Abstract B chứa số liệu làm bằng chứng. Một **encoder** chuyển câu hoặc abstract thành một vector. Khi hai vector đã có độ dài 1, điểm cosine là dot product `q · d`. Bộ **retriever** tìm các abstract được điểm cao nhất trong cả corpus. Một **qrel** là judgment của dataset giữa claim và abstract. Ở đây abstract có bằng chứng ủng hộ hay phản bác đều là relevant cho retrieval. Với abstract không được annotate, ta chỉ biết nó **chưa được chấm relevant**.

```text
claim  ── frozen encoder ── [D] ──┐
                                  ├── dot product từng abstract ── sort ── top 10
abstracts ─ encoder ── [N,D] ──────┘
```

**Hai trục nén.** Giảm lượng weight của encoder có thể giảm thời gian encode một query. Giảm `D` giảm byte cho mỗi vector và số phép tính trong scan. Một student 22M lưu vector 384 chiều có thể nhẹ về model nhưng vẫn tốn index. Với float32, 384D tốn 1.536 byte/document và 64D tốn 256 byte/document trước overhead. Đo memory, thời gian encode, index scan và chi phí fit riêng.

**Hai kiểu thất bại.** Hai abstract chưa được chấm relevant đổi vị trí 10 và 11, top-10 overlap giảm nhưng qrel metric có thể giữ nguyên. Khi chính abstract B là gold bị đẩy ra, Recall@10 giảm nếu B mất khỏi top 10 và không có gold khác vào bù. nDCG@10 còn phụ thuộc vào hạng của những gold còn lại.

## 1. Where Post-Training Quantization Breaks Text Embedders

Đây là phản biện gần nhất cho **động cơ** của GR2. Bài đo xem encoder sau khi nén weight có tiếp tục xếp đúng tài liệu như bản gốc không. Họ có cùng SciFact và cùng phép đo rank-10 eviction, nhưng can thiệp vào **weight precision**, còn GR2 can thiệp vào **số chiều vector sau encoder**. Một cách hình dung là giữ nguyên số nút của calculator nhưng làm tròn số được lưu bên trong, rồi nhìn xem điểm xếp hạng thay đổi bao nhiêu. [Preprint 14/09/2026, §§4–5](https://arxiv.org/html/2609.16391)

```text
cùng encoder checkpoint
   ├─ weight full precision → encode Q và D → rank T
   └─ quantize weight theo group → encode Q và D → rank S
rank T và S + qrels → overlap, mất rank-10, gold evictions, nDCG
```

`W4/g16` là 4 bit/weight với nhóm 16 weights trong phép đo. Với `Q[B,D]`, `X[N,D]`, score matrix là `[B,N]` cho mỗi phương án. Đây chủ yếu là một can thiệp sau khi train và một audit; không có loss hoặc gradient cho phép so rank ở Table 7/8. Phần paper đo thêm các objective hiệu chỉnh và distilled checkpoints là thí nghiệm riêng. [§§3–5 và Tables 7–10](https://arxiv.org/html/2609.16391)

**V.** Ở INT4/g16, các model trong Table 7 đổi khoảng 13–22% top 10 khi tổng hợp, trong khi nDCG thay đổi ít. Trên SciFact với EmbeddingGemma, trong 347 lượt tài liệu rời top 10 có 0 lượt được chấm relevant. Họ cũng chia theo margin `score(rank 10) − score(rank 11)` và quan sát quan hệ với eviction. [§5.4, Table 7, Figure 3 và §5.5, Table 8](https://arxiv.org/html/2609.16391)

**Ví dụ.** Hạng 10 và 11 lần lượt có `.503` và `.500`. Khi nén, hai điểm thành `.495` và `.498`. Loss chỉ để copy ranking sẽ cố cứu hạng 10. Nếu cả hai đều thiếu qrel positive, thay đổi này chưa cho lý do kỳ vọng Recall tăng. Nếu hạng 10 là gold, đây mới là loại sự kiện cần đếm trước khi train.

**I.** Phép đo rank-10, top-k overlap, near-tie và gold eviction đã có. Điểm GR2 có thể đóng góp là xác định liệu **những cặp có một gold phía trên cutoff và bị một PCA cố định đảo** có đủ tín hiệu để đáng ưu tiên hơn cặp gold sát cutoff cùng số lượng hay không. Một kết quả fit ít sự kiện, hoặc tăng fidelity mà Recall đứng yên, phù hợp với phản biện của paper.

## 2. Score-Only Distillation for Compact Dense Retrieval

Giả sử teacher là dịch vụ đắt tiền, chỉ trả điểm, còn lúc dùng thật chỉ muốn gọi student nhỏ. Tác giả hỏi student có học được rank từ một hàng score cho các candidate hay không. Họ đã dùng SciFact/FiQA/NFCorpus để dựng row train và có đối chứng rank weighting. [Preprint v1, Fig. 1, §§3–4](https://arxiv.org/html/2607.11465v1)

```text
query + gold + negatives đã chọn → score teacher offline, hàng t[C]
cùng candidate → encoder student → cosine → hàng s[C]
                    center từng hàng → MSE → update student encoder
serve → chỉ student, cosine search trên full corpus
```

Ví dụ `t=[.7,.5,.3]` và `s=[.8,.6,.4]`. `s` lớn hơn `t` đúng `.1` ở mọi cột, nhưng ba candidate giữ nguyên chênh lệch. Trừ mean ở mỗi hàng thu được vector `[.2,0,-.2]` cho cả hai nên loss bằng 0. Với batch, `t,s ∈ R^[B,C]`. Đặt `r_i=s_i−t_i` và `r̄=mean_i(r_i)`. Loss mỗi row là `mean_i (r_i−r̄)^2`. Gradient theo score student là `2(r_i−r̄)/C`. Teacher đã cache. Trung bình bình phương lỗi các cặp có cùng objective tới hệ số vì `mean_{i,j}(r_i−r_j)^2=2mean_i(r_i−r̄)^2`. [Eq. 1–2 và §3](https://arxiv.org/html/2607.11465v1)

**V.** Ở một seed và cùng Qwen row, centered MSE được `0.481` macro All-8, rank-weighted PairMSE `0.470`, positive-negative MarginMSE `0.456`. Mining tạo row thứ hai khi teacher margin ≥ `.05` và student margin ≤ `.05`, rồi giữ tối đa năm negatives theo độ lệch margin. Interval của biến thể mining chồng với interval của equal-fusion rows. Kết quả transfer sang dataset ngoài panel có cả giảm. [Table 2 và §§4.3, 4.5](https://arxiv.org/html/2607.11465v1)

**I.** `CE + pair MSE`, thêm mining do teacher–student disagreement, hoặc lấy SciFact để KD đều chưa thể đứng một mình làm novelty. GR2 phải giữ nguyên candidate pool/init/weight budget và so trọng số dựa trên lỗi nén với rank-only. All-pairs centered MSE là control chi phí thấp để đo xem selection có giúp hơn tín hiệu đầy đủ hay không.

## 3. PairDistill và RankDistil

**PairDistill.** Một reranker có thể trả điểm A `.72`, B `.71` nhưng khó nói nó có thực sự phân biệt A và B. Paper đưa `q,A,B` vào **pairwise reranker** để hỏi thẳng “trong A và B, cái nào hợp query hơn?”. Điều này thay đổi teacher, vị trí thay đổi là sau bước lấy và rerank candidate. [EMNLP 2024, §§4.1–4.3](https://aclanthology.org/2024.emnlp-main.1013.pdf)

```text
query → dense retriever → top k → pointwise rerank
→ lấy cặp cách nhau dưới δ hạng → pairwise teacher p_T[A>B,B>A]
cùng cặp → hai score bi-encoder → softmax hai chỗ → KL → update retriever
serve → dense retriever với vector riêng cho query và document
```

Input train có thể xem như `[B,P,2]` logits khi lấy `P` cặp mỗi query. Ví dụ teacher cho `[.8,.2]` và student cho `[.55,.45]`. Với logits student `[s_A,s_B]`, gradient của `KL(p_T||p_S)` là `p_S−p_T` trước hệ số trung bình. Nó tăng điểm tương đối của A. Điểm teacher pairwise được tính trên từng cặp, vì vậy có thể khác thứ tự do pointwise ban đầu sinh ra. Loss supervised gộp contrastive loss, pointwise KD và pairwise KD. Họ làm mới index và top-k candidates từ retriever vòng trước. Thí nghiệm có MS MARCO và BEIR, trong đó có SciFact. [Full text §§4–5](https://aclanthology.org/2024.emnlp-main.1013.pdf) · [Repo chính chủ](https://github.com/MiuLab/PairDistill)

**RankDistil.** Nếu hệ chỉ hiển thị top `k`, paper giữ order ở đoạn đầu của teacher và phạt các item ngoài đoạn đó có điểm student quá cao. Thuật toán lấy `P = Top_p(T)` và hard negatives `N` theo điểm student sau khi sample. Hai thành phần loss ép teacher prefix và phân biệt với phần tail. Ví dụ teacher list `A,B,C,D` có `p=2` và student xếp `D,A,B,C`. Loss đặt gradient trên score vector phần `P∪N` để sửa thứ tự A/B và hạ D trong so sánh với prefix. Teacher là nguồn order. Không cần gradient vào thao tác sort/sampling của teacher. [AISTATS 2021, Eqs. 1–4 và Algorithm 1](https://proceedings.mlr.press/v130/reddi21a/reddi21a.pdf)

**I.** Target gần nhau trong top-k đã xuất hiện ở PairDistill. Top-k ranking fidelity đã xuất hiện ở RankDistil. Thí nghiệm GR2 cần cùng bề rộng cửa sổ, cùng positive/unknown mix và cùng số cặp train để kiểm tra **lỗi quan sát sau PCA** có mang thông tin ngoài lựa chọn theo vị trí hay không.

## 4. DIVE

Khi dữ liệu có ít qrels, cập nhật thừa trên cặp đã được phân biệt có thể làm trôi geometry của embedding. Paper giữ encoder frozen, học adapter residual, rồi cắt ra một block `k` chiều để dùng. Hinge giúp giảm gradient từ các triplet đã thỏa margin. [Preprint v2, §3 và Eq. 6–14](https://arxiv.org/html/2605.20689v2)

```text
frozen vectors [3B,D] → residual adapter → các head [3B,H,k]
head 1 [3B,k] → query, gold, negative → hinge ranking
head 1 → student Gram [3B,3B] so frozen Gram [3B,3B] → SmoothL1
các head của cùng text → positives trong NT-Xent
ba loss → cập nhật adapter → serve chỉ head 1
```

Cho `m=.10` và `s(q,gold)−s(q,negative)=.03`, `max(0,m−margin)=.07`, đạo hàm theo margin `−1`. Khi margin là `.15`, loss và gradient từ hinge cùng bằng 0. Hai loss còn lại vẫn update. Gram là bảng điểm giữa mọi cặp vector trong batch. Vì cả hai bảng đều `[3B,3B]`, so được ngay dù một bên vector 4096D và một bên 128D. [Eq. 6–14](https://arxiv.org/html/2605.20689v2)

**V.** Thí nghiệm có SciFact, query-disjoint và ba seed, với chỉ số tại 128/256D. Khi thay hinge bằng softplus trong ablation validation, mean nDCG@10 tại 128D giảm từ `.4093` xuống `.2793`. Geometry, view contrast và hinge đều có ablation. [§4, Table 3](https://arxiv.org/html/2605.20689v2)

**I.** “Chỉ ưu tiên triplet đang sai” có prior work trực tiếp. DIVE kiểm tra margin theo **student hiện tại** từ qrel-based triplets. Cờ GR2 tính một lần từ **cùng frozen encoder trước và sau một compressor chuẩn**, tại cutoff theo full ranking. Một arm hinge đơn giản trên cùng pool sẽ tăng khả năng quy kết vì tách static attribution khỏi gradient gating động.

## 5. Matryoshka-Adaptor và SpecTemp

**Matryoshka-Adaptor.** Ta đã có vector `x[D]` từ encoder đóng băng. Adaptor residual cho `x′=x+f(x)`. Mục tiêu là prefix của độ dài `m` nào cũng lấy được thông tin. Họ đặt tín hiệu KD ngay ở score cosine **giữa hai embeddings**, đặc biệt với hàng xóm gần trong không gian gốc. [EMNLP 2024, §§3–4 và Eqs. 1–6](https://aclanthology.org/2024.emnlp-main.576.pdf)

```text
frozen [N,D] → adapter dùng chung → prefixes [N,m1], [N,m2], ...
full corpus cosine → top-neighbor IDs và pair targets
cùng IDs trên mỗi prefix → L1 score + reconstruction
nếu có qrels → softplus(score_negative−score_positive) theo mức relevance
loss → update adapter → serve prefix ở độ dài cần dùng
```

Nếu full xem A và B là neighbors với cosine `.80` nhưng prefix rơi xuống `.65`, L1 là `.15` và gradient theo score prefix là `−1`, nên khi tối ưu loss score prefix phải tiến lên. `top-k` ở đây là tập neighbor theo full representation. Bằng chứng thí nghiệm có nhiều BEIR/MIRACL/Fashion tasks, và có ablation tháo top-neighbor loss. [§§5–6](https://arxiv.org/html/2407.20243)

**SpecTemp.** PCA chọn trục có variance cao. Hình dung ba trục có eigenvalue `100,10,1`. Whitening scale các trục theo `λ^(-1/2)`, nên trục nhỏ được scale nhiều hơn so với lớn. SpecTemp dùng exponent trung gian `λ^(-γ(k)/2)` với `γ` chọn từ phổ corpus và noise floor cho từng `k`, sau đó áp dụng cùng phép chiếu cho query và document. Với `X[N,D]`, phép chiếu/trọng số cho `X′[N,k]`. Đây là thuật toán hậu kỳ, chọn scale bằng ước lượng phổ. Bước fit không dùng backprop. Paper so PCA, whitening, fixed power và prefix trên nhiều retrieval corpora. [SIGIR 2026, §§3–4](https://arxiv.org/html/2603.19339) · [Mã tác giả](https://github.com/liyongkang123/SpecTemp)

**I.** Neighbor preservation, hậu xử lý frozen encoder và tận dụng trục dưới phổ chính đều có prior work. Khi flip rate cao vì chọn một PCA baseline yếu, hiệu quả có thể biến mất ở SpecTemp. Baseline nén tốt hơn và cùng byte budget giúp biết lỗi do phương pháp nén nào gây ra.

## 6. Relevance-Guided Residual Calibration (RRC)

PCA thường nhìn độ phân tán của vector. Paper này đặt thêm câu hỏi “mỗi trục chiếu có hay nâng score tài liệu gold cao hơn negative không?”. `c(q)`, `c(d+/-)` là tọa độ PCA `k` chiều. Với trục `i`, đóng góp margin là `z_i = c_i(q)[c_i(d+)−c_i(d−)]`. Trục `i` có mean dương và variance nhỏ được điểm cao. [Preprint 26/10/2026, §§3.1–3.2](https://arxiv.org/html/2610.37707)

```text
corpus [N,D] → PCA basis [D,k] + spectral prior [k]
train qrels + sampled negative → triplet coordinates → z[P,k]
mean/variance theo query → positive weights e[k] → bỏ power trend log-scale
calibrate spectral prior → shared transform → cosine search
```

Ví dụ hai trục có `m=[.02,.01]`, `v=[.0001,.001]`. Ước lượng `e_i=max(m_i,0)/v_i` cho `[200,10]` trước đổi scale chung. Sau đó họ fit xu hướng theo `log λ` và giữ residual để chỉnh prior. Step chọn trọng số dùng thống kê và least squares; không backprop vào encoder. Thí nghiệm dùng ba encoders, bốn width, qrel cross-fitting, ba seed và so cùng storage ở phần quantization. [Eqs. 7–13, §4 và Appendix B](https://arxiv.org/html/2610.37707) · [Repo đính kèm bởi tác giả](https://anonymous.4open.science/r/rrc-spectral-compression-B5CE/)

**I.** Một reviewer hoàn toàn có thể yêu cầu RRC nếu GR2 tuyên bố “dùng relevance để hỗ trợ PCA” theo nghĩa rộng. RRC chỉnh từng **trục** dựa trên thống kê các cặp gold–negative. GR2 đặt câu hỏi về chọn từng **sự kiện đảo hạng quanh cutoff**, với same-budget controls. Sự khác biệt nằm ở biến can thiệp và phép đối chứng, không tự chứng minh kết quả tốt hơn.

## 7. Distill-VQ và CrossQ

**Distill-VQ.** Nếu nén document vector bằng cách tìm mã gần nhất, vector tái dựng có thể rất giống vector gốc nhưng các điểm theo query vẫn dễ đổi thứ tự. Paper giữ dense query/document embeddings làm teacher và học IVF centroids, PQ codebooks để score sau giải mã giống teacher. [SIGIR 2022, §§3.1–3.3](https://arxiv.org/pdf/2204.00185)

```text
frozen query [D] + original docs [C,D] → teacher scores [C]
same docs → coarse centroid IVF và subvector codes PQ → student scores [C]
match ranking/score supervision → update codebooks và centroids
serve → compact codes + index cho ANN
```

Ví dụ ba score `.62,.61,.30` có thể thành `.60,.61,.30` sau tái dựng. Với score distribution KD, cột đầu nhận gradient hướng tăng tương đối vì teacher giao phần mass lớn hơn cho tài liệu đầu. Qua phép giải mã/surrogate của phép chọn mã, gradient đi vào centroid/codebook, không yêu cầu học lại teacher. Họ so năm objectives gồm MSE, MarginMSE, RankNet, KL và ListNet trên MS MARCO/Natural Questions. [Full text §§3–4, Table 3](https://arxiv.org/pdf/2204.00185)

**CrossQ.** ColBERT lưu một vector cho mỗi token. Một query có `Q[m,D]` và abstract có `X[n,D]`. Tính ma trận `[m,n]`, lấy max trong mỗi hàng rồi cộng. Ví dụ query token “lowers” có max `.90` đến từ token “reduces”; nén làm token winner đổi, score của cả abstract có thể đổi theo. CrossQ học một codebook quantization theo context toàn document, nén document tokens trong khi query tokens giữ full precision. [Preprint 2026, §§3–5](https://arxiv.org/html/2608.19204)

```text
full token index → teacher MaxSim scores [C]
document context → quantize tokens → reconstructed token vectors → student scores [C]
listwise KL + softplus hard-negative + reconstruction tùy cấu hình
soft code / straight-through gradient → assignment net, codebook
serve → hard token codes và MaxSim
```

Hard-negative term là `softplus(γ·[s_-−s_+])`. Khi student xếp sai và `s_-−s_+ = .03`, đạo hàm theo gap là `γ sigmoid(γ·.03)`, kéo gap xuống. Listwise KL dùng top candidates cả hàng. Paper đo lỗi margin, nDCG, MRR và Recall ở nominal 2/4/8 B/token. Ở 2 B/token, MS MARCO MRR@10 báo `.369` so `.359` cho quantization baseline gần nhất ở cùng budget. [Eqs. 18–24 và §§6–8](https://arxiv.org/html/2608.19204)

**I.** Loss ranking chống nhiễu do nén có prior work trực tiếp. CrossQ đặt điểm nhạy ở MaxSim và near-tie hard negatives. Distill-VQ làm tương tự với centroid/codebook của single-vector ANN. GR2 thay đổi đơn vị can thiệp sang cặp gold–unjudged bị **PCA ở width cố định** làm đảo và so độ hữu ích theo relevance. Cả hai công trình quantization cho lý do phải tách index latency, index bytes, candidate depth và model latency.

## 8. Learn to Pool và The Fusion Tax

**Learn to Pool.** Cùng SciFact, paper lấy ColBERT 32M, gom nhiều token vectors thành ít cluster-average vectors, rồi đưa pooling vào trong vòng train để giảm số vector/index. Query/document token matrix từ `[m,D]` và `[n,D]` sang `[m′,D]` và `[n′,D]`. Teacher là cross-encoder reranker, cho score trên một positive và 15 negatives đã khai thác/lọc. `[B,16]` student MaxSim score sau pooling đi vào KL với teacher. Các cluster ID thường detach; gradient qua các giá trị vector trong phép lấy mean trở về encoder. Ví dụ mean của hai token là `(u+v)/2`, nên mỗi giá trị nhận một nửa gradient từ mean. Một multi-factor model giữ chất lượng baseline SciFact trong các pool factor 1–6 theo setup paper; factor 6 nghĩa giữ xấp xỉ một phần sáu số vectors. [LIR@ECIR 2026, §§3, 4.2.5](https://arxiv.org/html/2607.06036) · [PyLate fork](https://github.com/stefan-jo/pylate)

**The Fusion Tax.** Nếu dense đưa gold hạng 9 nhưng BM25 không có gold, việc cộng điểm hai nguồn có thể đẩy các tài liệu khác lên trên gold. Paper lấy BM25 và nhiều dense systems, giữ score/rank lists và so các phép fusion với từng parent. Nó đo theo query nDCG giảm, kể cả khi trung bình hay recall tăng. Pipeline diagnostic là `hai rankings → RRF hoặc interpolation → rank → ΔnDCG theo query`. Với một ví dụ RRF dùng `k=60`, A đứng hạng 9 ở cả hai nguồn được `2/69≈.029`; B đứng hạng 1 chỉ ở một nguồn được `1/61≈.016`. Fusion chính không cần gradient. Họ còn fit gradient-boosted classifier lên 17 đặc trưng để route, báo mean within-corpus AUC `.63` cho label thất bại của interpolation và router không hơn static interpolation trong holdout. [IEEE Access 2026, §§IV–V và Table XII](https://arxiv.org/html/2610.30612)

**I.** Learn to Pool làm giảm novelty của “compression-aware training trên SciFact”. The Fusion Tax làm giảm novelty của “đồng thuận giữa retrievers báo query tốt”. So MPNet hoặc BM25 hữu ích như sensitivity ở GR2. Lợi ích của việc thêm một nguồn cần được thử với cùng candidate pool, thành phần relevance và định mức loss.

## 9. MarginMSE và LEAF

**MarginMSE.** Hình dung teacher cross-encoder đọc `[query, document]` một lượt và trả hai điểm `50, 44` cho gold và negative. Student đọc query và từng document riêng, trả `6, 4`. Hai model dùng scale khác nhau. Paper truyền tín hiệu qua `margin_T=6` và `margin_S=2`, dùng `L=(margin_S−margin_T)²=16`. Với batch `B` triplets, có `[B,2]` score và `[B]` margins. Đạo hàm theo margin student là `−8` trong ví dụ, nên gradient descent kéo score gold lên và score negative xuống. Teacher scores cố định khi train student. Teacher có thể cho margin âm nếu chấm gold thấp hơn negative, nên gold nhãn và preference teacher cần kiểm tra riêng. [arXiv 2020/2021, §§3 và 5](https://arxiv.org/html/2010.02666) · [Mã tác giả](https://github.com/sebastian-hofstaetter/neural-ranking-kd)

**LEAF.** Hình dung corpus đã có index teacher 768D và ta muốn online dùng encoder nhỏ cho query. Đầu ra query phải ở cùng coordinate system của teacher, để dot product vẫn có ý nghĩa. Họ lưu `t[B,D]` cho text → student nhỏ + tầng đầu ra `s[B,D]` → L2 vector match → update student → test student embedding độc lập hoặc ghép teacher document index. Ví dụ `t=[.8,.6]`, `s=[.6,.8]` thì hiệu `s−t=[−.2,.2]`. Gradient L2 kéo thành phần đầu lên và thành phần sau xuống. Kết quả LEAF 23M so với teacher 109M giúp đặt parameter compression và output width cạnh nhau. Muốn giữ teacher index thì chi phí vector/document cũ vẫn được tính. [ACL 2026, §§3–5](https://aclanthology.org/2026.acl-long.2008.pdf)

**I.** GR2 dùng margin fit để xác định giá trị của **cách chọn cặp**. MarginMSE là loss cũ để làm matched control. Nhánh MPNet→MiniLM đặt câu hỏi parameter/teacher transfer gần LEAF và cần báo riêng so với 384D→64D khi giữ MiniLM frozen.

## Đọc câu hỏi GR2 cạnh những kết quả trên

| Paper gần nhất | Vị trí pipeline mà họ xử lý | So sánh mà GR2 cần trả lời |
|---|---|---|
| Weight PTQ diagnostic | Sau nén weight, đo eviction theo relevance và theo margin | Dưới PCA width cố định, fit có đủ **gold bị vượt qua cutoff** để làm training signal hay không |
| PairDistill, RankDistil | Sau mining/rerank, chọn cặp gần nhau hoặc teacher prefix | Cùng cửa sổ, qrel mix và số lượng cặp, cờ flip có hơn rule rank-only hay không |
| Score-Only | Xây candidate row và học teacher margins | Cùng row/init, chọn cặp nén hỏng có hơn uniform centered MSE hoặc weighting theo rank hay không |
| DIVE, RRC | Gating gradient theo current margin hoặc calibrate trục theo thống kê relevance | Khi thay comparator, static PCA-induced event có ích vượt một qrel-based control hay không |
| Distill-VQ, CrossQ, Learn to Pool | Rank-aware compressor học cùng signal trước serving | Thay đổi diễn ra tại một dense vector/document, measurement cùng width và exact search |

Nếu rất ít fit queries bị sự kiện hỏng có gold, câu trả lời nghiên cứu có giá trị của GR2 là giới hạn **tính khả thi của loss trong protocol này**, với số đếm và phạm vi suy luận. Nếu đủ sự kiện, so `gold-flip` với `all-flip` và `gold-near-tie` trên cùng mẫu. Chỉ có tăng nDCG/Recall cùng một audit giữ được gold mới hỗ trợ câu chuyện retrieval. [Bằng chứng về khoảng cách giữa fidelity và relevance](https://arxiv.org/html/2609.16391#S5)
