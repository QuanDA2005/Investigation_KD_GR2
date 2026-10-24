# NGUỒN GỐC TOÀN BỘ CÔNG THỨC / LOSS TRONG STARTER — KHÔNG GÁN NHẦM CHO PAPER

## Phân biệt 4 loại nguồn

1. **Định nghĩa toán học chuẩn**: như tích vô hướng, chuẩn L2, softmax, KL, MSE; không phải 'method tự phát minh' của dự án.
2. **Họ phương pháp đã được công bố**: KD soft targets, embedding matching, dual-encoder contrastive, similarity-preserving distillation, listwise distillation, CKA. Có dẫn bài đầu mối; **không tự nhận code là reproduction chính xác của paper**.
3. **Lựa chọn triển khai do chúng ta đặt ra**: λ=0.5; τ=0.1; teacher MPNet/student MiniLM; q và d cùng một encoder; chọn một positive doc/query; two-stage train/dev split bằng SHA256; mix supervised CE+KD; đo cosine; projection head linear; batch=8; sampling distinct docs; CPU batch1 timing. Đây là **phương án engineering pilot**, không được trích cho một paper như thể họ yêu cầu.
4. **Công cụ đo lường chuẩn / metric code do chúng ta tự viết**: Recall, nDCG, linear CKA, Spearman; không mới và không phải cơ chế distillation.

| In code | Math and meaning | Scientific origin / verified official link | What was our own choice? |
|---|---|---|---|
| `F.normalize(e,p=2,dim=-1)` | `z = e / ||e||_2`, representation has unit norm | Standard Euclidean geometry; SBERT https://aclanthology.org/D19-1410/ uses cosine sentence similarity | We normalize both q and doc vectors consistently |
| `sq @ sd.T` | `C[i,j] = z(q_i)^T z(d_j)` | Dual-encoder SBERT https://aclanthology.org/D19-1410/, DPR https://aclanthology.org/2020.emnlp-main.550/ | Symmetric student encoder in pilot; exact model pair is chosen by us |
| `F.cross_entropy(score,arange(B))` | `L_sup=−1/B Σ_i log [exp(C_ii/τ)/Σ_j exp(C_ij/τ)]` | Contrastive InfoNCE family CPC https://arxiv.org/abs/1807.03748 ; dense retriever DPR https://aclanthology.org/2020.emnlp-main.550/ ; SimCSE https://aclanthology.org/2021.emnlp-main.552/ has a related contrastive objective, **not exact q-doc loss** | Positive diagonal + all off-diagonal negatives may introduce false negatives, no special hard negative mining |
| `softmax(score)` | `p_j=exp(score_j/τ)/Σ exp(score_k/τ)` | Standard softmax; temperature KD discussion in Hinton et al. https://arxiv.org/abs/1503.02531 | τ=0.1 default not optimized or paper-mandated |
| `F.kl_div(log_softmax(C_S/τ),softmax(C_T/τ))` | `1/BΣ_i KL(P_T(i,:)||P_S(i,:))` | Hinton et al. 2015 soft-target KD https://arxiv.org/abs/1503.02531 ; retrieval listwise distillation precedent RocketQAv2 https://aclanthology.org/2021.emnlp-main.224/ | **Our fixed-teacher q×d row-wise KL**, not exact RocketQAv2 dynamic listwise KD. The toy loss does not multiply by τ²; if changing τ, scaling comparability needs study. |
| `Dense(384,768)` / `W z_S` | Project 384-D student output into 768-D space | Trainable projection/adapters in feature distillation are broadly established, e.g. FitNets https://arxiv.org/abs/1412.6550 ; output KD family https://aclanthology.org/2020.emnlp-main.365/ | This particular `Dense(bias=False)` projection was selected by us as a simple pilot. SFT+projection control is necessary. |
| `F.mse_loss(norm(WzS),norm(zT))` | `MSE=(1/(B D))Σ_{i,k}(student_{ik}-teacher_{ik})²` | Reimers & Gurevych EMNLP 2020 crosslingual teacher embedding regression https://aclanthology.org/2020.emnlp-main.365/ (the paper used parallel pairs; our SciFact q/doc setup is **not** their dataset/protocol) | We use query AND positive-doc supervision, normalized projected outputs, default element-wise mean. This loss's scale may be ~1/D; inspect lambda/grads before strong claims. |
| `sq@sq.T`, `sd@sd.T` | `R=Z Z^T ∈ ℝ^{B×B}` cosine Gram for normalized vectors | Similarity preserving feature KD: Tung & Mori ICCV 2019 https://openaccess.thecvf.com/content_ICCV_2019/html/Tung_Similarity-Preserving_Knowledge_Distillation_ICCV_2019_paper.html ; relational family: Park et al. CVPR 2019 https://openaccess.thecvf.com/content_CVPR_2019/html/Park_Relational_Knowledge_Distillation_CVPR_2019_paper.html | **OUR toy:** MSE of q-q AND d-d Gram matrices; NOT exact RKD distance/angle losses or exact SPKD implementation. |
| `L=Lsup+λLkd` | Multi-objective supervised + distill weighted sum | Broad distillation training design, Hinton et al. https://arxiv.org/abs/1503.02531 | Our λ=0.5 and no gradient balancing; no optimality claim. |
| `ndcg_at_k` | `DCG@k=Σ_{r=1}^k rel_r/log2(r+1)`; `nDCG=DCG/IDCG` | Järvelin & Kekäläinen 2002 https://doi.org/10.1145/582415.582418 ; BEIR benchmark https://arxiv.org/abs/2104.08663 | Simplified binary relevance, queries without positives excluded from evaluation loader; no official BEIR evaluator reproduction claim. |
| `recall_at_k` | `|Topk ∩ Relevant|/|Relevant|` | Standard IR recall, BEIR context https://arxiv.org/abs/2104.08663 | We use exactly positives from SciFact qrels (score>0). |
| `linear_CKA` | `||X_c^T Y_c||_F² / (||X_c^TX_c||_F ||Y_c^TY_c||_F)` | Kornblith et al., ICML 2019 https://proceedings.mlr.press/v97/kornblith19a.html | Centered, linear kernel-only diagnostic; no training loss. Compute numerically careful if small samples. |
| `pairwise_similarity_rank_spearman` | Spearman rank correlation on upper triangle of per-model similarity matrices | Standard correlation; CKA paper contextual use https://proceedings.mlr.press/v97/kornblith19a.html | Our diagnostic for q-query rank consistency, **not** established exact KD algorithm. |
| `SHA256(query_id) % 5` | Deterministic train-fit/custom-dev partition | Not from SciFact or BEIR paper | **OUR data split**, not official benchmark protocol. |
| `AdamW`, gradient clipping | `θ ← optimizer(θ, ∂L/∂θ)`; clip norm ≤1 | AdamW: Loshchilov & Hutter 2019 https://arxiv.org/abs/1711.05101 ; gradient clipping is a standard deep-learning technique | `lr=2e-5`, clip norm 1 are pilot hyperparameters; no matched-cost claim. |
| `torch.no_grad` and `requires_grad=False` | Frozen teacher: no gradients/backprop through T | Standard PyTorch training machinery; distinct from any named KD paper | Used for resource saving and teacher preservation. |

## What the code can and cannot claim

- The first frozen evaluation has **no distillation at all**.
- `sft` is **not** a distillation method by itself, even though it is in the experiment matrix.
- `score_kd` is a simplified frozen-teacher KL on teacher/student *within-batch scores*. It is **not** Hinton original logits class probability KD, and is **not** RocketQAv2 reproduction.
- `relation_kd` is Gram/cosine similarity matching. Cite Tung & Mori for similarity preservation, NOT say 'this is exact RKD' from Park et al.
- `output_mse` maps student outputs into teacher embedding space. Reimers multilingual KD used parallel translated pairs; we use English scientific query/doc pairs; that is a protocol difference and must be disclosed.
- The teacher pretrained checkpoints are public artifacts, and we are not training from scratch.
- Source links in these comments establish **related prior-art concepts**, not proof that custom code is bug-free or yields better scores.

## Nearest papers to audit in weeks 2–4

- EMO: https://aclanthology.org/2025.emnlp-main.385/
- TALAS: https://aclanthology.org/2026.acl-long.1509/
- LEAF: https://aclanthology.org/2026.acl-long.2008/
- ADAM: https://aclanthology.org/2024.findings-acl.692/
- MIPIC: https://aclanthology.org/2026.findings-acl.676/

These compete with novelty claims around geometry, layer alignment, student capacity, example selection and compact teacher-compatible embeddings. A method improvement should only be designed *after* evidence and this collision audit.
