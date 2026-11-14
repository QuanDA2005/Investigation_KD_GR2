# GR2 — Ý tưởng nghiên cứu, bằng chứng cần tìm, và các nhánh song song

## A. Thực tế đã có (không phải kết luận về KD)

- SciFact: 5.183 documents; 640 train-fit, 169 custom dev; official test chưa dùng để chọn method.
- Frozen MPNet 0.669979 nDCG@10; MiniLM 0.653354; BM25 0.670893 (cùng custom dev).
- 20-step SFT 0.653534; score KD 0.642735; relational KD 0.653890; output MSE matched SFT projection 0.627376 mỗi bên.
- Một batch gradient audit sau training: cosine SFT vs score KD −0.981956, vs relational KD −0.614998, vs output MSE +0.06809. **Không được suy ra causal effect** từ một batch.

## B. Thứ tự research questions

### H0 — Is the problem actually present?

**RQ:** Khi hard negatives được khai thác từ full corpus, MPNet có đáng tin hơn MiniLM trong ranking những hard candidates không? teacher-positive margin có phân biệt được nơi KD có thể giúp với nơi KD gây hại không?

**Đo:** `16_mine_hard_negatives.py`: teacher/student positive top1 trong cùng candidate set, teacher-only-right vs student-only-right, distribution margins, failure samples. Teacher scoring ở đây KHÔNG phải full-corpus held-out evaluation.

**Bác bỏ:** teacher hầu như không có advantage / margin không liên quan đến recovery; đừng cố tạo method KD mới trên cặp teacher này. Có thể thử BGE teacher stronger hoặc teacher reranker, nhưng phải đo teacher quality trước.

### H1 — Query-specific teacher reliability (near prior work; hypothesis only)

**Mechanism:** KD KL weights theo teacher-positive rank margin trên fit queries; hard-negative SFT không đổi. So E1 vs E2; test margin gate_scale 1, 2, 4 nếu pilot có signal; không tune vô hạn trên dev.

**Nearest prior:** ADAM (2024 Findings ACL) dùng teacher confidence và self-paced distillation cho dense retrieval. Dù objective/candidate construction khác, ý tưởng selection không mới.

**Ablation:** E0 SFT, E1 full KL, E2 reliability-gated KL; random selection với cùng coverage (chưa implement), threshold confounded control, strong teacher; teacher errors query slices.

**Success evidence:** improvement E2−E1 và E2−E0 giữ trên nhiều train seeds, nhiều retrieval corpora, hard-negative settings; nhất quán với reliability analysis.

### H2 — Gradient compatibility (near prior work; hypothesis only)

**Mechanism:** one-sided projection của weighted KD gradient khi dot(g_sup,g_kd)<0, bảo toàn first-order supervised descent direction. So E1 vs E3; E2 vs E4.

**Nearest prior:** PCGrad (NeurIPS 2020), CAGrad (2021), Recon (2023), gradient-aware KD variants. Không thể gọi bản chiếu gradient này là novelty.

**Ablation:** logged gradient cosine across *many* batches / checkpoints, full vs projected training, KD weight sweeps, update count/compute matched; test whether conflict reduction predicts better retrieval rather than assuming.

**Success evidence:** gradient interference frequency/effect decreases and paired held-out retrieval improves beyond E0. Conflict negative but no gain? reject.

### H3 — Retrieval under storage budgets (separate compression target)

**Mechanism:** `18_index_budget_probe.py` measures full fp32, fp16, int8 scalar storage, naive prefix, PCA. No training in this first stage; no claimed ANN speedups.

**Nearest prior:** MRL (2022), LEAF (2025), MIPIC and SUGAR (2026), 2D Matryoshka training for IR (2024). Do NOT propose vanilla nested embedding KD as novel.

**Evidence to seek:** on multiple corpora, quality degradation at target index bytes under fixed encoder memory/latency, per-query margin flips under quantization, and whether a retrieval-specific mechanism can recover ranking. At 5k SciFact docs, index savings are small in absolute bytes; require larger corpus if system claim.

### H4 — Layer budget + ranking stability (future branch, not yet coded)

**Problem to test:** Under actual CPU latency/memory constraints, does dropping or pruning upper/lower encoder layers yield unacceptable rank flips on hard negatives? Which layer changes are most consequential under fixed retrieval budget? Does KD with score margin constraints recover ranking without increasing inference cost?

**Prior work to read first:** 2D Matryoshka, structured pruning, early-exit retrieval, TALAS, SUGAR. Given teacher feedback, NOT 'just a new MSE'.

**Gate:** need baseline layer-dropping, pruned model size and measured latency, not only proxy FLOPs; independently evaluate ranking. Novelty still unknown.

## C. What could be a valid thesis eventually?

Not 'PCGrad + selective KD'. A credible research question would specify measurable failure (teacher errors vs hard-negative ranking instability / budgeted retrieval), demonstrate it persists across data and stronger baselines, identify which *known* method fails and why, and only then propose a mechanism that answers the documented gap. Code in this patch is **experimental control infrastructure**.

## D. Methodology sanity / no-leakage controls

- Keep fit-only query labels in training and miner. Custom dev only for eval; do not use official test until final stage.
- Teacher selection for further experiments must be measured on fit or a separate validation split; avoid tuning every detail to 169 dev queries.
- For each seed, same frozen-student mined pool, batch order, steps, backbone, optimizer, LR and temperatures across E0–E4.
- Log `training_seconds_excluding_mining`, teacher caching time, params, embedding dim, CPU and GPU memory. Adding preprocessing cost is required for end-to-end efficiency claims.
- Check false-negative leakage: currently masks only **known** positives in each candidate set; unknown relevance may still exist.
- Compare against E0 (hard-negative SFT), not only historical SFT on easier in-batch negatives; use three training seeds, held-out external datasets and paired bootstrap over query IDs.
- A more complex training objective is **not automatically** a better research result.

## E. Literature sources to read or contrast

- EMO: https://aclanthology.org/2025.emnlp-main.385/
- TALAS: https://aclanthology.org/2026.acl-long.1509/
- SUGAR: https://aclanthology.org/2026.emnlp-main.228/
- ADAM: https://aclanthology.org/2024.findings-acl.692/
- PCGrad: https://papers.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html
- LEAF: https://arxiv.org/abs/2509.12539
- MRL: https://proceedings.nips.cc/paper_files/paper/2022/hash/c32319f4868da7613d78af9993100e42-Abstract-Conference.html
- 2D Matryoshka Training for IR: https://arxiv.org/abs/2411.17299
