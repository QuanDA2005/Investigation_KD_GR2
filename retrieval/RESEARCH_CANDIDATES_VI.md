# GR2 — Các giả thuyết có thể bác bỏ, không phải research gap đã được xác nhận

Ngày 2026-11-15. Hai scripts CPU thực thi trong gói này:
- `audit_ranking_complementarity.py`: **đã chạy trên 169 custom-dev queries từ GR2**, kiểm tra RRF@10 cố định k=60, BM25 vs MPNet vs MiniLM. Đầu vào rankings chỉ top-10, do đó RRF hiện tại là một diagnostic *truncated-list fusion*, không phải full-corpus RRF.
- `spectral_retrieval_probe.py`: **chỉ smoke-tested bằng dữ liệu tổng hợp**. Chạy thử trên PC sau khi tạo `teacher_fit.npz`, để khảo sát principal components của teacher và kiểm chứng phổ năng lượng có tương quan với retrieval quality. Kết quả train-fit không đủ cho claims generalization.

## Hướng H1 — Single-student distillation từ complementary retrieval signals

**Động lực thật**: trong GR2, MPNet ~ MiniLM ~ BM25 theo mean nDCG, nhưng từng query có thế mạnh khác nhau; RRF top10 (không training) cải thiện đáng kể trong pilot diagnostic.

**Đã có prior work gần**: ADAM confidence KD, BinSKD selective teacher rows, RocketQAv2 listwise distillation, Lin&Lin Dense Lexical/semantic representations, HybridSparse (SIGIR26), SciRep (2026 scientific-text 2-stage ranking distillation), Fusion Tax (2026). Vì vậy 'BM25 + dense', 'RRF', 'multi teacher' hoặc 'teacher confidence gate' **không mới**.

**Giả thuyết hẹp để test**: đối với một student với compute fixed và không có BM25 at inference, training targets từ nhiều rankers có thể tốt hơn single teacher *nếu* examples với teacher disagreement được xử lý đúng. Nhưng fusion targets có thể khiến student học lỗi từ các nguồn mâu thuẫn.

Training pipeline: SciFact train-fit query → BM25, frozen MPNet, frozen MiniLM candidate pools → mask known positives → teacher rank/score outputs cached → RRF/soft targets → CE + lambda KL fused-target → train MiniLM → full-corpus retrieval student alone. Report teacher-side preprocessing costs separately.

Baseline ablations: matched SFT with same candidate pools and steps; MPNet KL; BM25 rank-only target; RRF target; weighted combination; confidence gating; and fused inference RRF oracle/reference (NOT same serving budget). For fairness, use independently learned target vs no model-based target. Important: BM25 has no stable softmax score comparability without calibrating candidate score scale.

Minimal objective example: `p_fused = softmax(rRF_scores / tau_teacher)` for fixed candidate set; `L=CE(q,pos,negatives) + lambda KL(p_fused || softmax(student_scores/tau_student))`. Contrast raw rank-only vs score-based teacher. Softmax temperature and teacher score scale chosen from train-fit, not dev labels.

Gate: if target RRF is not better than teacher on **separate training-held-out subset** OR KD does not beat matched SFT on ≥2 datasets, reject. Even if it works, nearest multi-teacher retrieval papers must be examined before claiming new method.

## Hướng H2 — Is low-energy geometry irrelevant to retrieval ranking?

**Động lực**: PGA-KD retains 85% energy in principal eigenspace. Paper itself notes removing spectral tail can harm OCR-heavy tasks. SUGAR already uses eRank and Grassmannian; domain PCA and task-aware spectral compression exist outside lab.

**Hypothesis**: among scientific retrieval queries, low-variance teacher directions sometimes carry signals useful for distinguishing difficult positives from hard negatives, so *energy-only filtering* may be suboptimal. But global low-energy spectrum might simply be noise.

Diagnostic before any KD: precompute MPNet doc+query embeddings on **train-fit only** (already produced by 16_mine_hard_negatives). Fit PCA on doc embedding corpus (no dev qrels), test energy cutoff 50/75/85/95/99%, fixed dims 32/64/128/256/384, top vs tail directions. Compare uncentered baseline and centered baseline separately to avoid a centering confound. Full-corpus retrieval nDCG@10 & Recall@10 on train-fit; record which queries degrade at each cutoff.

Only if diagnostic supports nontrivial tail information: try a *train-label-derived* discriminative component priority, e.g. measure margin loss contribution by subspace. Must compare to PGA-like vanilla spectral CKA, raw KD, PCA compression, random k-dimensional subspaces, and dimension-aware SUGAR/MRL baselines. No custom label info from dev/test used to pick directions.

Potential objective (NOT IMPLEMENTED in included scripts): `L=CE+lambda_1 L_KL+lambda_2 L_rankweighted_geometry`; weight each direction by its impact on training query-positive vs candidate-negative margins, not by eigenenergy alone. This needs careful gradient implementation, calibration, and prior-work check (e.g. task-aware spectral KD, FDD).

Gate: if removing low-energy tail does not measurably harm ranking, reject before training advanced method. If harmful but method is equivalent to prior known supervised PCA, reject novelty claim, still keep as useful negative/diagnostic finding.

## Hướng H3 — Joint quality–latency–index-memory under fixed budgets

**Động lực**: user target is Model Compression on software, not optimizing STS only. MIPIC, SUGAR, SMEC, 2D Matryoshka IR and LEAP already cover layer/dim adaptive schemes. Multi-budget training generic idea is NOT a gap.

Explore 6L/4L/3L MiniLM × output dimension 384/256/128/64 × FP32/FP16/int8 vector store. Measure full-corpus nDCG@10, Recall@10, CPU p50/p95 query-encoding latency (after warmup), model parameters (for layer drop), index bytes, and peak RAM. Distinguish: dimension reduction saves index/storage, layer reduction may save encoder inference FLOPs. Report if compression budget meets a retrieval-quality floor. Compare truncated baseline (non-MRL), PCA, independent finetuning for each budget, fixed MRL, and KD variants. Index-only probes and layer dropping **do not train**; KD training is separate follow-up.

Potential precise test: when optimizing at one budget vs multiple budgets, are high-hardness/low-frequency queries disproportionately harmed? Can distilling ranking-critical query/document margins improve the Pareto frontier compared to MRL/MIPIC-like controls? Novelty unknown; see 2D Matryoshka for IR, LEAP.

Gate: if no consistent Pareto improvement and no clear failure mechanism across ≥2 datasets, it is a systems measurement, not a strong KD novelty claim.

## Evidence standards

- All development of train-time policies must use train-fit or an additional train-side holdout. Dev only for model selection, a separately untouched official test/OOD dataset for final claims.
- Compare matched student initialization, data, candidate pools, number of optimizer updates, seeds, and training FLOPs where possible. 20-step pilot is smoke test, not full experiment.
- At least 3 seeds for survivors, paired-query bootstrap 95% CI on final metrics, sensitivity (tau/lambda/top-k/energy), and 2 independent evaluation corpora (e.g. SciFact + one different BEIR corpus).
- Model compression measure latency AND memory/index bytes and quality, plus cost of teacher preprocessing. Never compare methods only by nDCG or by number of steps if step compute differs.
- Never use *oracle* using dev labels for teacher routing, KD targets or deployed inference. Oracle performance is only an upper bound.

## Reproduction commands

Place the folder `GR2_GAP_EVIDENCE_2026_11_15` in the project root alongside the earlier addons.

CPU audit of previously saved rankings:

```powershell
python .\GR2_GAP_EVIDENCE_2026_11_15\audit_ranking_complementarity.py --results results --out results\gap_audit
```

Spectral diagnostic after GPU cache generation with previous script:

```powershell
python scripts\16_mine_hard_negatives.py --device cuda --batch 16 --top-k 30
python .\GR2_GAP_EVIDENCE_2026_11_15\spectral_retrieval_probe.py --cache results\next_round\teacher_fit.npz --data data --out results\gap_audit\spectral_train_fit.json
```

Existing Next Round baselines (run after miner):

```powershell
python scripts\17_train_evidence_kd.py --method sft_hard --steps 300 --batch 8 --seed 42 --out results\gap_audit\sft_hard_seed42
python scripts\17_train_evidence_kd.py --method kl_hard --steps 300 --batch 8 --seed 42 --out results\gap_audit\kl_hard_seed42
```

The experiments H1 'multi-source RRF KD' and H2 'rank-weighted geometric KD' require **additional training code and are NOT implemented by the two scripts included here**. Do not describe the archive as a full new KD training implementation.
