# Báo cáo tiến độ GR2 — Khảo sát KD và Model Compression (mẫu)

> **Trạng thái:** Mẫu để bổ sung artifact thật. Không phải một báo cáo 3 tuần đã hoàn thành.

## 1. Tên hướng tạm thời

**Diagnosing and Improving Knowledge Transfer Under Retrieval and Compression Constraints**

Tên là working title, chưa chốt research topic.

## 2. Motivation / Bối cảnh

Dense embedding encoders phục vụ semantic retrieval và RAG nhưng inference, model RAM và vector-index storage tạo chi phí. KD có thể giảm kích thước encoder, song chỉ có teacher lớn không đảm bảo student nhận được retrieval knowledge hữu ích. GR2 đã thử SFT, score KD, relational KD và output MSE KD trên SciFact, nhưng kết quả pilot chưa thuyết phục.

## 3. Research questions (giả thuyết, không phải facts)

- RQ1: Với retrieval domain hẹp, teacher có thực sự mạnh hơn student trên hard candidate sets?
- RQ2: Negative mining quyết định kết quả nhiều hơn KD objective không?
- RQ3: Gating theo teacher reliability và xử lý gradient conflict có cải thiện matched retrieval quality không?
- RQ4: Sau KD, giảm dimensions và encoder depth ảnh hưởng ranking ra sao dưới resource budget cụ thể?

## 4. Related work map

| Paper | Vấn đề | Teacher signal | Ý tưởng | Chỗ cần kiểm tiếp |
|---|---|---|---|---|
| TALAS (ACL 2026) | Capacity gap & training overhead | Cached sentence embeddings | Top-layer anchoring, LASD, SimCSE, ASAM | Chưa chứng minh tốt trên SciFact retrieval |
| EMO (EMNLP 2025) | Cross-tokenizer alignment | Attention/hidden states | MinED, CKA, OTIS | Higher train cost, excluded unmatched tokens trong IRA |
| ADAM (ACL Findings 2024) | Dark examples & teacher confidence for retrieval | Cross-encoder scores | Adaptive dark examples/self-paced KD | Selection prior work rất gần |
| PCGrad (NeurIPS 2020) | Conflicting gradients | Multiple tasks gradients | Gradient projection | Gradient control không mới |
| MRL (NeurIPS 2022) | Multi-width embeddings | Nested prefix objectives | Adaptive embedding length | Prior cho dimension compression |
| MIPIC/SUGAR/SMEC (2025–26) | Multi-scale geometry/index compression | Various geometry/spectral relations | Matryoshka variants | Cần đọc đầy đủ trước khi claim gap |

## 5. Experimental protocol

- SciFact 5.183 documents, SHA256-derived 640 fit queries / 169 custom-dev queries.
- Teacher = MPNet; student = MiniLM. Không mặc định teacher tốt hơn trong từng query.
- Metrics nDCG@10, Recall@10; controls SFT, KD, BM25; matched seed/steps/batch/pools/hyperparams.
- Hard negatives từ train-fit qrels, known positives masked. Còn nguy cơ unknown false negatives.
- Paired bootstrap theo query + variability across training seeds; official test chỉ để cuối.

## 6. Verified historical baselines (custom dev 169 queries)

| Method | nDCG@10 | Recall@10 |
|---|---:|---:|
| MPNet frozen | 0.669979 | 0.810651 |
| MiniLM frozen | 0.653354 | 0.795858 |
| BM25 | 0.670893 | 0.809665 |
| SFT 20 steps | 0.653534 | 0.784024 |
| Score KD 20 steps | 0.642735 | 0.792899 |
| Relational KD 20 steps | 0.653890 | 0.784024 |
| Output MSE 20 steps | 0.627376 | 0.792899 |
| Matched SFT+projection 20 steps | 0.627376 | 0.792899 |

**Lưu ý:** 20 steps + seed42 = pilot. Output MSE chỉ đối chiếu với matched projection SFT, không so trực tiếp SFT 384D.

## 7. New experiment results — THÊM SAU KHI CHẠY

### A. Teacher reliability and error slices

**Chưa chạy** hoặc chèn output thật từ `results/extended/audit_frozen_teacher_student.md`.

### B. Hard negative audit (random/BM25/dense/hybrid)

**Chưa chạy.** Giữ cùng optimizer steps/seed/batch để so công bằng.

### C. KD alternatives and gradient controls

**Chưa chạy.** Chèn `comparison_100steps_seed42.md`, cùng per-query confidence intervals.

### D. Pairwise teacher preferences

**Chưa chạy.** Chèn matched pairwise results, so full KL and SFT.

### E. Compression budget

**Chưa chạy.** Phân biệt *index bytes*, *encoder parameters*, *latency*; không kết luận edge-ready bằng ước tính.

## 8. Failure analysis & interpretation

Ghi các mẫu query where teacher>student, student>teacher, KD>SFT, KD<SFT. Mỗi kết luận phải kèm số query, seed variability và giải thích alternative hypotheses. Không suy luận nhân quả từ một gradient cosine.

## 9. Threats to validity

Single SciFact custom dev; incomplete qrels; teacher weak advantage; CPU/GPU hardware variations; hyperparameter searches; possible leakage; non-comparable pilot checkpoints; no official-test or external reproducibility yet.

## 10. Định hướng tiếp theo và câu hỏi xin thầy

- Liệu problem thực tế đáng đào sâu là **teacher knowledge reliability**, **ranking instability under compression** hay **encoder depth / memory budget**?
- Có baseline/paper chính thức nào thầy muốn em reproduce trước khi thử method mới?
- Mục tiêu chất lượng–latency–memory nào là hợp lý để đánh giá compression ngoài benchmark?

**Kết luận tạm:** Chưa xác định novelty. Bước tiếp theo là củng cố evidence và loại giả thuyết yếu trước khi thiết kế phương pháp mới.
