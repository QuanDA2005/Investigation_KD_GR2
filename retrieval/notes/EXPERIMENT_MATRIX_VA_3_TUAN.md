# GR2 — Ma trận 18 thí nghiệm/analyses và lịch 3 tuần

**Ý tưởng không phải càng nhiều càng tốt.** Có nhiều phép thử, nhưng chỉ nâng cấp những hypothesis có bằng chứng. Trạng thái `CODE` nghĩa là đã cung cấp code, **không** có nghĩa GPU run đã hoàn thành.

| ID | Test | Control cần thiết | Sản phẩm kiểm chứng | Ưu tiên | Hiện trạng |
|---|---|---|---|---|---|
| D01 | Frozen MPNet vs MiniLM | cùng 169 custom-dev queries | nDCG, Recall, CPU query timing | P0 | Đã có kết quả gốc |
| D02 | BM25 vs MPNet | cùng corpus, dev | lexical retrieval headroom | P0 | Đã có kết quả gốc |
| D03 | Per-query teacher vs student | cùng qrels, top10 rankings | teacher-win/student-win/tie, paired CI | P0 | CODE (20) |
| D04 | Query-length and gold-count audit | cùng custom dev | subgroup table, error examples | P0 | CODE (20,25) |
| D05 | Negative pool label contamination | fit-only qrels | unknown/known-positive warnings, duplicate count | P0 | CODE (21) |
| D06 | Dense hard-negative teacher margin | same frozen pool | teacher-positive top1 fraction | P0 | CODE ở addon trước |
| D07 | Random vs BM25 vs dense negatives | same SFT backbone/steps/seed | SFT nDCG vs sampling | P1 | CODE (23 + 17), chưa chạy |
| D08 | BM25 + dense hybrid negatives | same SFT backbone/steps/seed | SFT nDCG vs negative mixing | P1 | CODE (23 + 17), chưa chạy |
| D09 | Full listwise teacher KL | matched SFT hard | ΔnDCG, errors | P0 | CODE ở addon trước |
| D10 | Reliability-gated KL | full KL, same candidates | ΔnDCG teacher-good vs teacher-bad | P1 | CODE ở addon trước |
| D11 | Gradient-projected KL | full KL/SFT | cosine, norm, update effect, ΔnDCG | P1 | CODE ở addon trước |
| D12 | Selective + projection | E10/E11 and SFT | ablation for interaction | P2 | CODE ở addon trước |
| D13 | Soft pairwise teacher preference | full KL + matched SFT | ΔnDCG and gradient probe | P1 | CODE (24) |
| D14 | Selective pairwise preference | nonselective pairwise + SFT | gating ablation | P2 | CODE (24) |
| D15 | 100 vs 300 optimizer steps | same method/seed/batch | learning curves and retrieval delta | P1 | scripts support, chưa chạy |
| D16 | 3 training seeds | same hyperparams/data | mean±sample-SD, paired query bootstrap | P1 | CODE (26), chưa chạy |
| D17 | FP16/INT8/PCA/prefix index | same frozen encoder | bytes vs nDCG frontier | P1 | CODE (18), chưa chạy |
| D18 | Naive layer dropping 6→5/4/3 | same frozen model & dev | params, wall time, nDCG | P1 | CODE (28), chưa chạy |

## Những thí nghiệm KHÔNG nên bắt đầu ngay

- Full TALAS/EMO reproduction trên teacher hàng tỷ parameters: không thực tế trên RTX 3060 12 GB nếu chưa khảo sát memory/teacher signals; có thể cần author code/teacher offline caching hoặc tài nguyên khác.
- Hàng chục combinations của KD weights / temperatures dựa trên 169 dev queries: nguy cơ overfitting protocol cao.
- Một hướng mới đặt tên theo 2–3 components đã có: không phải novelty nếu chưa chứng minh failure mode khác prior works.
- Claim model edge-ready khi chưa đo CPU latency / power / RAM trên thiết bị triển khai cụ thể.

## Lịch tuần 1 — Có bảng và evidence nhanh

**Ngày 1** (laptop CPU): chạy 20 audit, tái tạo frozen rankings / BM25, ghi khoảng cách teacher–student, phân tích 10 query examples. Đọc TALAS/EMO theo Input→Signal→Loss→Update→Evaluation.

**Ngày 2** (PC GPU hoặc CPU với models đã cache): 16 negative miner + 21 auditor. Kiểm độ tin cậy teacher trên candidates được chọn. Dừng trước khi train nếu metadata/split sai.

**Ngày 3** (PC GPU, lưu để báo cáo): smoke 3 steps → E0 SFT hard + E1 full KL 100 steps. Kiểm logs, save checkpoints, evaluate 169 dev.

**Ngày 4** (PC GPU): E2 selective KL, E3 conflict KL, E4 combine. Compare matched E0, histogram gradient cosine theo step.

**Ngày 5** (PC GPU): D13 soft pairwise; D14 optional nếu có improvement. Viết bảng so sánh 7 configs. Đọc ADAM và listwise retrieval KD prior work.

**Ngày 6–7** (laptop CPU): query slices, method failure examples, notes: hypothesis nào bị bác bỏ? Làm weekly report, không tuyên bố novel method.

## Lịch tuần 2 — Kiểm tra tính ổn định / negative policy

**Ngày 8–9**: random/BM25/hybrid pool; chạy SFT hard with 100 steps trên mỗi pool và 1 KL representative, cùng seed 42 và matched steps; so việc chọn negatives có tạo gain lớn hơn KD không.

**Ngày 10–12**: chọn tối đa **hai methods** theo pre-set criteria; train 300 steps seeds 42,43,44 (matched controls). Hạn chế tuning trên cùng dev; kiểm bootstrap CI + seed variability.

**Ngày 13–14**: làm summary failure modes, so teacher-better vs student-better groups, read nearest prior for any observed trend, draft 2-page advisor update.

## Lịch tuần 3 — Model Compression và quyết định hướng nghiên cứu

**Ngày 15–16**: FP16/INT8/PCA/prefix; tạo bảng dimension vs nDCG vs storage. Mọi index bytes chỉ ước tính raw payload, không có ANN overhead.

**Ngày 17–18**: Layer-drop probe MiniLM keep 6/5/4/3, đối chiếu params, quality, encoding time; điểm giảm nhanh ở một độ sâu nào đó là hypothesis về ranking sensitivity chứ chưa chứng minh layer quan trọng theo cơ chế nhân quả.

**Ngày 19**: thêm một external dataset phù hợp (chỉ khi có đủ time, read BEIR split protocols). Nếu không có, ghi rõ external generalization *chưa làm*, không chế số.

**Ngày 20–21**: write report: motivation, literature matrix, protocols, baseline, evidence, hypotheses, ablation, threats, next decisions. Chọn 1–2 directions để xin ý kiến thầy, không chốt topic chỉ theo một dataset.

## Research gates (cần trả lời trước khi đề xuất loss mới)

1. **Is the teacher demonstrably helpful?** Teacher positive rate, per-query win/loss, candidate disagreement.
2. **Does the data sampling matter more?** Compare SFT across negative pools before new KD method.
3. **Does an advanced objective beat matched controls?** Same student, data, steps, batch, LR and candidate sets.
4. **Is benefit stable?** Multiple seeds, error slices, paired query intervals, ideally external dataset.
5. **Is it resource-efficient?** Encoder inference, parameters, index payload, actual latency and preprocessing time.
6. **Nearest prior work?** TALAS, EMO, ADAM, PCGrad, MRL, MIPIC, SUGAR, SMEC; no claiming these methods as our own.

**Advisor-facing output:** Table 1 (baselines), Table 2 (teacher reliability), Table 3 (E0–E4), Table 4 (pairwise vs KL), Table 5 (negative policy), Table 6 (compression budget), Figure A (per-query delta), Figure B (learning curves), Figure C (quality vs bytes), Section 'what failed and why unresolved'. Những bảng chưa có số ghi "chưa chạy".
