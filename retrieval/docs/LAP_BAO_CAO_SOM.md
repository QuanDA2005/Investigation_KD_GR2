# LỘ TRÌNH CÓ BÁO CÁO TIẾN ĐỘ SỚM — TỪ 26/10/2026

**Mục tiêu:** tạo báo cáo tiến độ GR2 với kết quả kiểm chứng thật, ngay trước khi có phương pháp KD mới. **Vấn đề nghiên cứu:** knowledge transfer vào compact text embedding student; retrieval là tác vụ huấn luyện và đánh giá, không phải sản phẩm chatbot/search engine.

## Tóm tắt quyết định

- **Từ ngày 1–2 (24–25/10)** có thể viết phần motivation, vấn đề, dữ liệu, phương pháp và định hướng đọc paper. KHÔNG có số retrieval từ model thật.
- **Ngày 3 (26/10)** bắt đầu có **bảng đo chính thức ở mức baseline** từ frozen teacher và frozen student trên cùng full custom dev. Có thể tạo báo cáo có số liệu đầu tiên.
- **Ngày 4 (27/10)** có thêm đối chứng BM25 và ví dụ lỗi, bản báo cáo đầu tiên đủ sức trình bày trong buổi họp tiến độ. Chưa có KD effects.
- **Ngày 5–6** bổ sung lý giải representation geometry, teacher selection và related work; giữ số liệu gốc.
- **Ngày 7 (30/10)** có SFT checkpoint 20 bước. **Phải đánh giá checkpoint trên custom dev** trước khi ghi vào bảng quality; training loss không thay thế retrieval metric. Đây vẫn chỉ là pilot.
- **Tuần 2** mới có so sánh SFT–KD theo loại supervision, mục tiêu là tìm failure modes và kiểm tra paper gần nhất.

## Nguyên tắc hai máy

- **Laptop — HỌC:** toy walkthrough, đọc tài liệu, tính tay và so sánh log. Không bắt buộc tải MPNet hoặc encode 5.000 docs.
- **PC — HỌC:** chạy 1–3 queries, 1 training step và `--explain` để nhìn tensor/gradient; không dùng làm kết luận.
- **PC — KẾT QUẢ:** chạy **đầy đủ custom dev** (`--limit-queries 0`), lưu JSON, và chạy huấn luyện/evaluation trên cùng dataset. Tất cả file đưa vào report generator lấy từ kết quả PC.

Các lệnh chạy từ thư mục gốc chứa `requirements.txt` và `scripts`. Cần Python, dependencies (requirements) và PC có CUDA hoạt động. Trong PowerShell, nếu không kích hoạt venv, thay `python` bằng `.venv\Scripts\python.exe`.

## Ngày 1, 24/10 — Laptop học code

```
python scripts/00_test_math.py
python scripts/06_test_research_metrics.py
python scripts/07_toy_walkthrough.py --method score_kd --pause
```

**Kết quả:** `research_notes/D01_toy_pipeline.md` và hiểu toán; không trích số toy làm báo cáo đo thực nghiệm.

## Ngày 2, 25/10 — Laptop xem dữ liệu và model nhỏ thật

```
python scripts/08_trace_real_encoder.py --device cpu
python scripts/09_trace_dataset.py --download --samples 2
```

**Kết quả:** ví dụ corpus, query, qrels và shape vector. Chưa tạo retrieval benchmark cho thầy. Có thể dùng `10_make_progress_report.py` không truyền `--frozen` để tạo khung Word trước, nhưng mọi metric sẽ ghi CHƯA ĐO.

## Ngày 3, 26/10 — PC chạy frozen và tạo BÁO CÁO 1

**PC — HỌC: nhìn một vài mẫu để hiểu luồng mã hóa, xếp hạng**

```
python scripts/01_frozen.py --download --explain --split train --subset dev --limit-queries 3 --batch 8 --device cuda --out results/D03_frozen_demo3.json
```

**PC — KẾT QUẢ: toàn bộ custom dev, KHÔNG giới hạn 3 queries**

```
python scripts/01_frozen.py --split train --subset dev --limit-queries 0 --batch 8 --device cuda --out results/D03_frozen_full_dev.json
```

Script này tạo thêm `results/D03_frozen_full_dev_error_cases.json`. Kiểm teacher/student `nDCG@10`, `Recall@10`, số query và CPU p50/p95. Teacher không tốt hơn thì đặt câu hỏi về model pair, **không kết luận KD không hiệu quả**.

**PC — SINH BÁO CÁO:**

```
python scripts/10_make_progress_report.py --frozen results/D03_frozen_full_dev.json --data data --out results/D03_bao_cao_khao_sat.md --docx results/D03_bao_cao_khao_sat.docx
```

**Bạn đã có báo cáo với số liệu thật.** Nhưng loại bằng chứng là **frozen model baseline**, không phải KD. Report tạo Word + Markdown + CSV, ghi nguồn JSON và một số query-level failures. Đọc một lần rồi thêm ghi chú/interpretation của chính mình.

## Ngày 4, 27/10 — PC đo BM25 và tạo BÁO CÁO 2

**Laptop — HỌC:** đọc DPR/SimCSE, tự tính CE và nDCG một truy vấn.

**PC — HỌC:**

```
python scripts/03_bm25.py --explain --split train --subset dev --limit-queries 3 --out results/D04_bm25_demo3.json
```

**PC — KẾT QUẢ:**

```
python scripts/03_bm25.py --split train --subset dev --limit-queries 0 --out results/D04_bm25_full_dev.json
```

**PC — CẬP NHẬT BÁO CÁO:**

```
python scripts/10_make_progress_report.py --frozen results/D03_frozen_full_dev.json --bm25 results/D04_bm25_full_dev.json --data data --out results/D04_bao_cao_khao_sat.md --docx results/D04_bao_cao_khao_sat.docx
```

**Báo cáo có gì:** motivation; setting; teacher vs student pretrained vs BM25; retrieval metrics và chi phí; query errors; paper list để kiểm nguyên nhân/novelty; việc sẽ triển khai SFT và KD. BM25 không phải hướng chuyển lĩnh vực; là đối chứng chống giải thích quá mức.

## Ngày 5, 28/10 — Laptop học relational KD, PC geometry

Laptop:

```
python scripts/07_toy_walkthrough.py --method relation_kd --pause
```

PC (sau khi tải model):

```
python scripts/05_geometry_probe.py --device cuda --limit 30 --explain --out results/D05_geometry.json
```

**Bổ sung ghi chú:** Gram matrix trong teacher/student; cosine relation; CKA. Kết quả geometry không tự tạo giả thuyết KD mới, không có SFT/KD gain trong ngày này. Đọc RKD, similarity-preserving KD, EMO để biết phần quan hệ đã có từ đâu.

## Ngày 6, 29/10 — Khảo sát model pair và đọc LEAF/TALAS

Laptop: chạy `07_toy_walkthrough.py --method output_mse --pause`, học projection và loss scale.

PC (nếu còn thời gian, chỉ là khảo sát thêm):

```
python scripts/01_frozen.py --split train --subset dev --limit-queries 0 --device cuda --models sentence-transformers/all-MiniLM-L12-v2 --out results/D06_frozen_alternative.json
```

**Bổ sung báo cáo:** ưu/nhược teacher/student model pair, đại diện các failure queries, lý do sẽ thử output/score/relation KD. Đọc LEAF để tránh khẳng định compact retrieval KD là mới; đọc TALAS để đánh giá gap capacity đã nghiên cứu tới đâu.

## Ngày 7, 30/10 — PC SFT, đánh giá checkpoint, cập nhật BÁO CÁO 3

**PC — HỌC:** một bước có in tensor, loss, gradient, update:

```
python scripts/02_train.py --method sft --steps 1 --batch 2 --explain --explain-steps 1 --out results/D07_sft_one_step
```

**PC — KẾT QUẢ:**

```
python scripts/02_train.py --method sft --steps 20 --batch 4 --seed 42 --out results/D07_sft20
python scripts/02_train.py --method sft --projection-head --projection-dim 768 --steps 20 --batch 4 --seed 42 --out results/D07_sft20_projected
```

Hai folder này có `student/`, `run.json`, `train_log.json`. **Đo retrieval của checkpoint trên cùng DEV (nên có, bắt buộc nếu muốn so quality):**

```
python scripts/01_frozen.py --split train --subset dev --limit-queries 0 --device cuda --no-cache --models results/D07_sft20/student results/D07_sft20_projected/student --out results/D07_sft20_eval.json
```

**PC — CẬP NHẬT BÁO CÁO:**

```
python scripts/10_make_progress_report.py --frozen results/D03_frozen_full_dev.json --bm25 results/D04_bm25_full_dev.json --trained results/D07_sft20_eval.json --data data --out results/D07_bao_cao_tuan1.md --docx results/D07_bao_cao_tuan1.docx
```

**Kết quả tuần 1:** teacher/student pretrained, BM25, student SFT (có/không projection), metric full custom dev, khoảng cách quality và các cảnh báo. Vì SFT 20 steps, chỉ gọi đây là thí nghiệm kiểm pipeline.

## Tuần 2: Cần bổ sung gì để báo cáo được về KD thật?

Không cần thêm một 'method' phức tạp. `02_train.py` đã có `output_mse`, `score_kd`, `relation_kd`.

**PC — HỌC trước (mỗi method 1 bước):**

```
python scripts/02_train.py --method score_kd --steps 1 --batch 2 --explain --out results/W2_score_kd_demo
python scripts/02_train.py --method relation_kd --steps 1 --batch 2 --explain --out results/W2_relation_kd_demo
python scripts/02_train.py --method output_mse --steps 1 --batch 2 --explain --out results/W2_output_kd_demo
```

**PC — KẾT QUẢ pilot:** (giữ seed/batch/steps phù hợp với SFT cho so sánh kỹ thuật, chưa paper claim)

```
python scripts/02_train.py --method score_kd --steps 20 --batch 4 --seed 42 --out results/W2_score_kd20
python scripts/02_train.py --method relation_kd --steps 20 --batch 4 --seed 42 --out results/W2_relation_kd20
python scripts/02_train.py --method output_mse --steps 20 --batch 4 --seed 42 --out results/W2_output_kd20
```

**Đánh giá tất cả trên cùng full custom dev:**

```
python scripts/01_frozen.py --split train --subset dev --limit-queries 0 --device cuda --no-cache --models results/W2_score_kd20/student results/W2_relation_kd20/student results/W2_output_kd20/student --out results/W2_kd_eval.json
```

**So theo từng query và cập nhật báo cáo:**

```
python scripts/04_diagnose.py --base results/D07_sft20_eval_error_cases.json --trained results/W2_kd_eval_error_cases.json --out results/W2_query_diagnosis.json
python scripts/10_make_progress_report.py --frozen results/D03_frozen_full_dev.json --bm25 results/D04_bm25_full_dev.json --trained results/W2_kd_eval.json --diagnosis results/W2_query_diagnosis.json --data data --out results/W2_bao_cao_kd.md --docx results/W2_bao_cao_kd.docx
```

**Chú ý:** Khi tạo bảng tuần 2, báo cáo SFT và KD cùng một bảng (có thể chạy `01_frozen.py --models` cho cả các checkpoints SFT và KD, hoặc thêm bằng tay) để không đánh tráo baseline. `output_mse` có projection và phải so với `sft+projection`, không chỉ `sft` thông thường. `KD λ=0.5`, false negatives, teacher strength và loss scale còn cần khảo sát.

## Paper cần đọc và điều muốn tìm (đưa nguyên nội dung này vào báo cáo)

| Paper | Dùng để trả lời câu hỏi gì? | Khi nào? |
|---|---|---|
| Sentence-BERT (2019) | Tại sao dùng bi-encoder, pooling, cosine để tạo embeddings? | Ngày 1–3 |
| BEIR (2021) + MTEB (2023) | Retrieval metric đang đánh giá cái gì, có giới hạn khả năng khái quát thế nào? | Ngày 2–4 |
| DPR (2020) + SimCSE (2021) | Supervised training dùng positive/negative ra sao? Có false negatives? | Ngày 4 và 7 |
| Reimers et al. (2020) | Output embedding matching đã có prior art ra sao? | Ngày 6 + Tuần 2 |
| RKD (2019), Similarity-Preserving KD (2019) | Relation transfer khác tọa độ embedding matching như thế nào? | Ngày 5 + Tuần 2 |
| RocketQAv2 (2021), ADAM (2024) | Score/listwise distillation và sampling examples đã được giải quyết đến đâu? | Tuần 2 |
| EMO (2025) | Có trùng ý tưởng attention/hidden-state CKA/OT hoặc cross-tokenizer alignment không? | Ngày 6–Tuần 3 |
| TALAS (2026) | Capacity mismatch, layer selection và self-distillation đã được đề xuất thế nào? | Ngày 7–Tuần 3 |
| LEAF (2026) | Compact retrieval KD và teacher-compatible embedding space có prior art mạnh gì? | Ngày 6–Tuần 3 |

Nguồn tài liệu nằm trong Excel 26 paper ưu tiên, `docs/NGUON_GOC_CONG_THUC.md` và tự động kèm link vào báo cáo. **Reading tasks và báo cáo là để phân biệt: paper đã chứng minh / mình đo được / giả thuyết đang kiểm tra / vấn đề có thể mới.**

## Những code cần thêm, hiện đã được bổ sung

- **Mới**: `scripts/10_make_progress_report.py` → JSON thật thành **Markdown + Word + CSV**, bảng baseline/metric, query examples, giới hạn và kế hoạch literature; cảnh báo khi khác split/query counts, khi thiếu data.
- **Đã có**: `01_frozen.py` → đo retrieval và lưu per-query rankings.
- **Đã có**: `03_bm25.py` → lexical control.
- **Đã có**: `02_train.py` → SFT và KD student checkpoints, training metadata.
- **Đã có**: `05_geometry_probe.py` → CKA/relational diagnostics.
- **Đã có**: `04_diagnose.py` → paired failure-case comparison.

**Mức chưa đạt paper-ready:** nguồn cache checkpoint, kết quả đa seed, student false negatives, λ/gradient fairness, capacity sweep, model choice và benchmark đa nhiệm cần kiểm toán/thêm sau. Không nên sửa tất cả trước báo cáo tuần 1 vì sẽ cản kết quả baseline đầu tiên.
