# Kết quả đối chứng SFT – KD (chỉ số đo thật)

**Dữ liệu:** SciFact train → custom dev 169 queries; 5.183 documents; frozen reference không huấn luyện.
**Lưu ý:** SFT 20 steps và KD 20 steps là pilot kiểm quy trình; không phải kết quả paper.
**So sánh cùng steps/batch chưa bảo đảm tối ưu hyperparameters hay thống kê đa seed.**

## Bảng retrieval metrics

| Model | nDCG@10 | Recall@10 | Δ nDCG vs frozen student | Params | CPU p50 ms |
|---|---:|---:|---:|---:|---:|
| Teacher MPNet (pretrained) | 0.6700 | 0.8107 | +0.0166 | 109,486,464 | 35.69 |
| Student MiniLM (pretrained) | 0.6534 | 0.7959 | +0.0000 | 22,713,216 | 7.60 |
| BM25Okapi (rank-bm25, regex lowercased tokenizer) | 0.6709 | 0.8097 | +0.0175 | — | — |
| SFT | 0.6535 | 0.7840 | +0.0002 | 22,713,216 | 7.09 |
| SFT + projection | 0.6274 | 0.7929 | -0.0260 | 23,008,128 | 9.00 |
| score_kd | 0.6427 | 0.7929 | -0.0106 | 22,713,216 | 7.14 |
| relation_kd | 0.6539 | 0.7840 | +0.0005 | 22,713,216 | 8.08 |
| output_mse | 0.6274 | 0.7929 | -0.0260 | 23,008,128 | 7.78 |

## Phân tích paired per-query (sau train − pretrained student)

Nhóm được xác định TRƯỚC huấn luyện từ frozen teacher–student, không dùng nhãn nhóm để train.
Khoảng bootstrap chỉ là ước lượng trên tập custom dev; không thay thế test/đa seed.

| Checkpoint | Nhóm | Số query | Δ nDCG TB | 95% paired bootstrap CI | Tăng / giảm / giữ nguyên |
|---|---|---:|---:|---|---|
| SFT | all | 169 | +0.0002 | [-0.0217, +0.0210] | 22 / 23 / 124 |
| SFT | teacher_better | 36 | +0.0565 | [-0.0169, +0.1322] | 14 / 9 / 13 |
| SFT | student_better | 27 | -0.0898 | [-0.1496, -0.0361] | 5 / 11 / 11 |
| SFT | tie | 106 | +0.0040 | [-0.0115, +0.0199] | 3 / 3 / 100 |
| SFT + projection | all | 169 | -0.0260 | [-0.0520, +0.0003] | 20 / 30 / 119 |
| SFT + projection | teacher_better | 36 | +0.0118 | [-0.0606, +0.0837] | 12 / 9 / 15 |
| SFT + projection | student_better | 27 | -0.1321 | [-0.2059, -0.0598] | 4 / 14 / 9 |
| SFT + projection | tie | 106 | -0.0118 | [-0.0363, +0.0139] | 4 / 7 / 95 |
| score_kd | all | 169 | -0.0106 | [-0.0311, +0.0095] | 16 / 26 / 127 |
| score_kd | teacher_better | 36 | +0.0223 | [-0.0395, +0.0848] | 10 / 9 / 17 |
| score_kd | student_better | 27 | -0.0996 | [-0.1575, -0.0452] | 3 / 13 / 11 |
| score_kd | tie | 106 | +0.0009 | [-0.0170, +0.0194] | 3 / 4 / 99 |
| relation_kd | all | 169 | +0.0005 | [-0.0219, +0.0221] | 22 / 23 / 124 |
| relation_kd | teacher_better | 36 | +0.0573 | [-0.0165, +0.1329] | 14 / 9 / 13 |
| relation_kd | student_better | 27 | -0.0935 | [-0.1535, -0.0381] | 5 / 11 / 11 |
| relation_kd | tie | 106 | +0.0052 | [-0.0115, +0.0233] | 3 / 3 / 100 |
| output_mse | all | 169 | -0.0260 | [-0.0520, +0.0003] | 20 / 30 / 119 |
| output_mse | teacher_better | 36 | +0.0118 | [-0.0606, +0.0837] | 12 / 9 / 15 |
| output_mse | student_better | 27 | -0.1321 | [-0.2059, -0.0598] | 4 / 14 / 9 |
| output_mse | tie | 106 | -0.0118 | [-0.0363, +0.0139] | 4 / 7 / 95 |

## So sánh KD với SFT được ghép cặp

Quan trọng hơn KD-vs-frozen: bảng dưới dùng đúng checkpoint SFT làm đối chứng.

| KD | Control | Δ nDCG KD−SFT | 95% paired bootstrap CI | KD thắng / thua / hòa |
|---|---|---:|---|---|
| score_kd | SFT | -0.0108 | [-0.0236, +0.0009] | 11 / 18 / 140 |
| relation_kd | SFT | +0.0004 | [-0.0013, +0.0025] | 4 / 3 / 162 |
| output_mse | SFT + projection | +0.0000 | [+0.0000, +0.0000] | 0 / 0 / 169 |

## Cách kết luận (KHÔNG khẳng định trước khi có số)

- So SFT với frozen student: đó là lợi ích học từ nhãn, chưa chứng minh vai trò của teacher.
- So từng KD với SFT: đó mới là kiểm định lợi ích KD bổ sung; cùng seed và ngân sách huấn luyện.
- So output_mse với SFT+projection: cả hai sử dụng projection 768D; không dùng SFT 384D làm đối chứng duy nhất.
- Xem nhóm `student_better` trước KD: nếu sau train giảm, có dấu hiệu tổn thất cần khảo sát, KHÔNG thể quy ngay cho KD.
- Nên thêm SFT+projection, các seed khác, điều chỉnh lambda và teacher screening trước khi tuyên bố method mới.
- Model có output embedding 768D không còn là 384D embedding compact ở tầng output; phải báo cáo chi phí thật.
- Geometry Q–Q không tự suy ra cải thiện Q–D retrieval.

**Nguồn frozen:** `results/D03_frozen_full_dev.json`
**Nguồn per-query:** `results/D03_frozen_full_dev_error_cases.json`
**Nguồn eval:** `results\D07_sft20.json`, `results\W2_kd20.json`
