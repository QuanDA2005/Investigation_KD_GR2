# BÁO CÁO KHẢO SÁT / TIẾN ĐỘ GR2 — Knowledge Distillation cho Compact Text Embeddings
**Ngày tổng hợp:** 2026-10-25 · **Trạng thái:** Có kết quả đo · **Loại nghiên cứu:** Khảo sát phương pháp Knowledge Distillation.

## 1. Đặt vấn đề và mục tiêu
Text embedding models tạo các vector dùng để so sánh văn bản. Một student gọn nhẹ có khả năng giảm chi phí so với một teacher lớn nhưng chưa chắc giữ được chất lượng biểu diễn. Dự án nghiên cứu **cơ chế chuyển giao tri thức (KD)**; semantic retrieval là môi trường đo tác dụng của embeddings. Đối chứng SFT/BM25 không phải mục tiêu chuyển hướng khỏi KD.

## 2. Research questions đang khảo sát — chưa xác nhận gap
**RQ0:** Teacher có thực sự tốt hơn pretrained compact student trên SciFact retrieval không, và chi phí khác nhau thế nào?
**RQ1:** Các tín hiệu output embedding, ranking score và relation có cải thiện student so với cùng-backbone SFT hay không?
**RQ2:** Chất lượng retrieval có tương ứng với thay đổi cấu trúc representation hay không, nếu không cần kiểm tra nguyên nhân nào?

## 3. Thiết lập thực nghiệm
- Teacher ứng viên: `sentence-transformers/all-mpnet-base-v2`; Student ứng viên: `sentence-transformers/all-MiniLM-L6-v2`. Chỉ khẳng định model nào được chạy ở bảng kết quả bên dưới.
- Dataset: BEIR SciFact. Script tách `qrels/train.tsv` theo SHA256(query ID) thành `fit` 80% và `dev` 20%. Đây là **custom dev**, không phải official dev.
- Primary metrics: nDCG@10 (chất lượng vị trí tài liệu đúng), Recall@10 (tỷ lệ tài liệu liên quan trong top 10), CPU batch-1 p50/p95 nếu đo được.
- `Frozen`: chỉ forward, không huấn luyện. `SFT`: huấn luyện student từ nhãn; `KD`: student học thêm supervision của teacher; teacher frozen.
- **Không dùng official test để lựa chọn model/loss.**

## 4. Kết quả đo: nguồn là file JSON, không điền số giả
| Giai đoạn | Model / đối chứng | #Query | nDCG@10 | Recall@10 | #Params | CPU p50 (ms) | CPU p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| Frozen pretrained | `sentence-transformers/all-mpnet-base-v2` | 169 | 0.6700 | 0.8107 | 109486464 | 35.69 | 39.56 |
| Frozen pretrained | `sentence-transformers/all-MiniLM-L6-v2` | 169 | 0.6534 | 0.7959 | 22713216 | 7.60 | 10.13 |
| Đối chứng BM25 | `BM25Okapi (rank-bm25, regex lowercased tokenizer)` | 169 | 0.6709 | 0.8097 | CHƯA ĐO | CHƯA ĐO | CHƯA ĐO |
| Student sau huấn luyện | CHƯA CHẠY | — | — | — | — | — | — |

**Nguồn số liệu trên máy:** `results/D03_frozen_full_dev.json`, `results/D04_bm25_full_dev.json`

### Lưu ý trước khi diễn giải
- Các run có split/subset và số query phù hợp; nếu có per-query log đã kiểm đồng nhất query IDs. Điều này chưa thay thế kiểm tra điều kiện huấn luyện/seed/model revision.
- Query IDs của các kết quả đã cung cấp được xác minh trùng nhau từ per-query logs.
- Frozen difference không chứng minh KD có hiệu quả. Train loss giảm cũng không chứng minh retrieval quality tăng.

## 5. Quan sát lỗi và câu hỏi tiếp theo
| Checkpoint | Query ID | Nội dung query | nDCG@10 | Top-1 | Gold relevant IDs |
|---|---|---|---:|---|---|
| `sentence-transformers/all-mpnet-base-v2` | 1046 | Ribosomal protein (RP) expression is controlled in part by stress-activated regulators. | 0.0000 | 26596106 | 16712164,418246,4324278 |
| `sentence-transformers/all-mpnet-base-v2` | 1098 | Stacking is more stable when a purine is present in the +5 position (C1698). | 0.0000 | 25787749 | 13552682 |
| `sentence-transformers/all-mpnet-base-v2` | 11 | 4-PBA treatment raises endoplasmic reticulum stress in response to general endoplasmic reticulum stress markers. | 0.0000 | 25510546 | 32587939 |
| `sentence-transformers/all-mpnet-base-v2` | 1138 | TRAP+ osteoclasts regulate mature osteoblast maintenance. | 0.0000 | 39776978 | 6796297 |

**CHƯA CÓ so sánh query-level giữa SFT và KD.** Bổ sung sau khi huấn luyện, đánh giá trên cùng dev và chạy `04_diagnose.py`.

## 6. Những paper cần khảo sát tiếp và MỤC ĐÍCH cụ thể
| Paper | Nguồn | Câu hỏi phải trả lời khi đọc |
|---|---|---|
| Sentence-BERT (2019) | https://aclanthology.org/D19-1410/ | Hiểu kiến trúc bi-encoder, pooling, cosine và baseline pretrained. |
| BEIR (2021) | https://arxiv.org/abs/2104.08663 | Xác minh protocol retrieval, nDCG@10, khả năng khác domain; SciFact chỉ một benchmark. |
| DPR (2020) | https://aclanthology.org/2020.emnlp-main.550/ | Đối chiếu supervised query-positive contrastive learning và in-batch negatives. |
| Reimers & Gurevych (2020) | https://aclanthology.org/2020.emnlp-main.365/ | Xem output embedding KD và giả thiết về cùng không gian vector. |
| Relational KD (2019) | https://openaccess.thecvf.com/content_CVPR_2019/html/Park_Relational_Knowledge_Distillation_CVPR_2019_paper.html | Kiểm định khi nào pointwise signal kém và relation information hữu ích. |
| EMO (2025) | https://aclanthology.org/2025.emnlp-main.385/ | Kiểm prior art về token mismatch, CKA, Optimal Transport và feature alignment. |
| TALAS (2026) | https://aclanthology.org/2026.acl-long.1509/ | Kiểm prior art về capacity gap, chọn layer và huấn luyện hiệu quả. |
| LEAF (2026) | https://aclanthology.org/2026.acl-long.2008/ | Kiểm sự trùng lặp với compact retrieval KD và teacher-compatible asymmetric retrieval. |
| ADAM (2024) | https://aclanthology.org/2024.findings-acl.692/ | Kiểm vấn đề negative examples và teacher soft-score; tránh nhận sampling là ý tưởng mới. |

**Lý do tiếp tục literature review:** không phải để tìm một loss nghe mới, mà để xác minh kết quả mình quan sát đã được giải thích/khắc phục trong nghiên cứu nào, và chọn baseline mạnh cần đối chiếu. EMO/TALAS/LEAF đặc biệt quan trọng để tránh trùng những phương pháp embedding KD gần nhất.

## 7. Công việc tiếp theo (có điều kiện rõ)
1. **Nếu chưa có frozen results:** chạy teacher + student trên **full custom dev**, kiểm nDCG/Recall/latency và ví dụ lỗi.
2. **Nếu chưa có BM25:** bổ sung cùng query partition để biết retrieval setting có hợp lý và tạo đối chứng không KD.
3. **Nếu đã có frozen teacher/student:** kiểm teacher task advantage và loại lỗi chính, khảo sát model pair nếu teacher không tốt hơn.
4. **Nếu chưa có SFT:** train student SFT, đánh giá trên full dev bằng `01_frozen.py` (dùng `--no-cache` khi checkpoint cùng path có thể đã đổi).
5. **Khi baseline ổn:** chạy score-KD, output-MSE KD, relation-KD. Đối chiếu SFT cùng student và cùng data/steps, tăng seeds và đọc source code/paper trước khi claim method.
6. **Nếu KD không cải thiện:** kiểm teacher signal, projection/λ gradient scales, false negatives, student capacity và prior art. Không tự động bỏ lĩnh vực KD.

## 8. Giới hạn & đề nghị thầy phản biện
- Dataset SciFact nhỏ và thuộc một domain; chưa thể nói mọi embedding task có kết luận tương tự.
- Số liệu run ngắn (3–30 queries hoặc 20 steps) chỉ là smoke/pilot; chưa đủ để tuyên bố cải thiện có ý nghĩa.
- Teacher/student pretrained từ nguồn khác nhau, có thể khác architecture và data; teacher to hơn không đảm bảo retrieval tốt hơn.
- Các prototype KD chưa tái lập chính xác EMO/TALAS/LEAF, và chưa có research gap mới được xác nhận.
**Hai câu hỏi muốn hỏi thầy:** (1) SciFact retrieval có phù hợp làm setting đầu hay nên bổ sung STS/domain gần hơn với lab? (2) Với các failure cases thực đo, nên so prior-art method nào trước khi đề xuất can thiệp?

---
**Tự động tạo bởi `scripts/10_make_progress_report.py`. Những số không xuất hiện trong JSON đều ghi CHƯA ĐO. Không sử dụng báo cáo từ dữ liệu giả để trình bày kết quả khoa học.**
