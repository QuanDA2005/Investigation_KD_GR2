# GR2 đã làm gì trước vòng Work

## Nguồn và phạm vi kiểm toán

| Nguồn | Nội dung đã kiểm tra | Dùng để xác minh |
|---|---|---|
| `archives/GR2_FULL_REVIEW.zip` | 198 tệp dữ liệu, code và báo cáo, kèm thư mục ZIP. Đã kiểm toàn bộ CRC, đọc source và artifacts trực tiếp trong ZIP. | `data/scifact/`, `scripts/common.py`, `scripts/00–15`, `D03–D08`, `W2_kd20`, bảng paired, protocol. |
| `archives/GR2_PROJECT_FOR_REVIEW.zip` | 190 tệp, 12 tệp `safetensors`, kiểm toàn bộ CRC. Đã đọc cấu hình, lịch chạy và checkpoint D07 dùng ở phép đo CPU bên dưới. | `results/*/run.json`, `train_log.json` và cấu hình student. Có 9 encoder checkpoints fine-tuned (3 projection tensors đi kèm). |
| `archives/GR2_TAT_CA_FILE_DANG_TRUY_CAP_2026-11-14.zip` | 265 tệp, kiểm toàn bộ CRC. Bản lồng của `GR2_FULL_REVIEW.zip` trùng SHA-256 với bản riêng. Các thư mục còn có tổng hợp Markdown, báo cáo và bản lưu chat. | Đối chiếu mốc, nhu cầu giải thích và nhánh thực nghiệm. Số liệu trong tổng hợp được đối chiếu với JSON hoặc CSV gốc. |
| `archives/GR2_NEXT_ROUND_2026_11_15.zip` | Patch 9 tệp, source 16–19, helpers, tests và README. Kiểm CRC. | Hard-negative KL, teacher reliability, gradient projection, PCA/prefix/int8 probe, test quy trình. |
| `archives/GR2_RESEARCH_EXPANSION_2026_11_15.zip` | 24 tệp, source 20–29 (không có 22), helpers, tests, ví dụ diagnostic. Bản `(1)` có SHA-256 giống hệt. Kiểm CRC cả hai. | Pairwise BCE, alternative negative pools, depth-drop probe, báo cáo và tổng hợp seed. |
| `./` | `scifact_compression.py`, `GR2_RESEARCH_GAPS.md`, `audit_scifact_rankings.py`, `audit_scifact_rankings.json`. | Đã có đề xuất 64D, PCA, flip weighting và smoke tổng hợp. Work tiếp nối pilot này với đối chứng bổ sung và split sạch hơn. |

`read_thread` trả 5 lượt từ `KD_n_ModelCompression`, hết trang cũ hơn, có placeholder file đính kèm và cắt một trả lời dài về loss ở giới hạn 20.000 ký tự. Đối chiếu phần loss với source trong ZIP. Sáu bản PDF tìm được trên ổ D gồm `TALAS.pdf`, `EMO.pdf`, `PGA-KD.pdf`, `11657_HieRD_Hierarchical_Relat.pdf`, `SUGAR.pdf` và `MIPIC.pdf`. Tên và hash kho chính nằm bên dưới để phân biệt chính xác các bản. Bản tổng hợp chat trong ZIP gồm 15 tệp Markdown, ghi rõ các mục archive gốc còn thiếu trong `FILE_CHUA_LAY_DUOC.md`.

| ZIP | SHA-256 |
|---|---|
| `GR2_FULL_REVIEW.zip` | `d0820fc4d6b8e0746380ad039215e8a88e47e149a58b9fcd1315f1e56e35c142` |
| `GR2_PROJECT_FOR_REVIEW.zip` | `ce902e5068437ac9ddb4660eebbfdb2e0c543a158a4fbf50595eeedb0ecb64b2` |
| `GR2_TAT_CA_FILE_DANG_TRUY_CAP_2026-11-14.zip` | `80f3c799502eba898379828552c1ff5100401864eefbde973035018e932c8b47` |
| `GR2_NEXT_ROUND_2026_11_15.zip` | `79e79b748cafd94f9b34fe764541b0875ee35756f3cd3ba9731baf688ac5faae` |
| `GR2_RESEARCH_EXPANSION_2026_11_15.zip` | `feb7a0781d957b4dfb64600ebc482ce16b7698b355f08b01ea66323f14d785d6` |

## Bài toán, dữ liệu và split cũ

Một **query** là claim tiếng Anh. Input tài liệu là title ghép với abstract. Mỗi query có một hoặc nhiều tài liệu positive được ghi trong `qrels`. Encoder biến query và tài liệu thành vector. Lấy dot product của hai vector đã chuẩn hóa L2 để tính cosine score, sắp xếp 5.183 tài liệu theo score và lấy 10 tài liệu đầu. Mục tiêu ở đây là document retrieval. Nhãn của BEIR không chỉ định câu evidence, stance hay lý do một tài liệu chưa được đánh giá. [SciFact gốc](https://aclanthology.org/2020.emnlp-main.609/) · [BEIR](https://arxiv.org/abs/2104.08663)

`scripts/common.py` dòng 38–58 đọc `data/scifact/corpus.jsonl`, `queries.jsonl` và `qrels/{train,test}.tsv`. `queries.jsonl` có 1.109 query. Bảng nhãn train có 919 hàng positive cho 809 query. Cách chia lịch sử lấy tám ký tự đầu của SHA-256 query ID đổi sang số, dev nếu `% 5 == 0`, fit nếu còn lại. Kết quả có 640 fit, 169 custom dev và 300 official test, 0 query ID chung. Khi casefold và chuẩn hóa khoảng trắng, có hai cặp trùng **fit–dev** (`89/90`, `86/85`) và hai cặp **dev–test** (`1291/1292`, `871/870`). Không thấy fit–test trùng nguyên văn theo phép kiểm này. Các phép đọc tên query test chỉ dùng để audit split, không tính điểm test. Cần bỏ bốn query dev trùng và giữ chuỗi thử nghiệm mới trên custom dev sạch. Đây là phép so khớp nguyên văn, chưa định lượng paraphrase hoặc dữ liệu pretrained từng thấy.

Trong 640 fit queries, 67 có ít nhất hai tài liệu positive. `02_train.py` dòng 39–41 chọn một theo ID nhỏ nhất dạng chuỗi để train. Có 10 query có một positive còn lại cũng là positive được chọn của query khác, vì vậy có thể bị đặt làm negative nếu cùng batch. Số 10 là khả năng theo giao qrels, không phải số batch có lỗi trong log. Patch sau đã mask các positive đã biết. Các tài liệu chưa được gán nhãn vẫn có thể liên quan.

## Loss chính xác của pilot lịch sử

```mermaid
flowchart LR
  A["Fit: B query và B positive docs"] --> B["MiniLM trainable: tokenize → encode → pool → normalize"]
  A --> C["MPNet frozen: tokenize → encode → pool → normalize"]
  B --> D["Student score [B,B]"]
  C --> E["Teacher targets cho KD"]
  D --> F["Cross-entropy đường chéo"]
  D --> G["CE + λ KD"]
  E --> G
  F --> G
  G --> H["Backward → clip 1.0 → AdamW cập nhật MiniLM"]
  H --> I["Dev: encode cả corpus, exact top 10, nDCG/Recall"]
```

Student `all-MiniLM-L6-v2` xuất `Q_s,D_s ∈ R^{B×384}` và teacher `all-mpnet-base-v2` xuất `Q_t,D_t ∈ R^{B×768}`. Với batch 4, `Z_s=Q_s D_sᵀ/τ` là bảng 4×4. Hàng 0, cột 0 là query đầu ghép positive của chính nó. Ví dụ hàng `[4, 1, 0, −1]` cho positive cột 0 xác suất khoảng 0,93 sau softmax. `L_CE = mean_i[−log softmax(Z_s[i])[i]]` tăng score đường chéo so với các cột còn lại. Mỗi batch lấy các query và tài liệu positive không lặp ID trong batch.

| Arm | KD target và công thức | Gradient |
|---|---|---|
| `sft` | `L=L_CE` | Vào encoder MiniLM qua cả hai nhánh query/document. |
| `sft --projection-head` | `L=L_CE` sau linear projection 384→768 và normalize. | Vào projection và encoder. Đây là đối chứng matched cho `output_mse`. |
| `output_mse` | `L_CE + λ/2 · (mean((Q_s−Q_t)²) + mean((D_s−D_t)²))` sau cùng projection 384→768. Mean lấy trên batch và dimensions. | Encoder và projection học các tọa độ teacher. Teacher được freeze và gọi trong `torch.no_grad()`. |
| `score_kd` | `L_CE + λ · mean_i KL(softmax(Z_t[i]) ∥ softmax(Z_s[i]))`, tức bắt chước phân bố score trên chính các tài liệu của batch. `Z_t=Q_t D_tᵀ/τ`. Code cũ dùng chung `τ=0,1`, không nhân `τ²`. | Từng student logit nhận update tỷ lệ với chênh xác suất student và teacher. Có thể đẩy ngược CE nếu teacher chọn cột khác. |
| `relation_kd` | `L_CE + λ/2 · (MSE(Q_sQ_sᵀ,Q_tQ_tᵀ)+MSE(D_sD_sᵀ,D_tD_tᵀ))`. Hai bảng q–q và d–d 4×4, khác q–d của score KD. | Điều chỉnh quan hệ trong mỗi nhóm. Ví dụ hai query teacher cosine 0,7 mà student 0,4 thì term đó tăng khi chênh 0,3. |

`scripts/02_train.py` dòng 84–132 và 147–171. Đợt 20 updates dùng seed 42, batch 4, AdamW `lr=2e-5`, clamp norm 1, `λ=0,5`. `results/D07_LEARN_*` là chạy giải thích 1 update, batch 2. Metadata SFT cũng có chuỗi tên teacher mặc định do lưu tất cả CLI arguments, trong SFT code không load teacher.

## Kết quả thật đã lưu và phần tái lập ở CPU

Số trong bảng là **custom dev cũ 169 query**. CI là paired bootstrap theo query trong CSV cũ, với một seed. Bảng không dùng để chọn kích thước hay hyperparameters cho official test. Nguồn `GR2_SFT_KD_SO_SANH_20steps_seed42.csv` và `_vs_sft.csv` của `GR2_FULL_REVIEW.zip`.

| Arm | nDCG@10 | Recall@10 | Δ nDCG so với SFT matched và CI 95% |
|---|---:|---:|---|
| MPNet frozen | 0,669979 | 0,810651 | — |
| MiniLM frozen | 0,653354 | 0,795858 | — |
| BM25 | 0,670893 | 0,809665 | — |
| SFT 20 updates | 0,653534 | 0,784024 | đối chứng |
| Score KD 20 updates | 0,642735 | 0,792899 | −0,010799 [−0,023570; +0,000925] |
| Relation KD 20 updates | 0,653890 | 0,784024 | +0,000356 [−0,001333; +0,002468] |
| SFT + projection 768D | 0,627376 | 0,792899 | đối chứng 768D |
| Output MSE 20 updates | 0,627376 | 0,792899 | 0 trên toàn bộ 169 queries |

`D08_AUDIT_output_mse` ghi 102/104 tensors tham số thay đổi, max absolute diff khoảng 0,0001984. Phép so sánh lại từ chính hai `safetensors` ở CPU cho đúng các số này, xem [legacy_checkpoint_weights.json](../logs/legacy_checkpoint_weights.json). Có 2/169 query đổi thứ tự top 10, 0 đổi tập và 0 đổi nDCG. `D08_GRAD_*` đo một batch fit 4 cặp ở mỗi checkpoint, dùng `||λ∇L_KD||/||∇L_CE||`. Output MSE có ratio 0,0321 và cosine +0,0681. Score KD có ratio 1,6545 và cosine −0,9820. Relation KD có ratio 5,5292 và cosine −0,6150. Các quan sát cho thấy độ lớn gradient của hai term có thể chênh lớn hoặc ngược hướng tại batch đó. Việc thay đổi gradient để cải thiện retrieval là một giả thuyết riêng.

`D05_geometry_500.json` ghi CKA 0,839456, relation cosine MSE 0,005542 và Spearman cặp cosine 0,739081 trên **169** query, dù tên file có `500`. Geometry similarity đo trên tập text này không xác định được số tài liệu relevant qua top-10 boundary.

Đã chạy lại `audit_scifact_rankings.py` từ `GR2_FULL_REVIEW.zip`. JSON [archived_ranking_diagnostic.json](../logs/archived_ranking_diagnostic.json) trùng byte với JSON audit cũ (SHA-256 `e3f8f1d76724771c87a1d72a6751cc43e7c202cfe88b880717de7aa36ab8f6c0`). Đây là tính lại metrics và fusion từ top-10 đã lưu. Không có score sau hạng 10 hoặc embeddings trong các JSON đó.

- MPNet hơn MiniLM 36 query, MiniLM hơn 27, bằng 106. Mean Δ +0,016624 có paired CI [−0,018900; +0,053615]. Frozen MPNet có 10 query tìm thêm ít nhất một known positive mà MiniLM bỏ lỡ, và chỉ còn 4 query khi xét thêm BM25. Cả ba nguồn bỏ hết tài liệu positive ở 14 query.
- Top-10 RRF k=60 dùng MiniLM+BM25 đạt 0,705067. Thêm MPNet đạt 0,720495, Δ +0,015428 [−0,006549; +0,038617]. RRF xử lý tie theo thứ tự nguồn rồi rank, do đó số có thể khác báo cáo trước dùng source ordering/tie-breaking khác. Quy tắc của phép chạy này nằm trong `audit_scifact_rankings.py`.
- Ví dụ query `1215`, MPNet rank tài liệu `16355392` ở hạng 1, MiniLM hạng 10. Query `955`, MiniLM đưa hai gold vào hạng 1 và 6 còn top 10 MPNet bỏ cả hai. Chênh theo chiều và độ lớn; teacher cứ đứng đầu về trung bình không đồng nghĩa thứ hạng của teacher luôn tốt với từng claim.

## Hai patch ngày 15/11 và khoảng trống đo đạc

| Source cũ | Thay đổi thực sự trong code | Bằng chứng thấy trong ZIP |
|---|---|---|
| `16_mine_hard_negatives.py` | Dùng frozen MiniLM tìm top 30 ứng viên hard trên fit, lọc positives, cache MPNet query/doc. Teacher reliability đo positive-vs-hardest-negative margin trong pool. | Code và tests, chưa có cache MPNet thật hay logs timing miner dense trong patch. |
| `17_train_evidence_kd.py` | Candidate `[B,2B]` nếu 1 mined negative/query. CE giữ one labeled positive, mask các known positive khác. KL có uniform hoặc teacher-margin weight `clip(margin/scale,0,1)`. Tùy arm, chiếu phần gradient KD nếu dot với CE âm, rồi AdamW. | Smoke với encoder giả và tests. Chưa có đối chứng hard-negative chạy encoder thật/multi-seed được lưu. |
| `24_train_pairwise_kd.py`, `pairwise_kd_utils.py` | Lấy mỗi positive so với từng allowed negative. Loss `BCEWithLogits(z_s^+−z_s^-, sigmoid(z_t^+−z_t^-))` với uniform hoặc gated weight. Cùng SFT CE. | Code và unit/synthetic tests. Đây là preference BCE, khác pair margin MSE trong Work. |
| `23_mine_alternative_negatives.py` | Random, BM25, BM25+dense hybrid. Cùng metadata và train-fit IDs. | Có random 640×30, 0 duplicate IDs trong mỗi row và 0 known-positive overlap. Chưa có artifacts đo encoder trên ba chiến lược training. |
| `18_index_budget_probe.py` | Giữ encoder, chạy FP32/FP16, scalar INT8 tái dựng FP32, prefix và corpus PCA; đo full-corpus dev. | Chưa thấy JSON/PCA numbers hoặc embedding arrays từ lệnh này trong ZIP. Không suy ra speed INT8 từ tái dựng FP32. |
| `28_layer_drop_probe.py` | Thử giữ lớp đầu hoặc cuối 6/5/4/3 rồi encode và chấm dev. | Chưa thấy run artifacts. Chi phí nén layers là câu hỏi khác giảm width vector index. |

Workspace `scifact_compression.py` đã có CE, centered MSE, boundary MSE, flip-weighted MSE, random, truncate và PCA. Code cũ dùng một train seed mặc định, projection train CPU và custom dev 169 chưa loại text trùng. Nguồn cho quyết định Work là mở rộng kiểm tra của ý tưởng này. Fit-only gate, same-count nearby/random pair controls, relevance-aware comparison, multi-seed lock, đo lỗi từng query và chi phí ở width bằng nhau giúp quyết định liệu cơ chế có đáng phát triển.

Đã chạy lại hai file kiểm tra toán/metric cũ `00_test_math.py`, `06_test_research_metrics.py` và gọi trực tiếp sáu kiểm tra không cần fixture từ `test_evidence_kd.py`. Xem [legacy_cpu_tests.txt](../logs/legacy_cpu_tests.txt). Suite cũ phụ thuộc pytest không chạy được trong môi trường này vì module chưa cài. Các số chạy lại trên CPU ở đây là kiểm tra công thức, logic và artifacts, tách khỏi các kết quả huấn luyện CUDA ghi trong metadata lịch sử.

## Phép đo PCA mới ở CPU trên checkpoint GR2 thật

Work tìm được **trọng số MiniLM đã SFT 20 updates** của lần `D07_sft20`, batch 4, seed 42, trong `GR2_PROJECT_FOR_REVIEW.zip`. CPU torch hiện có chạy được checkpoint này bằng BERT forward và WordPiece theo cấu hình lưu trong archive. Đối chiếu độc lập với `D07_sft20_error_cases.json`, toàn bộ **169/169** query custom dev lịch sử cho đúng tập **và** đúng thứ tự top 10, nDCG@10 gốc `0,653533579496`. Checkpoint nguồn đã fine-tune. `all-MiniLM-L6-v2` pristine của giao thức chính phải được đánh giá riêng.

PCA fit trên 5.183 vectors tài liệu, không dùng query labels. Trừ center học từ corpus, chiếu và L2-normalize lại query cũng như tài liệu. Lấy 9 cặp/query, kết hợp full-width ranks 8–10 với 11–13. Một pair tính là lỗi fidelity nếu margin 384D dương, nhưng margin sau nén ≤0. Với known relevant bên trong, flip có thể đẩy known positive xuống dưới một tài liệu chưa có nhãn. Với known relevant bên ngoài, flip có thể có chiều có lợi. Đây là counts theo **cặp**, gồm nhiều cặp có thể cùng query. Exact full-corpus nDCG đo song song, khác mẫu số với lỗi fidelity.

| Width và tập | nDCG@10 | Mean top-10 overlap với 384D | Adjacent-boundary flips / pairs | Flip đưa known positive xuống / lên |
|---|---:|---:|---:|---:|
| 384D, fit lịch sử 640 | 0,672023 | 1 | 0 / 5.760 | 0 / 0 |
| PCA64, fit lịch sử 640 | 0,597263 | 0,6750 | 2.311 / 5.760 | 22 / 6 |
| PCA128, fit lịch sử 640 | 0,648818 | 0,8256 | 1.748 / 5.760 | 13 / 3 |
| 384D, dev lịch sử 169 | 0,653534 | 1 | 0 / 1.521 | 0 / 0 |
| PCA64, dev lịch sử 169 | 0,566445 | 0,6663 | 572 / 1.521 | 7 / 7 |
| PCA128, dev lịch sử 169 | 0,623116 | 0,8266 | 399 / 1.521 | 7 / 4 |

PCA64 fit đảo khoảng 40,1% cặp vùng biên, nhưng chỉ 22 trong số 2.311 cặp đảo có known positive phía trong, trải trên **13 query**. Mask theo flip và mask theo cặp margin nhỏ gần nhất chỉ khác ở **4 query**. Với PCA128 là 13 cặp ở **8 query** và mask khác ở **3 query**. Cả hai width đều trượt fit gate ≥25 query bị ảnh hưởng và ≥15 query có mask khác nhau. Xem [archived_checkpoint_fit_screen.json](../logs/archived_checkpoint_fit_screen.json). PCA64 ở dev giảm nDCG khoảng 0,0871, trong khi đếm cặp vùng biên có known positive theo hai chiều là 7–7. Hai số này cùng tồn tại vì nDCG phụ thuộc toàn bộ top 10 và hạng của từng tài liệu. Vùng 8–13 hẹp có thể bỏ ngoài phân tích những thay đổi ranking liên quan. Chưa chuyển kết luận sang pristine MiniLM hoặc corpus khác.

Phép tiền xử lý và đo này mất khoảng 543 giây CPU trong phiên local. Không đặc tả đó là tốc độ encoder chuẩn hoặc tốc độ RTX 3060. Payload raw 5.183×384×4 = 7.961.088 bytes và PCA64 raw 5.183×64×4 = 1.326.848 bytes, cộng 99.840 bytes cho matrix và center nếu triển khai phép chiếu float32. Số lớp encoder giữ nguyên.

JSON [archived_checkpoint_pca_screen.json](../logs/archived_checkpoint_pca_screen.json) và mã [archived_checkpoint_screen.py](../logs/archived_checkpoint_screen.py) tái lập phép đo lịch sử. Từ thư mục `GR2_Work`, cần NumPy, torch CPU và hai ZIP đã nêu. `--out` phải là tên file mới.

```powershell
python .\logs\archived_checkpoint_screen.py `
  --full-review 'archives\GR2_FULL_REVIEW.zip' `
  --checkpoint-archive 'archives\GR2_PROJECT_FOR_REVIEW.zip' `
  --out .\logs\archived_checkpoint_pca_recheck.json
```

Có thể thêm `--data-dir <thư-mục-scifact> --cache <đường-dẫn-npz-mới>` để xuất cache tương thích với thí nghiệm Work. Cache mã hóa mọi text bằng checkpoint frozen, gồm query text official test phục vụ format ID thống nhất. Phép PCA audit chỉ truy vấn metrics của fit và custom dev, không mở test qrels. Work khóa archive-proxy cache ở chế độ dev.
