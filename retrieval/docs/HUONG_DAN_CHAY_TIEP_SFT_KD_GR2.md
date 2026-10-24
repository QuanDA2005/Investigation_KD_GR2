# GR2 — Hướng dẫn thực hành tiếp: từ Frozen Baseline tới SFT và KD

**Mốc chuẩn bị:** 25/10/2026 · **Máy:** Windows CMD, RTX 3060 12 GB VRAM · **Dự án:** `.\retrieval`.

> Đây là kế hoạch **thực nghiệm/pilot**, không phải bằng chứng rằng KD đã thành công hay có một phương pháp mới. Các số dưới đây chỉ là số bạn ĐÃ đo ở máy của mình; script mới không hard-code số đầu ra của thí nghiệm SFT/KD.

## 0. Hiện ta ở ngày mấy?

| Ngày lịch | Mục tiêu | Tình trạng tính đến hiện tại |
|---|---|---|
| 1 — 24/10 | Toán/toy pipeline | Phần học chưa kiểm tra đầy đủ |
| 2 — 25/10 | Trace dataset/encoder | Đã học một phần qua `--explain` |
| **3 — 26/10** | Frozen teacher/student, full custom dev | **HOÀN THÀNH TRƯỚC** |
| **4 — 27/10** | BM25, báo cáo Word | **HOÀN THÀNH TRƯỚC** |
| **5 — 28/10** | Geometry diagnostics | **HOÀN THÀNH PHẦN CHẠY** |
| **6 — 29/10** | Teacher selection, query-level errors, papers | Đã có error analysis; **chưa kiểm teacher thay thế** |
| **7 — 30/10** | **SFT và đánh giá checkpoint** | **BƯỚC TIẾP THEO** |
| **Tuần 2 — từ 31/10** | **KD pilot, đối chứng SFT–KD** | CHƯA CHẠY |

Hiện tại **chưa từng huấn luyện KD**. Các thao tác đã chạy chỉ đánh giá hai pretrained encoders, BM25, geometry và per-query differences.

## 1. Chúng ta đã biết gì và chưa biết gì?

SciFact: 5.183 documents, 169 custom-dev queries (`--split train --subset dev`).

- Pretrained **MPNet teacher**: nDCG@10 = **0.669979**, Recall@10 = **0.810651**, 109,49M parameters, output 768D.
- Pretrained **MiniLM-L6 student**: nDCG@10 = **0.653354**, Recall@10 = **0.795858**, 22,71M parameters, output 384D.
- **BM25 lexical control**: nDCG@10 = **0.670893**, Recall@10 = **0.809665**.
- Per query: teacher hơn 36, student hơn 27, bằng nhau 106; **bằng điểm không nhất thiết bằng ranking**.
- Geometry Q–Q của 169 queries: linear CKA = **0.839456**, cosine relation MSE = **0.005542**, Spearman = **0.739081**.

Chưa biết: KD có tốt hơn **SFT** hay không, teacher lớn hơn có làm KD có ích hơn không, có negative transfer hay không, độ ổn định qua nhiều seeds/benchmarks, độ mới so với paper.

## 2. Teacher 109M / Student 22,7M có quá nhỏ?

Trong **embedding bi-encoder**, cặp này tương đối hợp lý cho kiểm pipeline: student có ~4,82 lần ít parameters hơn; nhưng teacher không phải model retrieval hàng đầu và chênh lệch nDCG thực tế hiện nhỏ. Không kết luận "teacher mạnh" chỉ từ số tham số.

Giữ **MPNet → MiniLM-L6** làm cặp **pilot để học/có đối chứng**; *riêng* ngày 6 có thể kiểm một teacher lớn hơn, ví dụ `BAAI/bge-large-en-v1.5` (335M, 1024D) và đo trên **chính 169 dev queries**. BGE có cách dùng query instructions được model card khuyến nghị cho short query–long passage; lệnh đơn giản cùng encoder không có instruction chỉ là **screening sơ bộ**, chưa phải so sánh tối ưu hóa đầy đủ. KHÔNG đổi teacher giữa hai thí nghiệm rồi kết luận do method KD.

## 3. Thí nghiệm đối chứng là gì?

| Run | Student được train không? | Teacher tham gia loss? | Lý do cần có |
|---|---|---|---|
| Frozen MiniLM | Không | Không | Chất lượng trước khi học |
| **SFT** | Có | Không | Lợi ích chỉ do nhãn training và optimizer |
| **SFT+projection** | Có | Không | Control tương xứng với output-matching 768D |
| **Score KD** | Có | **Có** | Teacher truyền phân phối điểm Q–D trong batch |
| **Relational KD** | Có | **Có** | Teacher truyền cấu trúc Q–Q và D–D |
| **Output MSE KD** | Có | **Có** | Student với projection 384→768 khớp embedding teacher |
| BM25 | Không | Không | Baseline lexical không dùng dense encoder |

Các model được huấn luyện đều từ cùng checkpoint MiniLM ban đầu, với seed/batch/steps/lr cùng nhau trong bộ pilot. **Không** được train một model KD 1.000 bước rồi so với SFT 20 bước và nhận công lao của KD.

### Công thức gần với `02_train.py` từ bộ starter

Gọi **q** là query, **d+** là positive document; mỗi minibatch có `B` cặp. Student tạo embeddings chuẩn hóa `S_Q`, `S_D`. Teacher (chỉ phương pháp KD) tạo `T_Q`, `T_D`, `requires_grad=False`.

1. Supervised contrastive / InfoNCE với in-batch negatives:

   `Z_S = S_Q @ S_D.T / tau` kích thước `[B,B]`, nhãn diagonal `y=[0,...,B-1]`.
   `L_SFT = cross_entropy(Z_S,y)`.

2. **Score KD**: `Z_T = T_Q @ T_D.T / tau` rồi `L_KD = KL(softmax(Z_T) || softmax(Z_S))` (theo hàng).
3. **Relation KD**: `L_KD = 0.5[MSE(S_Q S_Q^T, T_Q T_Q^T) + MSE(S_D S_D^T, T_D T_D^T)]`.
4. **Output MSE**: thêm Dense projection đầu ra student từ 384→768; `L_KD = 0.5[MSE(S_Q,T_Q)+MSE(S_D,T_D)]` (ở đây `S` sau projection).
5. Tổng hợp: `L = L_SFT + lambda * L_KD`, mặc định `lambda=0.5`.

**Cẩn trọng:** script train cụ thể trên PC của bạn có thể đã được cập nhật so với bản starter. Script `12` sẽ đọc `--help` nhưng không tự chứng minh mọi phép toán trong bản thực tế giống hệt mô tả này. Muốn audit chi tiết toán, mở `scripts/02_train.py` trên PC. Dữ liệu train dùng `train` SHA256 `fit` ~80%, eval dùng phần `dev` ~20%, không train trực tiếp trên nhãn dev. In-batch negatives có nguy cơ *false negatives*.

## 4. Cài đặt file mới — không ghi đè code đang chạy tốt

Tải ZIP đi kèm, giải nén, copy **chỉ** hai file:

```text
.\retrieval\
├── scripts\
│   ├── 01_frozen.py                 [GIỮ NGUYÊN]
│   ├── 02_train.py                  [GIỮ NGUYÊN]
│   ├── 10_make_progress_report.py   [GIỮ NGUYÊN]
│   ├── 11_compare_frozen.py         [GIỮ NGUYÊN]
│   ├── 12_run_experiments.py         [MỚI]
│   └── 13_compare_sft_kd.py          [MỚI]
├── docs\
│   └── HUONG_DAN_CHAY_TIEP_SFT_KD_GR2.md  [MỚI]
├── data\scifact\...
└── results\...                     [KHÔNG XÓA]
```

**Windows CMD:**

```cmd
cd /d .\retrieval
.venv\Scripts\activate
python scripts/12_run_experiments.py --phase check
```

Phải thấy `CUDA: True` và `CHECK OK`. Nếu lỗi về CLI, gửi nội dung `python scripts/02_train.py --help` (không tự chỉnh code). Lệnh này không huấn luyện gì.

**Lệnh chạy thử an toàn**, chỉ in những command sắp dùng:

```cmd
python scripts/12_run_experiments.py --phase sft --dry-run
python scripts/12_run_experiments.py --phase kd --dry-run
```

## 5. Ngày 6 — PC: tùy chọn screening teacher mạnh hơn

Bước này độc lập với việc huấn luyện KD. Để tiết kiệm thời gian, có thể để sau SFT pilot.

```cmd
python scripts/12_run_experiments.py --phase teacher-screen
```

Lệnh tải và đánh giá BGE-large-en-v1.5 cùng MiniLM trên toàn bộ 169 custom dev; tạo:

- `results/D06_teacher_screen_dev.json`
- `results/D06_teacher_screen_dev_error_cases.json`
- `results/logs/D06_teacher_screen_dev.txt`

**Đừng tự động thay MPNet bằng BGE trong KD** trước khi đọc kết quả, xem instruction/query-prefix policy, so sánh cost và xem BGE có đủ tốt hơn MiniLM không. Nếu RTX 3060 OOM khi load, đừng đổi tất cả run; gửi log để chỉnh batch/evaluation riêng.

## 6. Ngày 7 — PC — HỌC: mỗi phương pháp 1 step

`--phase learn` sẽ chạy 4 demo 1 step từ pretrained student, gồm một SFT và ba KD. Nếu `02_train.py` bản trên PC hỗ trợ `--explain`, script tự bật; nếu không, in loss mà bản gốc hỗ trợ. **Không dùng checkpoint 1 step làm research results**.

```cmd
python scripts/12_run_experiments.py --phase learn
```

Các thư mục demo: `results/D07_LEARN_sft`, `results/D07_LEARN_score_kd`, `results/D07_LEARN_relation_kd`, `results/D07_LEARN_output_mse`; log: `results/logs/TRAIN_D07_LEARN_*.txt`.

Để hiểu đúng từng bước, theo dõi khi chạy:

`text → tokenizer → input_ids/attention_mask → encoder → pooling → normalize → similarity logits [B,B] → L_SFT (+ L_KD) → backward → AdamW step → save student`.

Teacher chỉ được gọi trong các method KD; không được optimizer cập nhật. Nếu `train_kd_loss` = 0 khi method `sft` là bình thường. Nếu loss = NaN/inf hoặc CUDA out-of-memory, không chạy tiếp.

## 7. Ngày 7 — PC — LƯU KẾT QUẢ: huấn luyện SFT pilot 20 steps

```cmd
python scripts/12_run_experiments.py --phase sft --steps 20 --batch 4 --seed 42
```

Tạo:

```text
results/D07_sft20/student/           pretrained MiniLM đã được supervised-fine-tune
results/D07_sft20/run.json
results/D07_sft20/train_log.json
results/D07_sft20_projected/student/  SFT thêm projection head 384→768
results/D07_sft20_projected/run.json
results/D07_sft20_projected/train_log.json
results/logs/TRAIN_D07_sft20.txt
results/logs/TRAIN_D07_sft20_projected.txt
```

**Đánh giá bắt buộc** (cùng full 169 custom dev, tắt document-cache của checkpoint để tránh dùng sai model):

```cmd
python scripts/12_run_experiments.py --phase eval --steps 20 --batch 4 --seed 42
```

Nếu mới có hai checkpoint SFT, script chỉ đánh giá SFT và tạo:

```text
results/D07_sft20.json
results/D07_sft20_error_cases.json
results/logs/EVAL_D07_sft20.txt
```

Log huấn luyện dùng tiền tố `TRAIN_`, log đánh giá dùng tiền tố `EVAL_` để không ghi đè lẫn nhau.

`--steps 20` chỉ là pilot kiểm tra train + checkpoint + eval, **không** phải huấn luyện đủ để kết luận một method tốt/xấu. Một số metric có thể giảm sau 20 bước.

## 8. Tuần 2 — PC — HỌC / LƯU KẾT QUẢ: ba KD pilot

Bắt đầu khi SFT và evaluation đã chạy không lỗi:

```cmd
python scripts/12_run_experiments.py --phase kd --steps 20 --batch 4 --seed 42
```

Tạo 3 thư mục:

```text
results/W2_score_kd20/student/
results/W2_relation_kd20/student/
results/W2_output_mse20/student/
```

Mỗi thư mục có `run.json`, `train_log.json` và model checkpoint. Đánh giá cả ba cùng SFT:

```cmd
python scripts/12_run_experiments.py --phase eval --steps 20 --batch 4 --seed 42
```

Tạo `results/W2_kd20.json` và `results/W2_kd20_error_cases.json` và, nếu lần trước chưa đánh giá SFT, cũng tạo file eval của SFT.

**Vì sao output_mse cần SFT+projection?** Output MSE dùng đầu ra 768D, nên phải so với student SFT cũng có head 768D. Nếu so riêng với SFT 384D thì không cô lập được tác dụng teacher vs thay đổi capacity/head.

## 9. Tạo đối chứng và báo cáo tự động từ số đo thật

```cmd
python scripts/12_run_experiments.py --phase report --steps 20 --batch 4 --seed 42
```

Tạo ra (nếu có đủ SFT/KD eval):

```text
results/GR2_SFT_KD_SO_SANH_20steps_seed42.md
results/GR2_SFT_KD_SO_SANH_20steps_seed42.csv
results/GR2_SFT_KD_SO_SANH_20steps_seed42_groups.csv
results/GR2_SFT_KD_SO_SANH_20steps_seed42_paired_queries.csv
results/GR2_SFT_KD_SO_SANH_20steps_seed42_vs_sft.csv
```

Nội dung:

1. Frozen teacher, frozen student, BM25, SFT, SFT+projection, score KD, relation KD, output MSE trên **cùng custom dev**.
2. **KD − frozen student**: KD có cải thiện so với chưa train không?
3. **KD − matched SFT**: teacher có tạo **lợi ích bổ sung** ngoài supervised training không?
4. Phân nhóm `teacher_better` (36), `student_better` (27), `tie` (106) dựa trên pretrained query-level nDCG; sau đó xem từng checkpoint đã làm nhóm nào tăng/giảm.
5. Paired bootstrap CI trên các query; chỉ là ước lượng, không thay thế test hoặc đa seed.

**Script tự kiểm tra** `n_queries=169`, `split=train`, `subset=dev`, `n_docs=5183` cho dense models, `query_id`/gold IDs giống nhau; nếu sai sẽ **dừng**, không nối các con số không so sánh được.

Báo cáo này là `.md` và `.csv`. Khi bạn muốn đưa vào bản Word báo cáo GR2, mở `results/BAO_CAO_KHAO_SAT.docx` và chèn bảng, hoặc dùng `10_make_progress_report.py` thêm `--trained` theo hướng dẫn trước. `12` không tự ý sửa báo cáo Word đã tạo.

## 10. Cách chạy qua đêm / tiếp tục khi bị ngắt

Chỉ sau khi một bước 1-step thành công và log/loss ổn, có thể chạy ba KD pilot. Chạy trong CMD, **giữ PC cắm điện và tắt Sleep**. Logs được tự ghi vào `results/logs/` đồng thời in terminal.

Nếu một run chết giữa chừng, script sẽ **không tự ghi đè checkpoint chưa hoàn chỉnh**. Đổi tên thư mục kết quả bị lỗi, ví dụ:

```cmd
ren results\W2_score_kd20 W2_score_kd20_FAILED
```

Sau đó chạy lại đúng `--phase kd` và những checkpoint đã hoàn chỉnh, cùng cấu hình, được bỏ qua. **Không đổi seed, LR, batch rồi giữ nguyên thư mục** vì điều đó làm mất tính tái lập.

Gợi ý thời gian: với 20 steps, đa số chạy từ vài phút đến hàng chục phút tùy chiều dài văn bản, tải model, GPU và API thực tế. Chưa có benchmark training trên chính máy bạn. Chỉ cân nhắc chạy nhiều giờ/đa seeds khi pilot pass.

## 11. Những kiểm tra quan trọng trước khi đưa số vào báo cáo

- `02_train.py` dùng train **fit**, `01_frozen.py` đánh giá held-out **dev**; không đào tạo bằng nhãn dev.
- Teacher được cố định `eval`/`requires_grad=False`; student có gradient.
- **Projection head** làm output 768D, thay đổi chi phí lưu embedding và có thể đổi tốc độ suy luận; không gọi nó student 384D.
- KD có ba loss khác nhau, mức lớn loss có thể không tương đương với cùng lambda=0.5. Chưa được tối ưu hệ số.
- 20 steps/batch4 là test pipeline; chưa có significance qua training seeds; dataset SciFact nhỏ và chuyên ngành.
- Original model cache không được tái sử dụng cho checkpoint đã train: vì vậy eval có `--no-cache`.
- Cùng seed không bảo đảm hoàn toàn deterministic CUDA; để so nghiên cứu phải lặp seeds ít nhất 3 và lưu model revision/environment.
- Nếu KD thấp hơn SFT, **không kết luận KD nói chung thất bại**. Phải khảo sát teacher strength, task fit, false negatives, LR, lambda, steps, sampling và nhiều dataset.

## 12. Nguồn cần đọc tiếp theo / lý do

- Hinton et al. (2015), [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531): teacher targets và distillation khác supervised labels.
- [Sentence-BERT (2019)](https://aclanthology.org/D19-1410/): encoder / pooling / vector similarity.
- [BEIR (2021)](https://arxiv.org/abs/2104.08663): ý nghĩa đánh giá retrieval và transfer ngoài domain.
- [Similarity-Preserving KD, ICCV 2019](https://openaccess.thecvf.com/content_ICCV_2019/html/Tung_Similarity-Preserving_Knowledge_Distillation_ICCV_2019_paper.html): cấu trúc similarity đã là prior art.
- [Representation KD for Sentence Embeddings, EMNLP 2020](https://aclanthology.org/2020.emnlp-main.365/): embedding KD đã có hướng công trình trước.

**Kết luận nghiên cứu khi chưa có KD:** hiện mới có động lực để THỬ phân tích teacher/student complementarity, chưa có bằng chứng để đề xuất thuật toán selective KD mới. Tiến hành SFT → KD đối chứng rồi mới xem có đáng tiếp tục ngách này không.
