# HƯỚNG DẪN 7 NGÀY BẰNG TIẾNG VIỆT: HỌC KD TRÊN LAPTOP, CHẠY THỰC NGHIỆM TRÊN PC

**Thời gian theo lịch gốc:** 24–30/10/2026. Bạn có thể học bù theo thứ tự ngày 1 → ngày 7; không cần bỏ phần đầu nếu đã qua ngày trên lịch.

**Đề tài:** Nghiên cứu cơ chế chưng cất tri thức (*Knowledge Distillation, KD*) cho các mô hình biểu diễn văn bản (*text embedding models*) nhỏ gọn. **Retrieval** (truy xuất/tìm tài liệu liên quan) chỉ là bài toán huấn luyện, kiểm tra và phân tích chất lượng biểu diễn của mô hình học trò; không phải dự án xây công cụ tìm kiếm hoàn chỉnh.

---

## 0. QUY ƯỚC CỰC KỲ QUAN TRỌNG: MỖI LỆNH CHẠY Ở ĐÂU, ĐỂ LÀM GÌ?

Trong tài liệu này, mỗi lệnh được đặt dưới đúng một trong ba nhãn:

- **[LAPTOP — HỌC, KHÔNG LẤY KẾT QUẢ KHOA HỌC]**: Xem từng phép biến đổi; chạy mô hình đồ chơi hoặc mô hình nhỏ trên CPU; tự suy ra công thức và ghi bài. Không phải số liệu để báo cáo hiệu quả KD.
- **[PC — HỌC, KHÔNG LẤY KẾT QUẢ KHOA HỌC]**: Dùng GPU NVIDIA 12 GB để in chi tiết những gì *mô hình thật* đang làm: dữ liệu, tokens, tensors, scores, loss, gradients và weights. Một bước hoặc 3 truy vấn chỉ để hiểu dòng chảy chương trình.
- **[PC — LƯU SỐ LIỆU / CHECKPOINT]**: Chạy mô hình/dataset thật, lưu JSON/checkpoint/log trong thư mục `results/` của **PC** để phân tích và báo cáo. **Có file kết quả không có nghĩa đã chứng minh giả thuyết khoa học**: chạy 20 bước vẫn chỉ là phép thử kỹ thuật; cần nhiều seeds, đủ thời gian huấn luyện và đối chứng phù hợp về sau.

**Quy tắc:** Lệnh học không được đưa các con số minh họa vào bảng kết quả nghiên cứu. Lệnh lưu số liệu có thể hỗ trợ đánh giá thực tế, nhưng phải ghi mức tin cậy (thử 3 truy vấn, toàn bộ dev, training smoke test, v.v.).

### Phân công cố định cho hai máy

| Máy | Việc chính | Có dùng GPU? | Có lưu kết quả nghiên cứu không? |
|---|---|---|---|
| **Laptop bình thường** | Học khái niệm, mô phỏng toán, đọc token, xem code, vẽ pipeline, viết ghi chú | **Không cần** | **Không**. Có thể lưu **nhật ký học** ở `results/hoc_laptop/` |
| **PC NVIDIA 12 GB VRAM** | Chạy teacher/student thật trên SciFact, huấn luyện, đo chất lượng truy xuất, lưu checkpoints | **Có** cho mã hóa/huấn luyện; một vài script CPU | **Có**. Lưu JSON/models ở `results/` trên PC |
| **PC ở chế độ HỌC** | Có thể chạy `--explain` trên GPU để nhìn sâu tensors và loss trước khi chạy dài | Có thể có | **Không lấy những kết quả ít mẫu làm bằng chứng** |

**Không cần làm một công việc hai lần trên cả laptop và PC.** Trường hợp có cả hai máy trong một ngày là vì **hai nhiệm vụ khác nhau**: laptop để hiểu toán, PC để chạy thật. Hai máy có môi trường Python và thư mục `data/`, `results/` **riêng**. Dữ liệu tải trên laptop không tự xuất hiện trên PC; nếu cần, tải riêng hoặc sao chép sang PC.

### Bảng tổng quan 7 ngày — mở bảng này mỗi sáng

| Ngày | LAPTOP — HỌC | PC — HỌC (nếu có) | PC — LƯU SỐ LIỆU / CHECKPOINT | Sản phẩm phải có |
|---|---|---|---|---|
| **1 — 24/10** | Test toán + mô hình đồ chơi SFT/score KD | Không cần | Không cần | `D01_toy_pipeline.md`, log học |
| **2 — 25/10** | MiniLM thật chạy CPU; đọc SciFact | Không cần | Không cần | `D02_encoder_va_du_lieu.md` |
| **3 — 26/10** | Đọc BEIR, tính nDCG bằng tay, xem log PC | `01_frozen.py --explain` với 3 truy vấn | `01_frozen.py` với toàn bộ dev tự chia | `D03_frozen_metrics.md`, JSON + lỗi |
| **4 — 27/10** | Mô hình đồ chơi SFT; tính CE bằng tay | `03_bm25.py --explain` nếu muốn nhìn điểm lexical | `03_bm25.py` trên toàn bộ dev | `D04_BM25_doi_chung.md`, JSON BM25 |
| **5 — 28/10** | Mô hình đồ chơi relational KD + hình học | `05_geometry_probe.py --explain` | Cùng lệnh lưu JSON hình học sơ bộ | `D05_hinh_hoc.md`, JSON hình học |
| **6 — 29/10** | Mô hình đồ chơi output MSE, tự tính projection | Có thể xem model MiniLM-L12 như một pretrained encoder | `01_frozen.py` đánh giá alternative compact model (nếu đã đủ thời gian) | `D06_chon_cap_mo_hinh.md`, JSON khi chạy |
| **7 — 30/10** | Đọc `02_train.py`, dự đoán từng shape, kiểm log PC | `02_train.py --steps 1 --explain` | `02_train.py --steps 20` SFT và SFT+projection | `D07_huan_luyen_SFT.md`, checkpoint + log |

**Trong tuần này, KD thật chưa phải mục tiêu đo so sánh cuối cùng.** Chúng ta mới kiểm tra nguyên lý, baseline trước huấn luyện và huấn luyện học trò không KD. Tuần 2 mới chạy các KD methods trên mô hình thật, sau khi hiểu và kiểm tra nền tảng.

---

## 1. CHUẨN BỊ MÔI TRƯỜNG — THỰC HIỆN RIÊNG TRÊN LAPTOP VÀ PC

Trên mỗi máy, giải nén ZIP, mở Terminal/PowerShell rồi chuyển vào thư mục gốc **có `requirements.txt` và thư mục `scripts/`**. Các lệnh trong 7 ngày đều chạy từ vị trí này.

### Trên laptop Windows — chỉ cần CPU

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/00_test_math.py
```

Sau cài đặt, bạn có thể kích hoạt `.venv` theo cách quen thuộc rồi dùng `python ...` trong các lệnh bên dưới. Nếu không kích hoạt được, thay `python` bằng `.\.venv\Scripts\python.exe`. Python 3.11 chỉ là ví dụ khuyến nghị: nếu chưa cài, kiểm tra `py -0p` rồi chọn phiên bản Python tương thích.

**Laptop chạy phần lớn bài học mà không cần GPU**. Riêng `08_trace_real_encoder.py` cần kết nối mạng để tải checkpoint MiniLM lần đầu; `09_trace_dataset.py` cần mạng để tải SciFact lần đầu.

### Trên PC Windows có NVIDIA 12 GB — kiểm tra CUDA

```powershell
nvidia-smi
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

Cài bản PyTorch **có hỗ trợ CUDA** theo công cụ chọn chính thức tại https://pytorch.org/get-started/locally/ (lệnh tùy driver/OS và phiên bản CUDA). Sau đó:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print('Dung duoc GPU:',torch.cuda.is_available()); print('Ten GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Khong co CUDA')"
```

Kết quả `True` mới cho biết PyTorch nhận GPU. `nvidia-smi` nhận card nhưng `torch.cuda.is_available()==False` có thể do PyTorch không phải bản CUDA. Không sửa `--device cuda` thành `--device cpu` rồi kết luận tốc độ GPU.

### Nếu dùng Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Với PC Linux, kiểm tra `nvidia-smi` và `python -c 'import torch; print(torch.cuda.is_available())'`; nếu không có CUDA thì chọn bản PyTorch phù hợp trước khi train.

### Tổ chức thư mục và nơi lưu

```text
GR2_KD_Explained_2026/
├── scripts/                  ← chương trình Python
├── data/scifact/             ← dữ liệu tải thật (mỗi máy có bản riêng)
├── data/cache/               ← embeddings tài liệu đã tính (nếu có)
├── results/
│   ├── hoc_laptop/           ← log BÀI HỌC của laptop, không phải thực nghiệm
│   ├── D03_*.json            ← kết quả frozen trên PC
│   ├── D04_*.json            ← BM25 trên PC
│   ├── D05_*.json            ← geometry trên PC
│   ├── D06_*.json            ← model khác trên PC
│   └── D07_*/                ← checkpoints/logs huấn luyện trên PC
└── research_notes/           ← giải thích bằng lời của chính bạn
```

Khi muốn tổng hợp, **chép `results/` từ PC về laptop để phân tích và viết báo cáo**, không chép đè các files toy đã tạo trên laptop lên dữ liệu kết quả của PC.

---

## 2. PIPELINE MÀ CHÚNG TA ĐANG HỌC — MỖI DÒNG ĐANG LÀM GÌ?

```text
SciFact (DỮ LIỆU THẬT)
   ├── corpus.jsonl: danh sách tài liệu (mã ID, tiêu đề, nội dung)
   ├── queries.jsonl: câu truy vấn / khẳng định khoa học
   └── qrels/train.tsv: cặp (query, tài liệu liên quan), nhãn đúng
             │
             ├── fit: khoảng 80% query có nhãn → HUẤN LUYỆN
             └── dev: khoảng 20% query có nhãn → ĐÁNH GIÁ

Huấn luyện một batch B cặp query + tài liệu đúng:
             ┌────────────────────────────────────┐
             │                                    │
       Teacher (thầy)                      Student (trò)
       FROZEN: không học                    ĐƯỢC CẬP NHẬT
       Tokenizer riêng                     Tokenizer riêng
       IDs → Transformer                    IDs → Transformer
       → Pooling → vector                  → Pooling → vector
       [B, 768]                             [B, 384]
             │                                    │
             └──── Tín hiệu KD ───────────────────┤
                                                  │
                           task loss + KD loss (nếu dùng KD)
                                                  │
                                     backward + optimizer
                                                  │
                                  LƯU student checkpoint
                                                  │
                         Student → truy xuất trên dev → nDCG/Recall
```

**Frozen:** đóng băng tham số, không cập nhật. Trong `01_frozen.py`, *cả teacher và student* chỉ suy luận, không train. Trong `02_train.py` chạy KD, **teacher frozen**, **student trainable** (được cập nhật). Trong `02_train.py --method sft`, **không nạp teacher**.

**Sáu khái niệm bắt buộc:**

- **Kho tài liệu (corpus):** các documents mà hệ thống truy tìm trong đó.
- **Truy vấn (query):** câu hỏi/câu khẳng định dùng để tìm tài liệu.
- **Nhãn liên quan (qrels):** dữ liệu được gán nhãn cho biết tài liệu nào đúng với truy vấn nào; khác với điểm mô hình tự dự đoán.
- **Bộ tách từ (tokenizer):** biến văn bản thành các đơn vị token và token IDs (số nguyên); chưa phải semantic embeddings.
- **Vector biểu diễn (embedding):** dãy số thực tóm tắt đặc trưng của văn bản.
- **Hàm mất mát (loss):** số đo lỗi dùng cho huấn luyện. **Gradient (đạo hàm theo trọng số)** và **optimizer (bộ tối ưu)** quyết định cách cập nhật student.

Các tên `sft`, `score_kd`, `output_mse`, `relation_kd`, `--explain`, `--pause` vẫn giữ **tiếng Anh trong lệnh** vì đó là tên tham số chính xác mà Python chấp nhận. Chữ mô tả ý nghĩa, câu hỏi và hướng dẫn trong tài liệu là tiếng Việt.

---

# 3. LỊCH TỪNG NGÀY — LAPTOP VÀ PC HOÀN TOÀN TÁCH BIỆT

## NGÀY 1 — THỨ BẢY 24/10/2026 · 2 GIỜ · HỌC CÁC BƯỚC TOÁN HỌC

### Cần đọc

- **Sentence-BERT** — Giới thiệu và kiến trúc: https://aclanthology.org/D19-1410/
- **Hinton et al. (2015)** — Knowledge Distillation, mục về soft targets: https://arxiv.org/abs/1503.02531

Bạn chưa cần hiểu từng đoạn toán trong paper. Chỉ cần nắm mô hình tạo ra vector và vì sao teacher có thể dạy student.

### [LAPTOP — HỌC] Chạy chính xác những lệnh này

```bash
python scripts/00_test_math.py
python scripts/06_test_research_metrics.py
python scripts/07_toy_walkthrough.py --method sft --pause
python scripts/07_toy_walkthrough.py --method score_kd --pause
```

**Vì sao có `--pause`?** Mỗi bước sẽ tạm dừng để bạn đọc rồi nhấn Enter. Chương trình đồ chơi không tải transformer hay SciFact; nó dùng các câu giả định và bảng embedding nhỏ.

Trong terminal, nhìn lần lượt: (1) câu văn bản → (2) token strings → (3) token IDs → (4) token vectors `[B,L,D]` → (5) vector câu `[B,D]` → (6) ma trận điểm `[B,B]` → (7) nhãn positive đường chéo → (8) cross-entropy → (9) phân phối teacher và KL nếu `score_kd` → (10) gradient → (11) trọng số học trò thay đổi.

Sau khi đã quan sát bằng `--pause`, lưu **nhật ký học** (chạy lại không có `--pause`):

```bash
mkdir results/hoc_laptop
python scripts/07_toy_walkthrough.py --method sft > results/hoc_laptop/D01_toy_SFT.txt
python scripts/07_toy_walkthrough.py --method score_kd > results/hoc_laptop/D01_toy_score_KD.txt
```

Nếu `mkdir` báo thư mục đã tồn tại, bỏ qua; không ảnh hưởng kết quả.

### [PC — HỌC]: KHÔNG CẦN

### [PC — LƯU SỐ LIỆU]: KHÔNG CẦN

**Vì sao chưa dùng PC?** Mục tiêu hôm nay chỉ là hiểu nguyên lý; dùng GPU không giúp nhìn rõ hơn phép nhân ma trận nhỏ.

### Bạn phải viết sau khi chạy

`research_notes/D01_toy_pipeline.md`: ghi **một ví dụ thật được terminal in ra**, kích thước đầu vào/đầu ra từng bước, công thức một lần tính loss, tại sao teacher gradient không có, tại sao student weights thay đổi. Vẽ một sơ đồ mũi tên.

**Hoàn thành khi:** tự giải thích được từ một câu thành score matrix, từ loss thành update. **Không có kết quả benchmark nghiên cứu nào trong ngày 1.**

---

## NGÀY 2 — CHỦ NHẬT 25/10/2026 · 2 GIỜ · MÔ HÌNH THẬT VÀ DỮ LIỆU THẬT

### Cần đọc

- Sentence-BERT — cách lấy sentence embeddings.
- BEIR — mục mô tả dữ liệu và phương pháp đánh giá: https://arxiv.org/abs/2104.08663

### [LAPTOP — HỌC] Chạy mô hình thật bằng CPU

```bash
python scripts/08_trace_real_encoder.py --model sentence-transformers/all-MiniLM-L6-v2 --device cpu
```

**Input:** câu truy vấn và ba tài liệu ví dụ nằm sẵn trong script, **không phải SciFact**.

**Diễn biến:** tải pretrained MiniLM lần đầu → tokenizer (token, token ID, mask) → Transformer (token embeddings) → pooling (sentence embedding) → cosine similarity → xếp hạng ba tài liệu.

**Output:** thông báo/giá trị in trên terminal, **không tạo file số liệu**. Không có training và không có cập nhật trọng số.

### [LAPTOP — HỌC] Xem bộ dữ liệu SciFact

```bash
python scripts/09_trace_dataset.py --download --samples 2
```

Lệnh này tải SciFact về thư mục `data/scifact/` trên **laptop**, in hai ví dụ có nhãn, số corpus documents, số truy vấn thuộc fit/dev, kiểm tra fit/dev có trùng query IDs hay không. Không huấn luyện mô hình.

### [PC — HỌC]: KHÔNG CẦN

### [PC — LƯU SỐ LIỆU]: KHÔNG CẦN

**Nếu bạn chỉ muốn tải SciFact một lần:** có thể chép thư mục `data/scifact/` từ laptop sang PC trước ngày 3. Nếu không sao chép, PC ngày 3 sẽ tự tải bản riêng bằng `--download`. Đây không phải là chạy trùng thí nghiệm; hai máy không dùng chung dữ liệu trên ổ cứng.

### Phải viết và nộp cho chính mình

`research_notes/D02_encoder_va_du_lieu.md`: (1) định nghĩa kho tài liệu, truy vấn, qrels; (2) chép 1 câu, token IDs, attention mask thật; (3) lập bảng `[B,L] → [B,L,H] → [B,D]`; (4) nêu khác nhau giữa toy model ngày 1 và Transformer thật ngày 2; (5) ghi fit/dev không trùng IDs.

**Hoàn thành khi:** phân biệt được dữ liệu đầu vào, vector mô hình dự đoán và nhãn ground truth. **Chưa có so sánh teacher/student đáng báo cáo.**

---

## NGÀY 3 — THỨ HAI 26/10/2026 · 3 GIỜ · ĐO TEACHER/STUDENT TRƯỚC KD

### Cần đọc

- BEIR: chỉ số nDCG@10 và Recall@10.
- MTEB: vì sao làm tốt truy xuất chưa đồng nghĩa làm tốt mọi tác vụ embedding: https://aclanthology.org/2023.eacl-main.148/

### [LAPTOP — HỌC]

Không chạy benchmark nặng. Tự tính nDCG@10 và Recall@10 bằng tay với 1 query và 3 vị trí xếp hạng; sau đó **đọc log do PC tạo**. Ghi câu hỏi: vì sao retrieval đòi vector chất lượng tốt?

### [PC — HỌC] Chạy 3 truy vấn, xem toàn bộ đường đi dữ liệu

```bash
python scripts/01_frozen.py --download --explain --split train --subset dev --limit-queries 3 --batch 8 --device cuda --out results/D03_HOC_frozen_3_truy_van.json
```

**Vì sao có `--explain` và 3 queries?** Để đọc chi tiết terminal; script vẫn mã hóa toàn bộ corpus SciFact (khoảng 5.000 documents) nhưng chỉ đánh giá 3 queries. **Kết quả 3 queries không được dùng để kết luận teacher/student tốt hơn.**

**Input:** corpus, queries, qrels từ SciFact và hai pretrained models mặc định MPNet (teacher) + MiniLM-L6 (student). **Output:** hai ma trận embeddings, thứ hạng documents, một số metrics mô tả. **Không huấn luyện, không optimizer, teacher/student đều giữ nguyên.**

### [PC — LƯU SỐ LIỆU] Chạy toàn bộ dev tự chia

```bash
python scripts/01_frozen.py --split train --subset dev --limit-queries 0 --batch 8 --device cuda --out results/D03_KET_QUA_frozen_dev.json
```

Script tự lưu:

- `results/D03_KET_QUA_frozen_dev.json`: nDCG@10, Recall@10, embedding dimension, số tham số, độ trễ CPU, thiết bị chạy.
- `results/D03_KET_QUA_frozen_dev_error_cases.json`: từng query ID, top-10 tài liệu và nhãn đúng.
- `data/cache/`: document embeddings đã mã hóa, giúp các lần đánh giá sau nhanh hơn. Khi checkpoint thay đổi nhưng cùng tên/path, cần `--no-cache` để tránh dùng vector cũ.

**Quan trọng:** dù `--device cuda`, chương trình vẫn nạp một bản model CPU riêng để đo độ trễ một truy vấn trên CPU; đó là phép đo phụ, không phải tốc độ GPU.

### Phải viết

`research_notes/D03_frozen_metrics.md`: bảng teacher vs student gồm model ID, số documents/queries, vector dimension, tham số, nDCG@10, Recall@10, CPU p50/p95 và 5 truy vấn bị xếp hạng kém. Chỉ chép số liệu từ JSON. Nếu teacher không hơn student, ghi “cần xem lại lựa chọn teacher/student”, **không ghi “KD đã thất bại”**.

**Hoàn thành khi:** có bảng kết quả frozen *toàn dev* trên PC, có file JSON và hiểu rõ nó đo điều gì.

---

## NGÀY 4 — THỨ BA 27/10/2026 · 1,5 GIỜ · ĐỐI CHỨNG BM25 VÀ MẪU ÂM

### Cần đọc

- Dense Passage Retrieval (DPR): https://aclanthology.org/2020.emnlp-main.550/
- SimCSE, học tương phản (contrastive learning): https://aclanthology.org/2021.emnlp-main.552/

### [LAPTOP — HỌC]

```bash
python scripts/07_toy_walkthrough.py --method sft --pause
```

Nhìn ma trận điểm `[B,B]`: vị trí đường chéo là query–positive document, các vị trí khác được dùng như mẫu âm (negative). Tính bằng tay softmax và cross-entropy của một hàng 2 phần tử. Chú ý: một tài liệu ngoài đường chéo đôi khi vẫn liên quan, tạo **mẫu âm sai (false negative)**.

### [PC — HỌC] Xem BM25 tính điểm như thế nào

```bash
python scripts/03_bm25.py --explain --split train --subset dev --limit-queries 3 --out results/D04_HOC_BM25_3_truy_van.json
```

Lệnh chạy CPU trên PC, không cần GPU. **BM25 không có teacher, student, neural embeddings hay KD.** Nó dựa vào từ xuất hiện trong query/document và tần suất từ để xếp hạng. Đây là đối chứng, không phải hướng nghiên cứu thay thế KD.

### [PC — LƯU SỐ LIỆU] BM25 trên toàn dev

```bash
python scripts/03_bm25.py --split train --subset dev --limit-queries 0 --out results/D04_KET_QUA_BM25_dev.json
```

Output chính: `results/D04_KET_QUA_BM25_dev.json` và `results/D04_KET_QUA_BM25_dev_ranked.json`.

So BM25 với teacher/student **chỉ khi cùng tập query IDs** (đều `train --subset dev --limit-queries 0`). Nếu BM25 tốt hơn, điều đó nói lên điều kiện retrieval dataset/method, **không phải lý do tự động bỏ nghiên cứu KD**.

### Phải viết

`research_notes/D04_BM25_doi_chung.md`: BM25 là gì, khác semantic retrieval ở đâu; supervised CE học gì từ positive/negative; 1 phép tính softmax/CE viết tay; bảng BM25 vs teacher vs student trên cùng dev.

**Hoàn thành khi:** có một đối chứng không KD được chạy và lưu trên PC, và hiểu vì sao đối chứng giúp đánh giá khoa học.

---

## NGÀY 5 — THỨ TƯ 28/10/2026 · 1,5 GIỜ · HÌNH HỌC VÀ KD QUAN HỆ

### Cần đọc

- Relational Knowledge Distillation (RKD): https://openaccess.thecvf.com/content_CVPR_2019/html/Park_Relational_Knowledge_Distillation_CVPR_2019_paper.html
- Similarity-Preserving KD: https://openaccess.thecvf.com/content_ICCV_2019/html/Tung_Similarity-Preserving_Knowledge_Distillation_ICCV_2019_paper.html

### [LAPTOP — HỌC] Mô phỏng relational KD

```bash
python scripts/07_toy_walkthrough.py --method relation_kd --pause
```

Nhìn khác nhau giữa **khớp từng tọa độ vector** với **khớp quan hệ giữa các văn bản**. Tự tính:

\[
R_T=E_TE_T^\top,\quad R_S=E_SE_S^\top
\]

Dù teacher 4 chiều và student 2 chiều trong toy, `R_T` và `R_S` vẫn cùng kích thước `[B,B]`. Chứng minh nếu quay trực giao embeddings thì quan hệ cosine không đổi.

### [PC — HỌC VÀ LƯU DIAGNOSTIC SƠ BỘ]

```bash
python scripts/05_geometry_probe.py --device cuda --limit 30 --explain --out results/D05_KET_QUA_hinh_hoc_30.json
```

**Vì sao gộp hai vai trò ở đây?** Lệnh `--explain` vừa in cách tính để bạn hiểu, vừa tự lưu JSON. Bạn được **lưu làm số liệu mô tả sơ bộ**, nhưng 30 queries và một cặp teacher/student chưa chứng minh nguyên nhân hay novelty.

**Input:** cùng 30 văn bản của dev → teacher và student frozen → normalized embeddings. **Output:** CKA (mức tương đồng biểu diễn), MSE của các ma trận cosine và Spearman trên thứ tự cặp độ tương đồng. **Không huấn luyện student.**

Nếu muốn một phép đo ít phụ thuộc 30 văn bản đầu tiên, sau khi hiểu mã hãy chạy full dev sample với `--limit 0` **không phù hợp** ở script này (cần ít nhất 4 texts và code lấy `selected[:args.limit]` nên 0 lấy danh sách rỗng). Hãy chọn số dương, ví dụ `--limit 80`, và ghi rõ `n_texts` từ JSON.

### Phải viết

`research_notes/D05_hinh_hoc.md`: ba điểm A/B/C và ma trận quan hệ, ý nghĩa CKA/Gram MSE/Spearman, một dòng số liệu từ JSON PC, sự khác nhau giữa Gram-MSE trong prototype và RKD gốc (RKD dùng distance/angle).

**Hoàn thành khi:** bạn hiểu quan hệ giữa các vector vẫn có thể so sánh được dù số chiều khác nhau, và có kết quả diagnostic có ghi hạn chế.

---

## NGÀY 6 — THỨ NĂM 29/10/2026 · 2,5 GIỜ · KD THEO VECTOR ĐẦU RA VÀ CHỌN MÔ HÌNH

### Cần đọc

- Reimers & Gurevych, Embedding Knowledge Distillation (2020): https://aclanthology.org/2020.emnlp-main.365/
- LEAF (ACL 2026): https://aclanthology.org/2026.acl-long.2008/

### [LAPTOP — HỌC] Chạy output-MSE KD trên mô hình đồ chơi

```bash
python scripts/07_toy_walkthrough.py --method output_mse --pause
```

**Input:** teacher vectors 4 chiều, student vectors 2 chiều. **Bước quan trọng:** một phép chiếu có tham số (projection) biến vector của student 2 chiều thành 4 chiều để so trực tiếp với teacher. **Output:** MSE, loss tổng, gradient và trọng số student sau cập nhật.

Bạn cần tự giải thích vì sao `[B,2]` không thể trừ trực tiếp `[B,4]`, projection được huấn luyện hay không, và khi lưu model thì projection có ảnh hưởng tới kích thước student không.

### [PC — HỌC]: KHÔNG BẮT BUỘC

Nếu muốn xem kiến trúc model MiniLM-L12 ngoài các mô hình ban đầu, có thể dùng `08_trace_real_encoder.py` với đúng tên checkpoint. Không cần chạy lại toàn bộ token tracing nếu thời gian hạn chế.

### [PC — LƯU SỐ LIỆU] Đánh giá một compact student khác (chỉ sau khi đã có D03)

```bash
python scripts/01_frozen.py --split train --subset dev --limit-queries 0 --models sentence-transformers/all-MiniLM-L12-v2 --batch 8 --device cuda --out results/D06_KET_QUA_MiniLM_L12_dev.json
```

Lệnh này mã hóa và xếp hạng SciFact bằng một checkpoint nhỏ khác, lưu JSON và error cases. Không huấn luyện. Đây là khảo sát **lựa chọn cặp teacher/student**, không phải thử một công thức KD mới. Nếu model tải không được hoặc không đủ thời gian, ghi rõ “chưa chạy” và đưa vào buổi sau, không điền số liệu giả.

### Phải viết

`research_notes/D06_chon_cap_mo_hinh.md`: bảng ba model (MPNet, MiniLM-L6, MiniLM-L12) gồm số tham số, chiều embedding, nDCG, độ trễ; ghi thiếu ở ô chưa chạy. Giải thích vì sao *teacher lớn hơn chưa chắc tốt hơn trên task này*, và vì sao projection thay đổi kiến trúc student.

**Hoàn thành khi:** biết lý do chọn teacher/student pair cho KD, hoặc biết rõ bằng chứng còn thiếu để chọn.

---

## NGÀY 7 — THỨ SÁU 30/10/2026 · 4 GIỜ · HUẤN LUYỆN STUDENT THẬT LẦN ĐẦU

### Cần đọc

- DPR và SimCSE về supervised contrastive / cross-entropy.
- TALAS về student capacity và tối ưu hóa: https://aclanthology.org/2026.acl-long.1509/

### [LAPTOP — HỌC]

Mở `scripts/02_train.py` và đọc theo 9 đoạn: `load_scifact` → tạo cặp query/document → lấy ngẫu nhiên một batch → student tokenization → student forward → similarity matrix → cross entropy → gradient → AdamW → lưu checkpoint. **Không train model lớn trên laptop trong ngày này**.

Trước khi xem log PC, viết ra dự đoán cho batch 2: hai query embeddings và hai document embeddings có shape `[2,384]`, score matrix `[2,2]`, nhãn đúng `[0,1]`. Sau đó đối chiếu output thật.

### [PC — HỌC] Quan sát CHÍNH XÁC MỘT BƯỚC huấn luyện

```bash
python scripts/02_train.py --method sft --steps 1 --batch 2 --explain --explain-steps 1 --out results/D07_HOC_SFT_1_buoc
```

**Input:** hai cặp query–relevant document từ phần `fit` của SciFact. **Mô hình:** MiniLM-L6 student. **Không nạp teacher** khi `--method sft`. **Output terminal:** token IDs, ma trận `[2,2]`, xác suất softmax, loss, gradient, độ thay đổi tham số và thông báo lưu checkpoint.

**Có tạo file** `results/D07_HOC_SFT_1_buoc/`, nhưng chỉ là checkpoint minh họa cho việc học, **không phải mô hình được đánh giá nghiên cứu**.

### [PC — LƯU CHECKPOINT HUẤN LUYỆN SƠ BỘ] Hai biến thể SFT

```bash
python scripts/02_train.py --method sft --steps 20 --batch 4 --seed 42 --out results/D07_SFT_20_buoc
python scripts/02_train.py --method sft --projection-head --projection-dim 768 --steps 20 --batch 4 --seed 42 --out results/D07_SFT_projection_20_buoc
```

**Hai thư mục đầu ra**, mỗi thư mục có:

```text
results/D07_.../
├── student/         ← model/trọng số student mới
├── run.json         ← model ID, cấu hình, thời gian, số pairs, bộ nhớ GPU
└── train_log.json   ← supervised loss theo step
```

**Phân biệt rõ:** đây là **checkpoints của phép thử kỹ thuật 20 bước**, không phải kết quả khoa học cho thấy SFT hiệu quả hay KD không hiệu quả. Các scripts này chỉ lưu training losses. Để có retrieval metric của checkpoint cần chạy `01_frozen.py` riêng trên `--models` trỏ tới thư mục `student/` và cùng held-out dev; tốt nhất thực hiện sau khi pipeline ổn định, không phải bước bắt buộc trong buổi đầu.

### Phải viết

`research_notes/D07_huan_luyen_SFT.md`: ghi một cặp query/document thật, IDs/mask, tensor shapes, loss trước/sau bước, gradient norm, tham số student thay đổi bao nhiêu, đường dẫn checkpoints, peak VRAM, lỗi gặp phải. Giải thích vì sao **SFT không phải KD** và vì sao cần SFT làm baseline để đo tác dụng của teacher về sau.

**Hoàn thành khi:** student thật đã được cập nhật và lưu đúng, bạn biết từng phép toán nào đã tạo ra update đó; không cần khẳng định chất lượng retrieval tăng.

---

## 4. NGÀY NÀO RA SỐ LIỆU NGHIÊN CỨU, NGÀY NÀO CHỈ HỌC?

| Ngày | Cái có thể đưa vào bảng tiến độ | Được xem là chứng minh KD tốt hơn không? |
|---|---|---|
| 1 | 2 log mô hình đồ chơi + bản giải thích | **Không** — dữ liệu tự tạo |
| 2 | Token IDs/model modules + hiểu SciFact | **Không** — không benchmark |
| 3 | **Frozen teacher/student full-dev JSON** | **Không** — mới là baseline trước KD |
| 4 | **BM25 full-dev JSON** | **Không** — đây là đối chứng retrieval |
| 5 | **Geometry diagnostic JSON** | **Không** — phân tích cấu trúc, chưa chứng minh nguyên nhân |
| 6 | **Alternative student full-dev JSON** (nếu chạy) | **Không** — khảo sát lựa chọn model pair |
| 7 | **Student SFT checkpoints + log huấn luyện** | **Không** — 20 bước là smoke test, chưa đo KD |

**Tuần 2** mới bắt đầu trên PC với `output_mse`, `score_kd`, `relation_kd` **mỗi method chạy một bước có `--explain` để học trước**, sau đó cùng protocol training đủ tốt và evaluation trên dev. Khi có kết quả từ các checkpoint thật, chúng ta mới phân tích transfer success/failure.

---

## 5. LỖI THƯỜNG GẶP VÀ CÁCH ĐỌC

| Hiện tượng | Bạn cần hiểu hoặc kiểm tra gì? |
|---|---|
| `ModuleNotFoundError` | Bạn đang dùng sai Python environment hoặc chưa cài `requirements.txt` trên đúng máy. |
| PC có card nhưng `torch.cuda.is_available()==False` | Kiểm driver và bản PyTorch CUDA; chạy `nvidia-smi` chưa đủ. |
| `CUDA out of memory` | Hạ `--batch` xuống 2, đóng các ứng dụng dùng GPU, không tăng độ dài chuỗi tùy ý. |
| Không thấy `data/scifact` trên PC | Laptop và PC có thư mục riêng; tải lại bằng `--download` hoặc chép dữ liệu. |
| Student 384-D khác teacher 768-D | Bình thường. Output KD cần projection; score/relational KD có thể so các ma trận `[B,B]` cùng kích thước. |
| Loss KD rất nhỏ | Kiểm reduction của MSE, hệ số λ và gradient contribution trước khi kết luận KD yếu. |
| Train loss giảm nhưng retrieval không tăng | Có thể overfit, data thiếu, teacher signal không phù hợp, false negatives, hoặc số bước quá ít; chưa phải novel research gap. |
| Dùng checkpoint mới nhưng điểm vẫn giống cũ | Kiểm đường dẫn checkpoint và `--no-cache`: không dùng document embeddings cũ khi đã cập nhật weights. |
| `--limit 0` trên `05_geometry_probe.py` | Không dùng: script đó lấy `selected[:limit]` và yêu cầu tối thiểu 4 câu. Dùng số dương như 30/80. |
| `--pause` và chuyển hướng ra file | Nếu dùng `--pause`, chạy tương tác; muốn lưu log tự động thì chạy lại **không** có `--pause`. |

## 6. HỌC CODE THEO THỨ TỰ, ĐỪNG NHẢY VÀO FILE TRAIN ĐẦU TIÊN

`07_toy_walkthrough.py` → `08_trace_real_encoder.py` → `09_trace_dataset.py` → `common.py` → `01_frozen.py` → `03_bm25.py` → `05_geometry_probe.py` → `02_train.py` → `04_diagnose.py`.

Muốn hiểu lý do có công thức nào, mở `docs/NGUON_GOC_CONG_THUC.md`. Muốn hiểu thuật ngữ, mở `docs/TU_DIEN_VI_EN.md`. Tên chính thức của paper giữ nguyên bằng tiếng Anh để bạn tìm đúng tài liệu gốc, còn phần giải thích trong lịch và sản phẩm cần viết đều dùng tiếng Việt.

**Một câu để không nhầm:** **Laptop = hiểu; PC chạy `--explain` = hiểu bằng mô hình thật; PC chạy full dev/train và lưu = tích lũy dữ liệu nghiên cứu.**
