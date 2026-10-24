# GR2 — HƯỚNG DẪN HAI KIỂM TRA CUỐI TRƯỚC KHI TỔNG HỢP BÁO CÁO

**Ngày soạn:** 25/10/2026. **Môi trường:** Windows CMD, thư mục `.\retrieval`, môi trường `.venv`, RTX 3060.

**Mục tiêu:** khép lại hai câu hỏi phát sinh từ thực nghiệm 20 steps trước khi gửi toàn bộ ZIP dự án; không phải tạo ngay một phương pháp KD mới.

## A. Cài đặt

Giải nén gói ZIP vào `.\retrieval\`, sao cho hai file mới nằm ở:

```
.\retrieval\scripts\14_audit_checkpoints.py
.\retrieval\scripts\15_audit_kd_gradients.py
```

Các file `01_frozen.py`, `02_train.py`, `common.py` và toàn bộ kết quả cũ **giữ nguyên**. Cả hai script KHÔNG gọi `optimizer.step()` hay `model.save()`.

Mở **CMD**:

```cmd
cd /d .\retrieval
.venv\Scripts\activate
python scripts/14_audit_checkpoints.py --help
python scripts/15_audit_kd_gradients.py --help
```

### Kiểm tra 1 — SFT+projection và Output MSE có thực sự khác nhau?

**PC — LƯU KẾT QUẢ KIỂM TOÁN** (KHÔNG TRAIN):

```cmd
python scripts/14_audit_checkpoints.py --sft results/D07_sft20_projected/student --kd results/W2_output_mse20/student --sft-errors results/D07_sft20_error_cases.json --kd-errors results/W2_kd20_error_cases.json --n-queries 12 --n-docs 64 --device cuda --out results/D08_AUDIT_output_mse
```

**Sinh file:**

```
results\D08_AUDIT_output_mse.json
results\D08_AUDIT_output_mse.md
```

**Đầu vào:** hai folder checkpoint đã train, dữ liệu SciFact, hai file per-query result. **Đầu ra:** trọng số có khác không; embedding trên cùng câu có khác không; cosine query–document có khác không; top-10 trên tập mẫu và full dev (nếu có file per-query) có khác không.

**Cách đọc:**

- `changed_tensors > 0`: các tham số không hoàn toàn giống nhau. Điều này **không** chứng minh KD giúp retrieval.
- `query_embeddings.rmse > 0`: cùng input nhưng vector đầu ra khác nhau. Nếu bằng 0 trong sai số tính toán, điều tra xem checkpoint KD có thực sự khác.
- `full_dev_rankings.changed_top10_order = 0` nhưng weights khác: sự thay đổi chưa làm đảo thứ tự top-10; nDCG hoàn toàn có thể giống nhau.
- `changed_ndcg10 = 0`: nghĩa là nDCG của tất cả query bằng nhau, **không phải** toàn bộ vector/weights đều bằng nhau.

**Giới hạn:** script chỉ encode một mẫu nhỏ query/doc để đo sai khác liên tục; riêng phép đối chiếu top-10 full dev dùng file đánh giá đã có, không chạy retrieval benchmark mới. Nếu file `..._error_cases.json` bị đổi tên, sửa đúng đường dẫn đầu vào, không tự đổi tên file gốc.

### Kiểm tra 2 — Gradient teacher/KD có đóng góp bao nhiêu?

**PC — LƯU KẾT QUẢ KIỂM TOÁN** (KHÔNG TRAIN):

```cmd
python scripts/15_audit_kd_gradients.py --method score_kd --checkpoint results/W2_score_kd20/student --batch 4 --seed 42 --device cuda --out results/D08_GRAD_score_kd
python scripts/15_audit_kd_gradients.py --method relation_kd --checkpoint results/W2_relation_kd20/student --batch 4 --seed 42 --device cuda --out results/D08_GRAD_relation_kd
python scripts/15_audit_kd_gradients.py --method output_mse --checkpoint results/W2_output_mse20/student --batch 4 --seed 42 --device cuda --out results/D08_GRAD_output_mse
```

**Sinh sáu file:** `.json` và `.md` tương ứng với ba lần chạy. Mỗi lần script lấy một batch **từ tập fit/train**, forward qua student checkpoint và teacher frozen, tính hai gradient tách biệt bằng `torch.autograd.grad`; **không cập nhật bất kỳ trọng số nào**.

Các dòng chính:

```
||grad Lsup||: ...
||lambda grad Lkd||: ...
norm ratio: ...
gradient cosine: ...
group: base_encoder {...}
group: projection_head {...}
```

Công thức:

\[
L_{total}=L_{sup}+\lambda L_{KD},\quad \lambda=0.5
\]

\[
r=\frac{\|\lambda\nabla_\theta L_{KD}\|_2}{\|\nabla_\theta L_{sup}\|_2}
\]

- `norm ratio` (**tỷ số độ lớn gradient**): KD tác động lớn/nhỏ so với supervised loss trên batch này.
- `gradient cosine` (**cosine góc giữa hai gradient**): gần +1 = hai tín hiệu cập nhật gần cùng hướng; gần −1 = xung đột; gần 0 = gần trực giao. Không suy luận nhân quả retrieval từ một batch.
- Với `output_mse`, đọc **cả nhóm `projection_head` và `base_encoder`**; đôi khi gradient chủ yếu tập trung vào projection, không truyền mạnh vào encoder.

**Hạn chế:** script tính lại đúng họ công thức trong bản starter `02_train.py` đang dùng. Nếu mã `02_train.py` trên PC của bạn đã được chỉnh sâu về loss, gradient script cần được đối chiếu với ZIP đầy đủ trước khi coi là kiểm toán chính xác. `student.train()` khiến dropout được bật, nên con số gradient có thể thay đổi ít giữa những lần chạy; `seed=42` giữ khả năng tái lập ở mức tốt nhất trong điều kiện này.

### Sau khi hoàn thành — ĐỪNG chạy thêm một loạt 100/500/1000 steps vội

Đầu tiên xem báo cáo:

```cmd
set PYTHONIOENCODING=utf-8
type results\D08_AUDIT_output_mse.md
type results\D08_GRAD_score_kd.md
type results\D08_GRAD_relation_kd.md
type results\D08_GRAD_output_mse.md
```

**Gửi toàn bộ project ZIP** trong đó có 8 file kiểm toán mới, các file JSON `D07_sft20.json`, `W2_kd20.json`, log, source, frozen/BM25/geometry và báo cáo tổng hợp.

## B. Lưu trữ ZIP sạch và bảo mật

Có thể gửi mã nguồn và `results` dưới dạng ZIP, nhưng trước tiên kiểm tra và loại bỏ `.venv`, `data/cache` lớn, cache Hugging Face, mật khẩu/API token, tệp `.env`, `.git`, mô hình weights cồng kềnh nếu dung lượng lớn. Nếu bỏ checkpoint weights, **giữ `run.json`, `train_log.json`, `modules.json` và toàn bộ eval JSON/per-query logs**, kèm ghi chú rằng không thể thực hiện kiểm toán lại weights từ ZIP. Để kiểm tra checkpoint thực sự, nên giữ tối thiểu 2 checkpoint SFT+projection và output_mse hoặc lưu phần audit đã chạy.

**Không xóa bản dự án gốc.** ZIP gửi là bản sao dùng để đối chiếu và tạo báo cáo.
