# GR2 · Nén embedding để truy hồi bằng chứng SciFact

Ưu tiên đọc [câu chuyện bảo vệ, pipeline và tiêu chí dừng](docs/METHOD.md). Câu hỏi của thí nghiệm là liệu ưu tiên **cặp chứa bằng chứng bị PCA đảo thứ tự quanh hạng 10** có giúp MiniLM 64D giữ bằng chứng ở top 10 tốt hơn đối chứng cùng số cặp hay không.

## Hồ sơ nghiên cứu

| Tài liệu | Nội dung |
|---|---|
| [Tiến độ và kết quả đã chạy](docs/PROGRESS.md) | CPU, fit screen, ý nghĩa của kết quả và tình trạng GPU |
| [Audit dự án GR2](docs/GR2_AUDIT.md) | ZIP, code cũ, loss đang chạy, data, rankings, checkpoint và giới hạn |
| [Phân tích paper của lab](docs/LAB.md) · [Literature matrix lab](docs/MATRIX_LAB.md) | Sáu PDF người dùng đưa, GitHub PGA-KD, công trình liên quan thêm và bảng tra nguồn |
| [Phân tích ngoài lab](docs/EXTERNAL.md) · [Literature matrix ngoài lab](docs/MATRIX_EXTERNAL.md) | Phạm vi tìm kiếm, công trình gần nhất, pipeline/loss/gradient và luận cứ novelty |
| [Phương pháp GR2](docs/METHOD.md) | Năm hướng, hướng được chọn, phương trình, ví dụ và tiêu chí bác bỏ |

## Chạy trên Windows RTX 3060

Giải nén bản Work và mở PowerShell ở thư mục này. Python 3.11 hoặc 3.12 là môi trường đề xuất cho setup mới. Có thể dùng Python cũ của GR2 nếu NumPy, torch và Sentence Transformers đã hoạt động. Ví dụ cài wheel CUDA 12.6 của PyTorch 2.7.1 cho Python 3.12. Chọn wheel theo driver hiện có và kiểm tra CUDA trước khi encode. [PyTorch, lệnh cài theo phiên bản](https://pytorch.org/get-started/previous-versions/)

~~~powershell
py -3.12 -m venv .venv
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
& $py -m pip install -r .\requirements.txt
& $py -c "import torch; print(torch.__version__, torch.cuda.is_available())"
& $py -m pip freeze | Set-Content .\environment.txt
.\scripts\Run-GR2.ps1 -Mode Check -Python $py
~~~

Nếu PowerShell chặn script của ZIP đã tải về, dùng các lệnh Python tương ứng ở dưới hoặc mở script sau khi đã xem nội dung. Nếu CUDA thiếu, dùng encoder CPU hoặc cache model local. Nếu batch encode không vừa bộ nhớ GPU, thử batch 8. Có thể để projection chạy CPU ngay cả khi encode bằng RTX.

### 1. Chuẩn bị data và cache

Từ ZIP **GR2_FULL_REVIEW.zip** sẵn có, script trích đúng bốn file BEIR SciFact vào runtime/scifact và giữ cấu trúc qrels. Cũng có thể bỏ qua Extract và truyền Data trỏ vào thư mục đã giải nén chứa corpus.jsonl, queries.jsonl và qrels.

~~~powershell
.\scripts\Run-GR2.ps1 -Mode Extract -Python $py -Archive 'archives\GR2_FULL_REVIEW.zip'
.\scripts\Run-GR2.ps1 -Mode Cache -Python $py -EncodeDevice cuda -EncodeBatch 16
~~~

Mặc định cache là runtime/minilm.npz. Lần đầu encode cần model trên Hugging Face hoặc thư mục checkpoint local. Tham số Model nhận ID hoặc path. Tham số Revision nhận commit SHA của repo model. Dùng LocalOnly khi làm offline. Log lưu revision được resolve nếu loader trả về. Nên giữ nguyên cache cho toàn bộ experiment.

[MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [MPNet model card](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) · [Tùy chọn SentenceTransformer](https://sbert.net/docs/package_reference/sentence_transformer/model.html)

MPNet là nhánh đối chiếu tùy chọn. Nếu dùng, tạo cache này **trước** lượt dev và dùng lại cùng cache khi khóa test.

~~~powershell
.\scripts\Run-GR2.ps1 -Mode Cache -Python $py -Cache .\runtime\mpnet.npz -Model sentence-transformers/all-mpnet-base-v2 -EncodeDevice cuda -EncodeBatch 8
~~~

### 2. Fit screen và dev

~~~powershell
.\scripts\Run-GR2.ps1 -Mode Screen -Python $py -Out .\runs\fit_screen_minilm
.\scripts\Run-GR2.ps1 -Mode Dev -Python $py -Out .\runs\dev_minilm
.\scripts\Analyze-GR2.ps1 -Python $py -Run .\runs\dev_minilm -Out .\runs\dev_minilm_errors_w64.json
~~~

Đọc counts trong fit_screen.json trước khi quyết định chạy matrix dev. Ngưỡng ở 64D là ≥25 fit queries có gold-inside flip và ≥15 fit queries có mask khác control relevance_rank. Nếu không qua, ghi nhận tín hiệu hiếm. Vẫn có thể chạy dev cho mục đích mô tả, với nhãn exploratory. Matrix mặc định có 64/128D và seeds 42/73/101 với cùng 15 epochs. Thêm MPNetCache ở lệnh dev và test nếu đã chọn nhánh MPNet.

### 3. Official test sau khi đã khóa

~~~powershell
.\scripts\Run-GR2.ps1 -Mode Test -Python $py -Lock .\runs\dev_minilm\manifest.json -Out .\runs\test_minilm
~~~

Giữ nguyên Data, Cache, MPNetCache, Widths, Seeds, Epochs và ProjectDevice từ dev. Nếu chạy trực tiếp bằng Python, giữ cả threads và các hyperparameters. Lock kiểm tra checksum data/cache/code và phiên bản môi trường trước khi đọc qrels test. Official test giữ 300 queries. Fit giữ 640 và dev còn 165 sau loại bốn bản trùng nội dung. Thiết kế này để một lần confirm sau khi đã chốt. Không thêm lựa chọn theo metric test.

### Các lệnh Python tương đương

~~~powershell
& $py .\gr2_data.py --zip 'archives\GR2_FULL_REVIEW.zip' --out .\runtime\scifact
& $py .\cache_embeddings.py --data .\runtime\scifact --out .\runtime\minilm.npz --device cuda
& $py .\run_experiment.py --data .\runtime\scifact --cache .\runtime\minilm.npz --out .\runs\screen --screen
& $py .\run_experiment.py --data .\runtime\scifact --cache .\runtime\minilm.npz --out .\runs\dev
& $py .\run_experiment.py --data .\runtime\scifact --cache .\runtime\minilm.npz --out .\runs\test --stage test --lock .\runs\dev\manifest.json
~~~

## Đọc file kết quả

- manifest.json xác nhận run hoàn tất và ghi provenance. settings.json được tạo ngay đầu run. Nếu một run dừng sớm thì giữ thư mục để chẩn đoán và chạy lại với Out mới.
- w64/summary.json có mean, từng seed, nDCG/Recall/Hit, top-10 fidelity, paired contrasts, lỗi quanh cutoff, mất/được gold và payload. 64D là endpoint chính. 128D là sensitivity.
- w64/seed_42/diagnostics.json có per-epoch CE/KD, thời gian fit, CUDA peak allocated khi chạy trên GPU, gradient batch đầu, và latency p50/p95 của projection, score/copy và sort. Benchmark exact single-query gồm time copy scores về CPU và CPU sort. Encode dùng batch-1 đo riêng trong cache metadata. Index bytes là vector payload float32.
- w64/seed_42/queries.jsonl có query ID, top docs, gold mất/thêm và cờ number/negation. Script phân tích lỗi so các query theo seed, gom slice và xuất ca tăng/giảm lớn để mở lại claim/abstract theo IDs.
- w64/seed_42/projection_weights.npz gồm input_mean và ma trận của từng arm. Áp dụng normalize((x − input_mean) @ W) cho cả query và document.
- logs chứa audit và các lượt CPU kiểm chứng được. Không có model weights hay SciFact data trong ZIP.

### Smoke test CPU trên dữ liệu thật bằng TF–IDF

Một vector lexical từ TF–IDF→TruncatedSVD giúp kiểm tra toàn bộ đường đọc dữ liệu, train và export kết quả khi không có weights pretrained. Các metric từ cache này minh họa workflow và mang nhãn lexical diagnostic. Kết quả dense cần cache MiniLM/MPNet thật.

~~~powershell
& $py .\cache_embeddings.py --data .\runtime\scifact --out .\runtime\lexical128.npz --lexical-smoke 128
& $py .\run_experiment.py --data .\runtime\scifact --cache .\runtime\lexical128.npz --out .\runs\lexical --widths 32,64 --seeds 42,73 --epochs 2 --benchmark 20
~~~

### Tái tạo diagnostic dense CPU bằng checkpoint lịch sử

Hai ZIP cũ chứa đủ dữ liệu, tokenizer và checkpoint SFT. Lệnh sau không cần truy cập model hub. Replay có thể mất vài phút. Dùng output mới cho mỗi lượt.

~~~powershell
& $py .\logs\archived_checkpoint_screen.py --full-review 'archives\GR2_FULL_REVIEW.zip' --checkpoint-archive 'archives\GR2_PROJECT_FOR_REVIEW.zip' --out .\runtime\archived_pca.json --data-dir .\runtime\scifact --cache .\runtime\archived_sft20.npz
& $py .\run_experiment.py --data .\runtime\scifact --cache .\runtime\archived_sft20.npz --out .\runs\archived_screen --screen
& $py .\run_experiment.py --data .\runtime\scifact --cache .\runtime\archived_sft20.npz --out .\runs\archived_dev --widths 64 --seeds 42,73 --epochs 2 --benchmark 24
~~~

