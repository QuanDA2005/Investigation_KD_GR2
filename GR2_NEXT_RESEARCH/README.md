# GR2 next research — tiếp tục từ đây

Đọc `../GR2_STATUS.md` và `REPORT_2026-11-28.md` trước. Thư mục này bổ sung artifacts, không thay bộ Work2. Kết luận hiện tại: chưa đủ bằng chứng cho một thuật toán KD mới. Phân biệt rõ index-width compression, storage precision, encoder compression.

## Tài liệu và nguồn

`survey_lab.md`, `survey_external.md`, `sources_lab.json`, `sources_external.json`: survey ngày28/11/2026, nguồn primary và mức đọc/version; appendix coverage cho matrix cũ. `EXPERIMENT_DESIGN.md`: H1/H2/H3, causal controls, tensor shapes, loss/gradient. `scope_audit.json`: phạm vi, ZIP/hash và file thiếu. `history_available.json` + hai `attachment_*`: chat5turn và transcript được trả về; không phải toàn bộ lịch sử.

## Artifacts thật

- `diagnostics_v2/`: primary completed H1/H2; `manifest.json`, `h1_compression.json`, `h1_supervised_comparison.json`, `h2_rescue.json`, perqueryJSONL, packed payloads. v1 giữ nguyên, superseded vì thiếu một số breakdown/comparison.
- `pool_ablation_v1/`:24trained64Dprojection weights,2pool arrays,design_before_run.json,summary.json,per_query.jsonl. Kiểm `status=complete`; không coi directory tồn tại là run thành công. Integer doc indices trong perquery factorial ánh xạ về sorted corpus docIDs.
- Logs tests:13existing trong `existing_tests_2026-11-28.log`,9diagnostic trong `diagnostic_tests_final.log`,2pool trong `pool_tests.log`; lệnh dưới cho phép chạy lại tests ra stdout. `round_verification.json` ghi kiểm tra cuối toàn bộ originals và training artifacts.

## Lệnh chạy từ PowerShell

Môi trường đã thực chạy: Python3.14.6, torch2.14.1+cpu, numpy2.5.1; CUDA unavailable. Không tải model, không cài package. Dùng NumPy/Torch hiện có. Các outputs phải là tên mới; không chạy lại audit_scope.py nguyên trạng vì các bản attachment/audit đã tồn tại.

```powershell
Set-Location .
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OMP_NUM_THREADS='4'
$env:OPENBLAS_NUM_THREADS='4'
$env:PYTHONPATH='.\GR2_Work'
$env:TEMP='.\GR2_NEXT_RESEARCH\test_temp'
$env:TMP=$env:TEMP
python -B -m unittest discover -s GR2_Work\tests -v
python -B -m unittest discover -s GR2_NEXT_RESEARCH -p test_diagnostics.py -v
python -B -m unittest discover -s GR2_NEXT_RESEARCH -p test_pool_ablation.py -v
python -B GR2_NEXT_RESEARCH\diagnostic_suite.py --out .\GR2_NEXT_RESEARCH\diagnostics_user_new --threads 4 --benchmark 40
python -B GR2_NEXT_RESEARCH\summarize_diagnostics.py --run .\GR2_NEXT_RESEARCH\diagnostics_user_new
python -B GR2_NEXT_RESEARCH\train_pool_ablation.py --out .\GR2_NEXT_RESEARCH\pool_user_new --seeds 42,73,101 --epochs 2
```

Diagnostic có process audit hook từ chối official test qrels. Factorial chỉ gọi loaderdev. Tests cũ có đường test trên **fixture nhỏ** trong test_temp, không chấm official test. Không cung cấp lệnh official test trong handover này vì thiết kế confirm chưa khóa.

## Đọc metric đúng

H1 gần256byte/vector không bằng matched toàn bộRAM/index: mean/W/scale tính riêng. INT8/FP16 decode vềFP32 scan, resident reconstruction còn giữRAM; latency loại encoder/document preprocessing/I/O. H2 là TFIDF128 lexicalproxy, khôngBM25. Coverage/oracle có nhãn là upper bound, không deployable model hoặc KD. Factorial chỉ họcW, encoder/teacher không đổi;24runs không phải24encoder training.

CI bootstrap theo query conditional on tested seeds; dev đã exploratory nhiều lần; chưa có multiple-comparison confirm, corpus thứhai hay test độc lập. Lưu kết quả âm cùng kết quả dương. Đừng dùng dòng fulltext ở matrix cũ để suy current version đã kiểm: xem source mới.

## Input cần người dùng bổ sung đúng phạm vi

Các ZIP/PDF thiếu liệt kê tại `../GR2_STATUS.md` và `scope_audit.json`. Nếu muốn reproduce historical BM25/frozen encoders hoặc train encoder, cung cấp các file đó vào `.` hoặc attach trực tiếp; không cấp quyền toànổ. Pristine cache chỉ chạy fit-only screen khi metadata/fingerprint/revision đã xác minh. Không mặc định lấy model cache ở thư mục khác.
