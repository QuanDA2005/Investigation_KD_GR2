# GR2 — Code thực nghiệm nén encoder và chọn dữ liệu hồi phục

29/11/2026, version1. Đây là **thực nghiệm encoder thật từ text**, khác projection/index code cũ. Đọc `PAPER_TO_EXPERIMENT_VI.md` để có mạch paper→hypothesis→controls; `DESIGN.md` ghi protocol và giới hạn.

## Ta đang thử điều gì?

Sau khi bỏ tầng, model đổi dự đoán. Có thay đổi làm model sai đi, cũng có thay đổi làm đúng hơn. Câu hỏi là **ưu tiên học lại những mẫu thực sự bị nén làm hỏng có hơn chọn mẫu khó hoặc chọn những chỗ thay đổi nhiều không?** PASER/RMC/DMU đã rất gần; chưa claim một thuật toán mới. Code dùng losses CE/KL sẵn có để tách data selection, supervision và teacher transfer.

Teacher khoảng355M; full student125M; nén thật bằng giữ6/8tầng thay vì12, student khoảng82–96M. Shapes `[batch,length]`→encoder `[batch,length,768]`→classifier `[batch,3]`. AdamW cập nhật toàn student, có gradient/tensor-delta check. Không phải học một phép chiếu vector.

## Máy nào đang chạy?

Máy Work hiện quan sát Intel Iris Xe, RAM16GB, không CUDA. History cũ nhắc RTX3060 12GB, chưa thấy trên máy hiện tại. CPU dùng môi trường riêng `.venv_cpu`; GPU dùng `.venv_gpu` riêng, không sửa môi trường cũ. `RUNTIME_CHECK.json` giữ quan sát/lỗi thực tế. Không tự thay driver hay paging settings.

Các file `cpu_pilot_cache/`, `cpu_screen_cache/`, `studies/cpu_public_checkpoint_pilot_v1/` là **pilot public-checkpoint**: upstream checkpoints đã học SNLI/MNLI, nên số dev không là clean generalization evidence. Chúng kiểm feasibility/implementation và gợi ý lỗi. Trạng thái thật đọc `result.json`, `SUMMARY.json`, `RESULTS.md`, không suy run đã xong từ việc có folder.

## Chạy GPU trên PC RTX3060 12GB

Lệnh gọn sau khi đọc script: `./CHAY_GPU.ps1`. Nó cài môi trường riêng, tải assets, chạy tests rồi chạy clean pilot8recovery arms và tạo bảng. Dùng `-SkipSetup` khi môi trường đã chuẩn bị, hoặc `-ContinuationControls` ngay từ study mới để thêm8full-model controls. Không chạy wrapper này trên máy Intel Iris hiện tại; CUDA check sẽ dừng training.

PowerShell tại folder này, dùng Python3.11 trở lên (CPU đã kiểm Python3.14). Cài CUDA build của PyTorch theo [nguồn chính thức](https://pytorch.org/get-started/locally/). Script dùng official cu128 wheel index; nếu driver không tương thích, cần chọn đúng build ở nguồn đó, không tự đổi driver trong task này.

```powershell
Set-Location .\encoder
.\setup_gpu.ps1
.\.venv_gpu\Scripts\python.exe .\fetch_assets.py --clean
.\.venv_gpu\Scripts\python.exe -m unittest test_research -v
```

`--clean` tải raw pretrained RoBERTa-base/large. Main study không khởi tạo từ checkpoints NLI đã fine-tune. Models lớn và MNLI train không nằm trong ZIP source, nhưng có URL/revisions/hashes và lệnh tải; tất cả được lưu dưới folder này. Data endpoint chỉ tải **train**, không official dev/test.

Lượt đầu: full teacher/student task-training fit-only rồi recovery ở một độ sâu, bốn cách chọn và hai objectives:

```powershell
.\.venv_gpu\Scripts\python.exe .\launch_gpu.py --study clean_pilot_v1 --stage all --seeds 42 --depths 8 --selectors all random js damage --objectives ce kd --steps 1000 --warmup-steps 3000 --batch 4 --accum 8
```

Lệnh này có **8 recovery runs**, không phải8seeds. `warmup` trong launcher là **fine-tune NLI thật**, không phải learning-rate warmup. Teacher/full student task-training đều3000optimizer updates trên40kfit pool, effective batch32. Classifier fresh, teacher355M và full student125M đều được train. Sau đó giữ cùng initializer cho các recovery arms; mỗi arm1000updates. Check selector-validation>=65% trước recovery để loại pipeline không học được task; chưa mở dev ở gate này.

Batch4 + accumulation8 = effective32. Nếu không vừa12GB, chạy studyID mới với batch2/accum16; không tiếp tục một study với cấu hình đổi mà gọi matched. `--checkpointing` và FP16 AMP đã bật trong launcher. Chưa có số peak VRAM/elapsed GPU thực để bảo đảm exact fit hay hứa thời gian; manifests sẽ đo khi chạy. Các lượt có thể dài, xem progress trong `studies/<study>/launcher.log` và từng `training.jsonl`.

Sau pilot và kiểm runtime, chạy ma trận đủ controls/ba recovery seeds ở studyID mới:

```powershell
.\.venv_gpu\Scripts\python.exe .\launch_gpu.py --study clean_full_v1 --stage all --seeds 42 73 101 --depths 6 8 --rules even --selectors all random hard dmu js damage unsigned --objectives ce kd --steps 1000 --warmup-steps 3000 --batch 4 --accum 8
```

Đây là **84 recovery runs**, nên triển khai theo stages, không vô tình xem như một lượt. Có thể chạy `--stage prepare`, `warmup`, `cache`, `recover` lần lượt với cùng toàn bộ options. Để thêm `gated`/`rmc`, dùng studyID/matrix riêng và đọc adaptation caveats trước claim. Ba recovery seeds dùng chung task-finetuned initializer seed2026; chưa đo uncertainty của cả upstream task-training. Muốn claim rộng phải repeat initializer/task, không chỉ recovery seeds.

Để phân biệt recovery-specific gain với continuation training thông thường, thêm `--continuation-controls` **ngay từ đầu studyID mới**. Launcher train thêm full12layer model trên đúng selectedIDs/steps/batch/loss của từng pruned run và kiểm hai ID lists bằng nhau. Số training runs tăng gấp đôi. Đây là control cần có trước causal claim “criterion hữu ích riêng vì compression”; không bắt buộc bật toàn84arms trước khi pilot cho thấy signal. CPU pilot hiện chưa có control này, nên không dùng nó làm causal evidence.

Launcher ghi `LOCKED_MATRIX.json` trước mở dev; refuse đổi matrix trong study đang có. Restart cùng lệnh bỏ qua runs hoàn tất và resume `resume.pt` ở mốc250updates. Resume contract kiểm data/selection/model/optimizer/loss/batch settings; checkpoint dùng ghi tạm rồi đổi tên. Nếu process dừng trước checkpoint đầu, run chưa có resume cần dùng output/studyID mới hoặc xử lý đúng folder incomplete, không đè một run completed.

Sau review, cache/resume còn bind SHA của nội dung text/labels, logits và model/tokenizer files; không chỉ sampleIDs. Full/pruned family phải cùng initializer. Các artifact incomplete được bảo tồn dưới tên mới rồi tái tạo; completed runs giữ nguyên. Completion metadata dùng atomic rename. Resume load checkpoint quaCPU rồi giải phóng bản tạm để tránh giữ thêm bản weights lớn trênGPU. Work bị replay do crash nằm trong `abandoned_attempt*`; total training counters chỉ mô tả checkpoint lineage thành công, phải cộng failed-work riêng khi báo tổngcost.

Lưu trữ cũng cần tính: CPU pilot đo final model8layer khoảng390MB và còn optimizer resume lớn hơn. Main pilot8arms giữ nhiều checkpoint, full84arms có thể cần trên100GB nếu giữ tất cả optimizer states; đây là ước tính từ cấu trúc/fileCPU, chưa là số GPU đo. Chạy pilot/stages trước, không tự động xóa artifacts cũ.

## Chạy và xem kết quả

```powershell
.\.venv_gpu\Scripts\python.exe .\summarize.py --study .\studies\clean_pilot_v1
```

Đọc `RESULTS.md`/`SUMMARY.json`: accuracy/dev, từng seed, paired premise-group bootstrap, params, actual timing/memory. Metrics thiếu là null/unrun. Caches đo scoring riêng; training ghi cả compute-loop time và tổngwalltime. Latency end-to-end tokenization+forward là batch1 p50/p95, throughput đo riêng; không dùng parameters/checkpoint bytes thay RAM.

So damage với random/hard/DMU/JSD/unsigned trên cùng k, labels/length bins, teacher-correct pool và init. All-data là comparator riêng vì eligibility khác. CE và KD dùng **cùng selected IDs**. Nếu CE ngang KD, nói gain do selection/supervision; nếu hard/JSD ngang damage, không có evidence cho criterion mới. Một seed/pilot nhỏ không kết luận thắng.

## CPU evidence và kiểm code

```powershell
.\.venv_cpu\Scripts\python.exe -m unittest test_research -v
.\.venv_cpu\Scripts\python.exe .\run_cpu_evidence.py
.\.venv_cpu\Scripts\python.exe .\summarize.py --study .\studies\cpu_public_checkpoint_pilot_v1
```

Driver CPU dùng các assets/cache trong workspace,512fit/128dev, teacher355M public NLI, student8layers,6runs×40updates một seed. Đây là feasibility run, chưa đủ làm main scientific result và không đo GPU. Full-base cache còn có2048fit records; derived512cache giữ source/ID provenance. Chạy tuần tự vì concurrent model load từng gặp lỗi paging-file1455. Nếu chưa có source cache/data, xem `commands.jsonl`/DESIGN để tái tạo hoặc dùng main clean GPU pipeline từ đầu.

## File quan trọng

- `experiment.py`: prepare/cache/screen/train/evaluate; CLI không có official-test split.
- `research_core.py`: labels, group split, scores, matched selector, KL, physical pruning.
- `test_research.py`: isolation, label semantics, attribution direction, matched quotas/gates, gradient và architecture contracts.
- `launch_gpu.py`, `setup_gpu.ps1`: staged GPU runs, strict CUDA check/resume.
- `summarize.py`: báo cáo từ artifacts thật, group bootstrap và seed uncertainty.
- `fetch_assets.py`, `ASSETS.json`, `DATA_SOURCE.json`, `models/*/SOURCE.json`: nguồn/version/hash.
- `PASER_CODE_CAVEATS.md`: public-code/paper mismatches; không biến bugs thành novelty.

ZIP source chỉ chứa code/báo cáo/tests/logs/metrics và cache nhỏ, không chứa model weights, optimizer states, dữ liệu text hoặc PDF tải về. Provenance gốc nằm ở `provenance/` khi giải nén; `CHAY_GPU.ps1` sẽ tải assets cần thiết vào folder mới. Trong workspace hiện tại, toàn bộ models/data/checkpoints vẫn giữ tại chỗ. Muốn replay CPU từ ZIP mới cần tải `fetch_assets.py --teacher`, prepare hai bộ data với sizes2048/256/256 và512/128/128, tạo full2048cache như manifest, rồi chạy driver; không giả định ZIP nhỏ đã chứa weights.

Không dùng official test tới khi protocol đã khóa và các controls đủ. Không chọn hyperparameters/method từ dev nhiều vòng rồi báo như kiểm định độc lập. Giữ negative results, mọi output mới ở runID mới. Files/scripts trước đây trong GR2 không bị thay đổi.
