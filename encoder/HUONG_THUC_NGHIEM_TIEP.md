# GR2 · Thực nghiệm tiếp theo cho KD và model compression

Ngày 30/11/2026. Tài liệu này đi kèm gói bổ sung cho `GR2_Encoder_Recovery` trên PC. Giải nén ba file Python cạnh `CHAY_THU.ps1` và `experiment.py`, giữ nguyên `.venv_gpu` và thư mục `studies` hiện tại. Mở PowerShell ở thư mục đó. Trên máy Work dùng `.venv_cpu` đã có. Các lệnh bên dưới dùng đường dẫn tính từ thư mục chứa `experiment.py`.

## Tải trên RTX 3060 12 GB

Lượt `CHAY_THU.ps1` thực hiện ba việc. Nó fine-tune RoBERTa-large khoảng 355M và RoBERTa-base khoảng 125M bằng nhãn NLI. Nó cắt bản base từ 12 xuống 8 layer (96.3M). Nó phục hồi bản 8 layer bằng CE trên năm cách chọn mẫu. Teacher đã tham gia chọn mẫu hợp lệ. Từng lượt phục hồi hiện tại chỉ tối ưu nhãn thật. KD là lượt bổ sung ở dưới.

Fine-tune 355M là phần tốn VRAM nhất. Một phép tính gần đúng cho trọng số FP32, gradient FP32 và hai moment FP32 của AdamW là 16 byte/tham số, tương đương khoảng 5.7 GB cho 355M trước activation, bản cast và bộ nhớ tạm. Cấu hình chuỗi tối đa 192 token, batch 4, tích lũy 8, FP16 và gradient checkpointing nhằm vừa máy. Tích lũy cho batch hiệu dụng 32. Tổng hiện tại là 11.000 bước theo cấu hình, nên thời gian có thể đáng kể ngay cả khi VRAM đủ. Xem giá trị `peak_cuda_allocated_bytes` trong từng `result.json` và chạy `nvidia-smi` khi huấn luyện để biết tải thực. Công cụ này cho biết VRAM toàn GPU. Số từ PyTorch chỉ tính cấp phát của tiến trình huấn luyện. Nếu riêng teacher hết VRAM, thiết kế lượt mới với batch 2 và tích lũy 16 để giữ batch hiệu dụng 32. Launcher hiện khóa cấu hình của study. [Thông số NVIDIA](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3060-3060ti/), [thành phần bộ nhớ khi train](https://huggingface.co/docs/transformers/model_memory_anatomy).

Khoảng 96M–355M là đủ để kiểm tra quan hệ nhân quả hẹp trong một family encoder, nếu đối chứng và dữ liệu đủ tốt. Kết quả một family chỉ có phạm vi family đó. Cần ít nhất một family khác để kiểm chứng khả năng tổng quát. Nếu nhóm 355M thiếu ưu thế trên `selector_val`, có thể thử teacher từ DeBERTaV3 raw pretrained và fine-tune trên cùng fit. Có thể cache logits khi student học để không để cả teacher lẫn student trong VRAM. Chưa triển khai lượt này. [DeBERTaV3 v4](https://arxiv.org/abs/2111.09543v4).

## 1. KD · Đo teacher giúp ở đâu và soft labels có giúp thật không

**Câu hỏi.** Với student đã nén, chỗ teacher sửa được lỗi có dự báo lợi ích thật sau khi học từ teacher không? Trong cùng một cách chọn mẫu, soft targets có tăng độ chính xác so với chỉ dùng nhãn thật không? Hiệu số accuracy tổng chỉ là một phần. Cần đếm hai chiều mẫu teacher đúng/student sai và teacher sai/student đúng, rồi kiểm tra sau huấn luyện xem KD sửa lỗi hay mang lỗi sang.

**Prior gần.** Cho và Hariharan quan sát trong thí nghiệm thị giác rằng teacher lớn hơn không nhất thiết truyền tốt hơn, và thử early stopping cho teacher. Stacey và Rei đã làm NLI, dùng soft predictions, upsampling mẫu student sai, ensemble và điều kiện chỉ truyền khi teacher đúng hoặc cho nhãn thật xác suất cao hơn student. GRACE cũng đã chọn teacher theo phản ứng gradient của một student trong bài toán sinh lời giải. Điều đáng thử trong GR2 là đo lợi ích của nguồn teacher dưới cùng mức nén, cùng mẫu fit và budget, rồi xem lỗi do cắt layer thực sự được phục hồi bao nhiêu. Đây là giả thuyết đang khảo sát. [Cho và Hariharan, ICCV 2019](https://arxiv.org/abs/1910.01348), [Stacey và Rei, Findings of ACL 2024, §2–4](https://aclanthology.org/2024.findings-acl.132.pdf), [GRACE, arXiv v3](https://arxiv.org/html/2511.02833v3).

**Chạy kiểm tra teacher trước.** Lệnh đánh giá teacher và bản base trên selector validation mà launcher tạo sau warm-up. Chạy sau khi hai file dự đoán đã xuất hiện. Với GPU pilot mới, đánh giá teacher với 8-layer trên cùng dev có thể đọc `teacher_eval_dev` và `baseline_even_d8_eval_dev` khi study hoàn tất. Dùng kết quả selector validation để định hướng. Xem dev theo thiết kế đã khóa.

```powershell
$py = '.\.venv_gpu\Scripts\python.exe'
$study = 'studies/clean_selection_ce_v1'
& $py teacher_audit.py predictions --reference "$study/warmup_full/eval_selector_val/predictions.jsonl" --candidate "$study/warmup_teacher/eval_selector_val/predictions.jsonl"
```

**Chạy KD thật sau khi nhóm CE đã có checkpoint.** Hai nhánh `random` và `damage` được chỉ định trước theo vai trò baseline và giả thuyết của pilot. Chạy một nhánh trước nếu muốn kiểm tra tải bổ sung. Lệnh mặc định đánh giá `selector_val`, giữ dev cho lần kế tiếp đã khóa. Mỗi nhánh chạy thêm 1.000 bước theo cấu hình PC. Nó không fine-tune lại teacher.

```powershell
& $py kd_followup.py --ce-run "$study/even_d8_s42_random_ce" "$study/even_d8_s42_damage_ce" --out followups/ce_vs_kd_v1
```

Input là hai câu NLI. Sau tokenize, `input_ids` có shape `[B,L]`. Teacher đã tính điểm trước, student tính logits trong mỗi batch. Cả hai có shape `[B,3]` cho ba nhãn. Baseline CE tối ưu nhãn thật. Nhánh KD dùng `(1 - alpha) CE + alpha T² KL(p_teacher || p_student)` với `alpha=0.5`, `T=2` theo cấu hình lưu của lượt CE. Gradient đi vào student. Script kiểm tra cùng thứ tự ID, điểm teacher đã khóa, initializer, seed và lịch bước. Vì bộ chọn mẫu CE gốc có dùng teacher, hiệu số CE–KD chỉ đo tác động **thêm soft targets trên chính tập đã chọn**. Một thí nghiệm teacher-source cần cố định ID độc lập với teacher, rồi so bản 125M và 355M trên đúng tập đó. Lượt này chưa chạy so sánh hai nguồn teacher. Các bước cấu hình trên CUDA là số vòng optimizer theo lịch, FP16 có thể bỏ qua cập nhật khi gradient overflow. Code cũ chưa đếm số cập nhật thực sau GradScaler.

Đọc `followups/ce_vs_kd_v1/RESULTS.json`. Bản 1 seed dùng kiểm tra pipeline và effect size. Để viết kết luận, khóa rule/budget, dùng tối thiểu 3 seed với matched CE/KD, báo effect theo seed và khoảng tin cậy bootstrap theo premise. Nếu muốn phát biểu về teacher source, bổ sung CE không dùng teacher để chọn mẫu và hai teacher trên cùng tập ID. `selector_val` là dữ liệu phát triển. Test chính thức để sau khi khóa thiết kế.

Khi quyết định chạy 3 seed, launcher gốc có sẵn matrix CE/KD. Ví dụ dưới đây là một study mới với hai cách chọn mẫu và hai mục tiêu, gồm 12 lượt recovery. Study mới sẽ warm-up lại hai model và chuẩn bị cache. Chỉ chạy sau khi hai lượt bổ sung ở trên cho thông tin đủ để khóa sampling, ngân sách và metric. Nhiều seed student ở đây vẫn dùng chung một warm-up seed, nên kết luận chỉ đo độ ổn định của giai đoạn phục hồi. Cần thêm teacher/initializer seeds nếu muốn tổng quát sang giai đoạn warm-up.

```powershell
& $py launch_gpu.py --study ce_vs_kd_3seeds_v1 --stage all --seeds 42 73 101 --depths 8 --selectors random damage --objectives ce kd --steps 1000 --warmup-steps 3000 --batch 4 --accum 8
& $py summarize.py --study studies/ce_vs_kd_3seeds_v1
```

## 2. Nén encoder · Cắt layer và nén trọng số cứu hay làm mất những mẫu nào

**Câu hỏi.** Khi mục tiêu là cùng một giới hạn dung lượng hoặc latency trên CPU, lựa chọn nào giữ quyết định đúng tốt hơn, giảm số layer hay lượng tử hóa trọng số? Hai kỹ thuật có tạo cùng loại lỗi không? Khi một cấu hình đổi nhãn, ta đếm cả mẫu đúng thành sai và mẫu sai thành đúng. Accuracy tổng có thể che cả hai.

**Prior gần.** Sajjad và cộng sự đã bỏ layer Transformer trên GLUE và so vị trí layer. Sirius-Tiamat là preprint tháng 11/2026 đã thử layer deletion và dynamic INT8 trên một decision encoder, đo decision flips và calibration. Cần coi đây là baseline gần, không tuyên bố phối hợp pruning + INT8 là mới. Điểm kiểm chứng tiếp theo là **trên encoder NLI có gold labels** và ở chi phí thực tương đương, lỗi nào được phục hồi bằng CE hoặc KD, có lặp lại theo loại ví dụ và theo seed hay không. So sánh 2×2 đầu tiên chỉ xác định hướng và tình trạng phần cứng. Một so sánh matched budget cần sweep cấu hình trên fit trước, rồi ghép cặp theo dung lượng hoặc latency đã định trước. [Sajjad và cộng sự](https://arxiv.org/abs/2004.03844), [Sirius-Tiamat v1](https://arxiv.org/abs/2611.26339v1).

**Chạy CPU sau khi PC có checkpoint base.** Mặc dù lệnh dùng Python trong môi trường GPU hiện tại, script chạy forward trên CPU. Bốn cấu hình tải tuần tự. Chạy lúc PC rảnh để số latency có ý nghĩa. Nó không cần huấn luyện thêm. Có thể đổi `--depth 6`, `--batch 8` hoặc số thread trong lượt riêng và dùng tên output riêng khi lập đường cong cost.

```powershell
& $py depth_int8.py --model "$study/warmup_full/model" --data-dir "$study/data" --limit 128 --out followups/depth_int8_cpu_v1.json
```

Bốn ô là 12 layer FP32, 12 layer INT8, 8 layer FP32 và 8 layer INT8. Dynamic INT8 lưu trọng số `Linear` ở INT8 và lượng tử hóa activations đầu vào của các lớp này khi chạy. Các phần như embedding vẫn FP32. Input token hóa được dùng lại, không có gradient. JSON ghi số module nén, byte của `state_dict`, latency forward p50/p95, accuracy, số đổi dự đoán, mất/cứu gold và hai nhóm chiều dài. Dung lượng serialize và RAM thực là hai trường khác nhau. Ghi rõ benchmark CPU/backend/threads nếu dùng trong báo cáo. [API PyTorch](https://pytorch.org/docs/stable/generated/torch.ao.quantization.quantize_dynamic.html), [Sirius-Tiamat v1, §5 và §17](https://arxiv.org/pdf/2611.26339).

## 3. Hướng tiếp theo nếu có tín hiệu · KD sau nén có truyền shortcut không

**Giả thuyết.** KD có thể kéo lại accuracy MNLI nhưng vẫn làm xấu nhóm câu đổi vai hoặc có nhiều từ trùng nhau. Để phân biệt lỗi teacher truyền với lỗi đã có sau pruning, đo cùng một nhóm trên full base, 8-layer chưa phục hồi, 8-layer CE và 8-layer KD. HANS đã có các cặp chẩn đoán lexical overlap, subsequence và constituent. Stacey và Rei cũng đã nghiên cứu NLI ngoài miền. Đóng góp tiềm năng nằm ở đối chứng quy nguồn lỗi giữa nén, CE và KD tại mức chi phí cố định, nếu số liệu lặp lại. Chưa có evaluator HANS hoặc kết quả HANS trong gói này. HANS cần được giữ làm bộ kiểm tra riêng sau khi khóa tiêu chí, cùng quy tắc ánh xạ neutral/contradiction sang non-entailment. [McCoy, Pavlick và Linzen, ACL 2019](https://aclanthology.org/P19-1334.pdf), [Stacey và Rei, Findings of ACL 2024](https://aclanthology.org/2024.findings-acl.132.pdf).

## Thứ tự đọc kết quả

1. Kiểm tra tải thực và số liệu teacher trên selector validation. Một teacher lớn vẫn có thể chỉ giúp ở vài nhóm. Một teacher chính xác hơn có thể truyền kém nếu student khó bắt chước phân phối của nó.
2. Chạy CE–KD đối chứng trên `random` và `damage`. Chênh lệch hai cặp mới là tín hiệu sampling có tương tác với KD. Một pilot âm có thể dùng để đóng giả thuyết hẹp theo budget đã thử.
3. Chạy benchmark nén trọng số khi máy rảnh. Nếu đường cong dung lượng/tốc độ không cho hai cặp gần ngân sách hoặc quá ít lỗi, chưa có dữ liệu để chọn đề tài theo hướng này.
4. Chỉ mở kiểm tra ngoài miền, thêm kiến trúc hoặc teacher mạnh hơn khi một câu hỏi còn đứng vững qua nhiều seed. Khi cần teacher mạnh hơn, thử tính trước logits của một teacher phù hợp NLI, dùng lại chúng cho mọi lượt student và công bố chi phí chuẩn bị teacher riêng.

## Kiểm tra đã chạy trên Work

- Cache public NLI cũ, 512 mẫu fit. Teacher 355M đúng 481/512, base 125M đúng 488/512, bản 8 layer đúng 308/512. So với 125M, teacher đúng riêng 12 và base đúng riêng 19. So với 8 layer, teacher đúng riêng 195 và bản 8 layer đúng riêng 22. Đây là mô tả cache trên fit. Các checkpoint public từng được huấn luyện upstream trên NLI, nên lượt này không dùng để chứng minh khả năng tổng quát.
- `followups/cpu_kd_followup_smoke_v1/RESULTS.json`. Hai lượt CPU thật trên RoBERTa 96.3M, hai bước mỗi lượt, seed 42, cùng bộ 128 ID fit được chọn. Code đối chiếu khớp hợp đồng fit, cache và ID. Cả hai đạt 82/128 trên `selector_val`. Đây là kiểm tra đường chạy và gradient. Chưa đủ budget, số seed, hay tính độc lập upstream để đánh giá hiệu quả KD.
- `followups/cpu_depth_int8_smoke_v1.json`. Benchmark thật trên 32 mẫu fit với public RoBERTa MNLI, 4 CPU threads và batch 1. Bản 12 layer FP32 đúng 30/32, state 498.7 MB. Bản 12 layer dynamic INT8 nén 74 lớp `Linear`, đúng 30/32, không đổi dự đoán và còn 242.1 MB. Bản 8 layer FP32 đúng 22/32 ở 385.2 MB. Bản 8 layer dynamic INT8 đúng 21/32 ở 213.6 MB. Các số này dùng để kiểm tra đường chạy và gợi ý đánh đổi, với checkpoint public và chưa hồi phục bản cắt. Timing chỉ là quan sát trên Work, chưa đo CPU của PC và chưa ghép cặp theo cùng budget. API dynamic INT8 cũ đưa cảnh báo deprecation trên bản PyTorch đã thử. Lượt đầu mắc giới hạn bộ nhớ ảo Windows khi chạy song song với training. Lượt đo hoàn tất dùng lại cùng model khi chuyển sang INT8 và chạy sau training.
- Pilot GPU sạch, so sánh nhiều nguồn teacher, matched deployment budget nhiều mức và official test chưa có số đo xác minh trong lượt này.
