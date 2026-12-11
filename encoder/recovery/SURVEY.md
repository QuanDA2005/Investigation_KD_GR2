# GR2 · Survey và chuỗi lập luận

Ngày 11/12/2026. Phạm vi chính là nén encoder NLP, lựa chọn cấu trúc và phục hồi sau nén. Decoder LLM, quantization, low-rank và embedding KD được đọc để đối chiếu cơ chế. Có 37 PDF công khai đã lưu trong papers/, kèm văn bản trích và SHA-256 trong DOWNLOAD_LEDGER.json. Việc có PDF không đồng nghĩa đọc toàn bộ. READING_LEDGER.json ghi mức đọc từng nguồn. Survey lịch sử được chép vào previous_surveys/, giữ nguyên nhãn preview, abstract và thiếu full text.

Đây là khảo sát có truy vết nguồn và mở rộng theo trích dẫn. Chưa có cơ sở gọi là bao phủ toàn bộ công trình model compression. Exact-title searches chỉ tìm được một phần công trình liên quan, chưa có citation-index đầy đủ. Mục “What Does Recovery Recover?” tìm thấy ở trang tổng hợp nhưng chưa xác minh primary full text, nên chưa dùng làm bằng chứng phương pháp.

## Bản đồ bài toán

| Nhánh | Đối tượng nén | Tín hiệu thường dùng | Ràng buộc khi chuyển sang GR2 |
| --- | --- | --- | --- |
| Depth/width pruning | Lớp, head, channel, hidden width | Loss/gradient, activation, mask học được | Cắt tensor thật và đo sau phục hồi |
| Sparse pruning | Trọng số hoặc mẫu N:M | Magnitude, activation, Hessian | Cần kernel tận dụng sparsity để có tốc độ |
| Quantization | Số bit weight/activation | Reconstruction, calibration, task loss | Dạng số và kernel phù hợp GPU/CPU |
| Low-rank | Ma trận weight | SVD có xét activation | Chi phí hai phép nhân ma trận |
| Compact student + KD | Student chọn trước | Logit, attention, hidden/embedding relations | Teacher đủ mạnh ở nhóm quan tâm |
| Dynamic inference | Tầng/token thực thi theo input | Router/early exit | p95, overhead và batching |
| Output/index compression | Vector đầu ra và index | PCA, quantization, retrieval loss | Liên quan pilot SciFact, đối tượng khác encoder weights |

## Nguồn sát nhất

### On the Effect of Dropping Layers

Input là encoder pretrained, số tầng cần bỏ và dữ liệu downstream. Pipeline thử sáu kiểu vị trí cắt rồi task fine-tune. Hidden width RoBERTa vẫn 768, độ sâu giảm. Bảng 2 báo RoBERTa 12 lớp đạt MNLI 86,44% và bỏ bốn lớp trên còn 86,20%. §5.1 cho thấy vị trí, mức cắt và model làm thay đổi kết quả. Giữ tám lớp đầu là baseline có tiền lệ. Cut-before-task-finetune khác giao thức checkpoint task-trained rồi recovery của GR2, nên điểm tuyệt đối chưa so trực tiếp được. [PDF v3, §3 và §5](papers/dropping_layers.pdf)

Simple English. Remove selected encoder layers, then train the remaining model on the task.

### CoFi — Structured Pruning Learns Compact and Accurate Models

Input là BERT đã fine-tune và tập task. Mask ở nhiều mức điều khiển head, chiều FFN, MHA/FFN block và hidden dimension. Học mask dưới ràng buộc mức nén. KD truyền đầu ra và representations với ánh xạ lớp linh hoạt khi cấu trúc thay đổi. Gradient đi vào mạng và mask trong search. Output là mạng dense nhỏ. Ý tưởng “học phần cần cắt cùng KD” có overlap trực tiếp. GR2 hiện chỉ bỏ nguyên encoder block, chưa tái lập CoFi. [ACL 2022, §3–4](papers/cofi.pdf)

Simple English. Learn which structures to keep while using the teacher to recover quality.

### Minitron

Input là model gốc, parameter budget và dữ liệu retraining. Đo importance theo activation/BI/PPL, tạo cấu hình depth/width, luyện ngắn ứng viên rồi luyện dài winner. Hình 9 cho thấy thứ hạng thay đổi trước khi ổn định. Loss KD gồm logit KL, có thử intermediate-state matching. Kết quả 15B → 8B/4B đi cùng lượng retraining lớn hơn GR2 nhiều. “Luyện ngắn để chọn cấu trúc” đã có prior. GR2 cần chứng minh tín hiệu theo nhóm hữu ích hơn accuracy sau cùng ngân sách. [§2.3, §3, §4.3, Hình 9](papers/minitron.pdf)

Simple English. Briefly retrain candidate architectures before choosing one for longer recovery.

### Repair Changes Which Layers to Remove

Với mỗi tập layer groups bị bỏ, ridge/least-squares bù các block thiếu bằng ánh xạ có thể fold vào weight còn lại. Khoảng 53.000 cấu hình có/không repair cho thấy optimum phụ thuộc repair. Rgs chấm candidate sau repair, Rfs dùng gradient-weighted residual. §7.5 kiểm thêm sau LoRA. Đây là preprint. “Chọn lớp theo cái còn lại sau sửa” đã có tiền lệ rất gần. Điều GR2 cần kiểm là mục tiêu theo nhóm, chi phí và khả năng dự báo của short task recovery trong encoder. [§3, §6–7, v1](papers/repair_selection.pdf)

Simple English. The best layers to remove depend on how the missing computation is repaired.

### ReCal

Original LLM và pruned probe cùng chấm teacher-generated prefixes. Forward KL tìm token bị pruning tác động mạnh, rồi reweight thống kê calibration trên original model để chọn lại mask FFN-width. Sau đó giữ pipeline SFT và on-policy KD. Bài tập trung Qwen3/generation/FFN, khác block pruning và ba nhãn NLI. §7 nêu giới hạn criterion/task và chưa tách hết trajectory, KL direction, weighting. [§3–5 và §7, preprint v1](papers/recal.pdf)

Simple English. Use teacher–probe disagreement to protect vulnerable predictions before recovery.

### PASER

Semantic clustering tạo nhóm instruction. JSD theo token đo thay đổi, phân ngân sách theo suy giảm, xếp mẫu có xét cost và lọc concept conflict. Recovery dùng tập đã chọn. Bài báo dùng 4–20% dữ liệu gốc và có nhiều pruners/models. App I đã có KD. “Chọn mẫu bị hỏng rồi thêm KD” có overlap cao. GR2 cũ chỉ lấy điểm số thành phần làm controls trong NLI, chưa tái lập PASER đầy đủ. [§3.2–3.4, §4 và App I](papers/paser.pdf)

Simple English. Select recovery instructions by capability damage, diversity and cost.

### What Breaks and What Comes Back

Bốn họ model 1,2–1,7B đã cắt cố định, sáu pool năng lực. RAH chạy 21 pilot, fit recovery curves, chọn mixture/scope. Mốc 1M healing tokens có một số lợi ích nhóm yếu. Khi tính cả 3,48M pilot tokens, uniform 4,48M có point estimate tốt hơn các kế hoạch. §4.3 chỉ một lợi ích worst-capability còn rõ khi resample seed. GR2 phải tính rejected-candidate/search cost. Bài chưa chứng minh mọi lựa chọn dữ liệu đều vô ích. [§3.3–3.4 và §4.3–4.4, preprint v1](papers/what_breaks.pdf)

Simple English. A recovery planner must earn back the cost used to build its plan.

### Robust Distillation for Worst-class Performance

Phân biệt ERM, balanced và worst-class objectives cho cả teacher/student. Student học soft targets có điều chỉnh margin, multiplier cập nhật theo risk. Loss cân bằng và minimax có nghiệm khác nhau. Teacher robust không tự bảo đảm student robust, per-class calibration có vai trò. Prior trực tiếp của “KD giữ nhóm yếu”. GR2 chỉ có inverse-frequency weighting và teacher-correct KL để thử giả thuyết, chưa triển khai margin-DRO đầy đủ. [UAI 2023, §2–3](papers/robust_kd.pdf)

Simple English. Better average teacher accuracy does not guarantee better student accuracy on its weakest class.

### RMC, DMU và Beyond Preserved Accuracy

RMC dùng variance loss qua nhiều mức pruning để ước lượng difficulty rồi điều chỉnh soft target, có MNLI/HANS. DMU ưu tiên mẫu student làm sai trong distillation và kết hợp augmentation NLI. Beyond Preserved Accuracy tách accuracy, label/probability loyalty và adversarial robustness. Teacher similarity, nhãn đúng và robustness là các đại lượng cần đo riêng. [RMC §4](papers/rmc.pdf) · [DMU §2](papers/dmu.pdf) · [Loyalty §3–5](papers/loyalty.pdf)

Simple English. Check which examples are helped and whether teacher errors are copied.

## Nguồn mở rộng theo cơ chế

| Paper, PDF lưu | Đoạn method/related work đã đối chiếu | Vai trò và giới hạn |
| --- | --- | --- |
| [ReplaceMe](papers/replace_me.pdf) | Linear map thay block rồi fold vào weight | Prior sửa lệch biểu diễn. Classifier-only của GR2 là diagnostic |
| [Rethinking Layer Redundancy](papers/calibration_search.pdf) | Thay objective/data calibration và search | Calibration chọn lớp khác dữ liệu recovery |
| [Fast Post-Training Pruning](papers/fast_pruning.pdf) | Fisher masks, rearrangement, output reconstruction | BERT baseline mạnh nếu chuyển sang head/channel |
| [ShortGPT](papers/shortgpt.pdf) | Block Influence từ cosine input/output | Thay đổi biểu diễn nhỏ không bảo đảm task giữ tốt |
| [Shortened LLaMA](papers/shortened_llama.pdf) | Block Taylor/PPL, CPT và LoRA | Scope/lượng recovery có thể chi phối heuristic |
| [SLEB](papers/sleb.pdf) | Abstract và references đã kiểm | Method chi tiết còn trong hàng đọc tiếp |
| [Sheared LLaMA](papers/sheared_llama.pdf) | Target shape masks, dynamic domain loading | Ghép cấu trúc và dữ liệu đã có tiền lệ |
| [FLAP](papers/flap.pdf) | Activation fluctuation, adaptive budgets, bias compensation | Recoverability đã được xét trong local reconstruction |
| [SliceGPT](papers/slicegpt.pdf) | Rotation invariance, PCA nội bộ, xóa rows/columns | Khác PCA embedding đầu ra |
| [LLM-Pruner](papers/llm_pruner.pdf) | Dependency groups, Taylor, LoRA | Decoder structure khác encoder |
| [SparseGPT](papers/sparsegpt.pdf) | Approximate Hessian sparse reconstruction | Cần runtime hỗ trợ sparsity |
| [Wanda](papers/wanda.pdf) | Weight magnitude nhân input activation norm | Bản gốc là weight sparsity |
| [GPTQ](papers/gptq.pdf) | Sequential quantization, Hessian compensation | Reconstruction khác task worst-group quality |
| [SmoothQuant](papers/smoothquant.pdf) | Equivalent scaling dời outlier sang weight | W8A8 cần đúng kernel |
| [AWQ](papers/awq.pdf) | Activation-aware scaling/clipping | Salient channels đã có prior |
| [SVD-LLM](papers/svd_llm.pdf) | Whitening/rank truncation/closed-form update | Giảm rank weights khác LoRA update |
| [IDEA Prune](papers/idea_prune.pdf) | Tích hợp train/prune/recover cùng LR schedule | Tính source pretraining cost làm đổi kết luận |
| [AutoCompress](papers/auto_compress.pdf) | Hardware-guided architecture search/KD | Ít parameter chưa đủ chứng minh speedup |
| [Group DRO](papers/group_dro.pdf) | Max group loss, regularization/early stopping | Worst-group là mục tiêu cũ, cần nhóm đủ mẫu |
| [Characterising Bias in Compressed Models](papers/compression_hooker.pdf) | Subgroup FPR/FNR dưới pruning/quantization | Overall accuracy bỏ sót nhóm tổn hại |
| [HANS](papers/hans.pdf) | Controlled NLI heuristics | OOD diagnostic ở giai đoạn thiết kế khóa, v2 chưa chạy |
| [MiniLM](papers/minilm.pdf) | Attention/value relation KL | Chọn student nhỏ trước rồi KD |
| [Born-Again Networks](papers/born_again.pdf) | Teacher/student cùng kiến trúc | KD là tín hiệu huấn luyện |

## Liên hệ công trình lab

- TALAS dùng final teacher sentence embedding làm anchor cho lớp trên student, self-distillation giữa lớp student, contrastive loss và ASAM. Pooled vectors qua projection nếu khác chiều. Đây là alignment/optimization cho embedding KD. Force mọi lớp RoBERTa NLI giống teacher cần luận cứ riêng. [§3.1–3.3](papers/talas.pdf)
- EMO kết hợp relational alignment với OT trên hidden token representations của hai tokenizer. OT cost là token-count teacher × token-count student. Bài gợi ý alignment với assumptions/cost khác ba nhãn NLI. [§3.1–3.2](papers/emo.pdf)
- CLC sửa rounding trong integer lattice để giảm mean output shift, có budget/covariance term trong bound. Giảm mean shift chưa đủ bảo đảm giảm MSE nếu variance cost tăng. Đây là hướng thay thế low-bit có luận cứ toán rõ, chưa có CLC reproduction code trong v2. [§3.2–3.4, Theorem 1](papers/clc.pdf)

Simple English. Each alignment or rounding mechanism needs a matching task, interface and cost model.

SUGAR, MIPIC, HieRD, SAMD, SRA và các mục khác giữ trạng thái đọc lịch sử trong previous_surveys/. Chưa tái đọc mọi full text ở lượt này. Membership lab chưa có roster chính thức. Không cộng mục cũ và 37 PDF thành số unique paper đọc sâu.

## Truy vết trích dẫn

Cạnh kiểm từ related work/references và mở primary destination gồm Repair-selection → ShortGPT/SLEB/ReplaceMe, Minitron → LLM-Pruner/SliceGPT/Sheared-LLaMA, What-breaks → PASER/Shortened-LLaMA, robust-KD → Hooker/Group-DRO, CoFi → MiniLM/Dropping-Layers, CLC → GPTQ/AWQ/SmoothQuant. CITATION_EDGES.json lưu các cạnh. Forward search theo exact title quanh ReCal, ReplaceMe, Minitron có ghi truy vấn và giới hạn trong SEARCH_LOG.json. Chưa có citation graph toàn ngành.

## Quyết định GR2

Vấn đề có chứng cứ là giữ chất lượng từng nhóm khi rút ngắn encoder với ngân sách recovery hữu hạn. Ba can thiệp cần kiểm riêng là cấu trúc giữ lại, phần weights được phép sửa, và loss khi sửa. Protocol v2 giữ controls chung để đo từng tác động. Gap trong RESEARCH_DIRECTIONS.md là giả thuyết có phép bác bỏ, chưa phải novelty đã xác nhận.
