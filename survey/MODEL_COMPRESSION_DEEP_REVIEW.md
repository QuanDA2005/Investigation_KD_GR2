# Track B — Nén mô hình: đọc phương pháp và đặt đúng phép so

Survey 28/11/2026; hoàn thiện handover 29/11/2026. Đây là phần bổ sung cho khảo sát lab/external trong `GR2_NEXT_RESEARCH`, không thay thế lịch sử đó. PDF và text nằm ở `compression_sources/`; URL, SHA-256, số trang và mức đọc ở `COMPRESSION_SOURCES.json`. Đã đọc các phần method được nêu dưới đây; không tuyên bố đọc từng dòng mọi appendix. Kết quả paper là tác giả báo cáo, chưa tái lập trên máy này.

## 1. Ta đang làm nhỏ cái gì?

Một văn bản qua tokenizer tạo IDs `[B,L]`, encoder tạo hidden states `[B,L,D]`, pooling tạo vector `[B,D]`; classifier có logits `[B,C]`, generator có `[B,L,V]`. Có nhiều chỗ độc lập để giảm chi phí:

| Cách | Đối tượng thay đổi | Cần đo chính |
|---|---|---|
| Index/output compression | Vector đã xuất: D hoặc số bit | Retrieval/STS, bytes/vector, tổng index và search latency |
| Weight quantization | Precision của weights/activations/KV | Chất lượng task, model bytes, peak RAM, latency với kernel thật |
| Structured pruning/layer dropping | Số tầng/head/channel hoặc hidden width | Chất lượng sau recovery, parameters, latency và recovery cost |
| Low-rank weight compression | `W[m,n]` thành `A[m,r]B[r,n]` | Task metric, `r(m+n)` parameters, chi phí hai phép nhân |
| Adaptive computation | Số tầng/token xử lý tùy input | Quality–latency curve, p95, gate overhead, batch behavior |
| Static/light architecture | Thay Transformer bằng student kiến trúc khác | Task coverage, tốc độ thực, lỗi do mất contextualization |

KD là **cách huấn luyện** student bằng teacher; bản thân KD không xác định thứ gì được nén. Nén mô hình cũng có thể chỉ dùng labels hoặc calibration, không dùng teacher riêng. Nén weights của encoder không đồng nghĩa giảm chiều vector, và ngược lại.

Đánh giá không bắt buộc retrieval: classification dùng accuracy/F1, NLI dùng accuracy và phân tích slice, STS dùng Spearman, QA dùng EM/F1; generation có PPL cùng task metrics. Retrieval dùng nDCG/Recall/MRR phù hợp setting. Reconstruction MSE là diagnostic phụ, không thay đầu ra task. Mọi speedup phải gắn hardware, batch, input length, precision và phần pipeline đã tính.

**Simple English:** Compress the deployed computation or storage you actually pay for, then measure both task quality and real cost.

## 2. Giảm tầng và cấu trúc

### LayerDrop — tập cho mạng quen hoạt động khi thiếu tầng

[v1 PDF](https://arxiv.org/pdf/1909.11556v1), đọc §3–4. Training random bỏ cả layer theo Bernoulli, thay vì đặt từng weight về zero. Giữ task loss gốc; gradient chỉ qua các tầng được dùng ở update đó. Inference chọn một mạng nông hơn, ví dụ bỏ đều tầng, không cần gate theo input. Input/output hidden vẫn `[B,L,D]`; depth giảm từ N xuống r. Paper đã so every-other, search-on-validation và data-driven selection; hai cách cầu kỳ chỉ thêm lợi ích nhỏ trong setup đó.

Điểm cần nhớ: đây là **training để chịu được pruning**. Lấy một checkpoint chưa học LayerDrop rồi bỏ tầng là baseline khác. Search validation có chi phí và nguy cơ overfit được chính paper nêu. Không lấy FLOPs/layer count làm wall-clock. Giới hạn suy ra: drop-rate, task và recovery ảnh hưởng kết luận; chưa có lý do cho rằng mọi tầng đều hoán đổi được.

**Simple English:** Randomly skip whole layers during training so a shallower subnetwork remains useful later.

### LLM-Pruner — bỏ các phần phụ thuộc nhau, rồi sửa phần còn lại

[v3 PDF](https://arxiv.org/pdf/2305.11627v3), §3–4. Bước 1 dựng dependency groups: bỏ một channel có thể phải bỏ các hàng/cột liên quan trong Q/K/V, output projection, FFN và norm. Bước 2 dùng task-loss derivatives/Taylor approximations, một số variants có diagonal Fisher approximation, để chấm **cả group** rồi prune. Bước 3 LoRA recovery: `W'=W+PQ`, chỉ P/Q được cập nhật, sau đó có thể merge.

Đây là thay đổi tensor weights thật, không phải chỉ mask zero rồi vẫn chạy cùng dense matrix. Importance estimation cần gradients; recovery cũng tốn training. Paper đánh giá PPL và common-sense tasks trên LLaMA/Vicuna/ChatGLM, không chỉ retrieval. Giới hạn suy ra: calibration/estimation data, approximation và pruning ratio đều ảnh hưởng; đơn vị group phải tương thích kiến trúc. “Prune rồi KD/LoRA” đã là prior, chưa phải gap.

**Simple English:** Find coupled structures, remove low-importance groups, and recover quality with small trainable updates.

### Sheared LLaMA — chọn trước hình dáng student, học mask rồi continued pretraining

[v2 PDF](https://arxiv.org/pdf/2310.06694v2), §2 và Algorithm 1. Chọn target depth/hidden width/head count/FFN width. Hard-concrete masks và Lagrange constraints ép mạng về đúng shape, trong khi tối ưu LM objective; sau đó giữ cấu trúc đã chọn và continued pretraining. Hidden `[B,L,D_s]` thật sự nhỏ hơn. Dynamic batch loading tăng tỷ trọng domain đang có loss cao so reference, dựa trên validation của từng domain.

Đây không phải một bước prune rẻ: cả architecture search, reference losses và lượng continued pretraining phải tính vào budget. Paper đã xử lý tương tác pruning–data mixture, nên “nén xong chọn lại dữ liệu” quá rộng để là gap mới. Kết quả source LLaMA2→1.3B/2.7B là bằng chứng của pipeline toàn bộ, không thể quy hết cho mask loss.

**Simple English:** Learn a subnetwork with a chosen dense shape, then spend recovery training where the pruned model needs it.

### L3Prune — với embedding, các tầng cuối có thể không đáng giữ

[RepL4NLP 2025 PDF](https://aclanthology.org/2025.repl4nlp-1.13.pdf), §3–4, đặc biệt §4.2–4.4. Cắt suffix của decoder encoder, **kể cả final layer**, rồi supervised contrastive LoRA training 1,000 steps. Layerwise initial loss curve có hai vùng minima trước/sau nửa depth, dùng chọn small/large variants. Output vẫn sentence embedding; task chuyển từ next-token generation sang representation learning nên không giữ nguyên kết luận generation.

Paper báo LLaMA pruning 50% còn MTEB-15 63.10, giảm 1.89 điểm trong setup của họ; không phải kết quả MiniLM/SciFact của ta. Controls quan trọng: full model cũng train cùng objective, simple suffix cut, random/even layer selection, cùng recovery tokens và actual parameters. Giới hạn suy ra: loss minima là heuristic và phụ thuộc model/data; matching phần trăm layers không matching số parameters giữa families.

**Simple English:** A good text encoder may need fewer decoder layers, especially after matched contrastive recovery.

### SBERT layer pruning — baseline nhỏ đúng bài toán

[PACLIC 2024 PDF](https://aclanthology.org/2024.paclic-1.68.pdf), method/evaluation pp3–5. So các vùng top/middle/bottom bị bỏ của Marathi encoders và NLI/STS training. Không cần bắt đầu mọi compression experiment từ LLM nhiều tỷ parameters. Đây là prior trực tiếp cho “bỏ tầng SBERT rồi fine-tune”. Mức chứng cứ hẹp theo ngôn ngữ/models/data của bài; chưa đọc hết mọi appendix, không dùng bảng đó để dự đoán speed trên CPU này.

## 3. Xoay không gian hoặc giảm rank trong weights

### SliceGPT — PCA bên trong mô hình khác PCA ở đầu ra

[v2 PDF](https://arxiv.org/pdf/2401.15024v2), §3, Theorem 1 và §3.2–3.3. Với RMSNorm và orthogonal Q, `RMSNorm(XQ)=RMSNorm(X)Q`. Hấp thụ Q/Qᵀ vào các linear weights để full-precision function giữ nguyên trước khi cắt; LayerNorm được biến đổi phù hợp. Thu activation calibration, dùng PCA theo block, bỏ các directions nhỏ và cắt hàng/cột tương ứng của weights. Mạng dense sau cắt có width nhỏ hơn.

Không có SGD bắt buộc ở single-shot stage; recovery fine-tuning là option riêng trong paper. **PCA64 hiện tại của ta chỉ tác động vector đầu ra**; nó không triển khai SliceGPT. Invariance trước truncation không chứng minh không mất chất lượng sau truncation. Phải tính residual transformations, calibration storage và runtime implementation. Đây là counterprior mạnh cho “PCA để nén model” phát biểu chung.

**Simple English:** Rotate internal coordinates without changing the original function, then physically remove low-energy dimensions.

### SVD-LLM — giảm rank theo lỗi activation, không chỉ theo weights

[v3 PDF](https://arxiv.org/pdf/2403.07378v3), §3, Figure 1, Theorem 3.2/Corollary 3.3. `W[m,n]`, calibration `X[n,T]`. Cholesky `XXᵀ=SSᵀ`; SVD trên `WS=UΣVᵀ`; giữ r singular values rồi `W_r=U_rΣ_rV_rᵀS⁻¹`. Trong điều kiện whitening, Frobenius reconstruction error gắn trực tiếp với discarded singular values. Layerwise closed-form update giảm lỗi lan truyền khi compress mạnh.

Đây là calibration/linear algebra, không phải distill logits, và **LoRA recovery không đồng nghĩa low-rank compression**: LoRA thường thêm update vào W đầy đủ. Factorization chỉ giảm parameters nếu `r(m+n)<mn`. Hai GEMMs có overhead; ít parameters chưa chắc nhanh hơn. Giới hạn suy ra: finite calibration, conditioning của covariance, rank allocation và downstream shift; theorem local không bảo đảm accuracy end task.

**Simple English:** Whiten the input statistics, truncate the weight factors, and correct later layers using the compressed inputs.

## 4. Giảm số bit: khác nén index

Một linear layer có `W[m,n]`, `X[n,T]`, `Y[m,T]=WX`. Quantizer lưu integer codes cùng scales/zero-points; activation quantization và weight-only quantization có kernel/cost khác nhau. Mục tiêu hay gặp là `||(W−Wq)X||²`; nó khác task loss. Cast vector cache sang INT8 không quantize encoder weights.

### GPTQ — round rồi bù lỗi vào weights chưa round

[v2 PDF](https://arxiv.org/pdf/2210.17323v2), §3–4/Algorithm 1. Thu X, dùng approximate second-order structure `H≈2XXᵀ` của layer reconstruction. Quantize theo columns; bù rounding error vào phần còn lại bằng inverse-Hessian information. Lazy block updates và Cholesky formulation làm phép tính khả thi và ổn định ở model lớn. Không backprop toàn bộ LM để học một loss mới.

Output là weights codes ở precision thấp, có thể chạy với low-bit kernels; PPL/task accuracy và actual serving cost mới là tiêu chí cuối. Calibration/memory của H, group size, dampening và kernel support là các ràng buộc. Không áp nguyên code GPTQ LLaMA vào MiniLM rồi mặc định hợp lệ.

**Simple English:** Quantize a block of weights and compensate its error in the weights that remain flexible.

### AWQ — bảo vệ salient channels bằng scaling

[PDF snapshot](https://arxiv.org/pdf/2306.00978), §3–4. Đọc bản bytes đã hash; URL download không khóa vN, nên **chưa xác nhận revision number**. Activation magnitude chỉ ra salient channels. Thay vì giữ 1% weights FP16 làm mixed-format khó chạy, scale channels trước quantization và inverse-scale input, search α trong một family scales để giảm output error; thêm clipping. Không dùng vanilla backprop qua rounding.

TinyChat là phần system để biến W4A16 thành speedup, không thể tách một bảng quality khỏi kernel. Paper đã xét calibration generalization, vì vậy “activation quan trọng hơn weight magnitude” và “nên xét data shift” đều không mới. Giá trị thực cần đo riêng prefill/decode/batch; quantization tăng arithmetic intensity trong regime memory-bound, chưa hứa tăng tốc mọi encoder workload.

**Simple English:** Scale important input channels before low-bit rounding, then use a deployment implementation that benefits from the packed weights.

### SmoothQuant — dời outliers từ activation sang weights

[v7 PDF](https://arxiv.org/pdf/2211.10438v7), §3–4. `XW=(X diag(s)⁻¹)(diag(s)W)`. Calibration estimates chọn s để chia độ khó quantization giữa activation và weight; có thể fuse scaling vào adjacent operations. Mục tiêu W8A8, dùng INT8 GEMM thực sự; không phải output embedding INT8.

Khác AWQ ở regime/mục tiêu chứ không chỉ tên. Scale dựa calibration; FP equivalence trước rounding không đảm bảo equality sau rounding. Có thể giảm memory/latency nhưng phải kiểm đúng kernels, layer patterns và rounding scheme. Đây là baseline bắt buộc khi muốn nói “outlier-aware quantization”.

**Simple English:** Smooth activation outliers with an equivalent rescaling so both inputs and weights can use efficient INT8 computation.

### SpinQuant — học phép xoay phù hợp quantization

[v3 PDF](https://arxiv.org/pdf/2405.16406v3), §2–3. Random rotations giảm outliers nhưng quality variance lớn. Optimize mergeable orthogonal rotations R1/R2 với calibration task loss của **quantized** network, Cayley SGD giữ orthogonality. R3/R4 dùng online Hadamard cho các vị trí không absorb được; weights backbone cố định trong rotation learning.

Đây là gradient optimization của rotations; không gọi mọi PTQ là “không học gì”. Full-precision invariance không chứng minh low-bit invariance; đó là lý do chọn rotation. Kết quả nhiều trials đã cho thấy seed/rotation cần controls. Online transforms có runtime cost dù nhỏ trong setup paper. Không gán lợi ích toàn bộ cho một regularizer.

**Simple English:** Learn a rotation that makes the quantized network work well; keep track of which rotations can be fused and which run online.

### CLC — lab sửa rounding trong chính lưới integer

[Published Findings EMNLP 2026 PDF](https://aclanthology.org/2026.findings-emnlp.158.pdf), §3, Eq.3–6, Theorem 1/Corollary 1. Tên tác giả theo PDF có **Hoang Thai Dinh**; không tự đổi theo metadata khác. Sau base quantizer, `e=Wq−W`, empirical activation mean μ tạo output shift `b=μᵀe`. Greedy đổi một số codes sang adjacent level `Δij=−sign(eij)sj`; chỉ nhận aggregate correction giảm mean-shift và giữ no-flip option, dưới budget.

Không train student bằng KD; đây là discrete post-quantization correction, architecture/kernels không đổi. Bound cho tổng layer MSE có phần mean gain và variance cost, **có assumptions và budget condition**; giảm first moment một mình không đảm bảo MSE hay task accuracy. Nearest counterprior của mọi ý tưởng “chỉ sửa những rounding errors quan trọng”. Khả năng tái lập cần calibration statistics, base quantizer và integer-grid constraints giống paper.

**Simple English:** Revise a limited number of rounding decisions to reduce mean output drift while controlling the variance cost.

### DRQ — reconstruction tốt trên calibration vẫn có thể xấu ở nơi khác

[v1 PDF, 08/10/2026](https://arxiv.org/pdf/2610.11226v1), abstract và §2–3. Minimize worst-case reconstruction dưới một uncertainty set của activation distribution. Offline refine **integer codes**, giữ bits/grouping/scales/zero-points/operators. Không cần thêm inference operation vì format giữ nguyên. Paper đã làm trực tiếp điều mà ta dễ tưởng là gap: local calibration loss thấp hơn chưa chắc downstream tốt hơn.

Giới hạn suy ra: uncertainty set, calibration statistics, search cost và model families được thử; worst-case của surrogate chưa phải mọi OOD task. Chỉ ghi mức đọc method chính, chưa audit optimizer/code hoặc proof appendix. Nếu nghiên cứu calibration shift phải so DRQ, không chỉ GPTQ.

### TTQ — calibration ngay lúc chạy, có chi phí phải tính

[v1 PDF, TTU workshop](https://arxiv.org/pdf/2603.19296v1), §2–3, pp1–4. Với incoming X, lấy per-channel norm/diagonal statistics, dùng fixed hyperparameters để scaled quantize W online; không grid search đắt như offline AWQ. Paper còn xét low-rank integration. Đây là adaptation từ prompt không dùng test labels; **không đồng nghĩa ta được phép tuning trên official test**.

Phải tính online quantization, reference/full weights availability, prompt length và peak RAM. Complexity ratio nhỏ khi dimensions/token count lớn không chứng minh negligible ở short-input desktop. Không gọi TTQ là main-conference ICLR acceptance; PDF là Test-Time Updates workshop. Đây là prior trực tiếp chống claim “thích ứng quantization với input mới” là ý tưởng chưa có.

## 5. Giảm computation theo input, không nhất thiết giảm weights

### PABEE — dừng khi dự đoán ổn định qua nhiều tầng

[PDF snapshot](https://arxiv.org/pdf/2006.04152), §3. Mỗi tầng có classifier/regressor. Training heads/backbone bằng supervised objectives; inference đếm số lần liên tiếp argmax không đổi (classification), hoặc prediction change dưới threshold (regression). Đủ patience thì exit. Shapes logits mỗi tầng `[B,C]`, chỉ chạy đến layer được chọn.

Stability không đồng nghĩa correctness; thêm heads/gating có overhead, batch có thể phải đợi samples khó. Đây là prior nonretrieval rất trực tiếp. URL lưu chưa pin revision number; không gắn latest version tùy ý. Không suy từ confidence thấp/cao một tầng ra exit đáng tin.

**Simple English:** Stop when several consecutive layer predictions agree, rather than trusting one layer's confidence alone.

### LEAP — học để intermediate embedding thực sự dùng được khi exit

[ACL Industry 2026 PDF](https://aclanthology.org/2026.acl-industry.52.pdf), §3–4, Tables 1/5/6/7. Loss gồm final cosine KD, mapped intermediate cosine, exit-quality sigmoid margins tới teacher-final và **stop-gradient student-final**, cùng similarity KL. Student được update; teacher cố định. Inference chỉ so pooled vector hiện tại với vector **k tầng trước**: `cos(p_l,p_(l−k))≥θ`; không cần tính layer cuối chưa chạy.

Paper báo 1.61× measured latency ở batch1 trên NVIDIA L4; layer reduction 1.80× là số khác. STS-B .760±.006 so controlled baseline .777; published external MiniLM .831 có training khác. Table6 retrieval early-exit average giảm 13.8% so LEAP full, ArguAna giảm 24.7%, SciFact giảm 13.1%. Đây là giới hạn quan trọng, không chỉ trích speedup. Table5 cột speedup/layer reduction cần đọc cùng Figure3 và Table7 để không lấy 1.80× làm measured speed.

Không nâng quan sát của paper thành định luật “mọi internal KD đều không thể early exit”: architecture/loss/threshold của controlled setting mới là đối tượng. Giới hạn suy ra: cần strong fixed-depth baseline, quality-matched latency và batch throughput. Evidence semantic failure có thể đáng khảo sát nhưng paper đã biết task dependence.

**Simple English:** Train useful intermediate embeddings, then compare already-computed layers to decide when to stop.

### Jasper-Flash — nén chuỗi token trước attention, rồi học thích nghi

[EMNLP 2026 PDF](https://aclanthology.org/2026.emnlp-main.1125.pdf), §2–4. Hai normalized teacher vectors 1024D ghép thành normalized 2048D target; cosine của target bằng mean teacher cosines. Qwen3-Embedding-0.6B student đổi sang mean pooling và head 1024→2048. Sau embedding: SwiGLU token-wise giữ `[B,L,1024]`, AdaptiveAvgPool1d giảm L; threshold80 giữ nguyên câu ngắn, câu dài dùng `L'=80+(L−80)ρ`.

Curriculum: học semantic target → fixed compression → random compression ratio với cosine và batch Gram-MSE → retrieval adaptation InfoNCE hard negatives + cosine + KL. Student/compressor/head học; teacher target cố định. Đây là **token/computation compression**, không chỉ vector/index compression. Dữ liệu 12M bilingual rồi 2.5M retrieval instances; không thể quy toàn bộ gain cho average pooling.

Paper báo English MTEB Mean(Task)74.75 ởρ=.5, 74.22 ởρ=.1; đây là aggregate nhiều task, không accuracy. Effectiveness max length1030, latency còn khảo sát2048 trên RTX4090; không trộn settings để claim quality ở2048. Paper đã nêu signal dilution và có stage/single-teacher ablations. Gap “pooling mất nghĩa” chỉ mở sau khi tìm failure thật hơn controls của họ.

**Simple English:** Pool long token sequences before expensive attention, and train progressively so the shorter sequence retains useful meaning.

## 6. Lab còn có nén bộ nhớ attention, khác pruning weights

### OCTOPUS — giữ KV states hữu ích trong cache có giới hạn

[ACL 2026 PDF](https://aclanthology.org/2026.acl-long.1631.pdf), §3–4 và budget mechanism. Backbone frozen; train tiny MLP gates per token/KV head. Gated softmax thêm `log(g_i)` vào attention logits. Stage1 attention-output matching + sparsity/entropy gate penalty; stage2 LM loss + same penalty. Inference lưu K/V/g, giữ sink/recent slots và top utility trong ngân sách B. Cache `[layers,B,heads,d_head]` bounded theo history length.

Đây là compression của **runtime state**, không làm backbone weights nhỏ hơn; gate còn thêm parameters. Những KV đã evict không tự khôi phục được. Paper so reasoning tasks dưới memory constraints; hơn full-cache teacher trên một task không có nghĩa dominance mọi task. Giới hạn suy ra: utility được gán lúc token tạo, selection/cache overhead và hardware implementation cần đo; không suy ra cue retention hoàn hảo từ attention weights.

**Simple English:** Keep exact key-value states for selected tokens under a fixed cache budget, using learned utility gates.

### CRISP — chọn sparse attention pattern trong prefill

[EMNLP 2026 PDF](https://aclanthology.org/2026.emnlp-main.184.pdf), §2–3/Algorithms1–4, Figure3. Từ Q/K/V `[n,d]` mỗi head, chọn recent representative queries, tính proxy attention `[b,n]`. `Cstruct` là mass tại sink/local anchors, route sang Vertical-Slash hoặc pooled-estimation path. VS dùng sink-aware noise floor chọn blocks; PE dùng pooled Q/K, normalized mass và cumulative coverage; cuối chạy sparse attention trên indices đã chọn.

Không training/KD bắt buộc: đây là inference routing/index selection trên pretrained model. **Cstruct đo structural mass, không trực tiếp là entropy**; paper nói hai thứ tương quan trong các kiến trúc sink-having được thử. Giảm prefilling attention FLOPs khác giảm model size hay KV-cache bound. Giới hạn đã nêu trong text: architectural sink/local assumption không phải property chung của softmax; proxy/search/sort overhead và long-context settings quyết định actual gain. Không dùng để hứa tăng tốc MiniLM short sentences.

**Simple English:** Read an inexpensive attention proxy, select a suitable sparse pattern, and compute attention only for the selected blocks.

## 7. Kiến trúc student cực nhẹ và phản ví dụ gần

### Model2Vec — code công khai, chưa pin commit

Đã đọc các snapshot `model2vec_distillation.py`, `model2vec_inference.py`, `model2vec_static.py` và lưu hash/URLs ở registry. Đây là **source-code reading**, không gọi là đã đọc full research paper. Tạo contextual model's token/vocabulary embeddings, optional PCA/postprocessing, rồi static token lookup + pooling khi encode. Student không chạy toàn Transformer cho mỗi câu. Cần phân biệt options của snapshot, không cho rằng mọi model dùng cùng normalization/PCA.

Lợi ích tốc độ đi cùng mất contextual token computation; câu có negation/order/multiple meanings cần đo thực chứ không kết luận từ kiến trúc. CMOW/matrix-embedding prior đã giữ word order, nên “thêm thứ tự từ vào static student” chưa mới. URL main không khóa commit; SHA cố định nội dung đã đọc, chưa xác minh đây là release benchmarked nào. `StaticEmbedding.py` URL thử trả404 được giữ trong manifest, không coi là source đã đọc.

### The Rescue Effect — early exit kết hợp quantization đã có

[v1 PDF](https://arxiv.org/pdf/2605.26415v1), §3–4. CLIP ViT-B/32 weight-dynamic-INT8 setting; shallow patch-token spatial mean/LayerNorm rồi per-exit projection tới text embedding space. Learned gates dùng confidence/top2 margin/spatial-activation variance, học từ held-out correctness labels. “Quantization noise tăng theo depth” được đo trong setup này, không phải quy luật mọi transformer. Gate requires labels/splits and overhead; noise-reduction argument có i.i.d. assumptions. Counterprior trực tiếp cho “quantize + earlyexit” và “lấy intermediate representation để tránh noise”. Không ngoại suy vision patches thành text spans mà không kiểm.

## 8. Hướng nào còn đáng kiểm và cần dừng ở đâu?

1. **B1: critical-cue retention dưới nén token/depth.** Tìm lỗi trên paired inputs có nhãn đúng, matched quality/cost, so simple pruning, L3Prune/strong token baseline và supervised recovery. Jasper/LEAP/Rescue đã rất gần; failure slice cần cụ thể, lặp lại và còn sau controls. Không mặc định thêm evidence loss.
2. **B2: chọn compressor theo cost thật và shift.** Dùng một model family/hardware. So actual packed/structured implementations; calibration fit-only, task metric locked-dev, peak RAM/p50/p95/tokens và recovery cost. DRQ/TTQ/CLC làm broad novelty thấp; có thể chỉ là feasibility result.
3. **Chưa chọn một method.** CPU/cached vectors hiện tại đủ kiểm index payload/pool effects, chưa đủ đo encoder compression. Không có run mới của các model/paper này, không official-test evaluation. Những con số SciFact của ta không phải benchmark thắng các papers trên.

**Simple English:** First demonstrate a repeatable failure that strong existing methods do not already fix. Only then design a new recovery or selection method.

## 9. Search/coverage và giới hạn

Families được chọn: depth/structured pruning, low-rank/rotation, weight/activation quantization, early exit/token compression, KV/sparse attention, static embedding. Nguồn dùng primary arXiv/ACL/public-author-code; không dùng review blogs làm bằng chứng method. Registry gắn bản vN khi URL có; AWQ/PABEE và Model2Vec snapshot chưa đủ xác nhận exact release/version, đã đánh rõ.

21 PDF được lưu ở `compression_sources/`; LEAF nằm trong supplement dưới đây. Methods đọc chọn lọc, appendices chưa exhaustive. Không bao phủ mọi compression paper của toàn ngành hoặc mọi publication của lab; công trình khác và access depth của vòng trước vẫn ở `survey_lab.md`/`survey_external.md`. PDF tải được không tự đồng nghĩa đã kiểm code hoặc tái lập.

## 10. Đối chứng encoder KD

### LEAF — đối chứng encoder KD đơn giản nhưng mạnh

[ACL 2026 PDF](https://aclanthology.org/2026.acl-long.2008.pdf), §3, §3.1–3.2, related-work context. Cache teacher vectors `[N,d_t]`. Student tokenizer → **trainable Transformer backbone** → masked mean pooling `[B,d_s]` → trainable linear `[d_s,d_t]` → normalize nếu teacher normalize. Loss paper Eq.3 là **L2 norm** `||y−t||₂`, không tự sửa thành squared MSE. Cả backbone và output head được AdamW update. Không cần relevance labels/hard negatives; black-box teacher chỉ cần embeddings.

Teacher-compatible space cho phép student query / teacher document asymmetric retrieval; paper còn thử multitask và kế thừa MRL/output quantization robustness khi teacher có. Đây là counterprior trực tiếp cho cách nói “MSE/vector regression không thể distill embedding tốt”. Corpus/query mixture, init và training schedule là thành phần lớn; 23M student/under100 A100-hours budget được paper báo không có nghĩa rẻ trên CPU này. Main-source sections đã đọc; chưa tái lập all leaderboards hay full appendix.

Khác code hiện tại của ta: LEAF gửi gradient vào encoder từ text; code ta gửi gradient vào W384×64 từ cached vectors. Tận dụng được data-isolation/logging/metrics, nhưng muốn encoder KD phải có forward text→model và chứng minh backbone nhận gradient.

**Simple English:** Regress teacher embeddings while training the whole small encoder; a projection-only cache experiment is a different intervention.
