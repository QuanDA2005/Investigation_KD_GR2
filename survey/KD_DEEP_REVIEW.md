# Track A — Đọc sâu Knowledge Distillation (28/11/2026)

Đây là khảo sát phương pháp thực sự: đã tải, lưu SHA-256 và đọc những phần method/results/limitations được ghi dưới đây của **11 full-text chính**, cộng **SAMD ở mức source code** và MoL ở mức publisher preview. Không gọi SAMD/MoL là đã đọc full paper. Ba công trình phản biện cơ chế KD được đọc thêm ở những phần chỉ rõ. Không chạy training model. Chỉ có một phép thử autograd bằng tensor giả để kiểm một đường gradient trong public script.

Phạm vi gồm encoder phân loại/STS, pretrained Transformer và mô hình sinh văn bản. Retrieval là một ứng dụng có thể chọn sau; khảo sát này không cố dẫn mọi phương pháp về SciFact, index hay score KD. Pilot 20 updates cũ không đủ bác bỏ KD nói chung.

**Dữ liệu nguồn:** `KD_SOURCES.json` có phương trình, pipeline, shapes, đường gradient, phiên bản, phần đã đọc và giới hạn từng bài; `kd_sources/` giữ PDF, text extraction, code snapshot và log. Số dưới đây là **tác giả báo cáo**, chưa tái lập. “A” là giới hạn tác giả nêu; “I” là suy luận/kiểm tra của người khảo sát.

## 1. Đọc loss để hiểu model đang học gì

Teacher là model cung cấp tín hiệu; student là model sẽ triển khai. Một batch có B văn bản. Encoder tạo hidden states `H[B,L,D]`; pooled sentence vectors là `E[B,D]`. Generator còn tạo logits `Z[B,L,V]` cho V token có thể sinh. Hai tokenizer có thể cho `L_s != L_t`, hai model có thể có `D_s != D_t`, nên không thể trừ mọi tensor trực tiếp.

Hãy theo một mẫu: “A inhibits B.” Teacher có thể tách `inhibits` thành một token, student thành hai. Có bốn quyết định độc lập: **trích kiến thức nào**, **ghép đối tượng nào**, **phạt khác biệt nào**, **lấy gradient/update thế nào**. Thêm một loss không tự trả lời ba câu còn lại.

### Vector, relation, probability là ba mục tiêu khác nhau

Cho student vector `s[D_s]`, teacher vector `t[D_t]`, projector `W[D_s,D_t]`. Cosine loss `1−cos(sW,t)` buộc hướng gần nhau; độ dài vector có thể khác. MSE `||sW−t||²/D_t` còn phạt độ dài và vị trí tọa độ. `W` có thể làm loss thấp trong khi representation chưa tốt cho task; phải kiểm đầu ra student dùng lúc inference có đi qua W không.

Với E chuẩn hóa theo hàng, `G=EEᵀ[B,B]` mô tả quan hệ giữa các mẫu. Loss `||G_s−G_t||²/B²` giữ hình học batch nhưng không buộc cùng hệ tọa độ. Nếu `E_s=E_t R`, `RRᵀ=I`, hai Gram giống hệt. Đây là phép tính minh họa của báo cáo, không phải một gap mới. CKA còn chuẩn hóa alignment giữa hai centered Gram; CKA cao là evidence về cấu trúc được đo, chưa phải correctness của quan hệ ngữ nghĩa.

Với logits z, `q=softmax(z/τ)`, target p cố định, forward KL là `Σ_v p_v log(p_v/q_v)`. Đạo hàm theo `z_v` là `(q_v−p_v)/τ`, trước hệ số giảm trung bình và `τ²` nếu có. Gold CE thay p bằng one-hot. Teacher tự tin nhưng sai sẽ kéo student về nhãn sai mạnh; entropy thấp không chứng minh hữu ích.

### Ví dụ gradient để tránh hiểu nhầm “teacher frozen”

`t = teacher(x)` dưới no-grad chỉ cố định teacher. Nếu `u = projector(t)` được tính **ngoài** vùng no-grad, projector vẫn học được. Nếu cả phép chiếu nằm trong `inference_mode`, projector không có gradient, dù tên tham số xuất hiện trong optimizer. “Có trong optimizer” và “nhận gradient” là hai điều kiện khác nhau.

Generator có thêm vấn đề distribution: prefixes có thể lấy từ gold, teacher hoặc student. GKD lấy student prefixes rồi backprop loss ở prefixes đó, không backprop qua hành động sampling. MiniLLM tối ưu sequence reverse KL bằng estimator có thành phần policy gradient. Hai cách không đồng nhất chỉ vì cùng dùng reverse KL ở một nơi.

**Simple English:** Choose the teaching signal, align the objects, define the loss, and trace the gradient. A smaller loss alone does not prove useful transfer.

## 2. Hai nền tảng encoder: TinyBERT và MiniLMv2

### TinyBERT — dạy nhiều chỗ, qua hai giai đoạn

[Proceedings full text](https://aclanthology.org/2020.findings-emnlp.372.pdf), §3, Tables 1/3/7; code được khóa tại commit trong JSON.

Pipeline: general corpus → teacher BERT và student → embedding MSE, hidden MSE qua projector, attention-score MSE; sau đó teacher đã fine-tune task → augmented task data → intermediate KD rồi prediction KD. Attention target là **score trước softmax**, không phải attention probabilities. `H_s[L,D_s]W=H'_s[L,D_t]`; attention mỗi head `[L,L]`; output logits `[C]`.

Student/projectors được update; teacher là target của từng stage. Table 3 ablates general KD/task KD/data augmentation; vì vậy so một loss mới với student không có cùng khởi tạo/augmentation sẽ trộn nhiều can thiệp. A: bài không có mục limitations riêng theo chuẩn hiện nay. I: mapping token/head trực tiếp cần cấu trúc tương thích; training corpus, augmentation và task teacher đều tạo chi phí. Kết quả GLUE không phải embedding retrieval.

**Simple English:** First learn general Transformer behavior. Then learn the task teacher using the same architecture and data controls.

### MiniLMv2 — đổi attention heads thành relation heads

[Proceedings full text](https://aclanthology.org/2021.findings-acl.188.pdf), §3, Tables 1/7/8.

Pipeline: cùng tokens → Q/K/V của teacher và student → concatenate rồi chia thành cùng số **relation heads** A_r → `softmax(QQᵀ/√d_r)`, tương tự KK/VV `[A_r,L,L]` → row KL teacher→student. Chỉ teacher layer chọn trước dạy last student layer; teacher lớn thường dùng upper-middle layer.

Không cần hidden widths hay số attention heads gốc bằng nhau. Student nhận gradient qua dot-products/softmax; teacher cố định. Table 1: 6×384 BERT-base teacher có 22M parameters, aggregate dev 78.2; không lấy average gồm nhiều metric làm một accuracy. Tables 7/8 kiểm relation types/head counts. A: không có limitations riêng. I: upper-middle layer selection và quadratic token relations vẫn là lựa chọn thực nghiệm; không giải quyết khác tokenizer. Cần baseline truncated encoder và task-agnostic initialization đúng phiên bản.

**Simple English:** Match relations among tokens after regrouping heads. Teacher layer choice matters as well as teacher size.

## 3. Lab encoder KD: từ cached output tới token/layer alignment

### TALAS — có thể dùng teacher output cache, vẫn dạy theo depth

[Published PDF](https://aclanthology.org/2026.acl-long.1509.pdf), §3 Eq.3–7, Algorithm 1, Tables 1/2/7/8, §7.

Teacher sentences `[B,D_t]` được cache. Upper student layers `[B,D_s]` qua `W_l[D_s,D_t]` học cosine target (TAMD); mọi cặp layer kề giữ cosine-Gram `[B,B]` bằng squared Frobenius/MSE (LASD). Hai dropout views cho SimCSE. `L=λ1 L_SimCSE+λ2 L_TAMD+λ3 L_LASD`. ASAM: lấy gradient, perturb weights, tính gradient tại weights đã perturb, cập nhật weights gốc.

Teacher không inference lại mỗi update. Student/projectors học; **paper không ghi detach upper LASD target trong Eq.5**, không tự khẳng định một chiều gradient. Table 1 Qwen3-0.6B→MiniLMv2 H384 average 74.79 vs EMO 72.98 trong protocol này. A: English-centric, compute/data scale hạn chế, ASAM hai forward/backward passes. I: upper layer chỉ là hypothesis về khả năng học; ASAM cần matched wall-clock control. TALAS vẫn dùng một thành phần MSE quan hệ; “MSE đơn giản nên vô ích” không phải kết luận của bài.

**Simple English:** Cache sentence targets, teach upper layers, connect adjacent student geometries, and optimize with two-pass ASAM.

### EMO — một nhánh giữ attention, một nhánh vận chuyển hidden states

[Published PDF](https://aclanthology.org/2025.emnlp-main.385.pdf), §3 Eq.6–22, Tables 1–4, Appendix A/C, §7.

MinED tìm tokens ghép 1–1; nhận teacher attention để chọn top-m. Attention rows `[m,L_s]`/`[m,L_t]` → Gram `[m,m]` → `Σ_l (1−√CKA)` (IRA). Nhánh OTIS dùng toàn bộ final tokens: `C=1−softmax(H_s(H_tP)ᵀ/√D_s)[L_s,L_t]`, importance masses và entropy OT; loss `<T*,C>`. Tổng `α CE+(1−α)(IRA+OTIS)`.

Student/P học; solver detach chưa code-audit. Table 1 Patent accuracy 66.5 vs SFT 63.1; SciTail 90.9 vs88.1. A: IRA bỏ tokens không ghép/không chọn; OTIS xét toàn bộ. I: printed Eq.9–10 viết `A[m,L] H_m[m,m]`, sai kích thước khi `L!=m` (đã xem PDF p5). Khi triển khai cần ghi rõ dùng left centering `H_m A` hoặc centered Gram; không sửa âm thầm rồi gọi exact replication. Teacher fine-tuning trong setup là bước chuẩn bị, không tự hiểu teacher jointly-updated trong KD.

**Simple English:** Match attention relationships on reliable token pairs; align all final token features with transport.

### MoL — teacher target là hỗn hợp layer, chưa có fulltext

[Publisher preview](https://www.sciencedirect.com/science/article/pii/S0950705126007276), DOI10.1016/j.knosys.2026.116001.

Preview mô tả Cross-Layer Attention dùng lexical embeddings và final context để ghép teacher vào token space student. Mỗi student layer được dạy bởi CKA-weighted mixture của một cửa sổ teacher layers. Có LLM2Vec/BGE-M3/Qwen3→BERT/TinyBERT, classification/pair/STS.

**Unknown:** full equations/normalization, loss coefficients, detach mixture weights, optimizer và đầy đủ ablation. Không suy diễn “softmax CKA” hay “gradient đi qua weights” nếu chưa có nguồn. Claim1–2% từ abstract chưa được xác định là absolute hay relative. Đây là prior trực tiếp chống claim “adaptive teacher-layer mixture chưa có”, nhưng chưa đủ để triển khai faithful baseline. Chỉ preview, không xếp vào11 fulltext đã đọc.

**Simple English:** A student layer can learn from a mixture of teacher layers. The exact published implementation remains unavailable here.

### SAMD — full paper đóng, public code đọc được và có đường gradient cần kiểm

[Publisher preview](https://link.springer.com/article/10.1007/s10994-026-07076-0), published05/06/2026; [locked repository](https://github.com/Thang1703hrsh/SAMD/tree/9ca6028a950cd65365c420c855716dcd65af58a9).

Code `code/mrd_loss.py`: offsets overlap→A `[L_s,L_t]`; chọn teacher tokens; `A_sel Att_t A_selᵀ`→student token space; top student submatrix→coverage-weighted `(1−CKA)`. Prefix cosine KD trung bình các d và full D, cộng SimCSE task loss trong public script. Đây là mô tả **code snapshot**, không đồng nhất loss published.

Audit `scripts/train_samd.py` lines323–338: projector teacher→student nằm trong `torch.inference_mode`; lines279–282 vẫn đưa projector vào optimizer. Phép thử synthetic cùng pattern trên PyTorch2.14.1 CPU: student gradient=True, projector gradient=False; chuyển projection ra ngoài inference mode cho cả hai=True. Log/code lưu trong `kd_sources`. Chưa chạy SAMD, chưa kết luận published numbers sai. Ngoài ra fast span function dùng overlap-length còn main function dùng Jaccard IoU; notebook/script route phải khóa. Fulltext tables/limitations chưa đọc được.

**Simple English:** Public code shows the alignment computation. One script freezes the projection operation too; optimizer membership does not restore its gradient.

## 4. Lab generator KD: span, trajectory, dual-space

### SRA — span chung giải quyết nhiều token thành một đơn vị

[arXivv2 full text](https://arxiv.org/html/2605.01205v2),02/06/2026; Eq.2–12, Tables1–4, §7, AppendixD.

LCS trên token end-offsets tạo spans chung. Last-token attention cung cấp token weights; Eq.3–4 cộng hidden states với **weights chuẩn hóa toàn sequence**, không tự thay thành mean chuẩn hóa riêng span. `C_s[M,D_s]W` học weighted cosine với `C_t[M,D_t]`; pairwise cosine differences `[M,M]` giữ geometry. LM heads của span states → shared vocabulary `V_t∩V_s` → span KL. Tổng `α CE+(1−α)(L_HS+L_spanKD)`.

Student/head/W có gradient; code detach chưa xác minh. Table1 Mistral7B→TinyLLaMA1.1B average22.52 vsDSKD21.33 trên5 benchmarks. A: static vocab mapping bỏ dimensions ngoài giao; online teacher inference vì cache spans lớn; scopecompute hạn chế. I: pooling là abstraction, không phải bằng chứng reasoning mechanism; causal span-logits không được diễn giải là exact probability của chuỗi nhiều token.

**Simple English:** Align common spans, pool features, preserve span geometry, and teach shared-vocabulary predictions.

### MTA — word ở dưới, phrase ở trên; bổ sung vào generator KD

[Published PDF](https://aclanthology.org/2026.acl-long.1507.pdf), §3 Eq.5–14, Tables1–7, §7.

Same tokenizer. Parser tạo words ở lower layers, noun/verb phrases ở higher layers. Token weights lấy từ hidden-similarity attention **bỏ causal mask/self-loop**, không lấy thẳng causal attention centrality. Weighted span averages `[M_l,D]` → pair cosine geometry; `L_DSA` so teacher/student tại mapped layers. Hidden cosine qua `W_l` cho thêm `L_Hid`. `L_total=L_base+λ_DSA L_DSA+λ_Hid L_Hid`; base có thể làDistiLLM/DistiLLM2/FDD.

Student/projectors học, teacher target; không có claim distill derivative bằng finite differences trong chính DSA. Table1 GPT2XL→GPT2120M,DistiLLM20.21→+MTA21.45 meanROUGE-L. Tables2/3 kiểmloss/granularity; Table7 đã có **time-matched baseline** nên không thể gọi mọi internalKD là thiếu time control. A: parser/structure overhead, budget/benchmark scope. I: extracted phrases là semantic units do parser chọn, chưa chứng minh đó là causal decisive evidence.

**Simple English:** Align word relations early and phrase relations late, alongside an existing generation distillation objective.

### DWA-KD — entropy chọn tín hiệu, Soft-DTW ghép sequence

[Published PDF](https://aclanthology.org/2026.findings-eacl.181.pdf), §3 Eq.7–25, Tables1–3/7, limitations.

DSKD projectors/cross-model attention tạo predictions trong cả student và teacher vocab. Student-space weights=`H_s·max(p_t→s)`; teacher-space weights=`1−H_t/logV_t`, được normalize theo sequence length. KL trong hai spaces và auxiliary CE. Embedding/hidden states qua projection tạo cosine cost `[L_s,L_t]`; normalized Soft-DTW loss so cross-cost với self-cost; entropy/attention quyết định penalty band. Tổng CE+weightedKD+DTW.

Student/projectors học. **Eq.22 dùng indicator** ngoài band: Soft-DTW có gradient qua cost, nhưng selector band không trơn theo center/width; không gọi toàn pipeline everywhere-differentiable. Table1 Qwen1.8B→GPT2120M meanROUGE-L17.68 vsDSKD16.68; Table7 batch4 peak29.92GB, step0.45s trong setup tác giả. A: quadratic sequence cost, projection initialization, compute scope. I: entropy confidence vẫn có thể sai; không suy đủ chạy trênRTX3060 từ student parameters.

**Simple English:** Weight useful-looking token targets in two vocabularies and align sequence features with soft time warping.

## 5. Capacity gap và student-generated data: prior ngoài lab

### Teacher Assistant KD (TAKD) — teacher mạnh hơn không tự dạy tốt hơn

[AAAI2020 full text](https://cdn.aaai.org/ojs/5963/5963-13-9188-1-10-20200513.pdf),pp2–6, Tables1–4, Figures2/3.

Train intermediate-capacity assistant từ teacher bằng CE+temperature KD; freeze assistant; train student từ assistant. Outputs `[B,C]`; kiến trúc teacher/assistant/student khác size, chung labels. Update assistant rồi student, không cần assistant ở inference.

Table1 CIFAR10CNN: noKD70.16, directKD72.57, TAKD73.51; ImageNetResNet65.20/66.60/67.36. Đây là vision evidence cho capacity gap, không tự chuyển số sangNLP. A: chọn assistant size có thêm burden. I: setup nói **top1 test accuracy sau120hyperparametertrials**; cần lưu giới hạn tuning khi dùng số, không copy protocol đó. Chi phí training assistant phải vào ledger. JSON giữ notation KL gốc; không tự suy argument order của implementation từ tên hàm trong paper.

**Simple English:** An easier teacher can be a better teacher, but the extra training cost and tuning protocol matter.

### GKD — prefixes của student là một trục thiết kế riêng

[v3 full text](https://arxiv.org/html/2306.13649v3),17/01/2024, §3Algorithm1/§4/Appendix.

Sample fixed-data batch với probability1−λ, hoặc student-generated batch vớiλ. Teacher chấm next-token distributions ở chính prefixes đó. Loss là average conditional divergence, có thểF-KL/R-KL/JSDβ. Shapes `[B,L,V]`; student update, **không gradient qua sampling distribution**. Student bắt đầu từSFT checkpoint.

T5XL teacher3B; students77M/250M/800M; XSum/translation/GSM8K/instruction, cùngSFT init cho baselines. Authors thấy divergence tốt nhất phụ thuộc task và diversity–quality tradeoff. A: cần student tạo được sequence đủ chất lượng; reverseKL có thể giảmdiversity; generation tăngcost. I: không gọi GKD “General Knowledge Distillation framework” arxiv2306.06629: đó là bài khác. Sampling intervention và divergence intervention phải tách trongablation.

**Simple English:** Ask the teacher how to continue the prefixes the student actually produces.

### MiniLLM — sequence reverseKL khác local tokenKD

[latestv6 full text](https://arxiv.org/html/2306.08543v6),31/01/2026; §2Eq.1–7/Algorithm, §3, AppendixC.

Minimize `E_x,y~qθ log(qθ(y|x)/p(y|x))`. Gradient được tách thành exact-vocabulary single-step term và future-return policy-gradient term. Sampling hỗn hợp teacher/student; importance weights được xấp xỉ theo token để giảm variance; thêm length normalization, PPO-style clipping và pretrainingLMloss. Teacher fixed, student update; same-vocab families.

GPT2/OPT/LLaMA students120M–7B; teacher1.5B/13B; evaluateROUGE-L,GPT4feedback, exposurebias, calibration và diversity. A (methoddiscussion): rewardhacking/variance/short-outputbias cần các biện pháp trên. I: full optimization không phải chỉ thay KL arguments; cached gold-logits baseline không matched data distribution. Latestv6 đổi title thành *On-Policy Distillation*; không trộn text phiên bản mới với citation năm2023 mà không ghi version.

**Simple English:** Optimize whole-sequence reverse KL using both local distribution gradients and future generation feedback.

### DistiLLM — độ trễ sinh data cũng là chi phí nghiên cứu

[v2 full text](https://arxiv.org/html/2402.03898v2),03/07/2024; §3Algorithm1, §4–5, AppendixA/C; [locked loss source](https://github.com/jongwooko/distillm/blob/d47e77ff9d27721783b32213be38c1204230cc0a/distillm/losses.py).

`SKLα(p,q)=KL(p||αp+(1−α)q)`; `SRKLα(p,q)=KL(q||(1−α)p+αq)`. Student-generated outputs được replay từbuffer; probability sử dụngφ được tăng khi validation loss xấu; frequency tạo mới=`φ(1−t/T)`. Dạy conditional logits `[B,L,V]`, student update, không gradient qua token sampling. Code giữ gradient qua student phầnmixture.

Benchmarks instruction/summarization/translation; soSFT/KD/SeqKD/GKD/MiniLLM, cóefficiencyablation. A: additionalGPUcost, hyperparameter/skew/data-sampling dependence; giới hạn tổng quát hóa trongAppendixA. I: “newskewloss” và “reusestudentoutputs” đã có; scheduler của bài dùngvalidation, phải tínhselectioncost và không dùngofficialtest. Không gọi mọi replay là on-policy.

**Simple English:** Stabilize the conditional objective and reuse student outputs to reduce generation cost.

## 6. Ba đối chứng làm thay đổi cách phát biểu gap

**CHAD/EWAD+CPDP**, [v1 full text](https://arxiv.org/html/2607.19956v1),22/07/2026,§3–6. CHAD label probe bằng cosine giữa per-sample KD gradient và mean validation CE gradient; fit regressor rồi gate KD, goldCE giữ nguyên. Gradient alignment gate vì thế đã cóprior trực tiếp. Teacherconfidence là comparator của paper, không phải giải pháp mới mặc định. Báo cáo trênBangla summarization không chứng minh mọi task có51.3% harmfulsamples. Đã đọcmethod/setup; không auditcode hay tái lập70GPUhours.

**A Functional Perspective…**, [v2 full text](https://arxiv.org/html/2510.12615v2),§3 vàintroresults; fullPDF56pagesđược lưu nhưng không đọc hếtappendix. Đã có random-control distillation, functional similarity và negativeasymmetrictransfer. Accuracygain không tự chứng minhteacher-specific knowledge; student có thể họcwrongteacherbehavior. Không gán title bảnv1 (*Rethinking…*) cho bảnv2 hiện dùng.

**What Mechanisms Does KD Distill?**, [PMLR243fulltext](https://proceedings.mlr.press/v243/wu24a/wu24a.pdf),pp1–5. Dùng counterfactual để phân biệt mechanisms; khảo sát logits-only,Jacobianmatching,contrastiveKD. “Student có cùngprediction nhưng dùngshortcutkhác” và “counterfactualmechanismdiagnostic” đã cóprior. Syntheticmechanismresults không tự bảo đảm textedits người làm là valid.

Root report đọc bổ sungGRACE/CALA/IWD; phải đọc các section đó trước khi chốtteacherselection/invariancegap. Khảo sát này không gọi ba tên đó là methodfulltext do người viếtfile này đã đọc.

## 7. Synthesis: khoảng trống có thể kiểm, chưa có novelty claim

### A1 — Chất lượng ghép token/span có che mất decisive semantic cue không?

**RQ:** Khi số calls/budget cố định, alignmentcoverage/CKA cao có phân biệt được preserved meaning và changed meaning (phủ định, số lượng, vai tròA/B) không? Đối tượng là classification/STS trước, có thểgen sau; không cầnretrieval.

**Nearestprior/counterargument:** EMO đã chỉ rõ excludedtokens; SAMD tăngcoverage, SRA dùngspan, MTA chọnword/phrase; Mechanisms2024 đã dùngcounterfactual; IWD đãinvarianceweighting. Vì thế “spanKD”, “counterfactualKD”, “preserveinvariance” đều không mới. Điểm cần kiểm còn lại là **alignment-specific failure taxonomy và tín hiệu đó có dự đoán transfer utility tốt hơn confidence không**, trên đúng studentbudget. Có thể không có khoảng trống nào sau đối chiếu thêm.

**Diagnostic rẻ:** 100–200 cặp fit-only có người kiểm, chia meaning-preserving và label-changing; ít nhất20cặp/kiểu. Cacheteacheroutputs, đo tokenizer fragmentation, coverage, mass củacue, CKA/embedding response, taskmargin. Có randomsame-lengthreplacement và punctuationsham. Freezeencoder; khôngtrainlossmới. Vớilabelchangingpair, teacher phải đáp đúng cảhai để gọi missedstudentcue; teacher sai thì phân loại teacherfailure.

**Falsify/stop:** alignmentmetrics không thêmpredictivevalue ngoài length/fragmentation/confidence, hoặc meaningfulfailures<20independentexamples, thì không mởnewloss. Nếu cósignal mới dùng encoderKD thật, sooutputKD,EMO/SAMDstyle/SRA thích hợp, shuffledalignment,uniformweights; giữcalls,initialization,labels,optimizerbudget. Improvement phải xuất hiện trênlockeddev và ít nhất2task/2tokenizerpairs trước khi nóigeneral.

### A2 — Teacher nào tốt phụ thuộc student đã bị nén kiểu gì?

**RQ:** Rankingteachertransferability có đảo khi cùngstudentfamily bị depthdrop so vớiwidth/lowrank, dù teacheraccuracy không đổi? Đây là cầu nối có thể giữaA/B, không bắt buộc hai trackhợp nhất.

**Nearestprior/counterargument:** TAKD,MiniLMv2layerselection,TALAScapacitygap,MoLmixture vàGRACE đã trực tiếpxử lýcompatibility. Không claim “chọntheoteacherstrength là sai” mới. Potentialcontribution chỉ còn controlledinteraction: **compressionoperator × teacher × teachingunit** tại matchedquality/cost, nếu chưa cóprior bao phủ chínhsetting.

**Diagnostic rẻ:** frozen teacher3size/domainchoices; student2architectureshapes và cùngfitdata. Đo teachererroroverlap, per-layerrelationmatch, adapterfitresidual vớivalidationfold tách. Chưatrainteacherassistant. Testteacherordering bằngshortmatchedencoderKD schedules chỉ sau memorysmoke. ControlsSFT,outputKD,oneinternalKD,random/permutedtarget; cùnginit vàtokenbudget. So teachercompatibilityselector chỉ nếudự đoán trước đượcordering trênfold khác; không chọnposthocbestteacher bằngofficialtest.

**Falsify/stop:** interactionordering không ổn định acrossseeds/splits, hoặc teacheraccuracy/GRACEbaseline giải thích hết, dừngmethodclaim; có thể báo nullinteraction. Mộtgradientcosinebatch không thay matchedtrainingeffect.

### A3 — Đổi teachingunit có còn đáng ở teacher-call/wall-clock budget nhỏ?

**RQ:** Trênstudent60–150M, outputcachedKD/internalspanKD vàon/off-policylogitKD nằm ở đâu trêncurvequality–teacherforwardtokens–VRAM–elapsedtime? Khi nào mộtinternalunitthêm ích ngoài việc mua thêmdata/steps bằngcùngbudget?

**Nearestprior/counterargument:** TALAS đãcachedoutput, MTA cótimecontrol, SRA nêucachestorage, DWA cóquadraticcost, GKD/MiniLLM/DistiLLM đãsupport/replaytradeoff,CHAD đãprobeutility. “Compute-efficientKD” không phải gap mới. Có thể chỉra empiricalunderreportedregime; cần kiểmthêmtrajectoryteacherselection/DRQ/Jasper/GRACE trongroot trước methodnovelty.

**Diagnostic rẻ:** tínhbyte/cacheledger và profile10forward/backwardsteps nhỏ; tasksclassification/STS hoặc shortsummary chỉ chọnmột trước. Budgetlevels=1×/2×/4×baselineelapsedtime, cùnghardware/batch/maxlength; reportoptimizationsteps **và** measuredtime. Internalteacherstates lưuchunked hoặconlinecostthật; APIteacher chỉoutput không được giả định cóhiddenstates. Generator loggold/studentprefixfraction vàactualgenerationtokens. Không tínhteacherpretraining, nhưng tínhteacheradaptation/caching/probe/tuning.

**Falsify/stop:** khônginternalunitnào thắng strongercheapbaseline tại2budgetlevels/2seeds hoặc bottleneckchỉimplementation, dừngnewobjective. Thành công tại1dataset có thể làengineeringfinding, không universalKDlaw.

## 8. Quyết định khả thi hiện tại

A1 là **diagnosticentry** nhẹ nhất để học cơ chế token/span; A2 cầnactualencoderKD vàteachercomparators nên chưachốt; A3 làràngbuộcđánhgiáchung, chưaphảimethod. Không ưu tiên newloss chỉ vì loss nhiều thành phần. Roadmap riêng ghi gate/stoprule vàoutputs cần có. Các code-reading caveats làreproducibilityfindings, không tự biến thànhresearchgaps.

## 9. Search/access log và phạm vi thực đọc

Exactqueries trong phiên: `TinyBERT MiniLMv2 self attention relation distillation teacher assistant capacity gap paper`; `GKD on policy knowledge distillation MiniLLM DistiLLM arxiv`; `"MoL: Mixture of Layers" distillation`; `"SAMD" "Span-Aware" distillation paper`; `Improved Knowledge Distillation via Teacher Assistant AAAI 2020 arxiv Mirzadeh`; `TinyBERT Distilling BERT for Natural Language Understanding ACL 2020`.

Directchecks:11PDFURLs trongmanifest; SAMDSpringer/GitHub; MoLpublisherpreview; CHAD2607.19956v1,FunctionalKD2510.12615v2,MechanismsPMLR243. Parent cungcấpnearestpriorlead; đã mởprimaryHTML vàtảiPDF, đọc phần khai rõ. Khôngsnowballtoànbộcitationgraph. Khôngdùngmirrornotes làm chứngcứmethod.

Accessfailure: publicdownloads banđầu trongrestrictednetwork bịDNSresolutionfailure cho11URLs; retryapprovedpublicdownload thànhcông200, không phảiunavailablepaper. SAMDpublisher làsubscriptionpreview; MoL chỉpreviewindexed. Khôngláchpaywall. LabTALAS/EMO/MTA/SRA/DWA PDFs không tìmthấypubliccodeURL trongtextPDF; điềuđókhôngchứngminhkhôngcórepo. JSON đánhcodeunknown. GitHubmetadataSAMD và5externalrepos đãkhóaHEAD/timestamp; snapshotHEAD khôngtự làrelease dùngtrongpaper.

ĐãxemảnhEq.pagesEMOp5/DWAp5 đểphânbiệtparsererror vànotationthực. Khôngclaimđọcline-by-line19+13+15+16+15+12+12+8+18+23+23pages; coverage theoJSON, methodđượcđọc thực, appendiceschỉselective. KhôngbenchmarkGPU/hardware,khôngtrain,khôngsửaartifactsnghiêncứucũ.
