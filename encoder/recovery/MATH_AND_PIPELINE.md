# GR2 · Toán học, ý tưởng và pipeline

## Từ văn bản tới xác suất

Một input x=(premise,hypothesis), nhãn y thuộc {contradiction, entailment, neutral}, có canonical IDs0/1/2. Tokenizer tạo input_ids và attention_mask kích thước B×L. RoBERTa-base tạo hidden H thuộc R^(B×L×768). Classifier lấy token đầu, qua dense768×768, tanh và output3×768 để sinh z thuộc R^(B×3). p_c=exp(z_c)/sum_j exp(z_j).

Hai câu dùng nhiều từ giống nhau vẫn có thể đổi chủ thể/tân ngữ. Classification cần học quan hệ giữa câu. Latency đo tokenizer+forward, còn loss được tính từ ba scores, không từ vector index.

## Cắt cấu trúc

Gọi S là tập chỉ số lớp giữ lại theo thứ tự, |S|=8. Mỗi layer còn nguyên attention/FFN width, encoder chỉ thực hiện các layer trong S. Khởi tạo theta_S^0 bằng weights tương ứng của model12lớp theta_0. Output width vẫn768. Các layers bị bỏ không tham gia forward/backward. Số tham số giảm124.647.939 xuống96.296.451 trong cấu hình classifier hiện tại.

Định nghĩa recovery operator R_B(S,theta_0,D_fit,seed) là B optimizer updates trên kiến trúc S. Cùng seed dùng cùng chuỗi minibatch để đối chiếu các cấu hình. Một optimizer update dùng microbatch4, accumulation8, nên effective batch32.

L_CE(theta) = E_(x,y)~D_fit [-log p_theta(y|x)].

Gradient của CE đối với logit z_c là p_c - 1[c=y]. AdamW cập nhật toàn bộ student trong full mode. Head mode đặt gradient encoder bằng0, chỉ cập nhật classifier. Freeze không làm thay đổi số tham số khi inference.

Một bước SGD minh họa là theta_(t+1)=theta_t-eta*grad L. Code dùng AdamW và gradient clipping, nên actual update có moments và weight decay. Max-length192 có truncation, mọi arm giữ giống nhau.

## Vì sao điểm ngay sau cắt có thể gây hiểu nhầm?

Classifier ban đầu được train để đọc H_12. Khi suffix cut, nó nhận H_8 và có thể không còn phù hợp. Việc thay distribution đầu vào và mất phép biến đổi của bốn lớp là hai tác động cùng xảy ra. Head-only recovery kiểm tra liệu chỉnh ánh xạ H_8→z đã đủ lấy lại phần lớn điểm hay chưa. Nó không tự chứng minh encoder vẫn giữ toàn bộ kiến thức.

Hiện tượng observed là even_0>suffix_0, nhưng suffix_100>even_100 và suffix_1000>even_1000. Hai candidates chưa đủ để suy ra một quy tắc tổng quát cho mọi S. Minitron đã có prior về ranking changes.

## Accuracy tăng gồm những thành phần nào?

Với reference f_0 và student f_S, đặt a_i=1[f_0(x_i)=y_i], b_i=1[f_S(x_i)=y_i].

Accuracy_S - Accuracy_0 = (Fixed - Lost)/N,

Fixed = sum_i (1-a_i)*b_i,

Lost = sum_i a_i*(1-b_i).

Student có thể sửa nhiều lỗi cũ và đồng thời làm mất một số câu vốn đúng. CSV accuracy nhóm chưa đủ tính Fixed/Lost. Cần predictions.jsonl cùng IDs. Code từ chối label/premise metadata khác và ghép lại thứ tự theo ID.

Với nhóm G_g định trước, N_g^+=sum_(i in G_g) a_i. Retention_g=sum_(i in G_g) a_i*b_i / N_g^+. Chỉ dùng nhóm có N_g^+>=25 trong worst_retention. Nhóm nhỏ vẫn xuất số liệu nhưng không chi phối selector. Nếu không có mẫu base đúng thì retention undefined, giữ null.

Retention điều kiện theo base đúng có thiên lệch theo tập câu base làm tốt, nên báo thêm accuracy_g và Fixed. Tăng retention không bảo đảm tăng true-label accuracy toàn nhóm hoặc OOD.

## Bài toán chọn cấu trúc

Với budget short=100, long=1.000, ta muốn chọn S trước khi nhìn kết quả long.

S_hat = argmax_(S in C) mean_seed min_g Retention_g(R_100(S)),

subject to mean_seed Accuracy(R_100(S)) >= Accuracy(f_0)-epsilon.

C gồm8masks khóa trước, epsilon=0,01. Khi bằng điểm retention, tie theo accuracy rồi tên mask. Baseline mạnh là chọn S tối đa hóa accuracy sau đúng100bước với cùng panel, seed và floor. Floor có thể khiến không có candidate hợp lệ. Khi đó code trả no selection thay vì âm thầm hạ ngưỡng.

Các selectors mốc0/100 hiện chỉ dùng selector_val. Analyzer xuất cả lựa chọn per-seed và aggregate3seeds. Đánh giá1.000 trên cùng selector là exploratory. Muốn kết luận generalization cần tập khác, không chọn group/hyperparameters tiếp từ final holdout.

Không cần enumerate toàn495cách chọn8trong12ở pilot. Tám masks kiểm tra tín hiệu ban đầu và chi phí vừa phải. Tập nhỏ chưa bảo đảm optimum toàn không gian.

## KD dùng ở đâu?

Teacher trong loss stage là full12 fit-only đã có, không cần model lớn mới. Với T=2, p_T=softmax(z_teacher/T), p_S=softmax(z_student/T).

KL_T = T² sum_c p_T,c [log p_T,c - log p_S,c].

Teacher logits detach nên grad teacher=0. Gradient theo student logits của term này tỷ lệ T*(p_S-p_T). Teacher cung cấp phân bố ba nhãn, giúp student học mức độ gần nhau giữa các đáp án.

Code có năm objectives.

| Tên | Công thức thực thi |
| --- | --- |
| ce | mean CE_i |
| group_ce | mean w_(g_i)*CE_i |
| kd | mean CE_i + lambda*mean KL_i |
| gated_kd | mean CE_i + lambda*mean a_i*KL_i |
| retain | mean CE_i + lambda*mean w_(g_i)*a_i*KL_i |

a_i ở loss stage tính trên fit từ teacher prediction==nhãn đúng. w_g=N/(K*n_g), n_g đếm fit samples thuộc label×token-length group, nên mean fit weights=1. lambda=0,5. Trọng số được tính hoàn toàn từ fit. Teacher bị gate loại trên mẫu teacher sai. CE vẫn học nhãn thật ở tất cả mẫu.

Teacher-correct anchoring có thể làm student bám quá mức vào bias/uncertainty của teacher. Nó cũng có thể không cần thiết nếu CE đủ tốt. Năm objectives kiểm riêng teacher scores, correctness gate và group weighting. L_retain là average regularizer có gate, không phải giải trực tiếp min-max group risk và chưa có guarantee worst retention.

## Full-model continuation control

f_12,B=R_B(full12,theta_0,D_fit,seed) và f_8,B=R_B(S,theta_0,D_fit,seed).

So f_8,B với f_12,B giúp đo mức chênh sau cùng quy trình cập nhật. So f_8,B với f_12,0 chưa tách phần lợi do luyện thêm. Code xuất cả hai comparison khi Controls có đầy đủ.

Cùng updates/examples chưa matching FLOPs giữa12và8lớp. Muốn claim cost efficiency cần tổngwalltime, GPU, precision, batching. Selection cost phải cộng cả các candidate bị loại và teacher-cache generation.

## Framework v2

Input checkpoint+fit/selector → kiểm provenance và disjoint premise → khóa hashes/config → tạo masks thật → reference predictions → optional teacher-fit cache → train với objective/scope/seed → checkpoint100/1.000 → paired accounting → selectors → proposal cho independent validation.

Các modules baseline/ được chép nguyên từ experiment.py, research_core.py và artifact_contract.py cũ để dùng model loading, tokenizer, canonical order, hashing và predict. run_study.py thêm physical masks, scope controls, objectives, resume và stages. study_core.py chứa accounting và loss. analyze_study.py ghép predictions và chọn candidate.

Đây là framework thực nghiệm tự triển khai của GR2. CE, KL, head-only recovery, inverse-frequency weighting và short-run architecture search đều có prior. Đóng góp nghiên cứu, nếu có, phải được kiểm riêng với nearest controls.

## Isolation, reproducibility và cost

- Fit cập nhật weights và tạo teacher targets. Selector dùng chọn cấu trúc, không gradient trực tiếp.
- Dev cũ đã được xem. Tập final mới phải loại mọi premise từng vào fit, selector hoặc dev đã dùng thiết kế.
- Official test còn khóa. HANS chưa chạy trong v2.
- Contract khóa source hashes, rows, objective, mask, seeds, schedule và environment. Source check yêu cầu clean3.000-step warmup. Chưa hỗ trợ sharded checkpoint, báo rõ khi gặp.
- Rolling resume lưu optimizer/scaler/weights mỗi50bước và milestone. RNG đặt theo seed+step. Log tail chưa commit được archive khi resume. CPU integration so tensor và predictions chạy liền/resume đã pass. CUDA bitwise reproducibility chưa xác minh.
- FP16 overflow thử lại cùng update với scaler nhỏ hơn, tối đa8lần. Test kiểm logic bằng CPU GradScaler và một gradient overflow có kiểm soát, chưa thay cho GPU runtime test.
- Prediction/teacher payload ghi qua temporary rồi rename, completion metadata bind SHA. Study lock tránh hai stages ghi đồng thời.
- peak_cuda_bytes của run/selector hiện là peak trong context đã có optimizer/training, có memory_scope kèm. Chưa có benchmark inference-only isolated process. Latency là FP32 tokenizer+forward batch1,15calls bỏ5warmup, độ ổn định còn hạn chế.
- STAGE_* ghi walltime toàn invocation. complete.json ghi training-loop time của checkpoint lineage. Replay/failure overhead cần đọc archived log và stage times.
