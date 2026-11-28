# Từ paper đến câu hỏi và phép thử cụ thể

29/11/2026. Các PDF/text đã lưu trong `sources/`; đây là đọc selected methods/appendices, chưa audit code hay tái lập kết quả paper. Source ledger/hashes nằm ở `ASSETS.json`. Các giải thích/gap dưới đây là suy luận của ta, không phải claim novelty đã được xác minh.

## PASER — prior làm ta phải thu hẹp ý tưởng

[PASER v3, 12/02/2026](https://arxiv.org/html/2502.12594v3), đọc §3, AppI, N.4 và U. Input là original/pruned LLM và instruction pool. Clustering tạo các nhóm semantic; mean tokenwise JSD `[N]` phân bổ budget giữa nhóm, JSD/log(length²) xếp mẫu trong nhóm; concept-consistency filtering loại xung đột. Sau đó recovery supervised hoặc KD. Output là model đã hồi phục. Paper báo chỉ dùng4–20% data. Giới hạn gồm clustering overhead/bias và phụ thuộc pruning quality. AppI đã có KD, AppN.4 so JSD/KLD/WD: “thêm KD sau selection” hoặc “đổi divergence” không mới.

**Simple English:** Select recovery examples according to the change caused by pruning, while balancing groups and cost.

Phép thử của ta chỉ lấy **JSD component** làm một control trong classification3nhãn, không gọi đó là tái lập full PASER. Ta chưa benchmark thắng PASER. Muốn method claim phải triển khai full baseline đúng setting hoặc giải thích adaptation với reviewers.

## RMC — độ khó lấy từ nhiều mức nén đã có từ2023

[Du et al., EACL2023](https://aclanthology.org/2023.eacl-main.129.pdf), đọc §4–5. Input có losses `[N,K]` của nhiều mức pruning. Variance theo K được map thành difficulty d trong[α,1]; teacher probabilities `[N,C]` được smooth bằng `p^d/sum(p^d)`. Student học CE+KL; backbone nhận gradient. Paper đo MNLI/HANS, FEVER và QQP, thấy OOD giảm mạnh hơn ID. Loss variance/pruning-based difficulty không mới. Code ta có adaptation dùng depth6/8/12; khác paper magnitude sparsity và số mức, nên gắn nhãn **RMC-style**, không exact reproduction.

**Simple English:** Estimate difficulty from how a sample's loss changes across compressed models, then soften easy teacher targets.

## DMU — chọn student-errors và tránh teacher sai cũng đã có

[Stacey & Rei, FindingsACL2024](https://aclanthology.org/2024.findings-acl.132.pdf), đọc §2.1–2.4. Domain-targeted augmentation tạo data; DMU upsample samples student misclassifies. Với labelled KD, gate giữ teacher đúng hoặc teacher gán xác suất gold cao hơn student. Paper dùng probability-MSE distillation và nhiều teacher/student settings. Vì vậy student-hardness và teacher-correctness là đối chứng cần có. Code ta kiểm **error-selection/gating components**, chưa triển khai GPT-generated augmentation hay nguyên loss pipeline của paper.

**Simple English:** Give more teaching attention to student mistakes, and avoid copying a less reliable teacher prediction.

## UniComp — task average không đủ, nhưng đánh giá rộng đã có

[EMNLP2026](https://aclanthology.org/2026.emnlp-main.2180.pdf), đọc method/evaluation và §5. Tác giả so pruning/quantization/distillation qua nhiều capability/reliability dimensions, latency/memory/training cost. Kết quả tùy task và compression family; một phần compute cost là estimate được đánh dấu trong paper. Không lấy broad observation “nén làm yếu reasoning” làm gap mới, cũng không ngoại suy số7–8B sang encoder125M của ta.

**Simple English:** Compare retained task behavior and measured deployment cost; one score does not describe all compression effects.

## Câu hỏi còn kiểm được: thay đổi có dấu và tác động của phép nén

Prior thêm: [Hooker et al., arXiv1911.05248v3](https://arxiv.org/html/1911.05248v3), đọc §2.3/3.2. PIEs đã đo disagreement giữa populations of compressed/noncompressed models và chỉ ra mẫu dễ bị nén ảnh hưởng thường khó/hiếm hoặc có nhãn mơ hồ. Vì vậy đếm prediction flips hay nói “compression harms some examples” không mới. Một submission title “What Does Recovery Recover?” được phát hiện thêm; primary OpenReview hiện không truy cập được, chỉ giữ lead, chưa coi method/venue là verified.

Cho full student trước nén B, student ngay sau nén P, independent teacher T. Một NLI pair `(premise,hypothesis)` qua encoder `[b,L,768]` và classifier tạo logits `[b,3]`. Định nghĩa `m(z,y)=z_y−max(z_c,c≠y)`; score damage `d=m(B(x),y)−m(P(x),y)`. d lớn nghĩa gold margin bị giảm; d âm nghĩa margin được cải thiện. JSD lớn chỉ nói output thay đổi, không cho biết thay đổi có giúp gold prediction không. Đây là tính chất toán học, **chưa phải model finding**.

Giả thuyết thực nghiệm: trong cùng source pool và budget, chọn theo d có thể hiệu quả hơn chọn theo unsigned divergence hoặc độ khó hiện tại. Counterargument: d có thể chỉ là một cách khác đo hardness; JSD/control có thể tốt tương đương; teacher gating có thể đã loại các trường hợp quan trọng; loss scale cũng có thể làm d lớn. Các đối chứng được thiết kế để chính chúng có thể bác bỏ ý tưởng.

Hai giả thuyết cạnh tranh cần phân biệt:

- **H1 — intervention-specific damage:** lợi ích tập trung ở lỗi mới do nén. Damage selection phải hơn hard/student-error/unsigned control, không chỉ random.
- **H2 — ordinary supervised recovery:** phần lớn gain do tiếp tục học nhãn hoặc oversampling mẫu khó. Nếu CE trên cùng subset tương đương KD, không quy gain cho teacher-specific transfer. Nếu hard/DMU tốt ngang damage, không có evidence cho criterion mới.

Screen chỉ fit: full-correct→pruned-wrong, reverse transition, teacher correctness, overlap của selected subsets và length/class mix. Recovery mới kiểm utility thật, vì chọn được nhiều lỗi không đảm bảo sửa được lỗi hoặc generalize.

Loss recovery dùng CE/KL đã có: `L=(1−a)CE(y,s)+a*T²*KL(softmax(t/T)||softmax(s/T))`. Gradient logits student của KD tỉ lệ `T(q_s−p_t)` trước reduction; teacher cached/detached, tất cả encoder parameters được optimizer cập nhật. Không thêm loss mới. Output là **checkpoint encoder ít tầng**, không phải một W chiếu vectors.

## Protocol để số có thể đưa vào báo cáo

Run chính: raw pretrained teacher355M và full student125M được task-train **fit-only**, sau đó nén full student xuống6/8layers. Selection chỉ nhìn fit cache. Cùng model init, eligible pool, label/length-bin quota, padded batch shape, optimizer steps và seeds. Báo actual nonpad tokens và elapsed time, không hứa same unique tokens. Shared teacher-correct gate cho các subset comparisons; all-data controls giữ riêng vì eligibility khác.

CE/KD trên cùng selected IDs, random/hard/DMU/JSD/damage/unsigned, cùng k. RMC/gated là optional strong controls cần chạy trước method claim. Dev chỉ đánh sau locked matrix. Không official test. Đo accuracy, paired premise-group CI, seeds, parameter/checkpoint bytes, CUDA peak memory, batch1 p50/p95 và throughput. Latency CPU và GPU không so trực tiếp.

Public NLI checkpoint pilot có upstream MNLI exposure; chỉ phục vụ integration/feasibility và exploratory observation. Kết quả chính phải từ clean task-training stages của launcher. Một seed/short CPU run không xác nhận phương pháp; score/null outcomes đều được giữ.

## Nếu kết quả âm thì báo cáo gì?

Vẫn có chuỗi lập luận đầy đủ: đã đọc các prior; prior broad rất gần; đề xuất một khác biệt cụ thể có thể bị bác bỏ; kiểm lỗi và chạy matched recovery; kết quả cho thấy criterion không hơn baseline hoặc gain đến từ supervision; vì vậy không phát triển thêm loss. Không đổi câu hỏi sau khi nhìn dev rồi trình bày như dự đoán ban đầu.
