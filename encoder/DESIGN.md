# Thử nghiệm chọn dữ liệu hồi phục sau nén encoder

29/11/2026. Người dùng yêu cầu tự chọn vấn đề từ survey, triển khai và chạy kiểm chứng, cho phép training dài hơn trên GPU vừa phải. Đây là quyết định triển khai của trợ lý, chưa là novelty được xác nhận.

## Câu hỏi và prior trực tiếp

Sau structural depth reduction, **độ thay đổi dự đoán** không có dấu: model có thể đổi theo hướng tốt hoặc xấu. Câu hỏi hẹp là chọn mẫu theo *mức mất gold margin do chính phép nén* có tiết kiệm recovery budget hơn chọn theo disagreement, độ khó hiện tại hoặc student errors không?

PASER v3 đã chọn recovery data bằng original–pruned JSD, clustering, cost và consistency; vì vậy broad idea "chọn mẫu bị pruning làm hỏng" **đã có**. RMC2023 đã dùng variance loss qua nhiều mức pruning để smooth teacher. DMU2024 đã upsample student-misclassified samples và có teacher-correctness gate. Ta kiểm một phần cơ chế dưới labels đáng tin; không gọi các component adaptations của ta là full reproductions của ba papers này. Gap tiềm năng chỉ còn giá trị của **signed, intervention-specific damage** ngoài những controls ấy, nếu thực nghiệm cho thấy có.

## Mô hình và dữ liệu

- Pilot teacher: `FacebookAI/roberta-large-mnli` (~355M); student checkpoint: `cross-encoder/nli-roberta-base` (~125M), công khai trained SNLI/MNLI. Không claim pristine task-general checkpoint hoặc upstream data sạch hoàn toàn. Tên teacher `cross-encoder/nli-roberta-large` dự kiến ban đầu không truy cập được (HTTP401); đã sửa sang model công khai xác minh được. Main clean GPU run bắt đầu từ raw `FacebookAI/roberta-large`/`roberta-base`, fine-tune teacher và full student chỉ trên fit trước khi prune/cache/recovery.
- Physically keep 6/8 of12 layers, suffix/even strategies; embeddings/classifier tiếp tục train. Student khoảng82–96M, không phải projection hay toy model.
- MNLI **train only**: deterministic group split theo normalized premise, 80% fit/10% selector-validation/10% locked dev. Không đọc official validation/test; fit-only diagnostic đầu tiên. Checkpoint public đã từng học MNLI train: split chỉ cô lập can thiệp recovery của ta, **không** chứng minh heldout-from-pretraining generalization. Báo restriction này cùng kết quả. Sau screening cần rerun từ unadapted base/teacher trained fit-only để chốt clean claim.
- Label order canonical contradiction/entailment/neutral, map từ model config và MNLI feature names, fail nếu không xác định.

## Can thiệp và đối chứng

Cache logits `[N,3]` của teacher, full base, pruned init; cache chỉ cho target/scoring, student training luôn text→encoder→logits. Mỗi selection strategy lấy cùng k từ từng (label,length-bin), rồi same steps/batch/init/seeds/loss.

Selection arms: stratified-random; student hard gold margin; DMU-style student errors; PASER-inspired JSD component; signed damage `margin(base,y)-margin(pruned,y)`; unsigned gold-margin change. Shared teacher correctness filtering trong selection comparison; thêm uniform all-label CE/KD, teacher-gated KD, RMC-style smoothing adaptation. Tất cả có labels; không gọi label-derived advantage là free KD. CE vs KD trên **cùng subset** tách selection/supervision/teacher transfer.

Training objective default `.5 CE + .5 T² KL(teacher_T || student_T)`, T=2, gradient vào toàn student; teacher logits frozen cache. CE-only cũng có đủ gradient budget cùng số steps. No new loss claimed. Benchmark checkpoint bytes/params, p50/p95/throughput actual, peak CUDA memory và fit/scoring/train elapsed.

## Mức chạy

CPU smoke: real pretrained base, actual pruning, fit-only screen, một ít optimizer steps và gradient/tensor-delta check; không lấy làm kết quả khoa học. GPU pilot: 20k fit examples, 2k selector validation, 2k dev, fixed1000 updates × arms, seeds42/73/101; gradient accumulation effective32, microbatch4–8, maxlen192, AMP. Full runs sau feasibility: budget1000/3000 steps, depths6/8, two layer rules. Không estimate thời gian như số đã đo.

Primary metric locked-dev NLI accuracy; damage/recovery slices fixed từ init của từng model, không chọn theo post-training outcomes. Secondary: class/length/lexical-overlap bins, prediction changes helpful/harmful, Spearman/selection overlap. Report paired bootstrap theo premise groups; seed CI chỉ ba seeds, không diễn giải mạnh. Trước khi mở official test phải lock protocol/model revision/code/arms. Không để CLI mở test mặc định.

## Điều kiện quyết định

Nếu signed damage chọn gần như cùng samples với hard/JS, hoặc không hơn matched baselines ở ít nhất hai depths/ba seeds, báo nhánh âm; không đặt thêm loss để cứu. Nếu chỉ CE gain, kết luận selection/supervision, không KD success. Nếu public-checkpoint reuse ảnh hưởng kết luận, cần clean fit-only training stage trước novelty. Có thể hoàn tất báo cáo nghiên cứu dù kết quả âm.

## Kế hoạch thực hiện

- [x] Tải public sources/model revisions và MNLI train vào đúng workspace, ghi hashes; kiểm dependencies/hardware thực.
- [x] Tests cho label mapping, group isolation, signed-vs-unsigned attribution, stratified matching, teacher gate và KL gradient; thêm content-contract/resume checks.
- [x] Implement data/cache/screen/train/eval/aggregate cùng run manifests và immutable output IDs.
- [x] Chạy real-model CPU screen và6short training runs; ghi kết quả, không suy thành GPU experiment.
- [x] Cung cấp GPU launch matrix có resume, logging và memory measurements. **GPU training vẫn unrun**: máy hiện tại Intel Iris Xe, CUDA=False.
- [ ] Báo cáo tiếng Việt theo paper→vấn đề→giả thuyết→thử nghiệm→kết quả thực→giới hạn, lưu code và ZIP source.

Không ghi đè artifacts cũ. Tất cả code/data/models/output mới nằm dưới folder này. Không truy cập đường dẫn user ngoài ..

Ruling sau fit screen: damage/unsigned overlap127/128 làm yếu sign hypothesis; giữ nguyên matrix, không thêm loss. Ruling sau short recovery: điểm damageCE cao hơn nhưng sửa ít damage hơn randomCE; ít new losses là khác biệt quan sát. Cần clean controls để hiểu tradeoff, chưa chốt method/novelty. Full GPU/strong ablations chưa chạy, không đánh dấu thành kết quả.
