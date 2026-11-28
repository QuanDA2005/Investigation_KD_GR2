# Track A — Cách tiến hành sau survey, chưa chọn một loss mới

Version1, 29/11/2026. Đọc `README_VI.md`, `KD_DEEP_REVIEW.md`, `GAP_CANDIDATES_VI.md` trước. A1/A2 trong review là câu hỏi cục bộ; A1/A2 ở GAP_CANDIDATES là các câu hỏi tổng hợp. Dùng **tên câu hỏi**, không chỉ mã, khi giao việc để tránh nhầm.

## Gate 0: đầu vào thật, chưa dùng official test

Cần một pretrained teacher/student encoder có revision, tokenizer, weights và license xác định; paired fit data có nhãn được kiểm hoặc một dataset công khai phù hợp. Cached sentence vectors không cho token states, gradients hay phản ứng với câu sửa. Hiện chưa xác minh đủ inputs cho diagnostic encoder mới; không giả lập kết quả bằng tensor ngẫu nhiên. Không tìm weights ngoài folder được cấp.

Chọn classification/NLI hoặc STS trước vì rẻ và không buộc retrieval. Split theo original example/family trước augmentation. Teacher/student model pretraining contamination không thể suy sạch chỉ từ split file; ghi dataset provenance. Giữ official test đóng tới design lock.

## Gate 1: teacher phản ứng đúng và student có bỏ sót cue không?

Fit-only screen 100–200 validated pairs: paraphrase giữ nghĩa và minimal change đổi nghĩa. Tách teacher-correct-both, teacher-error, student-error; đo correctness, logit margin/embedding response, token fragmentation, alignment coverage/cue mass. Sham controls: punctuation, same-length random edit; không gán nhãn bằng quy tắc thêm “not”. Không dùng dev để tìm edit types rồi báo như preregistered.

Đầu ra: paired records có original_id/variant_id/split/label/model_revision, taxonomy lỗi và uncertainty theo original families. “Teacher ổn định nhưng sai” là failure category, chưa phải chứng minh IWD thất bại. Nearest controls: IWD, Mechanisms2024, CHAD, FunctionalKD; IGA/EACL2023 còn cần đọc sâu hơn trước novelty.

Dừng nếu teacher không đáng tin, variants không valid, lỗi quá ít, hoặc length/confidence giải thích hết. Nếu có support, mới chọn một teaching intervention.

## Gate 2: thử transfer, tách khỏi augmentation và supervision

Matched arms: CE; CE + cùng augmented data; uniform output KD; confidence/correctness filtering; nearest published weighting/alignment đúng setting; proposed rule chỉ khi Gate1 hỗ trợ; shuffled/permuted teacher diagnostic. Cùng init, toàn bộ data/tokens, optimizer, trainable parameters, hyperparameter-search budget và seeds42/73/101. Task-specific teacher fine-tuning và feature caching được tính vào chi phí.

Kiểm trainable names, nonzero gradients và tensor deltas của backbone/head/projector ở một smoke update. Một loss giảm mà encoder không đổi là lỗi can thiệp. Nếu projector nằm trong no-grad/inference_mode phải xem có chủ đích không; SAMD finding chỉ áp public script đã khóa, không kết luận về published experiments.

Primary metric chọn trước theo task (accuracy/F1 hoặc Spearman), phụ paired consistency/calibration; báo từng seed và paired CI. Chọn checkpoint bằng fit-heldout hoặc locked dev protocol đã định; không best-of-many theo test. Thêm curve theo teacher-forward tokens, elapsed training, peak RAM và inference latency.

## Gate 3: chốt hay đóng?

Nếu augmented CE hoặc strong nearest baseline tương đương thì không nhận gain là KD mới. Nếu effect không ổn định qua seeds/tasks hoặc chi phí vượt lợi ích, ghi null/negative result. Nếu còn hiệu ứng độc lập mới mở second task/tokenizer pair và cập nhật nearest-work search. Chỉ sau design lock mới cân nhắc official test một lần theo protocol.

Khả năng dùng code cũ: split checks, cached-target I/O, fixed candidates khi có retrieval, per-query bootstrap và run ledger. Muốn encoder KD cần text forward và model optimizer mới; không dùng projection-only results để đại diện Track A.
