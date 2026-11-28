# Thiết kế vòng tiếp theo — v1, 28/11/2026

Đây là vòng chẩn đoán exploratory trên cache, không phải protocol đã khóa cho official test. Báo cáo kiểm toán 28/11 là nguồn sự thật lịch sử; số mới chỉ bổ sung với dataset/model ghi rõ. Không tối ưu hyperparameters sau khi xem dev trong vòng này.

## Câu hỏi và các cách giải thích cạnh tranh

**H1: PCA64 mất evidence vì phải bỏ nhiều chiều, chứ không chứng minh cần một loss chống flip.** Giữ payload gần 256 byte/document: PCA64 float32, PCA128 float16, PCA256 int8. Công bố riêng scale per-row (thêm 4 byte/document) và global (4 byte/index), transform W/mean, RAM khi giải mã, IDs/metadata/index overhead chưa tính. Đây là matched *vector payload*, chưa là matched toàn bộ chi phí hệ thống. Full384 float32/float16/int8 giúp tách tác động precision; supervised64 và random64 đã lưu hai seed là controls. Encoder frozen SFT20, PCA fit corpus không dùng nhãn query.

Điều bác bỏ nhu cầu cứu PCA64: cùng payload, tăng chiều/giảm precision lấy lại gold và giảm phần lớn nDCG loss. Nếu mọi compressor đều hỏng cùng gold ở cùng budget, mới có động cơ tìm cơ chế relevance-aware; vẫn phải đối chiếu RRC/JPQ/Distill-VQ, không suy novelty từ một dataset.

**H2: lexical bổ sung ứng viên nhưng fusion không nhất thiết chuyển headroom thành ranking tốt, và không phải KD.** Dense SFT20 và TFIDF→SVD128 tính toàn bộ scores. Cố định union(top100 dense, top100 lexical); tất cả scorers nhận cùng pool, không đưa gold vào pool dev. Sort bằng score giảm rồi docID chuỗi tăng. RRF c=60 so global-rank, within-pool-rank và truncated-source-rank; thêm union top10 sensitivity. Coverage/oracle là upper bounds có nhãn, không là algorithm deployable. Kiểm source/candidate order invariance.

Nếu coverage tăng mà RRF không tăng đáng tin, không kết luận cần fusion KD. Nếu RRF tăng, phải đo student transfer riêng cùng pool và qrels, rồi mới cân nhắc method. TFIDF128 không phải BM25 và không dùng để giải thích hai số RRF frozen-pretrained/169 cũ.

**H3: tín hiệu mới có thể đến từ mining/labels hoặc regularization, chưa chắc do teacher scores.** Một factorial nhỏ học cùng W[384,64] trên 640 fit: dense32 negatives so hybrid dense16+lexical16, deduplicate/fill từ dense để đủ32; mask tất cả gold; thêm cùng toàn bộ gold của query. Mỗi pool so CE-only, CE+dense centered-MSE, CE+permuted dense scores, CE+lexical centered-MSE. Cùng PCA init, 2 epochs, seeds42/73/101, batch16, lr.001, temperature.1, KD weight5. CE là multi-positive logsumexp. Đây là diagnostic chưa tune loss-scale; lexical target có scale khác dense là limitation. Từng seed cùng minibatch order trong mọi arm; permutation teacher cố định theo seed. Trộn cả positive scores là intentional negative control, không phải teacher có ích.

## Giải thích phép học từ đầu

Input là claim và abstracts đã có vector, không gọi encoder trong vòng train. Với batch B=16, pool C=32+số gold (padding nếu nhiều positives), Q[B,384], D[B,C,384], mean[384] và W[384,64]. Tính q'=normalize((Q−mean)W), d'=normalize((D−mean)W), score S[B,C]=einsum(q',d').

CE = mean(logsumexp(S/T trên valid) − logsumexp(S/T trên gold)). Nó tăng xác suất tổng của các gold so với candidates còn lại; unjudged không đồng nghĩa chắc chắn irrelevant. Centered-MSE dùng R=S−teacher rồi lấy mean((R−rowmean(R))²) trên valid. Gradient theo S là 2(R−rowmean)/C trước hệ số batch/weight; teacher không nhận gradient. Gradient đi qua normalize và W của cả query/document, encoder không đổi. Output W dùng chung, một vector64/abstract. Simple English: *Same pool, same student, change only the teaching signal.*

Ví dụ teacher [.8,.4,.1], student [.9,.5,.2] có centered-MSE bằng0 vì mọi score cùng tăng. Loss này không tự loại mismatch về scale. CE+dense scores thật thắng CE mà vẫn ngang scores xáo trộn thì chưa chứng minh đã truyền thông tin thứ hạng teacher.

## Evaluation và giới hạn

- Fit640; clean-dev165 giữ nguyên split/dedup cũ. Đọc train qrels, không đọc official test qrels. Dùng query text unassigned để loại trùng như loader đã audit; không gọi đó là chưa từng thấy dev.
- Mọi arm search toàn bộ5183 docs khi chấm dev; không chọn trên fit metric. Báo từng seed, mean và paired bootstrap theo query, conditional on seeds; không coi CI này là generalization across encoders/corpora, không chọn arm thắng sau multiple comparisons.
- Diagnostic compression đo p50/p95 CPU gồm query transform/scan/sort, loại encoder, reconstruction docs ban đầu và I/O. INT8/FP16 giải mã về FP32: không chứng minh tăng tốc kernel hoặc RAM resident giảm tương ứng bytes lưu.
- Factorial mới có gradient first-batch, epochs/steps/time/weights/perquery trong artifacts. Latency retrieval dùng diagnostic suite; encoder/GPU/VRAM chưa chạy.

## Quyết định trước official test

Không chạy official test trong vòng này. Chỉ chốt protocol confirm khi có một giả thuyết phân biệt được với controls, nearest fulltext đúng version, nguồn teacher/cache revision rõ và đủ seeds. Thêm một encoder/corpus độc lập trước claim tổng quát. Evidence-aware single-vector cần original rationale annotations và matched random/position/length controls; encoder compression cần weights hợp lệ cùng layer-drop/quantized encoder baseline. Hiện thiếu các input đó.
