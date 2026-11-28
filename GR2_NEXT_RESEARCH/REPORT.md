# GR2: kết luận vòng survey và diagnostic — v1

Ngày báo cáo: 28/11/2026, Asia/Saigon. Phạm vi máy: chỉ . và hai attachments được công cụ lịch sử trả về. Không đi theo các đường dẫn bên ngoài trong báo cáo/code cũ. Báo cáo đối chiếu Work1/Work2 ngày28/11 giữ nguyên làm handover lịch sử.

## 1. Điều đã làm thực sự

Đọc5 lượt chat khả dụng, gồm transcript hai Work; công cụ trả nextCursor=null/hasMore=false. Lưu nguyên phản hồi trong history_available.json. Hai attachments đã sao chép vào đây, gồm báo cáo kiểm toán và Pasted markdown(1).md. Không thể tuyên bố đọc toàn bộ lịch sử GR2. Inventory97 files gốc và checksum/ZIP nằm trong scope_audit.json; hash một file không có nghĩa đọc hiểu toàn bộ nội dung. ZIP Work53 files CRC tốt, khớp byte với bản giải nén. Không sửa source/log/weights cũ.

**Verified mới:** 13/13 tests cũ chạy lại; diagnostic compression/rescue trên5183docs/640fit/165dev; 24 lượt train projection (2pool ×4arms ×3seeds, 2epochs,80steps/lượt); 9 tests diagnostic và 2 tests pool pass. Output diagnostic chính là `diagnostics_v2/`; v1 giữ lại làm lịch sử trước khi thêm breakdown. Xem logs cùng manifest thay vì suy từ tên thư mục. Không train lại encoder, không mở official test qrels. Cache query chứa cả text official test theo format lịch sử, nhưng không dùng các query đó để tính loss/metric.

**Verified từ artifacts/handover:** replay169/169 và projection cũ tái lập ở vòng kiểm toán trước. Vòng này không encode checkpoint lại; chỉ xác minh ZIP/cache và dùng weights/cache đã có. RRF frozen-pretrained169 cũ .705067/.720495 vẫn giữ nguyên; .714996/.723230 chat cũ vẫn chưa giải thích hết. Diagnostic mới dùng SFT20 + TFIDF128/165 nên không thay thế các số đó.

**Thiếu trong phạm vi:** pristine MiniLM/MPNet cache; các ZIP review/patch và sáu PDF gốc được báo cáo cũ nhắc tới. Có sáu bản PDF-extracted text dưới .paper_scratch, nguồn/version của chúng cần so với publication hiện hành. Danh sách tên chính xác trong scope_audit.json. Không tìm chúng ở thư mục khác.

## 2. H1: lựa chọn width/precision giải thích phần lớn lỗi PCA64

Các số dưới đây là dev165, cùng frozen SFT20, exact cosine scan, không encoder fine-tuning. “Mất gold” là query mất ít nhất một gold đã có trong full top10, không phải tổng query không retrieve được gold.

| Cấu hình | Byte payload/doc | nDCG@10 | Query mất gold so full | Index+transform bytes |
|---|---:|---:|---:|---:|
| Full384 FP32 |1536|.653918|0|7,961,088|
| PCA64 FP32 |256|.562956|10|1,426,688|
| PCA128 FP16 |256|.621012|3|1,524,992|
| PCA256 INT8 per-row scale |260|.646540|1|1,742,332|
| PCA256 INT8 global scale |256 +4/index|.652393|0|1,721,604|
| Supervised64 cũ, mean seeds42/73 |256|.657825|—|1,426,688|

PCA256/global − PCA64 = **+.089436**, paired-query CI95%[+.057444,+.121473], conditional on fixed arms. Đây là matched vector payload gần như chính xác, **không matched total memory**: PCA256 tốn thêm294,912bytes transform so PCA64. FP16 full384 giữ nguyên nDCG trong lượt này; INT8 full384 giảm .001792. Tất cả là storage packing rồi giải mã FP32 để search; không suy ra tốc độ native INT8, resident RAM hay latency encoder.

**Kết luận:** giảm chiều xuống64 là một lựa chọn compressor gây mất thông tin mạnh trong cấu hình này. Không cần loss mới để cứu phần lớn lỗi đó ở cùng payload vector; đổi precision/width đã khôi phục gần full. “Không mất gold so full” không có nghĩa mọi ranking không đổi hoặc không còn error: nDCG vẫn thấp hơn .001526. Supervised64 còn là điểm Pareto đáng so vì transform nhỏ và có labels, nhưng phải so quantization mạnh trước khi quy toàn bộ gain .095 so PCA cho KD. So trực tiếp supervised64 mean với PCA256/global, delta chỉ **+.005432**, paired-query CI95%[−.035032,+.044653], chưa phân biệt được0; xem `h1_supervised_comparison.json`.

## 3. H2: có candidate headroom nhưng fusion lexical proxy gây hại

Mọi scorer dùng cùng union100, tie=(score giảm, docID chuỗi tăng); RRF c60, không gold injection. Dense .653918 nDCG/.784848 Recall; lexical TFIDF128 .362674/.553535. RRF full-depth ranks .567664/.768687: ΔnDCG **−.086254**, CI95%[−.13204,−.04180]. Within-pool-rank RRF .573640 và truncated-source RRF .565853 cũng không cứu kết quả.

Union top10 oracle Recall .829293; union top100 .945455 chỉ là coverage upper bound. Ở top10 lexical thêm gold cho8query; không so số này trực tiếp với BM25 bổ sung16/169 trước đây. Ở matched depth100, dense100 coverage đã .931313; lexical chỉ thêm gold ngoài dense100 cho3query, trong đó2no-hit rescues. Phần lớn chênh so dense top10 do tăng depth, không thể quy hết cho lexical. Xem breakdown trong h2_rescue.json. Có4830 kiểm tra đảo source/pool order cho cùng ranking. Tie rule đã cố định, không chọn thứ tự nguồn theo điểm.

**Kết luận:** H2 “lexical có thêm ứng viên” được ủng hộ cho proxy này, nhưng “cứ fusion là có teacher tốt hơn” bị phản chứng. Không bác bỏ BM25+dense; TFIDF→SVD128 yếu hơn lexical retrieval nguyên bản. Chưa có thông tin cho evidence-span hay stance errors vì thiếu rationale annotations.

## 4. H3: tách mining, labels và teacher scores bằng training thực

Thiết kế/shape/loss/gradient trong EXPERIMENT_DESIGN.md; artifacts trong pool_ablation_v1. Cùng student W384→64, cùng số32 negatives/query, tất cả gold, cùng init/minibatch/seeds42/73/101/2epochs. Đây là *self-compression teacher* SFT20, không external MPNet teacher.

| Mining | CE-only | +dense scores | +permuted dense scores | +lexical scores |
|---|---:|---:|---:|---:|
| Dense32 |.656406|.657265|.657515|.659184|
| Hybrid16+16, fill dense |.660046|.660698|.659642|.657743|

Hybrid−dense với CE-only **+.003639**, CI[−.000835,+.008744]. Dense scores−permuted trong dense pool **−.000250**, CI[−.002809,+.002090]; trong hybrid **+.001055**, CI[−.001517,+.004038]. Mọi contrast được báo đều có CI chứa0; không chọn seed thắng. Lexical KD tăng .002778 trong dense pool nhưng giảm .002302 trong hybrid pool; cả hai chưa phân biệt được0. Lexical/dense scores còn khác scale, λ5 chưa tune, nên không quy nhân quả cho thông tin teacher chỉ qua chênh mean.

**Kết luận:** training đã chạy được, nhưng chưa nhận diện lợi ích riêng của teacher scores so với mining/labels/regularization. Điều này phù hợp nhu cầu controls mà Score-Only v3 nêu; không phải reproduction paper vì khác dataset protocol/model/objective.

## 5. Survey và version thay đổi lập luận

Đọc survey_lab.md, survey_external.md và sources_*.json để biết từng nguồn fulltext/preview/unavailable. Matrix cũ24lab/34external chỉ là danh mục đầu vào, không phải mọi mục đã đọc fulltext. Survey lần này có query log và đánh dấu lại coverage; không có cơ sở hứa tất cả công trình chưa index hoặc sau paywall đã được bao phủ.

- Score-Only **v3 ngày11/11/2026**, title *What Score Distillation Transfers to Compact Dense Retrievers*, phải thay v1 trong lập luận mới. Các control mining/one-hot/scale-insensitive loss khiến claim “teacher scores tốt hơn” cần chứng minh trực tiếp. [v3](https://arxiv.org/html/2607.11465v3)
- RRC relevance calibration và CrossQ ranking-aware quantization là nearest prior mạnh; khác granularity/architecture không tự tạo novelty. Source-date anomaly của CrossQ được ghi riêng, không tự sửa theo mã arXiv. [RRC](https://arxiv.org/abs/2610.37707), [CrossQ](https://arxiv.org/abs/2608.19204)
- SUGAR local extraction/cách viết loss cũ khác published Eq15 ở hệ số của ortho term: cần lấy version online khi triển khai, không ghi đè bản lịch sử. MIPIC/SRA có bảnv2 cần đối chiếu thay liên kếtv1. Lab survey bổ sung CLC, M-VLM2Vec, DISCORD và kiểm author index. [SUGAR published PDF](https://aclanthology.org/2026.emnlp-main.228.pdf)

## 6. Chọn hướng: chưa đủ bằng chứng cho đề tài thuật toán mới

Hướng thực nghiệm tự nhiên nhất hiện là **kiểm tra khả năng giữ evidence theo tổng ngân sách index, với width và precision là hai trục độc lập**. Đây là research question/benchmark follow-up, chưa là novelty. H1 có bằng chứng rõ hơn lexical-fusion trong cấu hình sẵn có; ưu tiên kiểm tra nó trên pristine encoder/corpus thứhai, thay vì thêm loss flip. RRC/JPQ/Distill-VQ/SpecTemp và supervised projection là baselines cần thiết tùy scope; implementation paper chuẩn còn unrun.

Cách trình bày với thầy: “Từ PGA-KD/SUGAR em thấy nhiều cách giữ geometry; từ Score-Only v3 em thấy gain có thể đến từ candidates. Em đo trực tiếp trên SciFact và thấy PCA64 mất gold, nhưng khi giữ gần256byte và dùng256chiều INT8 thì lỗi mất gold biến mất trong dev. Vì vậy em chưa đề xuất loss mới; em muốn xác định liệu còn lỗi relevance nào vượt các compressor mạnh và matched supervision, trên encoder/corpus độc lập. Nếu không còn thì kết luận âm, không tự gọi đó là gap.”

**Gates tiếp theo:** có pristine cache provenance/revision hợp lệ; chạy fit-only screen để kết thúc kiểm tra chuyển kết luận flip, không mở full training matrix nếu support thấp. Đo budgets toàn hệ thống và quantizer/native kernels thật trước claim speed/memory; dùng seeds≥3 cho learned baselines. Chỉ mở nhánh relevance-aware khi lỗi lặp lại và khác controls đủ rõ. Lexical follow-up cần BM25 nguyên bản/historical rankings đúng scope rồi pool-matched CE/KD, không dùng proxy yếu làm căn cứ bác bỏ hybrid. Evidence-aware/encoder compression chờ inputs và nearest prior; official test tiếp tục giữ kín.

Giới hạn: một checkpoint SFT20, corpus5183 nhỏ, dev đã được xem nhiều lần, qrels không đầy đủ, bootstrap conditional; không có GPU, pristine encoder, official test, encoder compression hay novelty được xác nhận.
