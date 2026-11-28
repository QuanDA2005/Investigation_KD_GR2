# Gap tiềm năng: câu hỏi để kiểm chứng, chưa phải đề tài đã xác lập

Ngày28/11/2026. Các câu hỏi dưới đây do ta suy ra sau đối chiếu nguồn, không phải phát hiện thực nghiệm mới. Đọc hai deep reviews và source registry để thấy phương pháp/công thức/giới hạn cụ thể. Tìm thấy một hạn chế trong paper không chứng minh toàn ngành chưa giải quyết nó. Không chọn thêm loss trước khi quan sát được lỗi và vượt controls mạnh.

## A1 — Teacher ổn định nhưng có thực sự hiểu thay đổi quan trọng không?

**Câu hỏi dễ hiểu:** teacher trả lời giống nhau khi diễn đạt lại có thể là dấu hiệu hiểu đúng; nhưng nếu thay đổi ý nghĩa mà nó vẫn trả lời giống nhau thì đó là lỗi. Ta có đang nhầm hai loại ổn định này khi chọn kiến thức để distill?

**Bước xuất phát:** IWD tạo các phiên bản giữ nguyên nhãn rồi dùng độ bất biến của teacher để tính trọng số KD. TALAS/EMO và các alignment methods cho nhiều cách khớp representation, chưa tự bảo đảm khả năng phản ứng đúng với một thay đổi ý nghĩa cụ thể. IWD fulltext§Main Contributions/Discussion: https://arxiv.org/html/2609.22566v1 .

**Suy luận toán, không phải kết quả trên model:** teacher luôn xuất cùng một phân phối sẽ có disagreement=0 trên các paraphrase, dù dự đoán đó có thể sai. Vì vậy invariance đơn độc không tương đương correctness. Đây không phải lỗi code IWD: CE và các thành phần khác vẫn hoạt động; cần đo tác động thực.

**Screen đầu tiên:** dùng NLI hoặc phân loại với dữ liệu cặp đã được kiểm nhãn. Mỗi mẫu có biến thể giữ nghĩa và biến thể đổi nghĩa/đổi nhãn. Đo riêng teacher correctness, invariance hợp lý, sensitivity hợp lý; xác định số mẫu teacher ổn định-sai. Không tạo nhãn tự động chỉ bằng cách thêm “not”; phải kiểm nghĩa thật. Train/dev/test tách theo mẫu gốc và biến thể, không random tách từng câu.

**Nếu có support:** cùng student encoder, cùng toàn bộ ví dụ/nhãn/tokens/steps/seeds, so CE, uniform KD, teacher correctness/confidence filtering, IWD-style weighting và một rule xét cả hai loại biến đổi. Muốn quy gain cho transfer phải so augmentation+CE trên cùng dữ liệu. Tiêu chí chính là accuracy/F1 và paired consistency, không bắt buộc retrieval.

**Nearest prior có thể phủ nhận:** IWD, IGA2606.05025, What Mechanisms Does KD Distill? (PMLR243/wu24a), counterfactual KD và CHAD. Robustness Challenges in Model Distillation and Pruning for NLU cũng phải so. Thêm “counterfactual/invariance” vào tên method chưa mới. Nhánh này chỉ đáng tiếp tục nếu chỉ ra một thất bại còn tồn tại dưới các controls đó và chi phí sửa hợp lý.

**Dừng khi:** biến thể không đáng tin, lỗi hiếm, CE trên cùng dữ liệu đã xử lý tương đương, hoặc baseline robustness mạnh giải quyết được. Trạng thái: potential diagnostic question; novelty chưa đủ.

## A2 — Teacher phù hợp có thay đổi sau khi student bị nén cấu trúc?

**Câu hỏi dễ hiểu:** người dạy phù hợp với student6tầng có còn phù hợp khi student chỉ còn4tầng không? Cần chọn lại teacher hoặc loại tín hiệu hay chỉ cần cùng teacher và đủ recovery?

**Điểm nối:** GRACE/RSR đã chọn teacher/data theo student; TAKD đã xử lý capacity gap; pruning methods thay đổi cấu trúc. Vì vậy “chọn teacher phù hợp với student” đã được giải quyết ở mức rộng. Xem ADDITIONAL_NEAREST_PRIOR.md và các review.

**Screen:** cố định một task nhỏ và pool teachers có chất lượng hợp lý. So student gốc và các cấu trúc nén ở ngân sách gần nhau. Tính score compatibility ở từng student, rồi so với gain thật của short matched distillation runs. Khóa ranking teachers từ fit; dev chỉ đánh giá. Dùng Spearman và selection regret, không chỉ teacher accuracy.

**Controls bắt buộc:** best teacher theo fit-heldout quality; random teacher; GRACE/RSR đúng loại task; score tính trước/sau nén; same architecture vs different structure nhưng cùng params/latency; recovery bằng nhãn; nhiều seed. Không bê RSR autoregressive logits sang cosine embedding rồi gọi là cùng phép đo.

**Đóng góp khả dĩ nếu có chứng cứ:** failure map hoặc tiết kiệm chi phí lựa chọn teacher dưới một family compression cụ thể. Chưa có cơ sở đề xuất thuật toán mới. Phải mở thêm nearest literature về co-design/pruning+KD trước khi claim.

**Dừng khi:** teacher ordering ổn định, cheap existing score đủ tốt, noise giữa seed lớn hơn hiệu ứng, hoặc teacher quality không có đủ chênh để nhận diện. Trạng thái: nhiều confounders, chi phí cao hơnA1; chưa ưu tiên full runs.

## B1 — Nén token/tầng có làm mất những chi tiết quyết định nghĩa?

**Câu hỏi dễ hiểu:** mô hình vẫn đạt điểm trung bình tốt nhưng có bắt đầu bỏ sót từ phủ định, số lượng, chủ thể/đối tượng hoặc thông tin nằm ở vị trí khó không?

**Paper xuất phát:** Jasper-Flash giảm token bằng biến đổi feature rồi adaptive average pooling trước attention; L3Prune chọn độ sâu từ initial loss; LEAP học và quyết định early exit. Các phương pháp đã xử lý cả chất lượng và chi phí, nên không nói họ chỉ quan tâm speed. Giới hạn cần kiểm là metric trung bình có che một loại lỗi quan trọng trong setting cụ thể hay không.

**Screen:** một encoder có weights hợp lệ, bản gốc và các baseline nén thực sự; cùng đầu vào/cách tokenization. Dùng paired evaluation theo độ dài, vị trí và loại biến đổi, bên cạnh task metric tổng. Phân tích encoder output và predictions, không chỉ reconstruct loss. Retrieval có thể là một tác vụ phụ, thêmNLI/STS hoặc classification theo câu hỏi.

**Controls:** layer drop đơn giản; loss-based pruning/L3Prune; token pooling mạnh đúng implementation; random/position/importance selection cùng số token; cùng budget inference; supervised recovery vàKD recovery cùng data/steps. Không suy ra lỗi do pooling chỉ từ việc bản nén kém: tách pooling, sốlayer vàtrainingcurriculum.

**Nearest prior phản biện:** Jasper-Flash đã nêu signal dilution và có retrieval adaptation; LEAP đã xét exit geometry; Model2Vec và matrix embeddings/CMOW đã nghiên cứu student cực nhẹ, có kiến trúc giữ word order. “Giữ token quan trọng”, “thêm word order”, “prune rồi KD” đều quá rộng.

**Hướng method chỉ mở sau screen:** lựa chọn cấu trúc hoặc recovery nhắm đúng failure slice, không vượt hardware budget và hơn strong existing recovery. Nếu lỗi chỉ do train thiếu hoặc baseline yếu thì không có gap mới. Trạng thái: gần sở thích model compression, chưa verified phenomenon.

## B2 — Lựa chọn compressor có còn đúng ở bộ nhớ/tốc độ thực và dữ liệu thay đổi?

**Câu hỏi dễ hiểu:** cách nén thắng theo reconstruction loss hoặc FLOPs có thực sự thắng khi chạy trên máy mục tiêu, ở đầu vào khác dữ liệu calibration không?

**Điểm xuất phát:** GPTQ/AWQ/SmoothQuant/CLC/DRQ tối ưu precision và reconstruction; SliceGPT/SVD-LLM tối ưu cấu trúc/rank; TTQ xử lý thích ứng calibration. Vì vậy “calibration domain shift” và “loss thấp chưa chắc quality cao” đã có prior trực tiếp, không thể tự nhận mới.

**Screen:** lựa chọn một family encoder và một target CPU/GPU, không gom tất cảLLM. So các baseline triển khai được ở cùng model bytes/peakRAM hoặc latency ceiling; report cảquality, p50/p95, throughput, inputlength vàbatch. Calibration chỉ từ fit; evaluation shift giữ riêng. Đo real kernels và overheadscale/rotation/dequantization/gating; fakequant chỉ dùng diagnostic, không claim acceleration.

**Khả năng đóng góp:** một mismatch có hệ thống giữa criterion và downstream quality/cost, dẫn tới lựa chọn calibration/rank/structure tốt hơn dưới cùng budget. Cần benchmark đủ nhiều model/setting và nearest work mới, không chỉ một bảng tốc độdesktop. Trạng thái: đáng làm feasibility, novelty phương pháp thấp nếu chỉ benchmark.

## Những hướng giữ làm control, không nâng thành gap

- Supervised projection tốt hơn PCA: chưa đủ; quantization và learned compression là prior mạnh.
- Thêm residual/geometry/span/entropy loss: lab và external đã có nhiều phương pháp gần.
- Thêm lexical teacher/fusion: phải tách candidates/labels/teacher scores; chưa đủ bằng chứng từ H2/H3.
- Đổi forwardKL sangreverseKL hoặc student-generated contexts: MiniLLM/GKD/DistiLLM đã có; cần đọc đúng method trước cải biên.
- Nén depth×width×bits hoặc earlyexit+quantization: cũng có prior; một tổ hợp kỹ thuật không tự làcontribution.

## Ta tận dụng code hiện tại thế nào?

Giữ metric helpers, split checks, perquery analysis, pairedbootstrap, seed bookkeeping, output manifests và negativecontrols. Historical02/17/24 có trainingencoder thật để tham khảo; dùng đúng archiveversion. `diagnostic_suite.py` và `train_pool_ablation.py` hiện tại không đủ để học encoder hoặc tạo hiddenstates: cachevectors không có đườnggradient vềTransformer. Với taskclassification/generation cần datahead/loss/metric mới, không sửa tên task rồi dùng nguyênretrieval CE. Xem CODE_EXPLAINED_VI.md/CODE_REUSE_MAP.json.

## Quyết định hiện tại

Chưa chọn đề tài. Đề xuất một vòng proof-of-problem choA1 (KD) vàB1 (modelcompression), có thể dùng cùng bộ paired data nhưng hai câu hỏi/controls độc lập. A2/B2 giữ làm nhánh khác nếu nguồn lực/phát hiện phù hợp. Không chạy officialtest cho lựa chọn. Không bắt user theoSciFact hoặc indexcompression. Muốn đổi mức ưu tiên phải dựa trên bằng chứngscreen, không trên độ hấp dẫn của tên phương pháp.
