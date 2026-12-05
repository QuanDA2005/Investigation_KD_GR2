# GR2 · Khảo sát mở rộng về pruning và knowledge distillation

Ngày 05/12/2026. Danh sách này bổ sung cho [sổ khảo sát trước](../survey/COVERAGE_LEDGER.md). Sổ cũ có 117 mục ghi nhận. Một mục có thể là bài đã xuất hiện ở đợt khác, bài mới xem abstract hoặc bản đọc mã nguồn. Các bài bên dưới có mức kiểm tra ghi riêng. Chưa tái lập kết quả bài nào trong vòng này.

## Câu hỏi phân nhóm

- Pruning trả lời câu hỏi bỏ phần nào của model để giảm chi phí suy luận. Có thể chọn cấu trúc nhỏ bằng cách khác rồi dùng KD để huấn luyện, hoặc dùng KD với teacher và student cùng kích thước.
- KD cung cấp tín hiệu huấn luyện từ teacher. Vai trò của KD có thể là huấn luyện student đã định cấu trúc, tác động trong lúc học cấu trúc bị cắt, hoặc phục hồi model sau cắt.
- Phép thử CE và CE + KD trên cùng RoBERTa 8 lớp đo giá trị thêm của KD đối với cấu hình đã cắt. Nếu cần biết phần lợi đó có đặc thù cho việc cắt lớp, cần thêm hai nhánh CE và CE + KD cho model 12 lớp. Giữ teacher, dữ liệu và giao thức cố định, rồi so chênh lệch KD–CE giữa hai độ sâu. Cùng số bước không tự đồng nghĩa cùng chi phí huấn luyện.

## Đã đối chiếu phần phương pháp hoặc bảng kết quả

| Paper | Phần đối chiếu | Liên hệ với GR2 |
|---|---|---|
| [Beyond Preserved Accuracy](https://aclanthology.org/2021.emnlp-main.832.pdf) | §4.1–4.3, §5, Bảng 1–2. So CE và pure KD cho BERT rút xuống sáu lớp, và so fine-tune với KD sau cắt attention head. | Cùng MNLI, rất sát cách đặt baseline. Trong Bảng 1, hai nhánh sáu lớp bằng điểm MNLI-m nhưng lệch ở MNLI-mm và mức đồng nhất dự đoán. Hyperparameters giữa hai nhánh khác nhau. |
| [SparseBERT · Rethinking Network Pruning](https://aclanthology.org/2021.naacl-main.188.pdf) | §3.2.2–3.2.3 và Hình 3. Prune các ma trận trong attention/FFN trong lúc học embedding, attention, hidden states và dự đoán của teacher. | Kết hợp pruning và KD trong cùng pha. Làm thưa weight, khác việc bỏ bốn khối Transformer. |
| [CoFi · Structured Pruning Learns Compact and Accurate Models](https://aclanthology.org/2022.acl-long.107.pdf) | §3.1–3.2. Học mask ở nhiều mức và ghép tầng teacher với tầng student còn sống trong lúc huấn luyện. | Ví dụ KD được đưa vào quá trình tìm cấu trúc, vượt ra ngoài việc dùng CE + KL sau khi đã chọn tám lớp. |
| [DynaBERT](https://proceedings.neurips.cc/paper/2020/file/6f5216f8d89b086c18298e043bfe48ed-Paper.pdf) | §2.1–2.2. Dạy các mạng con theo chiều rộng rồi theo cả độ rộng và độ sâu, dùng dự đoán và biểu diễn bên trong. | Mục tiêu là một model hỗ trợ nhiều ngân sách suy luận. KD giúp train các mạng con. |
| [BERT-of-Theseus](https://aclanthology.org/2020.emnlp-main.633.pdf) | §3.3 và Hình 2. Tăng dần xác suất thay module gốc bằng module nhỏ, dùng CE trong quá trình thay. | Ví dụ giảm cấu trúc bằng cơ chế huấn luyện khác. Bài không thêm loss bắt chước đầu ra teacher. |
| [Minitron · Compact Language Models via Pruning and Knowledge Distillation](https://arxiv.org/html/2407.14679#S4.SS3) | §4.3, Bảng 11. So train từ đầu, prune rồi train thông thường, và prune rồi KD. Tác giả ghép theo ngân sách tính toán với lượng token khác nhau. | Đối chứng trực tiếp cho vai trò KD sau nén. Bài dùng decoder cỡ tỷ tham số nên kết quả số không chuyển thẳng sang RoBERTa. |
| [Shortened LLaMA](https://arxiv.org/html/2402.02834) | Phần retraining và §5. So LoRA, continued pretraining và kết hợp hai bước sau cắt độ sâu. | Có nhiều cách phục hồi cho model đã cắt. Mức nén ảnh hưởng chọn cách phục hồi. |
| [Adapt-Pruner](https://arxiv.org/html/2502.03460) | §2 và §3. Prune cấu trúc thích nghi theo tầng và lặp cắt với SFT. Tác giả chọn SFT trong thí nghiệm này. | Đối chứng về phương pháp nén và phục hồi bằng nhãn/dữ liệu gốc. |
| [How to Prune Your Language Model](https://proceedings.mlr.press/v234/kurtic24a/kurtic24a.pdf) | Phần nhiệt độ KD và lịch pruning, Hình 4–5. Tác giả thấy nhiệt độ hay dùng có thể làm target quá sắc trong setup của họ và báo cáo ablation. | Nếu đo KD, nhiệt độ và lịch huấn luyện là biến cần ghi rõ. Không mặc định mượn giá trị tối ưu của họ cho MNLI. |
| [NASH](https://aclanthology.org/2023.findings-emnlp.404.pdf) | §4.2–4.3. Áp dụng distillation hidden states và đầu ra trong nén encoder–decoder. | Thêm một ví dụ hai cơ chế hỗ trợ nhau, trên T5/generation. |
| [Self-Data Distillation](https://arxiv.org/html/2410.09982) | Bảng 2–4 và đối chứng so với SFT sau cắt decoder blocks. | Một cách phục hồi bằng dữ liệu do model gốc cung cấp. Cần phân biệt với KL trên cùng cặp câu MNLI. |
| [ReCal](https://arxiv.org/html/2610.11332) | §1–2 và mô tả phương pháp. Dùng một bản cắt thử để đo token bị ảnh hưởng, rồi chỉnh calibration để chọn lại kênh trước giai đoạn on-policy KD. Preprint. | Cảnh báo novelty trực tiếp cho ý tưởng chọn phần cần cắt dựa vào khả năng phục hồi bằng KD. Setup là FFN-width pruning cho LLM suy luận. |

## Bài có nguồn sơ cấp, đưa vào vòng đọc tiếp

Trang bài hoặc PDF đã được xác định. Những câu hỏi ở cột hai là lý do đưa vào danh sách, chưa phải tổng kết đầy đủ phương pháp và kết quả từng bài.

| Paper | Câu hỏi khi đọc |
|---|---|
| [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) | Teacher target, nhiệt độ và nhãn thật được kết hợp thế nào? |
| [Born Again Neural Networks](https://proceedings.mlr.press/v80/furlanello18a.html) | Abstract xác nhận teacher và student cùng kích thước. Đọc các đối chứng để hiểu KD có thể giúp thế nào khi không giảm model. |
| [Does Knowledge Distillation Really Work?](https://arxiv.org/abs/2106.05945) | Khả năng bắt chước teacher và score task thay đổi ra sao? |
| [On the Efficacy of Knowledge Distillation](https://arxiv.org/abs/1910.01348) | Cỡ teacher và mức chênh sức chứa có ảnh hưởng gì? |
| [DistilBERT](https://arxiv.org/abs/1910.01108) | Student nhỏ được khởi tạo và dạy ở pha pretraining nào? |
| [Patient Knowledge Distillation for BERT Model Compression](https://aclanthology.org/D19-1441/) | Chọn tầng teacher nào để dạy student ngắn hơn? |
| [MiniLM](https://proceedings.neurips.cc/paper/2020/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html) | Vì sao truyền quan hệ attention thay cho chỉ truyền logits? |
| [MobileBERT](https://aclanthology.org/2020.acl-main.195/) | Thiết kế sẵn student khác cấu trúc teacher giúp gì cho KD? |
| [Contrastive Distillation on Intermediate Representations](https://aclanthology.org/2020.emnlp-main.36/) | Thay cách khớp hidden states ảnh hưởng transfer ra sao? |
| [AutoTinyBERT](https://aclanthology.org/2021.acl-long.400/) | Tách công chọn kiến trúc khỏi công huấn luyện student thế nào? |
| [FastBERT](https://aclanthology.org/2020.acl-main.537/) | KD giúp early exit thế nào và compute thay đổi theo input ra sao? |
| [Greedy-layer pruning](https://www.sciencedirect.com/science/article/pii/S0167865522000885) | Cách chọn tầng theo task có lợi gì so với cắt đều? |
| [EarlyBERT](https://arxiv.org/abs/2101.00063) | Có thể chọn phần cấu trúc cần giữ từ sớm để tiết kiệm cả training không? |
| [When BERT Plays the Lottery, All Tickets Are Winning](https://aclanthology.org/2020.emnlp-main.259/) | Lợi ích từ mask hay từ trọng số khởi tạo? |
| [Movement Pruning](https://arxiv.org/abs/2005.07683) | Vì sao chấm độ quan trọng trong lúc fine-tune? Sparsity có đổi latency thật không? |
| [Block Pruning for Faster Transformers](https://aclanthology.org/2021.emnlp-main.829/) | Chọn độ hạt cấu trúc thế nào để dễ tăng tốc? |
| [Analyzing Multi-Head Self-Attention](https://aclanthology.org/P19-1580/) | Head nào dễ bỏ, và điều đó khác bỏ nguyên tầng thế nào? |
| [Are Sixteen Heads Really Better than One?](https://arxiv.org/abs/1905.10650) | Phân tích độ dư của attention heads được kiểm bằng cách nào? |
| [A Fast Post-Training Pruning Framework for Transformers](https://arxiv.org/abs/2204.09656) | Có thể tìm và hiệu chỉnh mask với ngân sách rất thấp không? |
| [The Optimal BERT Surgeon](https://arxiv.org/abs/2203.07259) | Tín hiệu bậc hai cho phép bỏ trọng số và bù lỗi như thế nào? |
| [ZipLM](https://proceedings.neurips.cc/paper_files/paper/2023/hash/ced46a50befedcb884ccf0cbe8c3ad23-Abstract.html) | Prune theo latency thực trên thiết bị được làm như thế nào? |
| [ShortGPT](https://arxiv.org/abs/2403.03853) | Chỉ số Block Influence chọn tầng bỏ ra sao? |
| [The Unreasonable Ineffectiveness of the Deeper Layers](https://arxiv.org/abs/2403.17887) | Bỏ đoạn tầng liên tiếp rồi hiệu chỉnh adapter khác cắt đều ra sao? |
| [The LLM Surgeon](https://arxiv.org/abs/2312.17244) | Chọn nhóm tham số và cập nhật các phần còn lại theo độ cong của loss thế nào? |
| [BESA](https://arxiv.org/abs/2402.16880) | Phân bố mức sparsity theo từng block giúp gì? |
| [SparseGPT](https://arxiv.org/abs/2301.00774) | Pruning một lượt ở LLM có những giới hạn triển khai nào? |
| [Wanda](https://arxiv.org/abs/2306.11695) | Dùng trọng số và activation để prune mà không huấn luyện lại thế nào? |
| [Think Before You Prune](https://arxiv.org/abs/2512.02185) | Pipeline pruning nhắm vào khả năng suy luận đo được gì? |
| [RestoreLCC](https://proceedings.nips.cc/paper_files/paper/2025/hash/099ba28b20462dac7bf057d21c27a011-Abstract-Conference.html) | Có thể hồi phục bằng bù phần activation mất đi thay vì đổi tín hiệu teacher không? |
| [Structural Pruning of Large Vision Language Models](https://arxiv.org/abs/2604.24380) | Cách cắt, tỷ lệ nén, dữ liệu phục hồi và KD tương tác thế nào trong một setting đa phương thức? |

## Phạm vi còn thiếu

Nhánh trên tập trung vào mối liên hệ pruning–KD. Để mở rộng cả GR2, giữ riêng các hồ sơ về [nén mô hình](../survey/MODEL_COMPRESSION_DEEP_REVIEW.md), [distillation](../survey/KD_DEEP_REVIEW.md) và [retrieval](survey_external.md). Trong lượt đọc tiếp, mỗi bài nên ghi cách chọn student, KD có tham gia vào chọn cấu trúc không, cắt xảy ra khi nào, có đối chứng CE cùng dữ liệu không, và tác giả tính chi phí huấn luyện thế nào. Các bài decoder, VLM và suy luận là nguồn đối chiếu cơ chế. Baseline chính để so GR2 cần phù hợp với encoder/NLI.

## Đối chiếu vị trí cắt và dữ liệu phục hồi

Tách ba quyết định trong pipeline. Dữ liệu *calibration* dùng trước khi cắt để đo tầm quan trọng của các lớp. Vị trí cắt quyết định lớp nào còn lại. Dữ liệu *recovery* dùng sau khi cắt để cập nhật trọng số. Mức ảnh hưởng của mỗi quyết định phụ thuộc model, nhiệm vụ, số lớp bị cắt và ngân sách phục hồi.

| Nguồn và phần đối chiếu | Họ kiểm tra gì | Bằng chứng và giới hạn |
| --- | --- | --- |
| [Dropping Layers, §3, §5.1, Bảng 2](https://arxiv.org/html/2004.03844v3) | Sáu quy tắc bỏ lớp encoder trước task fine-tuning. | Vị trí ảnh hưởng kết quả. Bỏ bốn lớp trên cùng của RoBERTa cho 86,20% so với 86,44% bản 12 lớp trên GLUE MNLI dev. Đây là so 12 và 8 lớp, còn bằng chứng về vị trí đến từ các quy tắc ở §5.1. Giao thức khác pilot GR2. |
| [PASER, ICLR 2026, §4.2 và Bảng 1–2](https://arxiv.org/html/2502.12594v3) | Giữ model đã cắt trong mỗi phép so. Phân cụm instruction, phân ngân sách theo suy giảm, ưu tiên mẫu bị ảnh hưởng và lọc mẫu gây nhiễu. | LLaMA3-8B cắt 25% theo LLM-Pruner đạt trung bình 69,83 so với 65,60 với chọn ngẫu nhiên trên bảy benchmark. Có nhiều kiểu pruning, không tách riêng vị trí block trên RoBERTa. |
| [From LLMs to LRMs, §4–5, Phụ lục D Bảng 6–7](https://arxiv.org/html/2601.18091) | Thay corpus ở bước calibration và ở bước recovery. Sau đó giữ các corpus cố định khi phân tích phương pháp pruning. | Corpus ảnh hưởng thứ tự quan trọng của lớp và kết quả sau luyện lại. Bảng 7 cho thấy corpus gốc có lợi rõ cho instruction-following trong các cột được báo cáo, nhưng trung bình classification ở cùng calibration có thể nghiêng về Alpaca. Bài kiểm tra nguồn dữ liệu, không phải quy tắc xếp từng mẫu của GR2. |
| [Rethinking Layer Redundancy, §1 và thực nghiệm](https://arxiv.org/html/2604.24938) | So bảy cách tìm tập lớp và hai cấu hình calibration, mỗi cấu hình ghép một bộ dữ liệu với một mục tiêu. | Calibration ảnh hưởng mạnh tập lớp được chọn. Ảnh hưởng lên accuracy reasoning tương đương với thuật toán tìm kiếm trong thiết lập của họ. Đây là calibration để chọn lớp, chưa phải chọn dữ liệu phục hồi. |
| [Repair Changes Which Layers to Remove, §1 và Hình 1](https://arxiv.org/html/2610.30552v1) | Chấm khoảng 53.000 cấu hình theo nhóm lớp trên bốn họ model, trước và sau bù bằng ánh xạ tuyến tính. | Vị trí tối ưu có thể đổi khi có bước bù. So sánh được nêu áp dụng cho linear repair, chưa trả lời nếu đổi quy tắc chọn mẫu để fine-tune. Preprint tháng 10/2026. |
| [What Breaks and What Comes Back, Hình 1, §4.3–4.4](https://arxiv.org/html/2611.00877v1) | Giữ model đã cắt, phân phối ngân sách phục hồi giữa sáu năng lực. So kế hoạch dựa vào 21 lượt chạy thử với chia đều. | Ở ngân sách phục hồi 1M token, lợi thế cho năng lực yếu nhất chỉ còn rõ ở một họ model khi tính biến động theo seed. Khi tính cả 3,48M token chạy thử, phương án chia đều với cùng tổng token đạt điểm ước lượng cao hơn. Preprint tháng 11/2026. |

Phạm vi kiểm tra này chưa thấy thí nghiệm giữ cùng RoBERTa/MNLI, cùng số lớp, cùng dữ liệu nguồn và ngân sách mà thay chéo vị trí cắt với quy tắc chọn từng mẫu phục hồi. Đây là tình trạng bằng chứng đã tìm được, chưa đủ để khẳng định một khoảng trống toàn ngành. GR2 đã thử thay quy tắc chọn mẫu trên một cấu hình cắt, đạt 76,40% theo độ tụt của nhãn đúng và 76,90% chọn ngẫu nhiên trên dev nội bộ. Chưa có phép đo đủ để xếp mức ảnh hưởng hai yếu tố. [Kết quả GR2](../encoder/RTX3060_EVIDENCE_2026-11-30/SUMMARY.json)

## Hướng nén model đang phát triển

- **Độ chính xác thấp và hỗn hợp.** Chọn bit-width theo độ nhạy của từng phần và khả năng thi hành của GPU. FP4 đã có phần mềm hỗ trợ triển khai, với mức tăng tốc đầy đủ phụ thuộc phần cứng. [vLLM LLM Compressor](https://docs.vllm.ai/projects/llm-compressor/en/latest/guides/compression_schemes/)
- **Nén cấu trúc theo phần cứng và ứng dụng.** Chọn chiều rộng và chiều sâu để thỏa giới hạn latency, throughput hoặc VRAM trên đúng thiết bị. AutoCompress kiểm tra mục tiêu theo engine phục vụ. MobileLLM-Flash dùng thời gian đo trên thiết bị để tìm kiến trúc nhỏ. [AutoCompress, preprint](https://arxiv.org/html/2611.08290v1) · [MobileLLM-Flash, ACL Industry 2026](https://aclanthology.org/2026.acl-industry.51/)
- **Phục hồi rẻ và giữ năng lực khó.** Cân nhắc phần nào của năng lực có thể phục hồi và tổng compute để đạt mức đó. Linear repair, calibration có xét khả năng phục hồi, và nén trong quá trình học đều đã có tiền lệ. [ReplaceMe, NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/hash/1c10d0c087c14689628124bbc8fa69f6-Abstract-Conference.html) · [ReCal, preprint](https://arxiv.org/html/2610.11332) · [IDEA Prune, NeurIPS 2026](https://machinelearning.apple.com/research/efficiency-structured-pruning)
- **Nén bộ nhớ suy luận cho ngữ cảnh dài.** Giảm bộ nhớ tạm KV cache trong quá trình model sinh token. Đây là điểm nghẽn khác với trọng số encoder phân loại MNLI. [TurboQuant, ICLR 2026](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/)

Hướng đáng đọc sâu cho GR2 là tìm dấu hiệu dự báo nhóm lỗi còn tồn tại sau một ngân sách phục hồi cố định. Nếu dấu hiệu này đủ ổn định để dùng trong một quy tắc chọn cấu trúc, cần đối chiếu trực tiếp với các phương pháp chọn lớp có xét bước phục hồi. Cách ghép pruning và KD, dùng độ tụt ngay sau cắt để chọn mẫu, hay tối ưu theo thời gian chạy đều đã có tiền lệ. Chưa xác nhận phương pháp hay novelty cho GR2 trong lượt này.
