# Chọn lớp theo khả năng phục hồi sau nén

GR2 · 29/12/2026 · V5 · Ghi chú nghiên cứu, phạm vi tập trung vào depth pruning

## 1. Câu hỏi dẫn đến thí nghiệm

Một mô hình đã học suy luận ngôn ngữ có 12 khối Transformer. Khi triển khai chỉ đủ chi phí chạy 8 khối. Ta có tiền để huấn luyện lại, nhưng huấn luyện đủ mọi cách cắt rất tốn kém. Vậy dựa vào phép đo rẻ nào để chọn đúng 8 khối còn lại?

Một trường hợp khiến câu hỏi này có ý nghĩa. Khi bỏ 4 khối cuối, bộ phân loại vốn học đọc đầu ra lớp 12 giờ phải đọc lớp 8. Nó có thể luôn chọn cùng một nhãn dù các câu vẫn có điểm số khác nhau. Khi bỏ 4 khối rải rác, bộ phân loại vẫn đọc lớp cuối, nhưng các lớp ở giữa nhận dữ liệu từ những lớp khác trước. Hai loại thay đổi có thể đòi hỏi mức phục hồi khác nhau. Đây là cách giải thích cần kiểm tra, chưa phải kết luận nhân quả.

Kết luận quan trọng từ tài liệu là chọn sau học ngắn đã có tiền lệ rất gần, kể cả mốc 100 bước. Đóng góp khả thi hiện tại là kiểm tra khi nào cần cập nhật encoder để chọn cấu trúc và khi nào chỉ cần sửa đầu đọc hoặc chọn sẵn Suffix. Một giá trị cụ thể là báo cáo chi phí và số điểm bỏ lỡ nếu chọn sai. Không tuyên bố đã phát minh recovery-aware pruning.

## 2. Phạm vi và nguồn

Đọc có mục tiêu các đoạn phương pháp, hình, kết quả và giới hạn trong bản văn trích từ PDF trước đây và bài gốc công khai. Tra cứu thêm bằng các cụm “layer pruning recoverability after fine-tuning”, “recovery-aware structural pruning”, “layer pruning linear probe BERT”, “pruning ranking before after retraining”, “early rankings transformer encoder” và tên bài. Từ Two Pitfalls lần theo Minitron, DarwinLM, TraceNAS, NIRVANA. Từ QuRe đối chiếu Feng và Minitron. Đối chiếu cả các công trình mà kết luận có thể làm giả thuyết của ta yếu đi. Không có căn cứ để loại trừ mọi bài trùng ý tưởng.

Các đường dẫn nội bộ dưới đây tính từ thư mục v2. P = papers, R = REP_V3/reading, V = PRIOR_V4/focus. Số hoặc tên sau dấu / là tên tệp .txt trích từ PDF. H = xem các phần trong HTML gốc, A = chỉ dùng tóm tắt. Các số phiên bản lấy từ tài liệu đã kiểm tra. Với bài mới dùng bản thảo arXiv và không suy ra trạng thái hội nghị từ header. Một số nguồn HTML không cố định phiên bản. V4 đã sàng lọc 260 ứng viên và lưu 70 PDF. Đây là số của vòng trước. Bảng sau là 24 nguồn trọng tâm, độ sâu đọc khác nhau.

## 3. Các bài sát nhất và hệ quả

| Nguồn và mức đọc | Bài đã thực hiện gì | Hệ quả cho GR2 |
|---|---|---|
| [Two Pitfalls of Block-Replacement Search, v4](https://arxiv.org/html/2611.35558v4) · H, V/224 §3–4, Fig. 1 | Kiểm tra cấu trúc thay block ở ngân sách latency cố định. Đo accuracy sau 100 bước trên nửa dữ liệu chọn, so với chất lượng phục hồi trên nửa khác. Ở các cấu hình dưới 7B, tỉ lệ xếp đúng cặp tăng 30 điểm so với tín hiệu tìm kiếm, khoảng 19–40. Chỉ tính cặp đủ phân biệt theo quy tắc của họ. | Trùng trực tiếp cách dùng acc100. Con số 30 là điểm về xếp cặp, không phải 30 điểm accuracy. Phải so cả nhóm ứng viên cạnh tranh, chi phí và chất lượng tập ứng viên. Họ đã tách tập chọn và đo. |
| [Minitron, v2](https://arxiv.org/abs/2407.14679v2) · P/minitron §2.3, Fig. 9 | Sinh cấu hình kích thước gần nhau, đổi độ sâu và chiều rộng, train ngắn rồi xếp bằng validation loss. Các ứng viên 8B đổi thứ hạng tới khoảng 300 bước. | Mốc 100 của ta chỉ là giả thuyết ngân sách. Đưa NLL sau học vào đối chứng. |
| [DarwinLM](https://arxiv.org/html/2502.07780) · H | Tìm cấu trúc bằng tiến hóa. Tăng số token đào tạo cho ứng viên còn lại qua mỗi vòng, dùng KL với mô hình gốc để chọn. | Đã có tìm kiếm thích nghi với việc học lại. So với V5, khác ở mục tiêu bắt chước và cách sinh ứng viên. |
| [Repair Changes Which Layers to Remove, v1](https://arxiv.org/abs/2610.30552v1) · P/repair_selection Fig. 1, §3, phụ lục | Đánh giá khoảng 53.000 tổ hợp trong các không gian nhóm lớp giới hạn. Dùng ánh xạ tuyến tính bình phương tối thiểu để sửa đoạn đã bỏ. Cách bỏ tốt nhất có thể thay đổi khi áp dụng phép sửa. | Tối ưu phụ thuộc phép phục hồi. Họ sửa liên kết giữa khối. Ta thử chỉnh bộ đọc và học toàn encoder. Không suy rộng tối ưu toàn cục. |
| [Is Oracle Pruning the True Oracle?, v2](https://arxiv.org/html/2412.00143v2) · H §3 | Phân tích tương quan trước và sau retraining trên nhiều họ mạng với khoảng 37 nghìn lượt train. Loss thấp ngay khi cắt đôi khi rất ít thông tin về kết quả sau đó. Có dùng oracle xấp xỉ ở quy mô lớn. | Sự đảo hạng đã có tiền lệ. Cần định lượng mất bao nhiêu điểm nếu tin vào điểm tức thời. Không thể khẳng định mọi mô hình đều đảo. |
| [TinyFusion, v1](https://arxiv.org/html/2412.01199v1) · H §4, Fig. 3 | Học phân phối mask cho diffusion Transformer. Mô phỏng khả năng phục hồi bằng LoRA và dùng KD trong phục hồi. | Phương pháp tối ưu mask gắn với khả năng học lại đã có cả ngoài NLP. Ta có thể đối chiếu proxy rẻ với huấn luyện cuối trước khi học mask. |
| [In-Context Learning as a Rehearsal of Recovery, v1](https://arxiv.org/abs/2612.29360v1) · V/2269 §3–4 | So độ lệch JS của dự đoán khi prompt có ví dụ dạy quy tắc mới. Kiểm tra hơn 1.600 lượt cắt và sửa trên 5 LM. Khảo sát cả khi bỏ ví dụ minh họa. | Ý tưởng thử khả năng học thay cho đo hư hại đã có. Encoder ba nhãn không có giao diện sinh như vậy. Ta thử khả năng đọc nhãn từ vector bằng ridge. Đây chỉ là phép tương tự. |
| [QuRe](https://arxiv.org/html/2612.12571) · H Fig. 1, ablation | Đo khả năng đầu ra phụ thuộc truy vấn với câu hỏi thật và yêu cầu mô tả video thay thế. Self-KD có thể khôi phục độ trôi chảy mà vẫn bỏ qua yêu cầu. Xếp đúng cả bảy block trên một model. | Proxy nên gắn với hành vi cần giữ. Với MNLI, tương lai thử đổi tiền đề trong khi giữ giả thuyết, cần cặp có nhãn kiểm chứng để chấm accuracy. |
| [What Breaks and What Comes Back, v1](https://arxiv.org/abs/2611.00877v1) · P/what_breaks pp. 2,5,7 | So nhiều phạm vi cập nhật, trong đó có LoRA toàn mạng và học ba khối cuối. Pilot 300k token phân biệt được lựa chọn trong các họ khảo sát. | Khả năng phục hồi gắn với tham số được mở. Không gộp head-only, CE toàn mạng và KD thành một đường học. |
| [LOOP, v1](https://arxiv.org/abs/2610.25679v1) · R/loop Fig. phương pháp và §3 | Cắt nhiều lượt xen kẽ on-policy KD. Dùng thay đổi biểu diễn trên chuỗi sinh và tín hiệu tối ưu trong phục hồi để chấm lớp tiếp theo. | Đã có phối hợp KD với chọn lớp. V5 cắt một lần, cùng CE cho mọi mask để tránh lẫn tác động. |
| [ReCal, v2](https://arxiv.org/abs/2610.11332v2) · V/52 tr. 4,8,15 | Dùng probe đã cắt, tính forward KL trên tiền tố teacher sinh và tập trung hiệu chuẩn vào tín hiệu chịu thiệt hại. Đánh giá sau on-policy KD. | Chọn dữ liệu hiệu chuẩn cũng có thể thay thứ hạng. Cố định các mẫu và lịch batch trước khi so mask. |
| [NIRVANA](https://arxiv.org/html/2509.14230) · H §3 | Dùng xấp xỉ bậc nhất theo không gian hàm lấy cảm hứng từ NTK để bảo vệ động lực học, phân bổ mức thưa và chọn dữ liệu theo KL. | Nếu score tuyến tính thất bại, gradient là hướng đối chứng có căn cứ. Chưa triển khai thuật toán này. |
| [TraceNAS](https://arxiv.org/html/2602.02891) · H §3 | Chấm tương quan Pearson giữa các tín hiệu gradient của mạng gốc và ứng viên, có trọng số theo mức tỉa. Không cần cập nhật trọng số để sàng lọc. | Cần tính cả backward khi so chi phí với ridge. V5 chưa benchmark TraceNAS. |

## 4. Encoder, đối chứng và đánh giá

| Nguồn và mức đọc | Cách làm và quan sát | Vận dụng |
|---|---|---|
| [On the Effect of Dropping Layers, v3](https://arxiv.org/abs/2004.03844v3) · P/dropping_layers Table 2 | Cắt trước fine-tuning. RoBERTa trên MNLI từ 86,44% xuống 86,20% khi bỏ 4 tầng trên. | Suffix là đối chứng mạnh và rẻ. Khác thứ tự train và split nên không so trực tiếp với 83,05%. |
| [Greedy-layer Pruning, v2](https://arxiv.org/abs/2105.14839v2) · R/depth Eq. 3, Table 1 | Chọn lớp bằng quyết định tham lam theo nhiệm vụ, thu hẹp không gian tìm kiếm. So với cắt phần trên. | So 8 mask thủ công chỉ đánh giá khâu xếp hạng. Muốn tuyên bố tìm kiếm tốt, cần baseline sinh mask như GLP. |
| [Fine-Tuned Transformers Show Clusters of Similar Representations](https://aclanthology.org/2021.blackboxnlp-1.42/) · R/cluster tr. 4 | CKA cho thấy nhóm lớp gần nhau, thử cắt trên nhiều tác vụ với cách sử dụng đầu phân loại khác nhau. Có trường hợp bỏ 4 lớp ít đổi điểm. | Khả năng đọc thông tin từ lớp giữa nên được đo riêng. CKA cao không đủ chứng minh dự đoán tốt. |
| [CoFi](https://aclanthology.org/2022.acl-long.107/) · P/cofi tr. 4–5 | Học mask thô và mịn. Kết hợp distillation dự đoán và ánh xạ lớp động trong lúc nén BERT. | Phân biệt nén đồng thời với KD và cắt xong mới học như GR2. |
| [Reassessing Layer Pruning, v1](https://arxiv.org/abs/2411.15558v1) · V/94 tr. 1 | Bỏ 25% cuối và học head cùng ba lớp cuối là đối chứng cạnh tranh trong LLM của bài. | Có thể thêm mức phục hồi trung gian nếu ridge thua rõ. Tỉ lệ và kiến trúc khác GR2. |
| [Calibration Matters More Than Search, v3](https://arxiv.org/abs/2604.24938v3) · P/calibration_search tr. 1 | Cấu hình hiệu chuẩn ảnh hưởng lớn đến việc chọn lớp trong các LM họ khảo sát. | Dùng chung 2.048 mẫu ở probe, khai báo nguồn và seed. Nên lặp với tập hiệu chuẩn khác sau này. |
| [Task-aware Block Pruning](https://aclanthology.org/2026.findings-eacl.320/) · V/19 tr. 4–6 | Gắn đầu đọc vào từng block để đo thay đổi entropy và độ tin cậy có điều kiện theo nhiệm vụ. | Ở GR2, NLL dùng nhãn thật và đo toàn cấu hình. Hai cách đo không tương đương. |
| [Investigating Layer Importance](https://aclanthology.org/2024.blackboxnlp-1.29/) · V/2004 tr. 1, phương pháp | Ước lượng đóng góp lớp với Shapley, có lớp chi phối hành vi. | V4 chỉ xét các tập con của bốn lớp mất. V5 giữ số lớp cố định rồi hoán đổi để kiểm tra giá trị gợi ý đó. |
| [As easy as PIE](https://aclanthology.org/2025.findings-naacl.364/) · V/335 tr. 1 | Phân tích các mẫu thay đổi hành vi khi nén BERT và BiLSTM. | Báo số câu thắng và thua riêng. Accuracy bằng nhau vẫn có thể sai khác mẫu. |
| [Hyperband](https://arxiv.org/abs/1603.06560) · A | Phân tài nguyên có thích nghi cho cấu hình. | Không gọi V5 là Hyperband. V5 train hết để đo sai số của quy tắc chọn sớm. |
| [Batch Calibration](https://arxiv.org/abs/2309.17249) · A | Ước lượng thiên lệch đầu ra từ một batch trong in-context learning. | Gợi ý phép trừ trung bình logit. Ta thử hậu kiểm chia fold ở classifier, không tái lập bài gốc. |

## 5. Ranh giới đóng góp

Câu hỏi có thể bảo vệ là liệu một bộ phân loại vừa bị mất vài lớp có đang dùng sai thông tin còn lại, và mức can thiệp tối thiểu nào giúp dự báo đúng cấu trúc sẽ phục hồi tốt. Ba mức quan sát gồm đầu ra cũ, bộ đọc tuyến tính mới khi khóa encoder, rồi cập nhật encoder ngắn. Đối chiếu lựa chọn với chất lượng sau 1.000 bước ở lịch mẫu khác. Báo chênh với Suffix ngay cả khi phương pháp phức tạp thua. Đây là một nghiên cứu thực nghiệm có giả thuyết. Không có bằng chứng đủ về khoảng trống toàn ngành.

Điểm cần làm sâu sau đợt này là kiểm tra tương tác giữa cách cắt và cách sửa. Lấy cùng các mask, cho mỗi mask chạy CE và KD từ cùng điểm khởi đầu, so các cặp bằng chênh lệch của chênh lệch. Nếu thứ tự đổi rõ theo cách sửa, cần chọn mask theo cách phục hồi định dùng. Nếu không đổi, quy tắc rẻ chung đáng ưu tiên. Thử nhiệm vụ thứ hai, thêm tỉ lệ nén, so với tìm kiếm thực sự và tính chi phí GPU. Không dùng lại reserve hiện tại để xác nhận giả thuyết nảy sinh khi nhìn nó.

