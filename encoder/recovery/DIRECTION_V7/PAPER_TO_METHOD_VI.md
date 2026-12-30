# Từ quan sát đến phương pháp trong 7 bài của nhóm đồng tác giả Linh Ngo Van

GR2 · 29/12/2026 · Đọc cùng LAB_94.md. Phần dưới là diễn giải sau khi xem abstract, cách làm, công thức và kết quả chính. Số của các bài khác nhiệm vụ không dùng để xếp hạng với MNLI của GR2. Các liên hệ về cách làm GR2 là suy luận của người đọc.

## 1. Điểm xuất phát cho GR2

Trong các đoạn truy xuất được từ Data Science, gồm Tóm tắt yêu cầu Capstone (4), Stock Chính, Stock Chính_Upgrade và các bản Stock Anomaly, người học nhắc các câu hỏi về động cơ, người dùng, bài toán ML, kiến trúc, đầu vào/đầu ra và cách đánh giá. Đây là lời người học tóm tắt và phản hồi từ các nhóm, không phải rubric chính thức hay phát ngôn đã kiểm chứng của thầy Khoát. Không truy cập kho hoặc ổ đĩa của Data Science.

Vận dụng cho GR2 bằng cách đặt từng câu hỏi trước khi viết công thức.

- Ai phải quyết định điều gì? Một nhóm đã có bộ phân loại văn bản chạy tốt, muốn thay bằng bản rẻ hơn. Nếu chỉ cần accuracy tốt với chi phí thấp, phương án có sẵn là giữ 8 khối đầu rồi train CE. Đừng mặc định người dùng cần thuật toán tìm kiếm.
- Tình huống nào khiến cách rẻ đó chưa đủ? Ví dụ hợp đồng dịch vụ đòi bảo toàn hành vi đã kiểm thử hoặc chỉ có ngân sách cập nhật rất nhỏ. Đây là hai động cơ giả định, cần ghi rõ điều kiện thực tế nào muốn mô phỏng. Không gộp hai bài toán làm một.
- Đầu vào và đầu ra ML? Ở cấp ứng dụng, phân loại cặp tiền đề và giả thuyết thành ba nhãn. Ở cấp nghiên cứu, tìm cách tạo một encoder nhỏ đạt chuẩn đã đặt dưới ràng buộc tính toán.
- Nếu bỏ bước mới thì sai ở đâu? Cần đo đúng lỗi ấy trước, rồi thay một cơ chế và thử loại bỏ nó. Không dùng độ phức tạp của sơ đồ để suy ra chất lượng nghiên cứu.

## 2. Bảy ví dụ

### 81 · A Spectral Viewpoint on Continual Relation Extraction

[Toàn văn, §3, bảng 1](https://aclanthology.org/2023.findings-emnlp.645.pdf). Đây là ví dụ đáng đọc đầu tiên vì tiêu đề gợi bài phân tích nhưng tác giả đi xa hơn.

Học một nhóm quan hệ mới có thể làm không gian biểu diễn các quan hệ cũ thay đổi. Nhóm tác giả đo hướng riêng của các lớp nhãn qua nhiều thời điểm. Quan sát trên các thí nghiệm cho thấy các hướng có trị riêng lớn thường được giữ tốt hơn. Từ đó họ thử giảm việc các chiều đặc trưng phụ thuộc nhau trong cùng lớp nhãn.

Trong batch, lấy vector của các ví dụ cùng nhãn r, trừ trung bình và lập ma trận hiệp phương sai K_r. Thêm vào CE tổng bình phương các phần tử ngoài đường chéo của K_r nhân hệ số μ. Gradient của phần mới đi qua các vector của từng lớp. Nó thúc đẩy giảm tương quan chéo. Không đồng nhất tác động này với khẳng định mọi trị riêng đều tăng trong mọi trường hợp.

Tại nhiệm vụ thứ 10, TACRED đạt 79,1 so với EMAR+ACA 78,1. Trên FewRel là 84,3 so với 84,7. Các mốc so sánh trong bảng được lấy từ nghiên cứu trước. Bài học là báo cả nơi giả thuyết yếu đi. GR2 chưa có bằng chứng rằng decorrelation xử lý đúng lỗi của mình.

### 16 · Complementary Lattice Correction

[Bài gốc](https://aclanthology.org/2026.findings-emnlp.158/) · bản lưu papers/clc.txt, hình 2 và bảng 1. Đây là ví dụ sát nhất về model compression.

Khi làm tròn trọng số từ w sang wq, đầu ra tuyến tính lệch một lượng xᵀ(wq−w). Trung bình độ lệch là μᵀ(wq−w). Nếu μ là trung bình activation khác 0 thì các sai số nhỏ có thể cộng dồn cùng chiều. Từ đó tác giả ước lượng μ trên tập hiệu chuẩn, tìm trọng số được phép sửa, dịch một nấc nguyên lân cận nếu giảm độ lệch, giới hạn ngân sách. Mô hình cuối vẫn lượng tử hóa. Điều kiện chặn MSE ở cấp lớp không bảo đảm accuracy cuối luôn tăng.

Mistral-7B 3 bit, RTN → RTN+CLC. WikiText-2 PPL 5,680 → 5,639, accuracy trung bình 5 tác vụ 0,650 → 0,670. Điểm quan trọng là tìm đúng sai số có thể can thiệp trực tiếp. Không cần tự chế một loss huấn luyện nếu thao tác sửa có cơ sở toán học.

### 52 · EMO

[Bài gốc](https://aclanthology.org/2025.emnlp-main.385/) · papers/emo.txt, §3.3, công thức 22, bảng 1. Hai tokenizer cắt cùng văn bản thành số token khác nhau. So hàng thứ i với hàng thứ i có thể so hai đoạn khác nhau. Căn chỉnh các token khớp được bằng MinED. So quan hệ attention ở token nổi bật bằng CKA. Với trạng thái ẩn, dùng optimal transport với khối lượng theo độ quan trọng.

Loss là α CE + (1−α)(IRA + OTIS). CE giữ nhãn nhiệm vụ, IRA truyền quan hệ và OTIS giải bài ghép khối lượng. Student được cập nhật. Với teacher LLM2Vec Mistral 7B, SciTail có BERT SFT 88,1, EMO 90,9, teacher 96,1. GR2 dùng cùng tokenizer nên không có lý do mượn OT chỉ vì bài này dùng nó.

### 32 · TALAS

[Trang bài](https://aclanthology.org/2026.acl-long.1509/) · kiểm tại papers/talas.txt tr. 3–8, bảng 1–3 do trang mạng không mở được ở lượt này. Một student nhỏ khó bắt chước mọi trạng thái của teacher. Dùng đầu ra cuối teacher để neo phần trên của student, dùng quan hệ nội bộ hướng dẫn tầng thấp, dùng hai lượt dropout để duy trì tính phân biệt của câu.

L = λ1 SimCSE + λ2 TAMD + λ3 LASD. ASAM là thủ tục tìm hướng nhiễu tham số rồi cập nhật trên vùng lân cận, không phải một nhãn mới. Với Qwen3-Embedding 4B → BERT-base, bình quân chín tác vụ của EMO là 76,58 và TALAS 78,83 trong cùng bảng. Đây là điểm gộp F1, AP và Spearman. Riêng WiC đi từ 69,76 xuống 69,24. Bài học là tách đích học, cách tối ưu và tiêu chí triển khai.

### 26 · MIPIC

[Bài gốc](https://aclanthology.org/2026.findings-acl.676/) · REP_V3/reading/mipic.txt, công thức 12–13, bảng 4–5. Khi người dùng cần lấy vector ngắn từ phần đầu của vector dài, cần sắp xếp thông tin để việc lấy phần đầu có ý nghĩa. SIA cộng các sai số quan hệ attention và 1−CKA qua chiều lồng nhau. PIC đưa tín hiệu từ sâu về nông theo lịch chiều. Một nhánh trả lời giữ quan hệ nào. Một nhánh trả lời ở độ sâu nào.

Trong ablation STS12, 32 chiều đạt 64,87 so với 63,12 khi dùng chiều bằng nhau. 768 chiều chỉ 67,64 so với 67,56. BERT-base train đạt 46,08 mẫu/s so với 121,76 của MRL trong bảng 5. Đây là một đánh đổi quan trọng. Với GR2, cần báo công sàng lọc dù kiến trúc suy luận giữ nguyên.

### 2 · IMPACT

[arXiv v1, §Method, công thức 9–10, bảng 1](https://arxiv.org/html/2612.28156v1). Căn chỉnh trung bình token trong một span có thể làm mất thứ tự. Trong khi đó lớp teacher khác nhau biến đổi thông tin ở mức khác nhau. Học phép chiếu từ vựng, chọn và cân lớp theo mức thay đổi biểu diễn, nội suy biên tiền tố để đo lượng thay đổi ngữ cảnh trên cùng khoảng văn bản. So hướng hai vector thay đổi bằng 1−cos, trung bình qua token và cân theo tầng. Thêm sai số này vào loss nền, mặc định DSKDv2.

Qwen1.5-1.8B → GPT2-120M, ROUGE-L trung bình 5 bộ qua 5 seed là 17,13 so với 16,20 DSKDv2. Vicuna riêng 15,19 so với 15,52. Học cách chỉ ra đại lượng mà một phép gộp làm mất. Không lấy khác tokenizer làm động cơ cho RoBERTa đã cắt lớp.

### 1 · CONTRA-KD

[arXiv v1, §3, Eq. 13, bảng 4](https://arxiv.org/html/2612.38488v1). So từng cặp trạng thái tĩnh có thể tạo đích xa khi student còn yếu. Học trường vận tốc từ trạng thái student đến teacher trên đường nội suy, rồi dùng các đích trung gian theo tiến độ học. Giai đoạn đầu học phép hiệu chỉnh. Giai đoạn sau cập nhật student với CE + KD + CONTRA. Đối chứng mấu chốt là dùng nội suy trực tiếp mà bỏ trường vận tốc.

GPT2 1,5B → 0,1B với DistiLLM, ROUGE-L trung bình 21,71 so với 20,30 trong bảng 4 qua 5 seed. Tác giả kiểm tra được phần phức tạp nhất có thêm giá trị không. Không suy ra rằng quỹ đạo của mô hình sinh là một phương pháp mới cho encoder. Với hai bài đầu danh sách, chỉ khẳng định bản arXiv đọc được, chưa xác minh tình trạng hội nghị 2027.

## 3. Truy ngược nguồn ý tưởng

Các liên kết dưới đây là nhánh tham khảo đã chọn để kiểm tra nền tảng. Không phải toàn bộ tài liệu được trích hay mọi bài trích dẫn xuôi. Đọc tóm tắt hoặc phần mô tả phương pháp của nguồn gốc để xác định cơ chế kế thừa.

| Từ bài nào | Nguồn đi trước | Điều đã tồn tại và câu hỏi còn lại |
|---|---|---|
| EMO | [FuseLLM](https://arxiv.org/abs/2401.10491) | Truyền kiến thức giữa các mô hình có kiến trúc và từ vựng khác nhau đã có. EMO xử lý thêm quan hệ nội bộ. |
| TALAS | [ASAM](https://proceedings.mlr.press/v139/kwon21b.html) | Tối ưu độ phẳng thích nghi đã có. Cần so với cùng pipeline khi bỏ ASAM. |
| MIPIC | [Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147) | Học vector lồng nhau đã có. Câu hỏi tiếp là phối hợp chiều và độ sâu. |
| CLC | [AWQ](https://arxiv.org/abs/2306.00978) | Activation đã được dùng để bảo vệ kênh quan trọng. CLC nhắm sai số còn lại sau chiếu số nguyên. |
| IMPACT | [SRA](https://aclanthology.org/2026.acl-long.1522/) | Khớp span đã có. Bài sau truy vấn cấu trúc nội span mà phép gộp có thể bỏ qua. |
| CONTRA-KD | [MTA](https://aclanthology.org/2026.acl-long.1507/) | Khớp quỹ đạo nhiều mức đã có. Bài sau mô hình hóa đường hiệu chỉnh liên tục. |

## 4. Điều cần loại khi viết đề xuất

Không lấy riêng việc cắt lớp, thay đầu đọc, dùng CKA, chấm sau 100 bước, so sai khác từng mẫu, thêm gate khi teacher đúng, dùng ensemble hay cộng tương tác từng cặp làm tuyên bố mới. Cần nêu cơ chế mà công trình gần nhất chưa giải quyết trong cùng ràng buộc, kiểm tra bằng đối chứng đủ mạnh, và giữ khả năng bác bỏ ý tưởng. Nếu chỉ có giá trị kiểm toán, gọi đúng là kiểm toán.

