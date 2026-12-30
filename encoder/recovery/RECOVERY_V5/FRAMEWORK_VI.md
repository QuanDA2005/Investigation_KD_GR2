# Từ hiện tượng đảo hạng tới kiểm tra cách chọn lớp

## Mục tiêu

Đầu vào là một RoBERTa-base đã học MNLI. Đầu ra là một model có đúng 8 khối, dùng độc lập. Model compression là mục tiêu. Structured layer pruning là thao tác bỏ hẳn 4 khối. Recovery là bước học lại sau khi cắt. KD là một cách cung cấp thêm tín hiệu trong bước học lại. V5 dùng CE để mọi cấu trúc được phục hồi giống nhau.

Nếu mục tiêu chỉ là triển khai ngay trên cơ sở bằng chứng cũ, Suffix + CE là mốc hợp lý. Để nghiên cứu, ta hỏi liệu có thể chọn cấu trúc với chi phí thấp hơn thử hết và có lợi hơn chọn sẵn Suffix không. Nếu chọn bằng điểm ban đầu có thể sai, ta cần bao nhiêu thông tin để sửa quyết định đó?

## 1. Cơ sở quan sát

Tính lại bằng audit_ce.py với ZIP ba seed 1798316466264687000 trong evidence/KD_1798316466264687000. Kiểm CRC và mã băm từng bộ dự đoán theo REP_V3/v2_lock.json. Các con số sau là selector_val nội bộ. Không trộn kết quả selector_curve.csv từ vòng thử trước với mã V2.

| Mốc | Suffix accuracy / NLL | Even accuracy / NLL | Suffix trừ Even, điểm % và khoảng 95% |
|---|---:|---:|---:|
| 0 | 32,85 / 1,0924 | 44,90 / 1,0021 | −12,05 [−13,73, −10,45] |
| 100 CE | 80,62 / 0,5327 | 74,87 / 0,6293 | +5,75 [4,38, 7,10] |
| 1.000 CE | 83,05 / 0,5583 | 77,92 / 0,5998 | +5,13 [3,88, 6,48] |

Ở đây cả accuracy và NLL đều sẽ chọn Even ở bước 0. Sau 100 bước cả hai chọn Suffix. Suffix tăng accuracy từ 100 lên 1.000 nhưng NLL xấu đi. Hệ quả là thước đo lựa chọn phải đi cùng mục tiêu. Ở 1.000 bước Suffix thắng riêng 184/182/163 câu, Even thắng riêng 82/72/67 câu theo thứ tự seed 42/73/101. So với full12 được học thêm cùng số bước, Suffix CE có chênh −0,27 [−1,15, +0,57] điểm. Chưa thiết kế kiểm định tương đương.

Khoảng tính từ 5.000 lần bootstrap theo 1.896 nhóm premise, cùng các câu cho hai mô hình, trung bình qua seed rồi lấy mẫu nhóm, mỗi câu trọng số ngang nhau. Đây là mô tả có điều kiện trên checkpoint, tập đã khảo sát và các seed cũ. Lịch cũ dùng seed + số bước, khiến các seed gần nhau trùng nhiều batch. Không coi đây là ba thí nghiệm hoàn toàn độc lập.

Thử mới bằng probe_logits.py. Chia 5 fold theo nhóm premise trên selector cũ. Với mỗi fold chỉ dùng bốn fold kia ước lượng tâm điểm từng lớp hoặc học ridge từ ba logits đến nhãn one-hot. Suffix ban đầu cho cả 2.000 câu nhãn neutral, Even có 1.663 câu neutral. Sau trừ trung bình, accuracy là 54,40% và 60,65%. Khi cho phép học tuyến tính từ ba điểm, kết quả là 60,40% và 60,95%. Mạng 12 lớp gốc tương ứng 81,50% và 81,70%. Chứng cứ cho thấy đầu ra còn tín hiệu, riêng thay đổi độ lệch chưa giải thích hết đảo hạng. Không coi điểm hậu kiểm như xác nhận độc lập. Ridge V5 có đầu vào giàu hơn và học trên fit.

## 2. Ba giả thuyết phân biệt được

1. Nếu chủ yếu do đầu đọc cũ, một phép dò tuyến tính trên biểu diễn khóa cứng có thể chọn cấu trúc gần tốt nhất mà khỏi cập nhật encoder khi sàng lọc. So ridge với acc0, acc100 và Suffix. Nếu chọn cùng cấu trúc thì trên tập này phương pháp tốn hơn chưa cho lợi ích về lựa chọn. Điều này không chứng minh encoder không cần huấn luyện để đạt điểm cuối.
2. Nếu phải cho các khối còn lại thích nghi, 100 bước cập nhật trọng số có thể giúp chọn tốt hơn. So chênh accuracy sau phục hồi của mask do acc100 chọn với mask do acc0 chọn trên dữ liệu và lịch mẫu khác. Đây là so sánh chính. Để tuyên bố hữu ích, còn phải tính lợi ích so với Suffix và chi phí tìm kiếm.
3. V4 trả lại lớp 8 cho các tổ hợp bị cắt của Even, đo đóng góp Shapley trung bình +1,518 logit vào chênh giữa nhãn đúng và nhãn đối thủ mạnh nhất. Trả lại lớp làm tăng kích thước. V5 giữ lại 8 rồi bỏ 7 hoặc 9 thay thế. Nếu cả hai tốt hơn Even, đó là bằng chứng gợi ý theo ngữ cảnh. Một phép hoán đổi còn thay đổi lớp bị loại nên không cô lập hiệu ứng riêng của block 8.

## 3. Pipeline toán học

1. Mỗi cặp premise và hypothesis được token hóa cùng nhau. Mỗi microbatch có B=4 cặp, độ dài train L=192. Embedding và từng khối tạo H thuộc R[B,L,768]. Mỗi khối gồm self-attention nhiều đầu và mạng feed-forward, có kết nối dư và chuẩn hóa. Mọi khối trả về cùng kích thước, nên sau khi bỏ khối 2 có thể đưa thẳng đầu ra khối 1 vào khối 3. Không thêm cầu nối. Head lấy vector tại token đầu, tạo z thuộc R[B,3]. Thứ tự nhãn trong file là contradiction, entailment, neutral.
2. Tạo tám mask từ cùng checkpoint 12 lớp đã fine-tune CE 3.000 bước. Không huấn luyện nối tiếp từ một mask khác. Mọi mask có 96.296.451 tham số, giảm 22,75% so với 124.647.939. Con số 4/12 mô tả phần khối encoder đã bỏ, không phải tỉ lệ giảm toàn bộ tham số.

| Tên | Số thứ tự block bị bỏ, tính từ 1 | Ý nghĩa |
|---|---|---|
| suffix | 9,10,11,12 | Giữ nguyên phần đầu |
| even | 2,5,8,11 | Rải đều, giữ hai đầu |
| swap7 | 2,5,7,11 | Giữ 8, đổi sang cắt 7 |
| swap9 | 2,5,9,11 | Giữ 8, đổi sang cắt 9 |
| late | 8,9,10,11 | Bỏ một đoạn gần cuối, giữ block cuối |
| middle | 5,6,7,8 | Bỏ một đoạn giữa |
| prefix | 1,2,3,4 | Bỏ đoạn đầu, dùng kiểm tra độ nhạy |
| spread | 3,6,9,12 | Rải đều, bỏ cả block cuối |

3. Chấm trước học trên 2.000 câu selector. Accuracy là tỉ lệ argmax trùng nhãn. NLL là trung bình −log p(y) với p = softmax(z). NLL thấp hơn tốt hơn. Phép dò ridge khóa encoder, lấy X [2048,768] từ token đầu trên cùng các ID của fit, Y [2048,3] là nhãn one-hot. Trừ trung bình theo cột để được Xc, Yc. Đặt G = XcᵀXc. Giải (G + λI)W = XcᵀYc với λ = max(10⁻⁹, 0,1 tr(G)/768). Dự đoán argmax của (x − x̄)W + ȳ. Không đưa W vào model phục hồi. Chi phí vẫn gồm chạy encoder, giải hệ và dùng nhãn fit.
4. Huấn luyện toàn bộ trọng số được giữ bằng L = −mean log p(y). Gradient theo z từng mẫu là (p − onehot(y))/B. Tích lũy 8 microbatch, chia loss mỗi microbatch cho 8, tương đương 32 lượt mẫu/cập nhật. AdamW lr 0,00002, weight decay 0,01, clip norm 1, AMP. Cùng seed dùng cùng chỉ số lấy mẫu ở từng bước. Tổng cộng 32.000 lượt lấy mẫu từ pool 40.000 trong 1.000 cập nhật, có thể lặp mẫu. Không gọi đây là một epoch.
5. Seed 42 dùng hai nhánh V2 và sáu lượt mới. Xếp theo acc0, −NLL0, ridge, acc100, −NLL100. Nếu bằng điểm chọn theo tên tăng dần. Quy tắc chính không đọc điểm 1.000 để quyết định. Lưu selection.json trước khi đánh giá reserve. Thực tế screen train hết 1.000 bước để kiểm tra xếp hạng, nên phần rút ngắn thời gian chỉ là mô phỏng.
6. Chạy mới cả 8 mask với seed 2042 và 4042. Hai dải seed + bước không trùng nhau và không trùng các dải cũ. Dùng chung khởi tạo gốc nên chưa đo biến thiên của warmup. Kiểm tra checkpoint bằng replay selector. Reserve lấy 3.000 premise riêng từ phần MNLI train còn lại, loại premise trong dev cũ và kiểm tra trùng fit, selector, dev trên PC. Chuẩn hóa bằng chữ thường và khoảng trắng, không bảo đảm loại hết câu đồng nghĩa. Tập mới cùng miền và mỗi premise chỉ có một cặp. Không dùng test chính thức.
7. Với mỗi quy tắc, tính accuracy trung bình của cấu trúc nó chọn trên reserve, chênh so với Suffix và regret = điểm tốt nhất quan sát trong 8 mask trừ điểm được chọn. Best-of-eight là mốc tham chiếu lạc quan. Báo Kendall τ-b cho 8 mask, bỏ prefix, và 6 mask mới. Tám điểm quá ít để suy rộng tương quan. Nếu có nhiều đồng hạng, τ có thể không xác định. Kiểm tra cả các cặp gần đầu bảng và điểm từng seed. Bootstrap V5 lấy 2.000 lần theo premise với seed cố định. Chênh 0 vì chọn cùng mask chỉ nói hai quy tắc ra cùng quyết định.

Chi phí lý thuyết riêng một lần chọn rồi tiếp tục đúng quỹ đạo là 8×100 + 900 = 1.700 bước so với 8.000 bước, hoặc 1.800 nếu train lại từ đầu. Suffix đặt trước chỉ mất 1.000. Chưa tính inference, probe hay I/O. V5 thật sự chạy thêm 22.000 cập nhật để kiểm toán. Báo training_s, peak_bytes và seconds trong các file probe. p50_ms chỉ đo 10 mẫu, không đủ để khẳng định cải thiện latency. Nếu công bố tốc độ cần đo lặp cùng batch, chiều dài và warmup trên thiết bị đích.

## 4. KD và bước sau

V2 dùng L = CE + 0,5 × T² × mean[g KL(softmax(zF/T) || softmax(zS/T))], T=2. F là bản base 12 lớp trước cắt đã học nhiệm vụ. Gated KD đặt g=1 khi F đúng, còn lại 0. KD thường đặt g=1 cho mọi mẫu. Chỉ student nhận gradient. Mọi mẫu vẫn học CE. Không cần chạy teacher khi dự đoán. V5 đặt trọng số KD bằng 0 cho tất cả mask.

Nếu acc100 thắng acc0 mà không thắng Suffix, kết luận về sự nguy hiểm của việc chỉ nhìn số ban đầu, chưa đề xuất dùng thêm search. Nếu ridge chọn gần ngang acc100, đo chi phí thật trước khi khuyên dùng. Nếu quy tắc khác nhau theo seed hoặc chênh lệch nhỏ, giữ kết luận chưa đủ. Thí nghiệm tiếp theo có căn cứ là so hai cách phục hồi CE và KD cùng tập mask, đánh giá xem mask tốt nhất có phụ thuộc cách phục hồi. Chốt protocol và lấy tập xác nhận khác trước khi thử thêm quy tắc.

## 5. Tái lập

- Vào thư mục v2. Chạy python -B RECOVERY_V5/audit_ce.py và python -B RECOVERY_V5/probe_logits.py bằng Python có sẵn, không cần PyTorch. Cần ZIP KD trong evidence và REP_V3/audit_logits.py, v2_lock.json. Xem thêm evidence/REP_ALL_1798477400855339100 và evidence/REP_BLOCK_1798475637938703200.
- Chạy GPU theo CHAY_VI.md. Không cần chép bộ tài liệu sang PC. study.py dùng lại REP_V3/run_rep.py, run_study.py, study_core.py và baseline. Khóa mã và dữ liệu. Check yêu cầu metadata V2, các dự đoán và checkpoint warmup gốc, không cần tải lại teacher.
- Khi nhận ZIP, đặt cạnh read_send.py trong RECOVERY_V5 ở máy phân tích. Chạy python -B read_send.py TEN_FILE_ZIP_THAT.zip. Công cụ đọc dữ liệu trực tiếp trong ZIP, kiểm tra code khớp, xác nhận quy tắc chọn, ghi Markdown cùng tên và từ chối ghi đè. Khoảng bootstrap có thể khác nhẹ comparison.csv do dùng RNG khác. Nên giữ cả hai.
- TEST.log là kiểm thử phần mềm. SMOKE.log dùng nli-roberta-base công khai riêng để chạy thật 3 cập nhật mỗi mask swap7 và swap9, 128 mẫu fit khả dụng, 64 mẫu kiểm replay, độ dài 96, CPU. Trọng số công khai có thể đã học MNLI. Không dùng số của smoke làm kết quả nghiên cứu. test_report.py dùng dữ liệu giả để kiểm tra ghi báo cáo. Chưa có số V5 GPU tại thời điểm đóng gói.

