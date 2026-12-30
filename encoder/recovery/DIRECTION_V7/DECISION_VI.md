# GR2 · Chọn vấn đề nghiên cứu sau V5 và V6

29/12/2026 · V7 là vòng đánh giá đề tài, chưa huấn luyện phương pháp mới. Đọc kèm PAPER_TO_METHOD_VI.md và LAB_94.md.

## 1. Bài toán thực tế

Một nhóm có bộ phân loại suy luận văn bản 12 khối đã fine-tune. Họ muốn thay bằng bản ít tốn chi phí hơn. Nếu chỉ cần chính xác trung bình, giữ tám khối đầu và học lại CE đã là mốc khó bỏ qua. Lý do cần nghiên cứu thêm có thể là nhóm phải bảo toàn những trường hợp model cũ đã xử lý đúng, hoặc họ bị giới hạn chi phí học lại. Đây là hai yêu cầu ứng dụng có điều kiện. Không tự nhận đã có khách hàng đặt yêu cầu đó.

Trong GR2, Suffix ban đầu chỉ đạt 32,85% nhưng sau CE đạt 83,05%. Even ban đầu 44,90%, sau CE 77,92%. Hai model có cùng số tham số. Mức mất điểm ngay sau cắt có thể dẫn tới lựa chọn sai. V5 kiểm tra nhiều cấu trúc. V6 thử sinh cặp lớp bằng tác động riêng sau khi học lại bộ đọc. Pilot CPU công khai có 128 + 64 mẫu, tỷ lệ xếp đúng 55,85% so với 63,51% khi cộng riêng. Nhận định đúng là xấp xỉ này chưa hoạt động trong pilot. Không coi V5 hoặc V6 đã tạo ra phương pháp mới thành công.

## 2. Ba phép đối chiếu mới

Từ evidence/KD_1798316466264687000/GR2_KD_SEND_3seeds_1798316466264687000.zip trong v2, kiểm tra CRC, mã băm, thứ tự ID, nhãn và nhóm tiền đề. F là checkpoint 12 lớp đã học 3.000 bước. F+ là F học thêm 1.000 CE. S là bản 8 lớp cắt từ F rồi học lại 1.000 bước. Có 2.000 câu selector đã dùng nhiều lần, seed 42, 73 và 101. Không dùng reserve hoặc official test.

### Cùng seed, cùng ngân sách

F+ và Suffix gated KD cùng đạt 83,3167% trung bình. Trung bình 70,67 câu F+ đúng mà S sai và 70,67 câu S đúng mà F+ sai. Đó là hai luồng triệt tiêu trong accuracy. Không mặc định một luồng quan trọng hơn nếu ứng dụng không yêu cầu. Số lẻ là trung bình ba lượt.

### Khác seed, có đối chứng tiếp tục học nguyên 12 lớp

Với sáu cặp có thứ tự j khác k, đếm F+ ở j đúng và model ứng viên ở k sai. Trừ mức F+ ở j đúng và F+ ở k sai, lấy hiệu trong từng câu, trung bình qua cặp. Chia cho tổng 2.000 để tính điểm phần trăm. Bootstrap 2.000 lần theo 1.896 nhóm tiền đề, giữ nguyên các lượt train.

| Ứng viên | Số câu đúng chuyển sai trung bình | Chênh so với đổi seed 12→12, điểm % | Khoảng 95% |
|---|---:|---:|---:|
| F+ khác seed | 64,67 | 0 | — |
| Suffix CE | 79,00 | +0,717 | [0,126, 1,303] |
| Suffix KD | 76,33 | +0,583 | [−0,075, 1,254] |
| Suffix gated KD | 74,33 | +0,483 | [−0,134, 1,116] |
| Even CE | 186,00 | +6,067 | [5,122, 7,039] |
| Even KD | 183,83 | +5,958 | [4,988, 6,948] |
| Even gated KD | 192,50 | +6,392 | [5,398, 7,452] |

Không trừ 70,67 ở phần trên cho 64,67 ở đây vì cách ghép seed khác nhau. Khoảng của Suffix gated KD chứa 0 nên bằng chứng hiện tại chưa đủ để khẳng định phần tăng thêm. Even có mức tăng lớn nhưng cũng kém accuracy tổng thể. Chưa xác định tác động nhân quả riêng của việc cắt. Không lấy việc cứu Even làm mục tiêu nếu có thể chọn Suffix ở cùng chi phí.

### Nếu bản thật sự đang dùng là F

Trong 1.630 câu F đúng, tiếp tục học F+ mất 71,33 câu. Suffix gated KD mất 75,67. Chênh ròng 4,33 câu. So theo cùng seed có 43 câu F và F+ cùng đúng nhưng S sai, đồng thời 38,67 câu F đúng, F+ sai nhưng S vẫn đúng. Không trộn với hai mốc trên.

Trong 1.500 câu F và cả ba F+ đều đúng, Suffix CE sai cả ba lượt ở 10 câu, Even CE ở 59. KD thường và gated đều không sửa được câu nào trong số 10 ở cả ba seed, mỗi cách sửa được 3 câu ít nhất một lần. Không dùng các ID này cho train. Không gọi lỗi là vĩnh viễn. Các seed cũ dùng seed + step nên nhiều batch trùng. Cùng checkpoint khởi đầu. Sáu cặp phụ thuộc nhau. Khoảng bootstrap chỉ mô tả biến động mẫu khi cố định các model, chưa hiệu chỉnh nhiều so sánh.

## 3. Các tuyên bố cần loại

- Số câu đổi từ đúng sang sai sau nén đã được nghiên cứu trong [Hooker](https://research.google/pubs/what-do-compressed-deep-neural-networks-forget/) và [As easy as PIE](https://aclanthology.org/2025.findings-naacl.364/). [Going Beyond Classification Accuracy](https://arxiv.org/abs/2012.01604) đã có loss giữ thêm thuộc tính ngoài accuracy.
- [Positive-Congruent Training](https://arxiv.org/abs/2011.09161) tăng trọng số khi model cũ đúng. [Regression Bugs Are In Your Model](https://aclanthology.org/2021.acl-long.515.pdf), bảng 3, đã so khác seed, KD và ensemble. MRPC BERT-base → BERT-base có tỷ lệ negative flip từ 4,17% xuống 1,72% khi KD logits. Không so trực tiếp với điểm MNLI.
- [ELODI](https://arxiv.org/abs/2205.06265) dùng ensemble và chênh logits của nhóm lớp điểm cao. [Margin Preserving Training](https://arxiv.org/abs/2511.08322) xử lý negative flips khi xuất hiện lớp mới. [Locally Adaptive Label Smoothing](https://proceedings.mlr.press/v139/bahri21a.html) xét churn. Không nhận giữ margin, lấy đồng thuận hay phạt bất đồng nói chung là mới.
- [Universally Slimmable Networks](https://arxiv.org/abs/1903.05134) có inplace distillation. [Concurrent Pruning and Self-Distillation](https://arxiv.org/abs/2109.15014) xét tương quan biểu diễn bản đầy đủ và bản tỉa. Hai nhánh song song tự nó chưa phải đóng góp.
- [Two Pitfalls](https://arxiv.org/html/2611.35558v4) có acc100 và cảnh báo xấp xỉ cặp. [CoCurve](https://arxiv.org/html/2607.17568v2) và [CBO](https://arxiv.org/html/2602.00161v3) đã xét tương tác cấu trúc. [Repair Changes Which Layers to Remove](https://arxiv.org/abs/2610.30552v1) tối ưu theo phép sửa.

## 4. Ba hướng đề xuất

### A · Ưu tiên kiểm tra khả năng thay thế dưới giới hạn lỗi mới

Động cơ là bảo vệ các trường hợp đúng của bản đang dùng. Câu hỏi là có thể dùng rủi ro của một lượt cập nhật không nén làm mốc để quyết định khi nào thật sự phải ép model nhỏ giữ hành vi cũ hay không. Ý tưởng chưa xác nhận mới. Cần so với công trình về constrained prediction, risk control, non-inferiority, compatible update và predictive churn trước khi nhận đóng góp.

Khóa F, cách train F+ và Suffix. Tách tập phụ theo premise cho hiệu chuẩn và một tập chưa dùng để xác nhận. Dùng lại checkpoint trung gian để kiểm tra CE và gated KD có đủ tốt chưa. So cả chi phí train thêm F+, tham số và thời gian dự đoán. Mốc triển khai ở đây là F, đúng với phép tính thứ ba.

Gọi R(M) là tỉ lệ trên toàn bộ mẫu mà F đúng và M sai. Tối thiểu hóa CE của S với ràng buộc R(S) ≤ R(F+) + δ. Mức tăng δ cần có lý do vận hành. Nếu chưa có, vẽ đường đánh đổi thay vì tùy chọn một ngưỡng đẹp.

Khi cần train, thay chỉ báo sai bằng sigmoid(−m/τ), m = logit nhãn đúng trừ logit đối thủ lớn nhất. Đặt r(M) là trung bình đại lượng đó nhân chỉ báo F đúng. Loss thử nghiệm L = CE + λ[r(S) − r(F+) − δ]. Điều chỉnh λ không âm theo vi phạm trên tập hiệu chuẩn. Không cho gradient đi vào F hoặc F+. Với mẫu fit tránh dùng độ đúng in-sample của F làm thước đo độ tin cậy ngoài mẫu. Có thể dùng dự đoán ngoài fold hoặc một phần nhãn riêng để ước lượng rủi ro. Giữ tập đánh giá cuối riêng.

Điểm dễ sai. Nếu λ cố định, r(F+) là hằng số và biến mất khỏi gradient. Đối chứng 12 lớp chỉ có tác dụng thật khi thay đổi λ hoặc quyết định chấp nhận checkpoint. Gradient phần thêm theo m là −λ g σ(1−σ)/τ với g là chỉ báo F đúng. Nó mạnh gần biên nhưng có thể quá nhỏ khi student sai rất tự tin. Đo R rời rạc vì surrogate phụ thuộc thang logits. Chỉ gọi là KD logits nếu thực sự có hạng KL.

Bắt buộc so với chọn checkpoint không train thêm, λ cố định tune công bằng, CE, KD, gated KD và focal distillation. Dừng nếu các cách rẻ đã đạt yêu cầu, nếu lợi ích mất khi kiểm soát số lần thử hoặc nếu không có nhu cầu bảo toàn hành vi. Công thức Lagrange tự nó là công cụ quen thuộc.

### B · Chọn phần cần mở để học lại dưới ngân sách thời gian

Nếu nhóm có nhiều tác vụ và ít thời gian cập nhật, mục tiêu có thể là đạt chất lượng cao nhất trong ngân sách phục hồi thực. Suffix học riêng head kém full CE 8,37 điểm. Hãy kiểm tra sau khi sửa head, đoạn nào đáng mở tiếp.

Thử vài cập nhật từng đoạn trên một phần fit. Đo giảm lỗi ở phần fit khác trên mỗi giây tính cả backward. Chọn đoạn có lợi ích tăng biên cao, dừng nếu không hơn mở các khối cuối. Không cộng điểm các đoạn khi chưa kiểm chứng tương tác. So head, last-k, LoRA, full CE, chọn đều cùng thời gian, tính cả chi phí tìm kiếm.

Nguy cơ trùng cao với [What Breaks and What Comes Back](https://arxiv.org/abs/2611.00877), [Reassessing Layer Pruning](https://arxiv.org/abs/2411.15558), [GradMAP](https://arxiv.org/abs/2602.14649), adaptive freezing và selective fine-tuning. Chưa chọn B làm đề tài.

### C · Khi nào phải bỏ dự đoán cặp lớp và đo trực tiếp?

V6 có thể sai vì hai lớp thực sự tương tác phi tuyến hoặc vì ước lượng lại ba đầu đọc từ rất ít mẫu. Cố định cùng cặp và tập chấm B. Lấy mẫu lại tập A theo premise, khớp ridge nhiều lần và đo biến động thứ hạng. So head chung, head riêng, chuẩn hóa điểm và đo trực tiếp cùng ngân sách. Nếu ridge ổn định nhưng đề xuất vẫn sai, bác bỏ giải thích do nhiễu fit head.

Chỉ khi tín hiệu có ích mới thử cấp lượt đo trực tiếp cho những cặp có khả năng làm thay đổi quyết định. So với ba cặp chọn đều, cộng riêng, tương tác và vét cạn 32 cặp. Cần xác nhận trên CE cuối, không chỉ điểm probe. Nguy cơ trùng với tìm kiếm chủ động, CoCurve và Two Pitfalls. Để nhánh phụ vì đo hết 32 có thể rẻ hơn tự xây bộ chọn.

## 5. Quyết định và tái lập

Chọn A để kiểm tra nhu cầu. Chưa ưu tiên train một loss mới. Đóng góp hiện có là phân tích đảo thứ hạng, một cơ chế đổi lớp đã thử và thất bại trong pilot, cùng việc tách ba mốc khi đo lỗi mới. Không tuyên bố novelty.

Chạy python -B audit_errors.py, python -B control.py và python -B deployed.py từ DIRECTION_V7 trong cây v2. Cần REP_V3/audit_logits.py, v2_lock.json và ZIP KD gốc. Mỗi script đối chiếu với JSON đã lưu khi chạy lại. control.json dùng mean là số câu, nfr_pct là phần trăm trên tổng. deployed.json dùng số câu. Không gộp pilot CPU V6 với GPU V2.

