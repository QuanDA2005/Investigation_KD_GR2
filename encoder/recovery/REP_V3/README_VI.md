# REP_V3 · Ba thí nghiệm giữ biểu diễn sau khi cắt RoBERTa

## Chạy trên PC

Giải nén GR2_REP_V3.zip vào thư mục recovery trên PC đã chạy Controls và KD. Để REP_V3 nằm ngang hàng với runs, baseline và run_study.py. Không lồng thêm thư mục. Không sửa tệp v2. Dùng lại .venv_gpu của GR2_Encoder_Recovery, không cài thư viện. Dùng PowerShell 5.1.

```powershell
Set-Location ".\encoder\recovery"
& ..\.venv_gpu\Scripts\python.exe .\REP_V3\run_rep.py check
```

Kỳ vọng fit 40000, selector 2000, available 21, missing trống. Check đọc manifest, kiểm chữ ký dữ liệu và file code, đếm sự có mặt của resume.pt. Bước chạy thực tế mới nạp trọng số, kiểm step, đối chiếu contract và dự đoán. Nếu lệnh báo lỗi hãy lưu đoạn lỗi. Không chạy lại Controls hay KD để chữa lỗi đường dẫn.

Chạy thử seed 42 cho cả ba phép đo, sau đó hoàn tất các seed còn lại. Chạy từng lệnh một.

```powershell
& ..\.venv_gpu\Scripts\python.exe .\REP_V3\run_rep.py pilot
& ..\.venv_gpu\Scripts\python.exe .\REP_V3\run_rep.py all
```

Có thể bỏ qua pilot và chạy thẳng all. Pilot gồm phân tích hai mask, tối đa 7 checkpoint cũ và 2 lượt head-only. All gồm tối đa 21 checkpoint cũ và 6 lượt head-only, tái dùng các kết quả đã hoàn tất. Dự đoán của F và hai bản vừa cắt được chạy lại để kiểm tra. Không chạy song song hai lệnh. Thời gian RTX 3060 chưa đo. Dành thêm vài GB trống cho sáu bản head có lưu cả encoder. Không phát sinh bản sao optimizer của 21 model cũ.

Nếu thiếu resume.pt, chương trình in rõ tên, phân tích các bản còn lại và vẫn có thể chạy head-only cùng hai bản vừa cắt nếu dữ liệu và dự đoán gốc còn đủ. Nếu thiếu nguồn, contract hoặc dự đoán cần thiết, chương trình dừng. Không suy diễn kết quả của bản thiếu. Chỉ dùng checkpoint tin cậy do chính bạn tạo. Code v2 nạp trạng thái resume của các lượt head do nó ghi.

**Gửi lại tệp REP_V3\REP_SEND_*.zip mới nhất** sau all, hoặc sau pilot nếu muốn xem sớm. Đó là số liệu, code, log, dự đoán có ID, hash nhóm tiền đề và nhãn. ZIP không chứa văn bản gốc, checkpoint hay hidden states. Nếu bị gián đoạn, chạy lại cùng lệnh. Để xuất phần đã xong hoặc chạy riêng từng nhánh, dùng một trong các lệnh sau.

```powershell
& ..\.venv_gpu\Scripts\python.exe .\REP_V3\run_rep.py reps
& ..\.venv_gpu\Scripts\python.exe .\REP_V3\run_rep.py head
& ..\.venv_gpu\Scripts\python.exe .\REP_V3\run_rep.py export
```

reps chạy TN2 và TN3 cùng lúc để tránh encode hai lần. head chạy TN1. Có thể thêm --seed 42, --seed 73 hoặc --seed 101 vào reps hay head. Output cộng dồn ở REP_V3/out. Hãy kiểm số dòng và inventory, vì export cũng xuất được phần chưa đủ. Lượt head chỉ tính hoàn tất khi có verified_head.json.

## Mốc so sánh

MNLI nhận một tiền đề và một giả thuyết, dự đoán mâu thuẫn, suy ra hoặc trung lập. F là bản RoBERTa-base 12 block học CE 3.000 bước trên fit, nằm ở ../studies/clean_selection_ce_v1/warmup_full/model tính từ v2. F vừa là mốc trước cắt vừa là teacher đóng băng của KD v2. F+ là bản 12 block tiếp tục CE 1.000 bước cùng seed. Đây là đối chứng cho biến động do train thêm.

Dùng lại runs/recovery_v2/<tên lượt>/resume.pt ở bước 1.000. Bước 100 chỉ cần predictions.jsonl cho phân tích margin. Không giả định có trạng thái ẩn ở bước 100. ZIP 3 seed gửi từ PC chỉ có kết quả, không có các trọng số đó. v2_lock.json ghim 21 contract và hash 64 bộ dự đoán vào đúng bản 1798316466264687000. Sai khác giữa bản PC và bản xuất sẽ khiến kiểm tra dừng nếu liên quan đến tệp được dùng.

Các số sau tính trên selector_val nội bộ đã được xem nhiều lần. F đúng 1.630/2.000 = 81,50%. Suffix vừa cắt đoán toàn neutral, đạt 32,85%. Even vừa cắt đạt 44,90%. Mỗi số cuối là trung bình 3 seed 42, 73, 101. Dấu gạch là cấu hình không chạy.

| Kiến trúc | CE | CE + KD | CE + gated KD |
|---|---:|---:|---:|
| F+ 12 lớp | 83,32% | — | — |
| Suffix 8 lớp | 83,05% | 83,17% | 83,32% |
| Even 8 lớp | 77,92% | 78,28% | 77,90% |

Khi tiếp tục train F, bản thân nó cũng đổi câu trả lời. Ở seed 73, F+ và suffix gated mỗi bên có 71 câu đúng mà bên kia sai, còn 23 câu cả hai sai khác đáp án. Cùng accuracy không đảm bảo cùng hành vi. Mức tăng trung bình của gated so với CE ở suffix khoảng 0,27 điểm phần trăm, chưa đủ khẳng định KD tốt hơn. Ba seed dùng nhiều minibatch chung do sampler v2 phụ thuộc seed + step. Không coi 6.000 dự đoán là 6.000 quan sát độc lập.

## Phân tích đã chạy từ log thật

Câu hỏi phụ là liệu ngay sau cắt có biết câu nào về sau vẫn sai. Chỉ xét 1.630 câu F đúng. Mục tiêu dương là student cuối sai trên câu ấy, kể cả trường hợp câu ấy từng đúng lại ở bước 100. Score rủi ro = max(logit nhãn khác) − logit nhãn đúng. AUROC 0,5 là xếp hạng ngẫu nhiên, 1 là mọi câu mất đều xếp trước mọi câu giữ. Nhãn thật cần thiết để tính điểm này. Đây là phân tích hồi cứu có nhãn.

| Mô hình cuối | Số mất TB so F | Số sửa TB | AUC điểm F | AUC ngay sau cắt | AUC bước 100 |
|---|---:|---:|---:|---:|---:|
| F+ CE | 71,3 | 107,7 | 0,885 | — | 0,903 |
| Suffix CE | 78,0 | 109,0 | 0,861 | 0,586 | 0,913 |
| Suffix KD | 76,7 | 110,0 | 0,890 | 0,629 | 0,927 |
| Suffix gated | 75,7 | 112,0 | 0,880 | 0,608 | 0,922 |
| Even CE | 169,7 | 98,0 | 0,815 | 0,542 | 0,915 |
| Even KD | 161,0 | 96,7 | 0,817 | 0,554 | 0,916 |
| Even gated | 168,3 | 96,3 | 0,822 | 0,540 | 0,920 |

Mỗi ô AUC là trung bình AUC từng seed. Điểm F giống nhau, nhưng nhãn đích “sẽ sai” phụ thuộc bản cuối. Điểm sau 100 bước có lợi thế đã quan sát quá trình học. AUC cao ở bước 100 không chứng minh khả năng tổng quát hay ưu thế của KD. Muốn biết phép đo hình học có ích ngay ở bước 0, phải so với F, không chỉ với model vừa cắt vốn suy sụp.

Tệp logit_audit.csv có đủ 21 dòng. Có thể tái chạy bằng Python chuẩn với lệnh python .\REP_V3\audit_logits.py .\GR2_KD_SEND_3seeds_1798316466264687000.zip nếu ZIP ở thư mục v2. Tập chính thức chưa dùng.

## TN1 · Khả năng đọc thông tin bằng đầu phân loại

1. Nạp F. Suffix giữ block 1–8. Even giữ 1, 3, 4, 6, 7, 9, 10, 12, đánh số từ 1. Các block có cùng chiều ẩn 768 nên nối trực tiếp bằng danh sách block mới.
2. Giữ nguyên trọng số head của F làm khởi tạo. Đóng băng embeddings và toàn bộ 8 block, encoder ở eval để tắt dropout. Cho head ở train. Với batch B, encoder cho H kích thước B × L × 768. Lấy H[:,0,:], qua dropout, dense 768 → 768, tanh, dropout, linear 768 → 3. Đây là head phi tuyến, không phải linear probe.
3. Cập nhật head bằng CE = −log softmax(z)[y]. Gradient theo logits là p − one_hot(y) trước khi lấy trung bình batch. Gradient chỉ cập nhật classifier. Dùng đúng train_run của v2, AdamW 2e−5, weight decay 0,01, clip 1, batch 4 × tích lũy 8, độ dài 192, AMP CUDA. Cùng 40.000 mẫu fit và lịch lấy mẫu theo seed. Kiểm tra trọng số encoder cuối trùng từng tensor với lúc đầu và head thực sự đổi.
4. So tại 0, 100, 1.000 bước với CE cập nhật toàn bộ cùng mask. heads.csv có 36 dòng khi đủ. Nếu head-only khôi phục gần bằng full CE, thông tin còn khai thác được bằng head đó. Nếu kém, cần kiểm tra thêm LR, head khởi tạo mới và đầu dò tuyến tính trước khi nói thông tin bị mất.

KD của v2 là một nhánh train độc lập xuất phát cùng bản vừa cắt. L = CE + 0,5 × g × T² × KL(softmax(zF/T) || softmax(zS/T)), T = 2. KD thường có g = 1. Gated dùng g = 1 khi F đúng, nếu sai vẫn học CE. F đúng 93,2275% fit. TN1 chỉ học CE, TN2–3 dùng lại cả các bản KD đã có.

## TN2 · Hình học qua từng tầng

Ở chế độ eval FP32, lấy vector đầu chuỗi trước classifier sau mỗi block. X là ma trận 2.000 × 768 của F, Y của model cần so. Mỗi hàng ứng với cùng một cặp MNLI. Không lấy embedding tầng 0 vì token đầu vào giống nhau. Đối chiếu mọi argmax và yêu cầu max chênh logits < 0,005 so với bản cũ.

Trừ trung bình cột để được Xc và Yc. Đặt K = Xc Xcᵀ, G = Yc Ycᵀ. Linear CKA = tổng tích từng phần tử K và G chia cho tích hai chuẩn Frobenius. layers.csv ghi thêm CKA sau hoán vị cùng lúc hàng và cột G, cosine thô và cosine sau centering. Hoán vị cố định chỉ là kiểm tra nền, không phải p-value.

* source ghép mỗi block còn lại với block gốc cùng chỉ số. Suffix vừa cắt phải cho Y8 = X8. Nếu so với X8 mà kết luận giữ được đầu ra cuối là nhầm.
* output ghép từng block student với X12. Đây mới là phép so với biểu diễn từng được đưa cho head gốc. Đối chiếu cả F+ để biết mức thay đổi do tiếp tục train.
* Có 23 model cần phân tích nếu đủ checkpoint, gồm hai bản vừa cắt và 21 bản cuối. Tổng 392 dòng layer gồm cả cặp trùng ở model còn block 12. Head-only không cần tính lại vì encoder được kiểm tra giữ nguyên.

## TN3 · Tổn thất theo từng cặp câu

Với từng câu i, tính dᵢ = 1 − cos(Kᵢ, Gᵢ) ở lớp cuối. Đó là 1 − PNKA. Mức lớn nghĩa là quan hệ của câu này với các câu khác thay đổi nhiều. So thêm bản bỏ đường chéo (profile) và 1 − cosine thô trên chính hai vector (cls). Sai số FP32 có thể làm khoảng cách sát 0 hơi âm.

* errors.csv chia theo F và model đang xét thành kept, lost, fixed, both_wrong. Báo cáo số mẫu, khoảng cách trung bình và AUC phân biệt lost với kept. Đây là liên hệ đồng thời với đầu ra cuối.
* matched_delta so lost trừ kept trong từng nhãn × 5 nhóm margin F ở các câu F đúng. Lấy trung bình theo số lost ở nhóm có cả hai loại. matched_lost là số được giữ. Ô trống nghĩa là không đủ điều kiện tính. Chưa kiểm soát tất cả yếu tố gây nhiễu.
* early.csv dùng biểu diễn ngay lúc cắt đối chiếu với lỗi cuối trên từng lượt, kèm ba đối chứng margin. Đây là phép phân biệt sớm. So AUC đơn biến hoặc ghép nhóm chưa chứng minh giá trị tăng thêm độc lập.
* vs_continued.csv dùng F+ cùng seed làm đối chứng hành vi, tách biệt với so với F. Chính F+ so với mình phải có lost = fixed = 0.

## Trạng thái và hướng tiếp theo

Đã chạy 4 kiểm thử CPU trên dữ liệu giả lập, gồm mô hình RoBERTa nhỏ, khôi phục trạng thái head và gated KD, đo hình học, nhóm lỗi, xuất file và kiểm tra trường hợp bất hợp lệ. Đã chạy audit_logits.py trên ZIP thực. Chưa chạy ba thí nghiệm GPU trên checkpoint thật ở phiên này. Không dùng official test. Muốn báo cáo chắc chắn cần đánh giá tập độc lập vì selector_val đã dùng để thăm dò. Đọc SURVEY_VI.md để xem nguồn xây dựng giả thuyết, đối chứng và điều kiện dừng.
