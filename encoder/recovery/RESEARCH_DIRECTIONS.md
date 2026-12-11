# GR2 · Ba hướng có mục tiêu và phép bác bỏ

Ngày 11/12/2026. Bài toán chung là nén cấu trúc encoder trong khi giữ chất lượng của các nhóm dữ liệu dưới ngân sách phục hồi giới hạn. Các lựa chọn trong tài liệu này là đề xuất nghiên cứu dựa trên bằng chứng hiện có. Chưa xác nhận thuật toán mới.

## Bằng chứng đầu vào

GPU CSV trên selector_val 2.000 cặp cho thấy suffix ở mốc 0/100/1.000 đạt 32,85/80,77/83,18%, even đạt 44,90/74,60/77,83%. Mốc 100 và 1.000 là mean ba seed. Bản 12 lớp là 81,50%, chưa được luyện thêm cùng 1.000 bước. Entailment của suffix sau 1.000 còn 83,56% so với 87,71% của base. Cặp >64 token còn 79,35% so với 81,60%. Mean tăng cùng một số nhóm giảm là hiện tượng đã quan sát. Chưa có raw GPU predictions/log để biết chính xác những cặp nào đổi.

Đây là lượt full-fit-pool recovery. Pilot chọn mẫu cũ dùng subset 4.000 cặp và dev khác, damage 76,40% so random 76,90%. Hai lượt trả lời những câu hỏi khác nhau.

## Hướng A · Chọn cấu trúc theo lỗi còn lại sau phục hồi

**Câu hỏi.** Với cùng tám lớp, liệu cấu hình được chọn theo nhóm dự đoán còn mất sau 100 bước có giữ nhóm tốt hơn lựa chọn theo accuracy tổng sau cùng 100 bước?

**Luận cứ.** Minitron đã dùng short recovery để xếp hạng. Repair-selection đã tính bước repair trong chọn lớp. ReCal đã đưa pruning damage vào calibration. GR2 đã thấy đảo thứ hạng từ mốc 0 sang 100. Phần cần kiểm tiếp là tín hiệu theo nhóm có thêm giá trị so với short-recovery accuracy trong encoder.

**Phương pháp ứng viên.** Khóa tám masks trước khi train, mỗi mask giữ tám lớp theo thứ tự gốc. Chạy CE tới 100 và 1.000 bước cùng minibatch theo seed. Trên selector, nhóm là label × length<=64/>64, giữ nhóm có ít nhất 25 cặp base dự đoán đúng. Chọn theo mean worst-retention qua ba seed dưới accuracy floor = base minus 1 điểm phần trăm. Tie theo accuracy, rồi tên mask. Accuracy floor và min-group là thiết kế đề xuất, chưa được tune.

**Đối chứng.** Suffix, even, mask có accuracy cao nhất mốc 0, mask có accuracy cao nhất mốc 100. Cùng panel ứng viên và cùng chi phí search. Có full12 CE continuation cùng minibatch, steps và seed.

**Bác bỏ.** Nếu criterion theo accuracy sau 100 đã ngang hoặc hơn retention trên tập độc lập, phần tín hiệu nhóm chưa có chứng cứ. Nếu mốc 100 dự báo kém kết quả 1.000 thì chưa dùng nó để loại ứng viên. Nếu thắng sau search nhưng thua khi tính tổng thời gian tìm cấu trúc, cần báo trade-off thay vì claim rẻ hơn.

**Code.** Stage Controls, Search, Analyze. Analyzer có --require-complete-search, tính cả lựa chọn per-seed và lựa chọn bằng mean ba seed. Kết quả hiện chỉ trên selector. Tập holdout độc lập/HANS chưa mở.

## Hướng B · Tách lệch ở classifier khỏi tổn hại encoder

**Câu hỏi.** Suffix rơi mạnh ngay sau cắt do đầu phân loại không còn phù hợp với biểu diễn mới đến mức nào?

**Luận cứ.** Sau suffix cut, accuracy contradiction/entailment bằng 0 và neutral bằng 100. Điều này chưa xác định confusion matrix và chưa chứng minh model chỉ đoán neutral. Tốc độ phục hồi bằng CE khiến giả thuyết head mismatch đáng kiểm. ReplaceMe, FLAP và Fast-pruning là prior cho bù lệch tín hiệu, nhưng thử head-only là diagnostic có mục đích khác.

**Phép thử.** Với suffix và even, cùng seed và dữ liệu, so full recovery với classifier-only. Freeze toàn bộ roberta, đặt backbone eval để tắt dropout ở phần đóng băng, giữ classifier train. AdamW chỉ cập nhật classifier. Đo mốc 100/1.000, loss, prediction changes và compute.

**Tiếp theo nếu có tín hiệu.** Nếu head-only gần full ở suffix và group degradation ít hơn, khảo sát affine/low-rank correction tại biên encoder-classifier hoặc staged recovery. Cần đối chứng head-only, low-rank adapter, full fine-tune và ReplaceMe phù hợp encoder trước khi có method claim. V2 chưa triển khai affine correction hay gọi đó là reproduction.

**Bác bỏ.** Nếu head-only vẫn kém nhiều ở mọi nhóm, lỗi không được giải thích đủ bằng mismatch đầu phân loại. Nếu classifier-only rẻ nhưng kém accuracy, đó là quality-cost trade-off. Parameter count deployment vẫn là tám lớp, freezing chỉ giảm chi phí train.

**Code.** Stage Head dùng các CE full runs từ Controls làm comparator.

## Hướng C · Giữ dự đoán đúng bằng teacher-correct anchoring

**Câu hỏi.** Loss recovery có thể sửa lỗi do cắt mà giảm số cặp vốn đúng bị làm sai, đặc biệt ở nhóm ít mẫu?

**Luận cứ.** Beyond Preserved Accuracy phân biệt fidelity và accuracy, Hooker/Group-DRO chỉ ra subgroup harm, robust KD cho thấy worst-class cần mục tiêu và teacher calibration phù hợp. RMC/DMU đã có difficulty-based KD và student-error weighting. Broad “KD bảo vệ nhóm yếu” có overlap cao.

**Phương pháp ứng viên.** Teacher là chính full12 checkpoint fit-only, freeze và cache logits [N,3] trên fit. Loss CE dùng mọi cặp. KL anchor chỉ dùng teacher-correct fit pairs, nhân inverse-frequency weights của label×token-length fit groups. Lambda=0,5 và temperature=2 được khóa. Vì weights tính theo mọi fit pairs rồi gate correctness, đây là weighted average penalty, chưa phải estimator đều trên tập teacher-correct hay bảo đảm minimax.

**Ablation.** CE, group-weighted CE, CE+unweighted KD, CE+teacher-correct gated KD, CE+group-weighted teacher-correct KD. Cùng fixed mask, initializer, minibatches và steps. So suffix/even tách hiệu ứng cấu trúc khỏi loss. Nguồn teacher cùng tokenizer, chưa cần RoBERTa-large.

**Bác bỏ.** Nếu gated KD ngang retain, weights theo nhóm chưa thêm giá trị. Nếu group CE đã ngang retain, chưa nhận diện thêm lợi ích teacher scores. Nếu giữ fidelity nhưng mất true-label accuracy hoặc OOD thì chưa đạt mục tiêu. Group-DRO/margin-robust KD và RMC/DMU đúng setting còn là nearest baselines trước công bố, chưa được reproduction trong v2.

**Code.** Stage Losses có năm objectives trên hai masks, ba seeds. Các CE runs trùng Controls được dùng lại khi contracts khớp. Tổng panel Losses có 30 runs, trong đó sáu CE có thể đã xong.

## Thứ tự ưu tiên

1. Controls để có full12 continuation và paired predictions.
2. Head để biết lỗi nào sửa được với chi phí nhỏ.
3. Search để kiểm hướng A trên tám masks, giữ đủ panel trước xếp hạng.
4. Losses kiểm hướng C nếu có mất dự đoán đúng đáng kể.
5. Chọn một can thiệp có tín hiệu, đọc/triển khai nearest baselines còn thiếu, rồi khóa final evaluation với nhóm premise độc lập và task thứ hai.

Ưu tiên nghiên cứu là A, B là diagnostic tìm cơ chế, C là hướng loss có ablation. Kết quả B/C có thể làm ta chỉnh phương pháp A. Cả ba cùng thuộc nén encoder dưới ngân sách recovery, chưa có cơ sở gộp mọi thành phần thành một framework chiến thắng.

## Phạm vi nặng và nhẹ

RoBERTa-base khoảng125M, student khoảng96M, effective batch32 và max length192 là encoder thật. Một run1.000updates xử lý32.000 lượt cặp, lấy mẫu từ pool40.000. Nó chưa chắc đi qua mọi cặp. Full12 control có3runs, hai masks full có6runs, head thêm6, search thêm18 full-runs mới nếu controls đã có. Losses thêm24 nếu sáu CE đã có. Các stages là nhiều giờ GPU tùy tốc độ thực, không phải tổng thời gian Probe. Nên chạy theo thứ tự trên và đọc actual stage timing để quyết định mở panel.

Quan trọng về độ khó nghiên cứu là tác động mới có thể kiểm và tái lập. Tăng số parameters hoặc ghép thêm loss chưa đủ tạo đóng góp. V2 tạo công cụ cho phép đo và bác bỏ các giả thuyết, mọi GPU score mới vẫn unrun.
