# GR2 — Đã đọc gì, thử gì, kết quả thật đang nói gì?

29/11/2026. Đây là báo cáo một vòng nghiên cứu/thử nghiệm, không tự chốt novelty. GPU study chưa chạy vì máy Work hiện có Intel Iris Xe/16GB và PyTorch CPU; RTX3060 12GB là cấu hình trong handover cũ, chưa xác minh trên máy hiện tại.

## 1. Từ survey đến câu hỏi cụ thể

Đã đọc tiếp PASERv3, RMC2023, DMU2024, UniComp2026 và selected PIEs sections, có public PDFs/version/hash và PASER source snapshot. Broad idea chọn dữ liệu theo pruning damage đã có, nên không nhận là gap mới. Phép thử hẹp: gold-margin damage có giúp lựa chọn recovery data hơn disagreement hoặc độ khó thông thường không? Chi tiết paper→pipeline/shapes/loss/limitations nằm trong PAPER_TO_EXPERIMENT_VI.md.

Hai giả thuyết cạnh tranh: signal riêng của compression damage, hoặc chỉ là supervised hard-example recovery. Dùng cùng subset cho CE/KD để tách hai chuyện. Không thêm loss mới.

## 2. Thực sự đã chạy

Public NLI teacher RoBERTa-large ~355M; full student124,647,939params; physically keep8/12layers even →96,296,451params. Đã encode2048fit với full model, screen512fit với full/pruned/teacher, rồi6recovery runs×40optimizer updates=240updates, seed42. Mỗi run128selectedexamples, batch4, fixed padded length128, toàn encoder nhận gradient. Đây là real-model feasibility, không phải tensor giả hay projection-only.

**Giới hạn quan trọng:** public NLI checkpoints đã học MNLI/SNLI upstream. Split premise-groups chỉ cô lập recovery của ta; số dev128 dưới đây là exploratory/feasibility, không là clean heldout evidence. Chưa đủ schedule/seeds/controls để đánh giá research claim. Không official test.

## 3. Fit screen: có lỗi để nghiên cứu, nhưng giả thuyết sign bị yếu đi

Full accuracy0.953125; pruned0.601562; teacher0.939453. Đúng→sai191; sai→đúng11. Trong128samples chọn, random có60lỗi mới, JSD83, damage78. Damage/unsigned trùng127/128; vì vậy nếu có gain chưa thể quy cho sign. Xem HYPOTHESIS_LEDGER.md.

## 4. Short recovery: số quan sát, chưa kết luận phương pháp

| Selection | Loss | Updates | Accuracy trên exploratory dev128 | Train seconds CPU |
|---|---|---:|---:|---:|
| damage | ce | 40 | 0.843750 | 114.39 |
| damage | kd | 40 | 0.820312 | 111.33 |
| js | ce | 40 | 0.781250 | 112.69 |
| js | kd | 40 | 0.781250 | 114.85 |
| random | ce | 40 | 0.804688 | 107.10 |
| random | kd | 40 | 0.796875 | 106.62 |

Các intervals paired premise-group ở SUMMARY.json chỉ conditional trên một seed/checkpoint; không thay3seed uncertainty, không corrected multiple comparisons. Các bảng slice và latency ở từng eval_dev/metrics.json. CPU peak RAM chưa đo; model bytes không phải RAM.

Trong pilot này damage+CE=84.38%, random+CE=80.47%, JSD+CE=78.12%. Damage+KD=82.03% thấp hơn damage+CE; hiện không có bằng chứng lợi ích KD bổ sung.

Phân tích lỗi còn làm câu chuyện khác đi: trong61mẫu dev bị nén làm sai, random+CE sửa52, damage+CE sửa49. Nhưng damage+CE chỉ làm mất5/64mẫu vốn sống sót đúng qua nén, còn random+CE mất13/64. Điểm tổng cao hơn ở đây đi cùng **ít lỗi phát sinh mới hơn**, không phải sửa nhiều pruning damage hơn. Đây là quan sát trên pilot nhỏ/public checkpoints, chưa xác nhận cơ chế tổng quát.

### Baselines trước recovery

- full_eval_dev: accuracy0.976562; params124647939; batch1 p5075.97ms.
- pruned_init_eval_dev: accuracy0.500000; params96296451; batch1 p50111.43ms.

### Quyết định từ số hiện có

Không nâng criterion này thành một method mới từ short public-checkpoint pilot. Fit screen đã không ủng hộ causal story về sign; short recovery chỉ xác nhận encoder/pipeline chạy được và cho một kết quả có thể bác bỏ. Đối chiếu damage với JSD/random, CE vớiKD trong bảng; mọi lợi thế cần qua hard/DMU/unsigned/all-data, matched continuation và clean multi-seed runs trước khi diễn giải. Không dùng việc chọn mẫu chứa nhiều lỗi làm bằng chứng recovery success.

## 5. Code chạy dài trên GPU

README_VI.md có lệnh đầy đủ. Main clean pipeline bắt đầu từ raw pretrained RoBERTa-large/base, task-train teacher/full student fit-only; gate selector-validation trước pruning; cachefit; matched selection/recovery; lock matrix trước dev. Pilot8runs×1000updates; full84runs gồm6/8layers và3recovery seeds. Optional continuation controls tăng gấp đôi và cần cho compression-specific causal claim. Chưa có GPU memory/time numbers, không hứa fit/time tuyệt đối; AMP/checkpointing/microbatch4accum8 nhắm12GB, có cấu hình batch2accum16.

## 6. Verified / unverified / unrun

- Verified: real public checkpoints/forward, physical pruning,6short encoder runs, gradient/weight changes, source hashes, matched subset quota/CE-KD IDs; xem VERIFICATION.json và tests log.
- Author-reported: kết quả các papers; chưa tái lập full PASER/RMC/DMU. Code adaptations ghi đúng phạm vi.
- Hypothesized: selection criterion còn có ích độc lập sau controls; novelty chưa xác nhận.
- Unrun: clean fit-only teacher/student GPU training, main1000/3000step runs, multi-seed/main ablations/continuation, official test; không điền số cho các phần này.

## 7. Handover

Bắt đầu README_VI.md, PAPER_TO_EXPERIMENT_VI.md, HYPOTHESIS_LEDGER.md, DESIGN.md. Không đọc lại toàn bộ chat để chạy code. Giữ nguyên các negative SciFact/index results cũ và không coi chúng là đề tài đã chọn. Đọc nguồn/labels/splits trước khi dùng số vào báo cáo. Nếu full controls bác bỏ idea thì báo nhánh âm, không tiếp tục cứu bằng loss.
