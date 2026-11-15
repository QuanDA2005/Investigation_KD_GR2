# Tiến độ GR2 Work · 15/11/2026

## Trạng thái

- Đã đối chiếu source, kết quả và checkpoints trong các ZIP GR2, tìm đủ sáu PDF local, và kiểm source PGA-KD công khai. Khảo sát theo authors, venues, references, forward search và họ cơ chế. Các matrix ghi nguồn, loại kiểm chứng và chi tiết còn thiếu. Phạm vi công khai đến mốc 15/11/2026, với giới hạn về roster, khả năng tìm kiếm, paywall và citation indexing như ghi trong tài liệu.
- Đã chốt một thí nghiệm về **giữ bằng chứng khi nén embedding index** với đối chứng cùng width và cùng số cặp. Cấu hình chính khi xác nhận dùng frozen pretrained MiniLM 384D. Lượt dense CPU bên dưới dùng **D07_sft20** đã fine-tune 20 updates trong GR2, nên là diagnostic theo checkpoint.
- Đã chạy lại archived ranking, kiểm checkpoint, chạy **13 unit/smoke tests mới**, chạy hai seed trên SciFact thật cho lexical diagnostic và hai seed trên vectors dense tái tạo từ D07_sft20. Các test dựng dữ liệu nhỏ kiểm cả xuất weights, từ chối lock sai và đường chạy test khi lock đúng.
- Đã dùng 640 fit và 165 clean dev trong các run mới. Đã audit IDs và nội dung trùng của split. Official BEIR test (300 query) chưa được chấm. Host có Torch CPU, CUDA unavailable, thiếu thư viện encoder Hugging Face và truy cập model hub từ Python/PowerShell không phân giải DNS. Nhánh cached CPU đã được chạy, nhánh encoder/CUDA trên RTX và bộ test chính với pretrained MiniLM/MPNet còn chưa xác minh.

## Audit checkpoint và fit gate

Replay encoder D07_sft20 trên CPU dùng đúng config, tokenizer và trọng số trong checkpoint đã lưu. Ở 384D, **169/169 thứ tự top 10 khớp hoàn toàn** với artifact lịch sử. Replay nDCG@10 là **0,653534** trên dev cũ 169 queries. Lượt main bên dưới bỏ bốn claim trùng, dùng 165 queries. [Log replay](../logs/archived_checkpoint_pca_screen.json) · [Audit GR2](GR2_AUDIT.md)

| Width D07_sft20 | Cặp fit PCA flip/tie | Cặp fit gold-inside flip/tie | Fit queries có gold-inside flip | Fit queries mask khác near-margin | Fit queries mask khác large-residual |
|---|---:|---:|---:|---:|---:|
| 64 | 2.311/5.760 | 22 | 13 | 4 | 2 |
| 128 | 1.748/5.760 | 13 | 8 | 3 | 3 |

**Cả hai width đều dưới gate ≥25 query có gold-inside flip và ≥15 query phân biệt được với đối chứng gần cutoff.** Ở 64D, 18/22 cặp được bonus trùng control chọn margin nhỏ, 20/22 trùng control chọn residual lớn. Xáo trộn thứ hạng có nhiều, nhưng lượng supervision khác đối chứng rất nhỏ. Số đếm ở cutoff cố định chỉ nói về 9 cặp hạng 8–13. PCA có thể mất thêm gold do một doc từ ngoài cửa sổ lọt vào top 10. [Fit-only screen](../logs/archived_dense_fit_screen/fit_screen.json)

## Lượt dense CPU trên clean dev

Dùng toàn bộ 5.183 abstracts và 165 query dev sạch. Học projection 64D trên fit hai epochs với seeds 42 và 73. Đây là lượt mô tả sau khi gate fit không đạt.

| Arm | nDCG@10 | Recall@10 | Top-10 overlap với 384D |
|---|---:|---:|---:|
| D07_sft20 full 384D | 0,65392 | 0,78485 | 1,00000 |
| PCA 64D | 0,56296 | 0,74242 | 0,66545 |
| Supervised projection 64D | 0,65783 | 0,79697 | 0,60303 |
| Centered MSE KD 64D | 0,65781 | 0,79697 | 0,60515 |
| Bonus mọi flip | 0,65960 | 0,79697 | 0,60606 |
| Bonus gold-inside gần cutoff | 0,65921 | 0,79697 | 0,60606 |
| Bonus gold-inside residual lớn | 0,65926 | 0,79697 | 0,60636 |
| **Bonus gold-inside flip** | **0,65926** | **0,79697** | **0,60636** |

- ΔnDCG gold-inside flip trừ gần cutoff **+0,000044**, CI paired query 95% **[0,000000; +0,000131]**. Recall bằng nhau. **164/165** query có cùng nDCG, trung bình hai seed. Rescore query 1018 đóng góp toàn bộ chênh lệch. So residual, ΔnDCG **0** trên cả hai seed.
- So supervised projection, ΔnDCG **+0,00143**, CI **[−0,00405; +0,00798]**. Đây là bằng chứng chưa phân biệt được lợi ích weighting với training noise trên thiết lập này.
- PCA làm 10/165 query mất ít nhất một gold từng có ở 384D. Projection supervised, gold-inside flip và near-margin đều khôi phục đầy đủ gold bị mất cho **4/10** query ở mỗi seed. Contrast flip–rank bằng 0 trong nhóm PCA mất gold. Tách nhóm query có số hoặc từ phủ định cũng không cho chênh lệch nDCG.
- Payload 64D là **1.326.848 bytes** so với **7.961.088 bytes**, thêm **99.840 bytes** cho transform. Seed 42, CPU, 24 phép đo batch-1 sau warm-up, exact search p50 khoảng **0,62 ms** full và **0,66 ms** arm đề xuất, chưa tính encoder. Lượt này đo size giảm rõ, còn latency exact-search không cải thiện. GPU VRAM và latency chưa được đo.

[Summary](../logs/archived_dense_cpu/w64/summary.json) · [Ca lỗi và slices](../logs/archived_dense_errors_w64.json) · [Diagnostics seed 42](../logs/archived_dense_cpu/w64/seed_42/diagnostics.json)

## Smoke lexical độc lập

TF–IDF → TruncatedSVD 128D trên cùng corpus, nén 32/64D, hai seeds và hai epochs. Đây là kiểm thử đường chạy bằng dữ liệu thật. Ở 64D, fit có 27 query mang gold-inside flip nhưng chỉ 11 query mask khác near-margin, dưới gate 15. Contrast chính ΔnDCG **+0,00021** và CI chạm 0. Kết quả lexical chỉ dùng để kiểm logic và khả năng lặp. [Fit screen](../logs/lexical_fit_screen/fit_screen.json) · [Summary 64D](../logs/lexical_scifact_cpu/w64/summary.json)

## Quyết định nghiên cứu

Pilot ủng hộ việc **đo relevance loss do nén**. Pilot chưa ủng hộ claim rằng ưu tiên các cặp gold bị đảo là cơ chế huấn luyện tốt hơn. Việc đầu tiên trên PC là chạy **fit screen với frozen pretrained MiniLM** theo README. Nếu tiếp tục thiếu support, có thể báo thầy kết quả âm có đối chứng với số đếm và giữ official test cho một thiết kế khả thi hơn. Bản khảo sát không xác lập quyền ưu tiên tuyệt đối cho phương pháp.

