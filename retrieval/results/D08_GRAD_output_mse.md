# Kiểm tra gradient — output_mse

- Không optimizer step, không cập nhật trọng số.
- Batch từ SciFact fit: 4 cặp
- Supervised loss: 0.00148702913
- KD loss: 0.00261853472
- λ: 0.5
- ||∇ Lsup||: 0.0514373402
- ||λ ∇ Lkd||: 0.0016535165
- Tỷ lệ ||λ∇Lkd|| / ||∇Lsup||: 0.03214622863855748
- Cosine giữa hai gradient: 0.06808951505584714

## Theo nhóm tham số

- base_encoder: ||sup||=0.0502210964; ||weighted KD||=0.00150920137; ratio=0.030051143353596165; cosine=0.07538786703739354
- projection_head: ||sup||=0.0111194172; ||weighted KD||=0.000675594583; ratio=0.060758092792600644; cosine=0.010283765263015127

Đây chỉ là phép đo gradient trên một batch tại một checkpoint; không suy ra chất lượng retrieval hoặc độ mới phương pháp.
