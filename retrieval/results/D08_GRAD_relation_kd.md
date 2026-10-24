# Kiểm tra gradient — relation_kd

- Không optimizer step, không cập nhật trọng số.
- Batch từ SciFact fit: 4 cặp
- Supervised loss: 0.00227588322
- KD loss: 0.0270767622
- λ: 0.5
- ||∇ Lsup||: 0.0679711289
- ||λ ∇ Lkd||: 0.375824494
- Tỷ lệ ||λ∇Lkd|| / ||∇Lsup||: 5.529178348026423
- Cosine giữa hai gradient: -0.6149976976583273

## Theo nhóm tham số

- base_encoder: ||sup||=0.0679711289; ||weighted KD||=0.375824494; ratio=5.529178348026423; cosine=-0.6149976976583273

Đây chỉ là phép đo gradient trên một batch tại một checkpoint; không suy ra chất lượng retrieval hoặc độ mới phương pháp.
