# Kiểm tra gradient — score_kd

- Không optimizer step, không cập nhật trọng số.
- Batch từ SciFact fit: 4 cặp
- Supervised loss: 0.0200137515
- KD loss: 0.0959589928
- λ: 0.5
- ||∇ Lsup||: 1.06646757
- ||λ ∇ Lkd||: 1.76445674
- Tỷ lệ ||λ∇Lkd|| / ||∇Lsup||: 1.6544870143816102
- Cosine giữa hai gradient: -0.9819562188555349

## Theo nhóm tham số

- base_encoder: ||sup||=1.06646757; ||weighted KD||=1.76445674; ratio=1.6544870143816102; cosine=-0.9819562188555349

Đây chỉ là phép đo gradient trên một batch tại một checkpoint; không suy ra chất lượng retrieval hoặc độ mới phương pháp.
