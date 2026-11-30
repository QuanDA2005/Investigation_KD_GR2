# Kết quả thực nghiệm thực sự có trên đĩa

Bảng chỉ đọc run/result/eval artifacts. Ô trống là chưa chạy/chưa hoàn tất. Không suy novelty từ smoke hoặc một seed. Train seconds là cumulative retained checkpoint lineage nếu có; failed/replayed work trong abandoned_attempt files phải cộng riêng khi báo tổng cost.

| Run | Steps | Params | Train seconds | Dev accuracy | Batch1 p50 ms |
|---|---:|---:|---:|---:|---:|
| even_d8_s42_damage_ce | 1000 | 96296451 | 382.2555422000587 | 0.764 | 4.715699935331941 |
| even_d8_s42_hard_ce | 1000 | 96296451 | 383.3514551001135 | 0.499 | 4.949399968609214 |
| even_d8_s42_js_ce | 1000 | 96296451 | 383.5378927998245 | 0.6455 | 4.763799952343106 |
| even_d8_s42_random_ce | 1000 | 96296451 | 382.6417217999697 | 0.769 | 4.977599950507283 |
| even_d8_s42_unsigned_ce | 1000 | 96296451 | 383.35357649996877 | 0.75 | 4.800199996680021 |
| warmup_full | 3000 | 124647939 | 1595.3869781999383 | unrun | unrun |
| warmup_teacher | 3000 | 355362819 | 4560.103921900038 | unrun | unrun |

Paired comparisons và uncertainty xem SUMMARY.json. Không có official test. Data/checkpoint provenance phải đọc trong run.json và data MANIFEST trước khi dùng số.
