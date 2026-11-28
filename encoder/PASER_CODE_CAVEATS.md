# Paper/source-code consistency check — PASER

29/11/2026. Public repository `https://github.com/BokwaiHo/PASER`, snapshot commit `72b7fe77005dd52781623db79d62a0c897225551`. Đã đọc README, paser.py, model_utils.py và phần data utilities. Không cài/chạy repository tác giả và không suy source snapshot này chính là implementation dùng cho mọi bảng paper.

- Paper Eq4 mô tả mean theo response tokens có conditioning `x,y_<m`. Snapshot `compute_cds`/`compute_ies` chỉ tokenizes `sample['instruction']`, rồi `compute_jsd` sum qua mọi phần tử logits. Chưa thấy response-token mask hay token-count normalization trong các functions đó. Vì vậy không tự coi output code này là đúng Eq4.
- `compute_ies` cộng input token count với `len(output_string)` (characters), khác token-length notation của paper. Không dùng ratio đó như exact token-cost measurement.
- `model_utils.py` import `get_peft_model` rồi định nghĩa function trùng tên gọi chính `get_peft_model(...)`; theo Python name resolution, wrapper đó sẽ tự gọi lặp nếu thực thi. Đây là kết luận static từ snapshot, không phải một published-run failure đã tái lập.

Những điểm này là giới hạn tái lập cần ghi lại hoặc hỏi tác giả khi reproducing. **Không biến code mismatch thành research gap**. Control JSD của ta là component adaptation toán học được khai rõ, chưa phải full PASER. Muốn tuyên bố hơn PASER cần paper-faithful baseline và đối chiếu implementation nghiêm túc hơn.
