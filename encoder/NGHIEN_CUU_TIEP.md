# Từ khảo sát tới phép kiểm đầu tiên trên GPU

30/11/2026. Hướng ưu tiên cho vòng thực nghiệm tiếp theo là **hiệu quả của cách chọn dữ liệu hồi phục sau cắt tầng encoder, xét đồng thời số lỗi được sửa và số lỗi mới phát sinh**. Đây là một câu hỏi nghiên cứu, với đóng góp phương pháp phụ thuộc vào kết quả và đối chiếu prior tiếp theo.

## Các công trình dẫn tới câu hỏi

| Công trình | Họ làm gì và báo cáo gì | Hàm ý cho GR2 |
|---|---|---|
| [PASER v3, ICLR 2026](https://arxiv.org/html/2502.12594v3) | Nhóm dữ liệu instruction, đo thay đổi phân phối giữa model gốc và đã nén bằng JSD, chia ngân sách theo nhóm, lọc dữ liệu xung đột. Bảng 2 báo cao hơn random 4,41 điểm reasoning trung bình trong các cấu hình LLM-Pruner được liệt kê. Phụ lục I thử recovery bằng KD. Đã đọc phần phương pháp, kết quả và các mục phụ lục liên quan ở vòng trước. | Chọn mẫu theo tác động của pruning và dùng KD để hồi phục đều đã có prior. `js` trong code GR2 kiểm riêng thành phần độ lệch phân phối trên NLI. |
| [Du et al., EACL 2023](https://aclanthology.org/2023.eacl-main.129.pdf) | Mục 4–6 dùng biến thiên loss qua các mức pruning để ước lượng độ khó và làm mềm phân phối teacher theo từng mẫu. Ở dòng sparsity 40%, HANS đạt 58,6 với RMC, 56,2 với distillation chuẩn và 59,8 với BERT-base chưa nén. | So sánh với cách dùng độ khó, đặc biệt khi nghiên cứu robustness hoặc thêm KD. |
| [Stacey & Rei, Findings ACL 2024](https://aclanthology.org/2024.findings-acl.132.pdf) | Mục 2 và bảng 3 dùng mẫu student thường đoán sai để tăng tần suất huấn luyện. TinyBERT đạt 65,94 trên SNLI-hard với DMU, so với 60,02 của KD, trung bình 10 seed. | Một phương pháp chọn mẫu có thể hữu ích vì thấy nhiều mẫu khó. So `hard` trong phép thử đầu và DMU ở giai đoạn xác nhận. |
| [As easy as PIE, arXiv:2503.21714](https://arxiv.org/html/2503.21714) | Đọc mục 2, 4.1 và 6. So dự đoán phổ biến nhất qua các lần khởi tạo của model gốc và model đã pruning, gồm BERT trên SNLI. Các mẫu bất đồng thường dài hơn và khó hơn. Điểm tổng có thể che sự thay đổi đó. | Đếm mẫu đổi dự đoán ở cấp từng câu đã có prior trực tiếp trong NLP. |
| [Xie et al., ACL 2021](https://arxiv.org/html/2105.03048) | Đọc mục 2–4 chọn phần. Đo negative flips trong các lần cập nhật model NLP và dùng distillation đối với model cũ để giảm lỗi mới. Một số thay đổi chỉ về seed gây negative flips tới 3,56% theo định nghĩa của bài. | Đối chứng train tiếp model nguyên vẹn giúp phân biệt hiệu ứng của pruning với hiệu ứng fine-tune. Nếu đề xuất cách bảo toàn dự đoán bằng KD, cần so với cách của Xie và Focal Distillation. |
| [Damage Predicts Recovery, arXiv:2609.26241](https://arxiv.org/html/2609.26241) | Đọc abstract và mục 5.3. Đổi dữ liệu hiệu chuẩn ở các LLM tài chính. Họ báo sửa 53,2% lỗi xuất hiện sau nén và 15,6% lỗi vốn có trong phân tích GPTQ/SparseGPT. | Phân tích lỗi phát sinh do nén và lỗi có từ trước đã có ví dụ gần. Đây là hiệu chuẩn cho compression các LLM tài chính. GR2 đang kiểm chọn dữ liệu cho fine-tune encoder sau cắt tầng. |

Hai đầu mối cần giữ trong danh sách kiểm novelty gồm [The Fragility and Dynamics of LLM Pruning-Recovery Steps](https://arxiv.org/html/2610.15574), với các thí nghiệm thay dữ liệu và mục tiêu của pruning/recovery, và [OpenReview gCu8m0xQCI](https://openreview.net/forum?id=gCu8m0xQCI), nơi hiện gặp bước xác minh trình duyệt. Chưa xác minh được nội dung nguồn đầy đủ của đầu mối OpenReview.

Hướng hiện tại nối với hai vòng survey trước đó. Các bài TALAS, EMO, SRA và MTA giúp hiểu nên truyền tín hiệu nào giữa teacher và student. LayerDrop, SliceGPT, Jasper-Flash và CLC cho thấy các kiểu giảm chi phí ở tầng, chiều ẩn, chuỗi token và trọng số. Thử nghiệm truy hồi SciFact trước đây chủ yếu kiểm vector đầu ra. Kết quả âm của flip loss được giữ như một lý do để chuyển phép thử sang encoder. Xem [bản đồ khảo sát](../survey/README_VI.md).

## Số liệu pilot thay đổi giả thuyết thế nào

Trên pilot công khai một seed, RoBERTa thực sự giảm từ 12 xuống 8 tầng và 124.647.939 xuống 96.296.451 tham số. Đã chạy 6 lượt hồi phục, mỗi lượt 40 updates. Trên dev 128 mẫu, `damage + CE` đạt 84,38%, `random + CE` 80,47%, `JSD + CE` 78,13% và `damage + KD` 82,03%. Trong 61 mẫu chuyển từ đúng sang sai sau nén, random sửa 52 còn damage sửa 49. Trong 64 mẫu đúng cả trước và ngay sau nén, random làm sai thêm 13 còn damage làm sai thêm 5. Trên fit, `damage` và `unsigned` chọn trùng 127/128 mẫu. Khoảng bootstrap từng nhóm premise của chênh lệch damage–random qua 0 và chỉ phản ánh một lần huấn luyện.

Checkpoint pilot đã học MNLI trước đó. Các con số trên đủ để đặt câu hỏi và kiểm quy trình. Một giải thích cần kiểm là cách chọn dữ liệu tác động khác nhau lên khả năng sửa lỗi và khả năng giữ những dự đoán đang đúng. Một cách giải thích khác là dao động của seed, tập nhỏ hoặc việc chọn mẫu khó thông thường.

## Chạy trước một mức nén, năm cách chọn

Giữ 8 tầng, seed 42, cùng optimizer, số mẫu và 1.000 lượt cập nhật cho từng cách chọn. Dùng `random`, `hard` theo độ khó của model đã nén, `js` theo độ lệch phân phối, `unsigned` theo độ lớn thay đổi margin và `damage` theo mức giảm margin của nhãn đúng. Cả năm dùng CE và cùng tập ứng viên do teacher lọc theo dự đoán đúng. Như vậy phép thử tập trung vào tiêu chí chọn mẫu, với teacher phục vụ lọc dữ liệu. Lượt launcher mặc định trong `CHAY_GPU.ps1` có mục tiêu rộng hơn và thiếu hai đối chứng `hard` và `unsigned` của câu hỏi này.

Trên máy có NVIDIA/CUDA, chạy PowerShell:

```powershell
Set-Location .\encoder
.\setup_gpu.ps1
.\.venv_gpu\Scripts\python.exe .\fetch_assets.py --clean
.\.venv_gpu\Scripts\python.exe .\launch_gpu.py --study clean_selection_ce_v1 --stage all --seeds 42 --depths 8 --selectors random hard js unsigned damage --objectives ce --steps 1000 --warmup-steps 3000 --batch 4 --accum 8
.\.venv_gpu\Scripts\python.exe .\summarize.py --study .\studies\clean_selection_ce_v1
```

Launcher bắt đầu từ RoBERTa pretrained, huấn luyện full model và teacher trên tập fit của dự án. Nó lấy dữ liệu MNLI từ split train và chia theo premise thành fit, selector-validation và dev. Giữ official test đóng theo giao thức đã định. Model 355M và 125M phục vụ fine-tune khởi tạo, model khoảng 96M phục vụ recovery. Đây là cấu hình nhắm 12 GB. VRAM và thời gian trên RTX chưa được đo.

Đọc `studies/clean_selection_ce_v1/SUMMARY.json`, nhất là accuracy, `initially_damaged`, `repaired`, `originally_correct_survivors`, `new_losses_of_survivors`, thời gian và VRAM. Đối chiếu với model nguyên vẹn và model đã cắt tầng trước khi train hồi phục. Giữ riêng hai mẫu số khi báo tỷ lệ sửa và tỷ lệ phát sinh lỗi mới. Ghi chi phí cache và chấm điểm khi so hiệu quả theo ngân sách.

## Thế nào là đủ để tiếp tục

- Nếu `unsigned` tương đương `damage`, bỏ giả thuyết rằng dấu của margin là thành phần tạo lợi ích. Nếu `hard`, `js` hoặc random cho kết quả tương đương, báo giới hạn của bộ chọn trên cấu hình đã thử.
- Nếu có chênh lệch đáng theo dõi, lặp trên ít nhất ba seed và thêm mức nén hoặc một tập NLI độc lập. Sau đó dùng `--continuation-controls` ở study riêng để train tiếp model nguyên vẹn trên đúng dữ liệu và lịch cập nhật. Đây là cách kiểm liệu kết quả có đặc thù với recovery sau nén.
- Nếu hiệu ứng lặp lại, thử phân bổ ngân sách giữa mẫu cần sửa và mẫu cần giữ. So với trộn ngẫu nhiên, chỉ dùng một nhóm, và một baseline giảm negative flips đã công bố. Thử CE và KD trên cùng mẫu để biết teacher giúp riêng bao nhiêu. Kiểm accuracy, tỷ lệ sửa và lỗi mới ở cùng chi phí, sau đó thêm latency và bộ nhớ đo thật.

Một bài đầy đủ có thể đóng góp bằng một phát hiện thực nghiệm chắc hoặc một phương pháp mới có tác dụng rõ. Một framework nhiều thành phần chỉ có lý do xuất hiện khi từng thành phần xử lý một thất bại đo được và khi bỏ riêng thành phần đó, kết quả thay đổi theo dự đoán.
