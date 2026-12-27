# GR2 KD cho RTX 3060

Chỉ thêm GR2_KD.py cạnh run_study.py. Không sửa code đang chạy, không cài thêm gói. Các lệnh dưới dùng PowerShell ở PC, chỉ sau khi Controls đã xong và trả dấu nhắc. Không chạy song song các stage.

    Set-Location ".\encoder\recovery"
    & ..\.venv_gpu\Scripts\python.exe .\GR2_KD.py all

Lệnh all đã tự kiểm tra Controls. Nếu chỉ muốn kiểm tra, dùng check thay all. Nếu chỉ còn khoảng một giờ, dùng pilot thay all. Pilot chạy đủ bốn lượt seed 42. Sau đó dùng all để tiếp tục. Mỗi lượt có checkpoint lưu mỗi 50 bước. Cùng lệnh tiếp tục từ checkpoint gần nhất sau khi ngắt. Đừng thay đổi run_study.py hoặc các file baseline.

## Tiến trình

1. Kiểm tra 9 lượt CE và chữ ký nguồn, code, fit và selector_val trong runs\recovery_v2. Nếu chưa đủ, hoàn thành Controls trước. Không cần Analyze để chạy KD.
2. Dùng bản 12 lớp trước khi train tiếp làm teacher, tính 3 logit cho mỗi cặp fit. Dòng predict ... / 40000 là suy luận. Teacher chỉ chạy một lần để tạo cache, sau đó được giải phóng. Nếu cache v2 khớp thì dùng lại.
3. Mỗi seed chạy lần lượt suffix KD, even KD, suffix gated KD, even gated KD. Tất cả bắt đầu từ cùng nguồn 12 lớp đã bỏ 4 lớp như CE. Không lấy checkpoint sau 1.000 bước CE để train tiếp. Không dùng teacher 24 lớp. Mỗi lượt train 1.000 bước, đánh giá ở bước 0, 100 và 1.000. Chỉ selector_val, không official test.
4. Cùng batch hiệu dụng 32, max_length 192, AdamW 2e-5. CE + 0,5 × T² × KL(teacher || student), T=2. Nhánh gated chỉ thêm KL khi teacher đúng, vẫn có CE cho mọi câu. Đây là biến thể focal KD chỉ bật/tắt, chưa kiểm soát tổng cường độ KD. KD_GATE.json ghi tỷ lệ bật trên fit. Nếu gần 100%, hai loss gần nhau.
5. ZIP được tạo tự động sau mỗi seed ngay cạnh GR2_KD.py. Gửi GR2_KD_SEND_...zip mới nhất. Có thể gửi bản 1 seed trước. Sau khi ngắt, nếu cần xuất thủ công các lượt hoàn thành, chạy lệnh sau khi process cũ đã dừng.

    & ..\.venv_gpu\Scripts\python.exe .\GR2_KD.py export

## Đọc kết quả

KD_SUMMARY.json trong ZIP ghi số seed đủ cả 4 nhánh, trung bình theo các seed đã ghép và từng lượt hoàn thành. accuracy là tỷ lệ 0–1, delta_vs_ce_pp là chênh lệch điểm phần trăm với CE cùng cách cắt và seed. Số lost và fixed dùng bản 12 lớp trước continuation làm mốc. fewer_lost_vs_ce dương là KD giữ được nhiều câu gốc đúng hơn CE, extra_fixed_vs_ce âm nghĩa là sửa được ít câu gốc sai hơn CE. Đọc cả hai cùng accuracy. BTC là tỷ lệ câu gốc đúng vẫn đúng. Ba seed giữ nguyên để ghép với Controls. Chúng có một phần chuỗi minibatch trùng nhau nên không diễn giải như ba mẫu độc lập.

Dự trù khoảng 40–60 phút cho seed đầu và tổng khoảng 1,75–2,5 giờ cho cả ba seed, dựa trên log 8 lớp cũ. Tùy ổ đĩa, GPU, kích thước batch và chi phí đánh giá. Nên còn trống khoảng 7 GiB cho pilot hoặc 18–20 GiB cho cả ba sau Controls. ZIP không chứa checkpoint, dữ liệu câu gốc hoặc môi trường ảo. ZIP có log, đường dẫn kỹ thuật, nhãn, ID, điểm từng câu và dự đoán. Chỉ chia sẻ trong phạm vi dự án.
