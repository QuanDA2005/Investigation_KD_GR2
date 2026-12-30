# V9 · Cập nhật nguồn sau khi nhận đủ bảy PDF

Đọc [ghi chú chi tiết và điều kiện đi tiếp](../../Paper/Ghi_chu_V9/DOI_CHIEU_6_PAPER_VI.md) và [thư viện gốc](../../Paper/README.md). Giữ [danh sách cũ](THIEU_PDF.md) để tra lịch sử.

Các mục 1–7 trong danh sách cũ đã có toàn văn tại Paper. Đã đọc phương pháp, đối chứng, kết quả chính và hạn chế liên quan đến GR2. JD-LLM là bản nộp ẩn danh. LAGR ghi ICIC 2026 và năm ấn bản 2027. Mục 7 là bản tác giả của bài KED trên IEEE TAI. Xem [đối chiếu với arXiv v1 và phân tích tương tác](../../Paper/Ghi_chu_V9/KED_VA_V9_VI.md). KED đã có ghép mẫu và chuyển thông tin theo nhóm. Nếu tách hai câu thành hai nhánh hoàn toàn độc lập rồi cộng logits thì phép đo tương tác V9 luôn bằng 0.

Ưu tiên đo phản ứng với việc đổi cách ghép hai câu sau cắt lớp. Khi có đầu ra probe, tách điểm tương tác thành trung bình trên cặp gốc và trên cặp chéo. Hai cặp gốc cũng đi vào phép tính lỗi nên cần xác nhận trên những cặp có nghĩa và có nhãn độc lập. Xem mục 4 của ghi chú chi tiết trước khi cân nhắc huấn luyện.

Đây là cập nhật tài liệu. Chưa chạy thêm mô hình, chưa kiểm chứng loss V9, chưa xác nhận novelty. Các ZIP cũ không chứa bản cập nhật này.
