# Hồ sơ GR2 V5 · 29/12/2026

- Chuyển sang PC duy nhất GR2_RECOVERY_V5.zip nằm cạnh thư mục này trong v2. Đọc CHAY_VI.md. Đây là phần bổ sung cho project cũ, giữ nguyên .venv_gpu.
- GR2_Recovery_Report_EN.docx và REPORT_EN.md có cùng nội dung. Các số liệu chính thuộc thí nghiệm hai cách cắt đã xong. Chưa có kết quả GPU so tám cấu trúc.
- SURVEY_VI.md đối chiếu 24 nguồn. FRAMEWORK_VI.md giải thích bằng ví dụ, công thức, pipeline, đối chứng và giới hạn.
- TEST.log và test_v5.py kiểm 4 trường hợp. SMOKE.log và local_smoke.py kiểm 2 mask trên CPU bằng trọng số công khai riêng. DATA.log và test_data.py dựng lại dữ liệu bằng code baseline cũ, xác nhận khớp hash fit và selector của V2, không trùng ID hay premise chuẩn hóa giữa 3.000 câu mới và 44.000 câu cũ.
- audit_ce.py và probe_logits.py đọc ZIP KD cũ ở evidence, cho ra hai JSON cùng tên. Chạy trong cây v2 đầy đủ. read_send.py đọc ZIP từ PC khi có. test_report.py kiểm quy trình đọc bằng dữ liệu giả.
- Bản tài liệu không chứa toàn bộ workspace, model, dữ liệu thô hay ZIP các kết quả gốc. Không cần giải nén bản này đè lên PC. Không sửa file của lượt đang chạy.

