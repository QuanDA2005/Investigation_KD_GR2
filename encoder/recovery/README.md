## Cập nhật sau thực nghiệm CE và KD

Đọc [Cách giải thích GR2](../GR2_CACH_GIAI_THICH.md) khi giải thích cho người học. [Báo cáo 21 lượt](../recovery/evidence/KD_1798316466264687000/GR2_CE_KD_Report.pdf) và [số liệu đã đối chiếu](../recovery/evidence/KD_1798316466264687000/KD_VERIFIED.json) thay thế trạng thái chưa chạy bên dưới. Controls và KD đã chạy trên PC. Full12 CE 83,32%, suffix CE 83,05%, suffix gated KD 83,32% trên selector_val. Chưa chứng minh tương đương hay lợi ích KD chắc chắn. Chưa chạy official test.

## Ghi chép lịch sử

# GR2 · Research release v2

Ngày 11/12/2026. Đây là thư mục bàn giao mới nhất cho survey, ý tưởng có nguồn, toán học và code nén encoder. Bài toán ưu tiên là chọn cấu trúc tám lớp dựa trên chất lượng sau phục hồi, kèm diagnostic classifier-only và loss bảo vệ teacher-correct predictions. Chưa có kết quả GPU mới hoặc novelty đã xác nhận trong release này.

## Đọc theo thứ tự

1. [SURVEY.md](SURVEY.md) có bản đồ phương pháp, paper sát nhất, mối liên hệ lab và references.
2. [RESEARCH_DIRECTIONS.md](RESEARCH_DIRECTIONS.md) có ba câu hỏi, prior overlap, đối chứng và phép bác bỏ.
3. [MATH_AND_PIPELINE.md](MATH_AND_PIPELINE.md) giải thích shapes, CE/KL, retention, chọn cấu trúc và training.
4. [RUN_ON_PC.md](RUN_ON_PC.md) chỉ rõ đặt folder ở đâu và chạy gì.
5. [VERIFICATION.json](VERIFICATION.json) ghi checks thực sự đã chạy và phần unrun.

## Tài liệu trong phiên bản

- papers/ có37PDF gốc và trích văn bản. DOWNLOAD_LEDGER.json ghi URLs/pages/bytes/hashes. READING_LEDGER.json ghi phạm vi đọc và mức xác minh.
- CITATION_EDGES.json và SEARCH_LOG.json lưu đường truy vết backward/forward cùng giới hạn.
- previous_surveys/ giữ các survey/matrices cũ và snapshot code encoder cũ.
- history/ giữ master ZIP gốc28/11 và trạng thái trước khi cập nhật. Raw history vẫn bị giới hạn theo handover cũ.
- evidence/ giữ kết quả GPU30/11 và CSV Probe/Curve nhận11/12. Predictions/log GPU mới vẫn chưa được nhận.
- baseline/ là snapshot các module dùng lại. run_study.py, study_core.py, analyze_study.py và CHAY_V2.ps1 là code mới.
- CODE_PC.zip là bộ code và hướng dẫn để chép sang PC, không mang theo37PDF và các archive lịch sử lớn.

## Trạng thái

Verified bằng CSV là suffix mean83,18% và even77,83% sau1.000bước trên selector_val2.000cặp, ba seeds. Chưa có full12 continuation tương ứng. Chưa có paired negative-flip evidence cho lượt GPU này vì mới nhận CSV.

Verified bằng CPU là objective/accounting contracts, physical masks, head-only gradient, exact tiny-model resume, interrupted-log recovery và AMP retry logic trên CPU scaler. Chưa kiểm CUDA reproducibility hoặc training accuracy của protocol v2.

Unrun là controls/search/head/losses GPU của v2, independent holdout, HANS, nearest full-method reproductions, task/model thứ hai và official test. Các scores paper trong survey là authors report, chưa được tái lập tại đây.

Protocol sử dụng defaults do lượt nghiên cứu này chọn gồm8masks, min-group25, accuracy tolerance1điểm%, budgets100/1.000, seeds42/73/101, lambda0,5 và T2. Những defaults này cần giữ cố định trong một study. Thay chúng thì dùng study ID khác.
