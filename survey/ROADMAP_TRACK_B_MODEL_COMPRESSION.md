# Track B — Từ diagnostic tới compression thực sự

Version1, 29/11/2026. KD là một recovery option, không bắt buộc. Mục tiêu ban đầu là proof-of-problem cho **critical-cue retention dưới token/depth compression**, chưa phải đặt tên thuật toán.

## Gate 0: kiểm khả thi trên đúng model và máy

Chỉ chọn một encoder family và một task nhỏ; cần weights/revision/tokenizer/config hợp lệ trong phạm vi hoặc tải public source rõ provenance. Không tự tìm folder khác. Kiểm backend hỗ trợ thật cho packed INT8/low-bit hoặc physically pruned dense model. Chưa có run encoder mới được xác minh trong bộ này; current cached vectors không đủ cho token/depth study.

Khóa mục tiêu deployment: batch1 latency hay throughput, input lengths, CPU/GPU, threads, warmup. Ghi cả model bytes, peak resident memory, transforms/scales/gates, output-vector/index bytes khi có. Fake quant/dequant-to-FP32 là diagnostic, không claim native speedup. Không gộp index savings thành encoder savings.

## Gate 1: failure map trước method

So original encoder, simple suffix/even layer drop và một strong published pruning/token baseline phù hợp architecture. Actual depth/width/token counts phải thay đổi; zero masks cùng dense shape không đủ. Dùng validated paired inputs giữ/đổi nghĩa, chia theo phủ định/số lượng/role/order/position/length; đo task metric và cue error delta. Baselines cùng recovery objective, data/tokens, init và ngân sách.

Nearest priors: L3Prune/SBERT-pruning cho depth; Jasper-Flash cho pooling+progressive KD; LEAP/PABEE cho exits; SliceGPT/SVD-LLM cho width/rank. Không bắt buộc triển khai mọi paper trên mọi model. Nếu áp dụng khác kiến trúc paper phải ghi là adaptation, không gọi exact reproduction.

Dừng nếu supervised recovery giải thích hết, lỗi do chưa train đủ, hoặc metric tổng và paired slices không có bất thường ổn định. Số liệu index H1 không chứng minh tồn tại failure này.

## Gate 2: recovery hoặc selection intervention có đáng không?

So compressed model không recovery; supervised recovery; output KD; nearest internal/token-aware method; intervention mới nếu Gate1 hỗ trợ. Tách tác động chọn cấu trúc, đổi dữ liệu, supervision và KD. Seeds42/73/101; cùng search budget, report single-seed values và uncertainty. Benchmark fixed-depth student từ đầu là control cho adaptive approach; actual wall-clock là control cho layer-count claims.

Nếu nhánh hardware/calibration được chọn thay vì semantic cue: RTN và strong activation-aware/second-order baseline; thêm CLC/DRQ/TTQ đúng regime. Calibration chỉ fit; shift-dev không cập nhật calibration ngoài protocol đã khóa. Online adaptation dùng inputs có thể hợp lệ theo task, nhưng mọi tuning rule phải khóa trước và tính online overhead.

## Gate 3: tiêu chí đi tiếp

Một method chỉ đáng phát triển khi vượt strong baseline tại matched cost hoặc giữ quality với cost thấp hơn, có stable effect ít nhất ba seeds và không đánh đổi lỗi nghiêm trọng ở slice quan trọng. Nếu chỉ khác FLOPs nhưng latency không giảm, báo engineering limitation. Nếu không có gap sau controls, kết luận chưa đủ thay vì cứu hướng bằng thêm loss.

Code cũ dùng lại cho metrics, output comparison, split isolation, candidate/tie rules và logging. Muốn Track B phải bổ sung actual model operator cùng backend benchmark. Các code prototype layerdrop lịch sử chỉ là inference probe; chưa coi là trained compressed encoder.
