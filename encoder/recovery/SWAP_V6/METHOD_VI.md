# Tìm một cấu trúc 8 lớp bằng cách đổi hai block sau khi thử sửa đầu đọc

GR2 · 29/12/2026 · SWAP_V6 · Đề xuất nghiên cứu và thử nghiệm ban đầu

## Phân biệt đóng góp

V5 là thiết kế thí nghiệm xếp hạng một danh sách cho trước. Chọn bằng accuracy sau 100 bước có tiền lệ trực tiếp. Phát hiện đảo hạng là bằng chứng thực nghiệm trong thiết lập của mình. Việc lập trình và đối chiếu không làm quy tắc đó trở thành thuật toán mới.

V6 là một đề xuất cụ thể để sinh cấu trúc. Thuật toán bắt đầu từ model 8 lớp giữ các khối 1–8. Nó đề xuất khối nào nên lấy lại trong 9–12 và khối nào phải bỏ trong 1–8 để trả chi phí. Hai quyết định được giải cùng nhau. Điểm riêng cần kiểm tra nằm ở tương tác của thay đổi dự đoán sau khi học lại một đầu đọc theo từng cấu trúc tạm. Một bước đổi giữ nguyên số khối. Không có bảo đảm tối ưu toàn bộ 495 cấu trúc.

## Dòng lập luận

1. V2 và V3. Suffix cho toàn neutral ở bước 0, sau đó 74,68% khi chỉ học classifier và 83,05% khi mở toàn model. Even lần lượt 44,90%, 64,33%, 77,92%. Giữ classifier cũ khi chấm một phép cắt có thể trộn lẫn việc mất tín hiệu và việc đầu đọc không còn phù hợp. Mức cải thiện không cho biết lượng thông tin bị mất theo nghĩa lý thuyết.
2. V4. Khôi phục một block đo được lợi ích nhưng tăng kích thước. Dữ liệu cũ gợi ý block 9 có đóng góp lớn trong tập bị loại của Suffix. V6 không ép chọn block 9. Bắt đầu từ Suffix vì đó là đối chứng có chi phí tìm kiếm thấp đã mạnh ở thí nghiệm cũ. Hai swap7, swap9 của V5 đi từ Even nên khác V6.
3. V5. Ridge đơn lẻ cho biết một đầu đọc tuyến tính có thể khai thác gì từ từng cấu trúc. Chưa giải quyết việc ghép lớp nào với lớp nào. Cộng hai sai số trung bình có thể bỏ mất thông tin về sự trùng khớp giữa các mẫu.
4. Giả thuyết V6. Với cùng chi phí, một block được đưa trở lại có giá trị nếu tác động sau khi sửa đầu đọc của nó bù được tác động bỏ một block khác trên đúng các mẫu và đúng chiều điểm lớp. Ta sẽ dùng dự đoán từng mẫu để xếp cặp và kiểm tra lại trực tiếp. Đây là suy luận của dự án. Tác động không nhất thiết cộng được trong Transformer.

## Học cách đặt vấn đề từ các bài có thầy Linh Ngô Văn

| Bài và nguồn nội bộ ở v2 | Trở ngại cụ thể | Quyết định của tác giả | Bài học chuyển sang đây |
|---|---|---|---|
| [EMO](../papers/emo.txt), phần phương pháp | Teacher và student tách token khác nhau. So token theo đúng chỉ số bị lệch. | Ghép token bằng khoảng cách chỉnh sửa, chọn token quan trọng, dùng CKA cho quan hệ và optimal transport có trọng số cho hidden states. | Xác định chính xác đại lượng đang bị so sai. Ở đây đầu đọc học cho lớp 12 lại đang chấm đầu ra lớp 8. |
| [TALAS](../papers/talas.txt), teacher anchoring và self-distillation | Ép mọi tầng student bắt chước cùng đích cuối có thể không phù hợp năng lực từng tầng. | Teacher hướng dẫn phần trên. Quan hệ nội bộ dẫn tín hiệu xuống dưới, kết hợp ASAM. | Tách chức năng của từng bộ phận. Ở đây đầu đọc tạm chỉ phục vụ quyết định cấu trúc, còn classifier triển khai học lại cùng encoder. |
| [MIPIC](../REP_V3/reading/mipic.txt), SIA và PIC | Khi cắt chiều và thay độ sâu, biểu diễn cần được tổ chức theo cả hai trục. | SIA duy trì quan hệ giữa các chiều biểu diễn, PIC truyền tín hiệu ngữ nghĩa theo độ sâu. | Mỗi thành phần cần có mục đích và phép thử loại bỏ riêng. V6 kiểm tra hai thành phần bằng thiết kế 2×2. |

Đây là ba bài về embedding. Ta học cách lập luận từ chúng. Chưa áp dụng loss của chúng hay tuyên bố mở rộng thuật toán của tác giả.

## Những tiền lệ có thể làm yếu tuyên bố mới

| Nguồn | Phần đã có | Phân biệt với đề xuất |
|---|---|---|
| [Two Pitfalls, v4](https://arxiv.org/html/2611.35558v4), §3–4 | Xếp cấu trúc theo accuracy sau 100 bước. Phân tích rủi ro khai thác sai số của hàm xấp xỉ cặp. | Dùng việc sửa đầu đọc làm phép đo cho hai can thiệp đơn, trước khi ghép thành một ứng viên. Đo trực tiếp ba lựa chọn để phòng xấp xỉ sai. |
| [Kwon, v2](https://arxiv.org/abs/2204.09656v2), §4.2–4.3 | Sắp xếp lại mask xét tương tác trong lớp và chỉnh mask để khớp activation. | Hoán đổi là tiền lệ. Đơn vị ở đây là cả block ở những vị trí khác nhau. |
| [CBO, v3](https://arxiv.org/html/2602.00161v3), §3 | Chọn tập block bằng tối ưu nhị phân có tương tác bậc hai. | V6 chỉ thực hiện một lần đổi quanh một cấu hình. Tín hiệu từ dự đoán ngoài tập học của các đầu đọc vừa khớp. |
| [CoCurve, v2](https://arxiv.org/html/2607.17568v2), §2, Eq. 3 | Dùng tích vô hướng thay đổi đầu ra khi loại đơn vị riêng để mô hình hóa hiệu ứng tăng cường hoặc bù nhau, đo trên head attention và nhóm FFN. | Đây là tiền lệ toán học rất gần. V6 dùng một phép cộng, một phép bỏ, chấm bằng head được học lại theo từng can thiệp, có nhãn. Không nhận tích vô hướng hay ý tưởng bù trừ là mới. |
| [CAHP, v1](https://arxiv.org/html/2606.19150v1), §III | Chọn tập attention head bổ sung nhau bằng phân cụm đồ thị và thông tin thống kê theo lớp. | V6 ghép thay đổi điểm dự đoán ở cấp mẫu sau thay đổi độ sâu. |
| [XMerge, v2](https://arxiv.org/html/2609.02083v2), §3,6–7 | Chọn block bằng độ lớn và góc rồi khớp lại block gần chỗ cắt. | Ridge tạm không sửa block tại biên hay đi vào triển khai. |
| [Repair Changes Which Layers to Remove](https://arxiv.org/abs/2610.30552v1), Fig. 1 | Đã xét cấu trúc dưới một phép sửa và chỉ ra cấu trúc tốt nhất có thể thay đổi. | Phải đo xem thứ tự sau phép sửa rẻ có giúp cho CE toàn mạng. Đây là nơi V6 có thể thất bại. |
| [Phang, Liu và Bowman](https://aclanthology.org/2021.blackboxnlp-1.42/), Fig. 3 | Đã so các cách sử dụng đầu phân loại sau truncation. | Thay đầu đọc cũng đã có tiền lệ. |

Đã tra lại tiêu đề trong hai bảng cũ (1.517 và 362 dòng), xem các đoạn phương pháp liên quan của các nguồn trên. Bốn bản HTML CBO, CoCurve, CAHP, XMerge được đối chiếu bổ sung trong vòng này. Chưa rà soát đầy đủ các biến thể tìm kiếm kiến trúc bằng linear probe, kernel ridge, optimal brain surgeon, bi-level pruning và surrogate có refit. Không đủ căn cứ nhận đây là thuật toán đầu tiên. Phần cốt lõi có nguy cơ gần một biến thể của phương pháp xấp xỉ tương tác đã có. Tên thư mục chỉ dùng quản lý phiên bản.

## Một ví dụ minh họa

Nếu bỏ lớp 3 làm model giảm điểm của đáp án đúng trên câu A, ta muốn lấy lại một lớp giúp chính câu A. Một lớp giúp câu B có thể có cùng lợi ích trung bình. Điểm riêng của từng phép thay đổi không cho biết chúng có bù nhau. Ví dụ chỉ xét một tọa độ điểm trên hai câu. Khi bỏ lớp 3, điểm thay đổi (−0,3, 0). Đưa lớp 9 vào làm thay đổi (+0,3, 0). Đưa lớp 10 vào làm thay đổi (0, +0,3). Nếu các thay đổi cộng được, lớp 9 bù được biến động mà lớp 10 không bù. Phép tính thật dùng ba tọa độ trên tất cả câu, có xét sai số với nhãn. Đây là ví dụ giả định.

## Thuật toán

Tách hai tập A và B từ fit theo tiền đề chuẩn hóa, mỗi tập 1.024 mẫu trên PC. Dùng A học đầu đọc, B tính điểm. Cả hai đã thuộc tập warmup của encoder nên chỉ có độc lập đối với việc học đầu đọc. Không dùng selector để chọn cặp.

1. Gọi S là khối 1–8. Tạo S+i với i từ 9 đến 12 và S−j với j từ 1 đến 8. Có 13 cấu trúc tính cả S. Cấu trúc 7 hoặc 9 lớp chỉ phục vụ đo can thiệp.
2. Mỗi cấu trúc K dùng trọng số từ checkpoint 12 lớp cùng lúc. Khóa encoder. Dùng token đầu của lớp cuối lấy X_K thuộc R[1024,768] trên A. Mục tiêu Y thuộc R[1024,3] dạng one-hot. Sau khi trừ trung bình cột, giải (XᵀX + λI)W = XᵀY với λ bằng 0,1 lần trung bình đường chéo XᵀX, chặn dưới 10⁻⁹. Trả lại trung bình nhãn khi dự đoán. Không lan truyền gradient qua encoder. Đầu đọc riêng W_K cho mỗi cấu trúc giúp tránh dùng một classifier duy nhất ở các độ sâu khác nhau.
3. Với cấu trúc K, Z_K là ma trận điểm ba nhãn trên B. Định nghĩa L(Z) = ||Z − Y_B||²_F / |B|. Ridge cho điểm thực, không nhất thiết là xác suất. Gọi U_i = Z_(S+i) − Z_S và V_j = Z_(S−j) − Z_S.
4. Đối chứng độc lập chấm I(i,j) = L(Z_S + U_i) + L(Z_S + V_j) − L(Z_S). Quy tắc đề xuất chấm P(i,j) = L(Z_S + U_i + V_j). Khai triển được P = I + 2⟨U_i,V_j⟩_F / |B|. Hạng tương tác âm làm giảm sai số dự báo so với I. Đây là đẳng thức trong mô hình dự báo. Z của mô hình đổi cặp thật có thể khác tổng dự báo vì các lớp phụ thuộc lẫn nhau và W được khớp lại.
5. Xếp 32 cặp theo P tăng dần. Khóa ba cặp đầu, ghép các block thật và khớp lại ridge cho từng cấu trúc này. So loss thật của ba cặp trên B và S. Giữ S nếu không có cải thiện. Đây là quyết định thực sự tạo ra chỉ số lớp được giữ. Khi đo kiểm toán, đánh giá thêm các cặp còn lại sau khi đã khóa để tính mức bỏ lỡ.
6. Nếu có ứng viên khác S, quay lại đúng trọng số của các lớp đã chọn từ checkpoint warmup, bỏ ridge, dùng classifier gốc. Chạy CE toàn mạng 1.000 bước, AdamW lr 2e−5, batch hiệu dụng 32, lịch mẫu 6042 và 8042. Gradient CE đi qua head gốc và các lớp còn lại. Không train teacher và không có loss KD trong lần này. Khi suy luận chỉ cần model tám lớp.

## Phép thử bác bỏ

| | Cộng điểm từng can thiệp | Xét thay đổi từng câu |
|---|---|---|
| Softmax của head cũ | old_independent | old_matched |
| Đầu đọc ridge học lại | repaired_independent | repaired_matched, phương pháp đề xuất |

So sánh chính là hai ô hàng dưới. So cột phải giữa hai hàng chỉ gợi ý vai trò của việc thay đầu đọc vì softmax và ridge có thang đo khác nhau. Cần bổ sung head tuyến tính có softmax hoặc calibrate chung trước khi gán nguyên nhân hoàn toàn cho refit. Phải so với Suffix cố định.

- Chuyện chọn ứng viên. Cùng giới hạn kiểm tra ba cặp, danh sách đề xuất có chứa cặp có loss ridge thấp hơn danh sách cộng riêng không? So thêm với kỳ vọng khi chọn ngẫu nhiên 3 trong 32, tính trên cả 4.960 bộ ba. Kiểm toán cả 32 cặp dùng cùng B nên chỉ mô tả độ khớp của xấp xỉ. Dùng common_endpoint để các nhánh cùng thước đo.
- Chuyện phục hồi. Cấu trúc được chọn sau 1.000 CE có tốt hơn cả repaired_independent và Suffix theo từng seed? Nếu hai nhánh chọn cùng mask thì không có lợi ích chọn cấu trúc trong trường hợp đó. Nếu xấp xỉ tốt nhưng CE kém, không có bằng chứng đã dự báo đúng khả năng phục hồi sau CE. Khi đó không nên gọi kết quả là cải thiện recovery.
- Chuyện chi phí. Quy tắc đơn cần 13 phép dò và 3 kiểm tra trực tiếp. Đối chứng cộng riêng có cùng ngân sách. Khi xét tất cả 32 cặp thật, baseline vét cạn chỉ cần 33 cấu trúc kể cả Suffix. Bản kiểm toán của ta thực chạy 45. Lợi ích lý thuyết phụ thuộc cách cache các lớp chung, chi phí giải ridge và thời gian thực. Không quy đổi số cấu trúc thành số lần tăng tốc.
- Chuyện khái quát. Kết quả trên selector cũ được dùng nhiều lần chỉ mang tính khám phá. Hai seed dùng chung warmup. Muốn xác nhận cần thêm điểm khởi đầu, nhiệm vụ khác và tập đánh giá chưa dùng, khóa trước khi đọc. Không dùng official test.

