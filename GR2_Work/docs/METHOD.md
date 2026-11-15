# Câu hỏi nghiên cứu GR2

## Bài toán

Một claim như “Protein X giảm huyết áp ở nhóm Y” đi vào encoder và thành một vector. Mỗi abstract trong SciFact cũng có một vector. Hệ thống tìm 10 abstract giống claim nhất để đưa cho bước kiểm chứng phía sau. Abstract liên quan có thể **ủng hộ hoặc bác bỏ** claim. GR2 đang làm bước **abstract retrieval**. SciFact gốc còn có rationale ở cấp câu. BEIR SciFact mà GR2 dùng đánh giá relevance ở cấp abstract. [SciFact, §2](https://aclanthology.org/2020.emnlp-main.609/) · [BEIR và các split](https://github.com/beir-cellar/beir)

**Câu hỏi chọn**. Khi nén vector MiniLM từ 384D xuống 64D, liệu ưu tiên những cặp sát hạng 10 mà PCA thực sự đảo thứ tự, trong đó tài liệu phía trên là bằng chứng đã được gán nhãn, có giữ bằng chứng tốt hơn các đối chứng có cùng số cặp, cùng labels và cùng số chiều hay không?

MiniLM là encoder nhỏ của GR2 so với MPNet. Trong thí nghiệm chính, encoder giữ nguyên và 384D MiniLM tự làm **reference teacher** cho projection nén. Điều này cô lập ảnh hưởng của *embedding width*. Encoder chạy đủ sáu tầng ở mọi arm. Nén vector giảm kích thước index và số phép tính dot product. Chi phí encoder được ghi riêng. Nhánh MPNet là đối chiếu distillation giữa hai encoder.

## Cách kể với thầy

> Em bắt đầu từ SciFact GR2. Pilot MPNet lớn hơn MiniLM nhưng lợi thế điểm trên custom-dev còn bất định. Distill cả hàng score trong 20 steps cũng chưa cho thấy lợi ích rõ. Lúc đó em chưa biết chênh lệch đến từ encoder, tín hiệu teacher hay cách lấy candidates.
>
> Đọc PGA-KD, em thấy ở bước tạo target họ chọn những thành phần giữ phần lớn năng lượng trong teacher Gram để student học geometry. Ở Table 5, mức giữ phổ tốt thay đổi giữa tác vụ, nên em muốn đo trực tiếp phần quan trọng với quyết định retrieve của GR2. Đọc Score-Only, em thấy ở bước loss họ đã chuyển toàn bộ chênh lệch score, thử cả top-rank weighting và mining theo chênh lệch teacher–student. Rank-weighted PairMSE còn thấp hơn centered MSE trong ablation của họ. Vậy “thêm pair loss ở top 10” chưa đủ lý do để làm.
>
> CrossQ chỉ ra near-tie có thể bị nén làm đổi quyết định bên trong MaxSim. Paper về weight PTQ còn cho kết quả sát SciFact hơn. Với một cấu hình EmbeddingGemma, 347 tài liệu trong top 10 bị thay mà không có tài liệu nào trong số đó được gán nhãn relevant. Em rút ra rằng việc bắt chước ranking cũ chỉ đáng ưu tiên nếu lỗi nén chạm vào bằng chứng có nhãn. Em sẽ cố định encoder, đo lỗi do thay vector rộng bằng PCA hẹp, rồi so trọng số trên những lỗi đó với trọng số chọn cùng số cặp bằng khoảng cách score hoặc độ lớn méo score. Em chấm full corpus trên query chưa train và theo dõi mất bằng chứng tách riêng với mức bắt chước rank.
>
> Nếu các cặp có bằng chứng bị đảo quá ít, hoặc đối chứng score distortion cho kết quả tương đương, em sẽ báo rằng cơ chế chọn cặp chưa được nhận diện ở SciFact. Nếu tăng fidelity mà không tăng nDCG hoặc Recall, kết quả nói về preservation, còn ích lợi cho evidence retrieval vẫn chưa có bằng chứng.

[PGA-KD, §3 và Table 5](https://aclanthology.org/2026.emnlp-main.257/) · [Score-Only, §§3–4](https://arxiv.org/html/2607.11465v1) · [CrossQ, setup và G.4](https://arxiv.org/html/2608.19204) · [Where Post-Training Quantization Breaks Text Embedders, §§5.4–5.5](https://arxiv.org/html/2609.16391)

Các phép tính của từng paper có trong [hướng dẫn các paper của lab](LAB.md) và [hướng dẫn các công trình ngoài lab](EXTERNAL.md). Các số của pilot và split nằm trong [audit GR2](GR2_AUDIT.md).

## Các hướng đã cân nhắc

| Hướng | Điểm xuất phát | Phản biện độ mới | Khả thi |
|---|---|---|---|
| Ưu tiên lỗi đảo cặp có evidence khi nén width | PGA-KD cho thấy chọn geometry đáng kiểm tra theo task. PTQ cho thấy rất nhiều flip không đổi judged relevance. Code GR2 cũ có pilot chọn mọi flip. | Score-Only, PairDistill, CrossQ, Matryoshka-Adaptor, DIVE, RRC và PTQ đã bao phủ phần lớn công cụ. Phần phân biệt là phép can thiệp có nhãn trên pair flip từ compressor cố định, so với đối chứng cùng query và số cặp. | **Chọn.** Fit một ma trận nhỏ trên CPU được. Thách thức chính là ít cặp chứa gold gần hạng 10. |
| Distill từ evidence sentences vào một vector abstract | HieRD/EMO dạy từ cấu trúc nhỏ, SciFact có rationale sentence IDs. | TCT-ColBERT và Learn to Pool chuyển tín hiệu token-level về representation gọn hơn. Khác biệt khả dĩ là đối chứng chọn câu có cùng vị trí/độ dài với rationale SciFact. | Cần join bản SciFact gốc theo claim/doc ID và xử lý lệch giữa BEIR với rationale. |
| Chọn phần phổ đóng góp cho margin trong teacher Gram | PGA giữ eigenpair theo năng lượng, nhưng tổng eigenvalue lớn không bảo đảm score tại hạng 10. | RRC đã đặt relevance lên spectral transforms. Chọn theo đóng góp local cho query–doc boundary còn chỗ để audit. Loss CKA có thể gián tiếp hơn score KD. | Audit nhỏ khả thi. Training cần EVD trên candidate group. |
| Distill phần bổ sung từ lexical BM25 và dense | RRF từ ranking cũ có rescue rõ. MPNet làm tăng ít hơn khi đã có BM25. | Fusion và multi-teacher KD đã gần. Fusion Tax còn audit khi fusion hại từng query. Nếu pool union giải thích điểm, learned gate không thêm giá trị. | Dễ audit với saved ranks. Cần full candidate scores và control cùng pool khi train. |
| Nén depth và width trong cùng student | TALAS dùng upper layers, MIPIC liên kết checkpoints depth–width, SUGAR dùng multi-width supervision. | Đây là vùng có prior trực tiếp. Thêm layer MSE hoặc prefix có ít khả năng phân biệt. | Chi phí cao hơn, một run nhỏ khó tách depth, width và train budget. |

[PairDistill](https://aclanthology.org/2024.emnlp-main.1013/) · [Matryoshka-Adaptor](https://arxiv.org/abs/2407.20243) · [DIVE](https://arxiv.org/abs/2605.20689) · [RRC](https://arxiv.org/abs/2610.37707) · [TCT-ColBERT](https://arxiv.org/abs/2010.11386) · [Learn to Pool](https://arxiv.org/abs/2607.06036) · [Fusion Tax](https://arxiv.org/abs/2610.30612)

## Pipeline và shapes

~~~mermaid
flowchart LR
    A["Claim + 5.183 abstracts"] --> B["Frozen MiniLM · 384D"]
    B --> C["Teacher cosine · full corpus"]
    B --> D["PCA cố định · 64D"]
    C --> E["Fit only · 32 candidates + gold thiếu"]
    D --> F["So sánh margin quanh top 10"]
    E --> F
    F --> G["Chọn cặp và đặt trọng số"]
    B --> H["Train projection W · 384 × 64"]
    E --> H
    G --> H
    H --> I["1 vector mỗi abstract · exact top 10"]
    I --> J["Dev/test · nDCG, Recall, lost gold, fidelity"]
~~~

1. **Encode.** Chuẩn hóa L2 vectors teacher. Claim batch **B × 384**, document index **N × 384**, với N = 5.183. Điểm cosine là tích vô hướng. Dùng title, một dấu cách, rồi abstract.
2. **Nén chuẩn.** Tính mean μ và PCA axes từ **shared corpus**. Reference compressed score dùng cùng μ và cùng projection cho query/doc rồi L2 normalize. Qrels và claim text nằm ngoài PCA. Với width d, W₀ là **384 × d** và cố định khi định nghĩa flip. 64D là chính, 128D là sensitivity.
3. **Panel fit.** Giữ 32 doc đầu từ MiniLM full-width theo thứ tự. Append mọi gold fit ngoài top 32. Batch có candidate IDs và masks **B × C**, C có thể lớn hơn 32. Pad chỉ phục vụ batching. Một query có thể có nhiều positives.
4. **Định nghĩa cặp.** Lấy hạng 8–10 và 11–13, tạo **B × 9** cặp có hướng. Gọi Δₜ = tᵢ − tⱼ là margin của reference 384D. Eligibility dùng Δₜ > 10⁻⁷ để tránh tie. Biến cố flip là Δ₀ ≤ 0 sau PCA. Cặp “gold inside” có qrel dương ở i và j chưa được ghi là positive. Cặp flip chứng minh thứ tự hai doc đổi hoặc hoà dưới compressor cụ thể. Mất membership top 10 thực tế được đo riêng trên toàn corpus.
5. **Train.** Tất cả arm học bắt đầu từ W₀, cùng candidates, AdamW, learning rate và thứ tự batch theo seed. Chỉ W có gradient. Encoder, teacher, PCA, candidates và masks cố định trong vòng train.
6. **Serve/eval.** Lưu W, μ và vector docs d chiều. Với claim mới, encode rồi chiếu và chấm toàn bộ corpus bằng dot product. Bước này chỉ dùng một dense encoder và một index.

### Loss và ví dụ

Với $z(x)=\operatorname{normalize}((x-\mu)W)$ và $s_i=z(q)^\top z(d_i)$, loss supervised theo query là

$$
L_{\rm CE}=\log\sum_{i\in{\rm valid}}\exp(s_i/T)
          -\log\sum_{i\in{\rm gold}}\exp(s_i/T).
$$

Điểm gold được đẩy lên theo độ thiếu probability mass của cả tập positives. Loss dùng cả tập gold khi có nhiều bằng chứng.

Đặt $A$ là mask cặp eligible và $M$ là mask các cặp được bonus. $w_{ij}=A_{ij}+3M_{ij}$. Loss distillation dùng

$$
L_{\rm pair}=
\operatorname{mean}_{q}\frac{\sum_{ij}w_{ij}
[(s_i-s_j)-(t_i-t_j)]^2}{\max(1,\sum_{ij}w_{ij})},
\qquad L=L_{\rm CE}+\lambda L_{\rm KD}.
$$

Ở arm chính, M là flip **và** gold-inside. Loss vẫn có thành phần uniform trên tất cả cặp eligible. Arm rank và residual dùng cùng số bonus trên mỗi query, chọn trong cùng tập cặp gold-inside. Với query không có gold-inside flip, cả ba arm dùng cùng uniform boundary loss.

Ví dụ ở hạng 10 có doc A, điểm teacher 0,55, có qrel. Hạng 11 là B điểm 0,54 và hạng 12 là C điểm 0,52, cả hai vắng qrel. Sau PCA, A = 0,48, B = 0,46, C = 0,50.

| Pair | Teacher margin | PCA margin | Ý nghĩa |
|---|---:|---:|---|
| A–B | +0,01 | +0,02 | Sát tie hơn theo teacher, thứ tự giữ nguyên |
| A–C | +0,03 | −0,02 | PCA đảo thứ tự gold A và C |

**relevance_rank** bonus A–B. **relevance_flip** bonus A–C. Giả sử chỉ xét hai cặp này thì trọng số của A–C là 4 trên tổng 5. Ở W₀, residual A–C là −0,05. Đạo hàm phần pair đối với score A là $2(4/5)(-0.05)=-0.08$, với score C là +0,08 trước khi nhân λ và trung bình batch. Gradient descent có xu hướng tăng A và giảm C. Vì query và doc cùng đi qua W, update thực còn nhận gradient của CE, các cặp khác và normalization. Log đo tỷ lệ norm KD/CE và cosine ở batch đầu trước update. Cùng số cặp và cùng trọng số vẫn có thể tạo norm gradient khác nhau.

### Đối chứng

| Arm | Giữ / thay đổi |
|---|---|
| full, truncate, random, pca | Full 384D và các compressor không train nhãn. Random orthogonal có seed. |
| svd_margin | Reweight trục PCA có giới hạn bằng chênh lệch gold/ứng viên còn lại trên fit. Một control spectral đơn giản tại cùng budget. |
| sft | Baseline supervised **projection-only** với đúng CE và W₀ như các arm KD. Fine-tuning encoder cũ nằm trong audit lịch sử. |
| score_kl, center, pos_margin | KD qua softmax KL, row-centered score MSE, hoặc MSE margin gold–ứng viên hợp lệ còn lại. Centered MSE bằng nửa trung bình squared error trên mọi cặp có thứ tự trong một row. |
| boundary, rank, shuffle, flip | Cặp quanh hạng 10 uniform, hoặc cùng số bonus theo margin teacher nhỏ, random cố định hay flip PCA. |
| relevance_rank, relevance_residual, relevance_flip | Cùng số bonus và cùng tập gold-inside. Xếp theo teacher margin nhỏ, độ méo tuyệt đối PCA lớn, hoặc đảo dấu. |
| mpnet, mpnet_center | Nếu có cache MPNet, frozen 768D và KD từ điểm MPNet lên cùng projection MiniLM và candidates. MPNet frozen có encoder/index riêng. |

## Giao thức xem kết quả

- **Fit screen trước train.** Ở 64D, yêu cầu ≥25 fit queries có gold-inside flip và ≥15 queries có mask relevance_flip khác relevance_rank. Đây là ngưỡng tối thiểu để tránh chạy một contrast gần như trùng. Khi thiếu support, dừng claim về cơ chế. Báo overlap với control residual. Nếu hai mask gần như trùng thì SciFact chưa tách được hai giải thích.
- **Dev khóa trước test.** Split mới 640 fit, 165 custom-dev, 300 official test. Giữ fixed top 32, radius 3, λ=5, bonus=3, T=0,1, AdamW lr=0,001, 15 epochs, batch 16, seeds 42/73/101. λ=5 nhân các loss có scale khác nhau. Contrast chính so các arm pair cùng loss và scale. Nếu thấy loss-scale có vai trò trên dev, báo hiệu ứng và đăng ký lại control trước khi đọc test. Sau dev, dùng manifest khóa data/cache/code/settings. Không chọn seed thắng.
- **H1 về relevance.** Endpoint chính là nDCG@10 của relevance_flip trừ relevance_rank ở 64D. Tín hiệu đáng theo tiếp khi Δ ≥ +0,01 và khoảng 95% paired bootstrap theo query không chứa 0, Recall@10 không giảm quá 0,01 và đa số seed có cùng dấu. Báo Δ với relevance_residual, flip, center và sft ngay cả khi âm. Nếu residual đạt ngang hoặc hơn thì chưa quy được kết quả cho sự kiện đổi dấu. Bootstrap seed + query có chỉ ba seed nên dùng như sensitivity.
- **H2 về cơ chế.** Kiểm tra số query mất gold thật sự khi PCA search toàn corpus, top-10 overlap, tỉ lệ sai hướng trong 9 cặp eligible và các gold IDs được lấy lại. Cần ít nhất 10 held-out queries có actual PCA gold loss để đọc nhóm này. Slice chọn từ compressor cố định trước khi so sánh arm và mang tính thăm dò. Fidelity tăng trong khi nDCG/Recall đứng yên chỉ cho thấy mô phỏng reference tốt hơn. Gold mới do arm tìm thấy cũng được tính.
- **Chi phí.** 64D có 256 bytes/doc float32 so với 1.536 bytes/doc ở 384D, giảm 6× phần payload. Với 5.183 docs là 1.326.848 thay cho 7.961.088 bytes, thêm 99.840 bytes cho W và mean. Log tách encode, projection, score/copy và sort. Xem p50/p95 ở cùng máy, số threads, batch và precision. Chênh lệch payload không trực tiếp dự báo độ nhanh ở 5K docs.
- **Phạm vi novelty.** Đây là một kiểm định nén index có đối chứng trên SciFact, tiếp nối flip pilot cũ. Chứng cứ cho cơ chế cần vượt đủ control và được lặp ở corpus/encoder thứ hai trước khi nâng thành claim tổng quát. Recall của qrels có giới hạn vì abstracts chưa gán nhãn có thể hữu ích.

