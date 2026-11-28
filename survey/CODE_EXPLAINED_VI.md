# Code GR2 đang làm gì?

Đây là bản đọc mã nguồn và kết quả có sẵn ngày 28/11/2026; không chạy thí nghiệm mới. Điểm quan trọng nhất: **phần Work hiện tại học cách nén vector đã có, không huấn luyện lại Transformer encoder**. Code huấn luyện encoder thật nằm trong các ZIP lịch sử. Có code không đồng nghĩa code ấy đã chạy thành công.

## 1. Từ câu chữ đến danh sách tài liệu

```text
query/document text
  → tokenizer → Transformer encoder → pooling → normalized vector 384D
  → compressor: centered projection 384D→64D, hoặc PCA + precision packing
  → cosine scores với document index → xếp hạng → top10
```

**Text** là claim cần tìm bằng chứng hoặc tài liệu `title + space + abstract`. **Tokenizer** biến chữ thành token IDs và attention mask. **Encoder** biến token thành biểu diễn theo ngữ cảnh; pooling gom chúng thành một vector cho cả câu/tài liệu. Normalize đưa độ dài vector về 1, nên tích vô hướng hai vector bằng cosine similarity. Đây là *retrieval*: tìm tài liệu liên quan, chưa phải hệ thống kết luận claim đúng/sai hoặc xác định câu bằng chứng.

`GR2_Work/cache_embeddings.py` có đường encode MiniLM/MPNet: `model.eval()` rồi `model.encode(...)`. Nó lưu vector và metadata qua `save_vectors`; không có optimizer/backward. Đường lexical thay encoder bằng TFIDF→TruncatedSVD, chỉ là proxy lexical, không phải BM25. Trong các lượt 28/11, hai cache đã có được nạp trực tiếp:

- Dense SFT20: documents `[5183,384]`, queries `[1109,384]`; metadata gọi đây là MiniLM đã có 20 SFT updates, seed42, max length256. Không phải pristine pretrained MiniLM.
- Lexical: documents `[5183,128]`, queries `[1109,128]`.

Cache query có cả text ngoài fit/dev. Loss và metric hiện dùng đúng các hàng fit/dev đã chọn; sự hiện diện của text official test không chứng minh đã chấm test. Cache không lưu token-level hidden states hay đường tính gradient trở về encoder.

**Simple English:** *The encoder reads text. The compressor makes its vectors smaller. Search compares vectors. These are three different jobs.*

## 2. “Train” hiện tại thay đổi cái gì?

Trong `gr2_projection.py`, `project(x, center, weight)` tính:

```text
z = normalize((x − center) @ W)
```

Ví dụ batch `B=16`: query `x` có shape `[16,384]`; mean `[384]`; `W` `[384,64]`; kết quả query `[16,64]`. Nếu mỗi query có `C` candidates, documents là `[16,C,384]` → `[16,C,64]`; `einsum` tạo scores `[16,C]`. Khi search toàn corpus, một query64D nhân với document index `[5183,64]` để có 5183 scores. Không cần encode lại tài liệu mỗi query.

`fit_pca` lấy mean và eigenvectors từ covariance của **document vectors không dùng qrels**. PCA64 là 64 trục đầu. `train_projection` khởi tạo W từ PCA, tạo `torch.nn.Parameter`, rồi dùng **`AdamW([weight])`**. Chỉ 24.576 hệ số của W được cập nhật; center, cached query/document vectors và encoder đều cố định. Cùng W áp dụng cho query và document.

Loss tổng là `CE + 5 × KD` theo cấu hình các lượt hiện có. CE tăng điểm của nhóm gold so với toàn bộ candidates, cho phép nhiều gold. KD yêu cầu score của vector nén gần target teacher. `center` dùng MSE sau khi trừ offset trung bình của residual mỗi query; `score_kl` khớp phân phối softmax; `pos_margin` khớp chênh score gold/non-gold. `boundary` xét các cặp quanh cutoff10; `flip/rank/shuffle` tăng trọng số các cặp theo quy tắc khác nhau. `relevance_*` thêm điều kiện gold ở phía trong và non-gold ở phía ngoài.

Ở mặc định k10/radius3, boundary gồm 3 hạng bên trong × 3 hạng bên ngoài = 9 cặp/query. “Flip” nghĩa là PCA đảo thứ tự một cặp mà full vectors phân biệt được, không tự động nghĩa là mất bằng chứng. `prepare_boundary` tạo candidates từ top32 full scores và thêm gold **cho fit training**; đánh giá vẫn search toàn corpus.

`loss.backward()` lấy gradient `∂loss/∂W`; optimizer dùng nó sửa W. Gradient là hướng thay đổi trọng số để giảm loss, không phải metric retrieval. Code ghi norm CE/KD và cosine giữa hai gradient ở batch đầu: hai loss nhỏ/lớn không đủ cho biết chúng tác động mạnh/yếu bao nhiêu. Tên arm `sft` ở đây nghĩa CE-only **projection**, không phải SFT lại encoder.

**Simple English:** *The loss changes W. It does not change MiniLM. A lower training loss does not guarantee a better top10.*

## 3. Mỗi file đảm nhiệm việc gì?

| File | Việc thực sự làm | Có train encoder? |
|---|---|---|
| `GR2_Work/gr2_data.py` | Đọc text/qrels, chia split, kiểm ID/hash/shape cache; trích data từ ZIP | Không |
| `GR2_Work/cache_embeddings.py` | Encode với model cố định hoặc tạo lexical cache | Không |
| `GR2_Work/gr2_projection.py` | PCA, projection training, loss, search/evaluation | Không; chỉ W |
| `GR2_Work/run_experiment.py` | Điều phối width/seed/arms, fit screen, lưu weights/metrics/manifest; có test lock | Không; gọi train W |
| `GR2_NEXT_RESEARCH/diagnostic_suite.py` | Diagnostic H1/H2 từ cache và weights cũ; pack/reconstruct precision | Không, không fit W mới |
| `GR2_NEXT_RESEARCH/train_pool_ablation.py` | Thử candidate mining × teacher score trên W64 | Không; có train W |
| `audit_scope.py`, `verify_*.py`, `test_*.py`, `package_handover.py` | Audit, kiểm kết quả, test, đóng gói; không phải learner | Không |

`pool_ablation_v1/summary.json` có **24 lượt = 2 pools × 4 arms × 3 seeds**, mỗi lượt 2 epochs/80 optimizer steps. Pools là dense32 negatives hoặc dense16+lexical16, loại trùng rồi bù dense cho đủ32. Gold thêm riêng. Arms: CE-only, dense centered KD, candidate-permuted dense KD, lexical centered KD. Teacher dense chính là frozen SFT20 tạo cache: *self-compression*, không phải external MPNet. Tất cả contrast bootstrap được báo có CI95% chứa0; chưa chứng minh lợi ích riêng của teacher scores. Đây không phải 24 encoders hay 24 datasets.

## 4. H1/H2 kiểm tra điều gì và chưa chứng minh gì?

H1 hỏi: ở gần256 byte/document vector, tăng chiều và giảm precision có giữ relevance tốt hơn PCA64 FP32 không? Dev165: full384 `.653918` nDCG@10; PCA64 FP32 `.562956`; PCA128 FP16 `.621012`; PCA256 global INT8 `.652393`. Query mất ít nhất một gold từng ở full top10 giảm 10→0 giữa PCA64 và PCA256/global. “0 mất gold” không có nghĩa ranking hoàn toàn giống full.

Wider projection cần transform lớn hơn. PCA256/global có256 byte/doc cộng4 byte scale cho toàn index; row-scale là260 byte/doc. Byte payload không phải tổng RAM: code giải mã documents về FP32 trước search. Thời gian hiện đo query transform/pack/reconstruct, cosine scan và sort; **không đo encoder**, không chứng minh native INT8/FP16 kernel nhanh hơn. So supervised64 hai seeds với precision control mạnh chỉ còn delta `.005432`, CI chứa0.

H2 hỏi lexical có bổ sung candidates và RRF có xếp chúng tốt hơn không. Mọi arm dùng cùng union top10 hoặc top100 của dense/lexical; không chèn gold. Với union100: dense `.653918`, RRF full-depth `.567664`; RRF làm giảm nDCG trong cấu hình này. Oracle coverage recall `.945455` là trần dùng nhãn, không phải ranker/KD đã học. Lexical100 thêm gold ngoài dense100 cho3 dev queries; so với dense top10 cho con số lớn hơn vì còn tăng depth. Không suy kết luận “BM25 không hữu ích” từ TFIDF128 proxy.

Output chính là `diagnostics_v2`; v1 được giữ nguyên. Các số trên đối chiếu trực tiếp JSON, không chỉ chép từ narrative.

## 5. Code encoder thật trong ZIP lịch sử

Master ZIP giữ các archive gốc dưới `05_ZIP_NGUYEN_GOC/`. Đọc archive trong bộ nhớ; không giải nén ghi đè. `CODE_REUSE_MAP.json` giữ member path + SHA256 để phân biệt phiên bản.

- Bản14/11, `03_DU_AN_GR2_GIAI_NEN/scripts/02_train.py`: tokenize text, gọi student forward có gradient, teacher MPNet frozen/no_grad khi KD; `AdamW(student.parameters())`, backward/step, lưu `student/`. Có CE, output MSE, score KL, relation KD. Output MSE có head384→768 để khớp teacher; đó không phải giảm kích thước encoder.
- `GR2_NEXT_ROUND_2026_11_15.zip`: `16_mine_hard_negatives.py` encode cố định/mining/cache; **`17_train_evidence_kd.py` train student encoder** trên hard negatives; `18_index_budget_probe.py` chỉ probe index; `19_compare_matched.py` so kết quả.
- `GR2_RESEARCH_EXPANSION_2026_11_15.zip`: **`24_train_pairwise_kd.py` train encoder**, phụ thuộc helpers của17 và cache16. `28_layer_drop_probe.py` bỏ Transformer blocks rồi encode/evaluate; không recovery training. Các scripts20/21/23/25/26/27/29 là audit/mining/analysis/report/comparison.
- `GR2_GAP_EVIDENCE_2026_11_15.zip`: ranking complementarity và spectral probes, không learner encoder.

Còn bản `02_train.py` trong nested `GR2_FULL_REVIEW.zip` và starter ZIP: ba vị trí, hai nội dung khác nhau. Bản project giải nén giống byte với FULL_REVIEW; starter có hash khác. Giữ cả provenance, không tự chọn “mới nhất” theo tên. Phát hiện source không xác nhận các addon17/24/28 đã được chạy; cần log/checkpoint tương ứng.

## 6. Tái dùng cho hai hướng

**Track A — actual encoder KD:** tái dùng tokenizer/forward và encoder optimizer từ02/17/24; candidate controls và phép so paired từ code mới; nạp text lại để giữ gradient xuyên encoder. Cần model/student/teacher revision và weights đúng, checkpoint provenance, dataloader, full evaluation cùng budget. Cache hiện tại chỉ có sentence vectors, không cung cấp teacher hidden states/attention hay đường gradient. MPNet teacher weights/cache phù hợp chưa được xác minh trong input đang dùng; latency encoder mới cũng chưa có. Layer-drop28 chỉ là điểm xuất phát cho probe, chưa là phương pháp pruning+recovery.

**Track B — actual compression:** nếu nén embedding/index, có thể dùng ngay PCA, learned W, precision packing, byte accounting và gold-loss evaluation. Cần thêm native compressed search và đo resident RAM/end-to-end latency để claim hiệu năng thực. Nếu “compression” nghĩa giảm model parameters/layers hoặc quantize encoder weights, W384→64 và INT8 document vectors **chưa làm việc đó**; phải sửa encoder và đo lại.

SciFact là dataset đang dùng, không phải chủ đề nghiên cứu bị khóa. Loader cũ chỉ hash query ID để chia fit/dev169; loader mới loại trùng text và dùng fit640/dev165. Không so trực tiếp metric169 và165 như cùng protocol. Chuyển dataset cần adapter schema/qrels, split rõ và encode cache mới; không thay tên file rồi giữ cache cũ. Kết quả hiện chỉ là một corpus nhỏ, một historical encoder checkpoint và dev đã được xem nhiều lần, chưa là bằng chứng generalization hay novelty. Không chạy official test để viết tài liệu này.
