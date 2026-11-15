# Đọc paper của nhóm Linh Ngo Van từ đầu

Đọc cùng [literature matrix](MATRIX_LAB.md). Sáu phần đầu dùng chính các PDF tìm ở `archives` và đối chiếu venue công khai. Các ví dụ số dưới đây để tính tay, còn kết quả báo cáo lấy từ bảng của paper. Cụm “gradient chạy” mô tả nhánh tính toán dẫn về trọng số được học. Khi phương trình và mô tả chưa chỉ ra `detach`, chi tiết đó cần mã nguồn để xác nhận.

## Kiến thức nền dùng chung

- **Token** là mẩu văn bản hoặc patch ảnh đưa vào encoder. Một câu có $T$ token qua một layer cho $H\in\mathbb R^{T\times d}$. Pooling (ví dụ lấy [CLS] hoặc trung bình các token) trả về một **embedding** $e\in\mathbb R^d$ cho cả câu.
- **Teacher** là model đã học, thường lớn hơn. **Student** là model nhỏ cần triển khai. Ở lúc train, teacher sinh mục tiêu phụ. Ví dụ khi cả hai có embedding cho cùng câu, loss $1-\cos(e_sW,e_t)$ nhỏ khi hai vector sau khi chiếu cùng hướng. $W\in\mathbb R^{d_s\times d_t}$ giải quyết khác số chiều. Nếu teacher cố định, gradient đi qua $W$ và student đến encoder.
- **Gram matrix** cho batch $X\in\mathbb R^{B\times d}$ là $G=XX^\top\in\mathbb R^{B\times B}$. Ô (G_{ij}) đo quan hệ giữa ví dụ $i,j$. Hai model có số chiều embedding khác nhau vẫn so được hai ma trận $B\times B$. Nếu mỗi vector được L2-normalize thì ô này là cosine similarity. **CKA** so hai Gram matrices sau khi center bằng $C=I-\mathbf1\mathbf1^\top/B$, chuẩn hóa Frobenius và lấy inner product. Một kết quả CKA cao nói pattern toàn batch giống nhau. Rank của một doc cụ thể cho một query vẫn có thể sai.
- **InfoNCE** cho batch $B$ cặp tạo bảng điểm $B\times B$, rồi dùng cross-entropy với positive trên đường chéo. Với một hàng logits $[2,1,0]$ và positive ở cột đầu, loss xấp xỉ $0.408$. Gradient theo logits là $\mathrm{softmax}([2,1,0])-[1,0,0]$, giúp đẩy điểm positive lên và điểm hai negative xuống.
- Với retrieval kiểu SciFact, input là claim $q$ và corpus gồm các abstract. Hai encoder pass riêng cho query và doc, sau đó xếp doc theo cosine. Lỗi cần cải thiện có thể rất hẹp. Một doc cùng chủ đề lên ở rank 10 còn abstract chứa kết quả làm evidence ở rank 11. Việc đổi chỗ hai doc này có thể đổi Recall@10 dù hai bảng geometry toàn batch gần giống hệt nhau.

## 1. TALAS — Chọn layer nào của student để học trực tiếp từ teacher

**Bài toán.** Cần student nhỏ cho nhiều task embedding. Cho student bắt chước mọi token và layer của teacher tốn bộ nhớ, và layer đầu của student thường còn biểu diễn đặc trưng từ vựng, khó ép nó giống embedding câu cuối của teacher. TALAS chèn tín hiệu KD ở hai vị trí trong model rồi cải thiện bước optimizer. [ACL 2026, §3, Fig. 1, Algorithm 1](https://aclanthology.org/2026.acl-long.1509.pdf)

```text
Câu → teacher cố định → embedding cuối [B,dT] → cache ngoài vòng train
   └→ student layers → pool mỗi layer [B,dS]
          ├→ vài layer trên → W_l → so từng câu với teacher cache          (TAMD)
          ├→ từng cặp layer liền kề → hai Gram cosine [B,B]               (LASD)
          └→ layer cuối, hai dropout views → InfoNCE với positive cùng câu (SimCSE)
                                   tổng có trọng số → ASAM → student
```

1. **Teacher anchor, Eq. 3.** Với tập layer trên $A$, tính $L_{TAMD}=\mathrm{mean}_{l\in A,i}[1-\cos(e^l_{S,i}W_l,e_{T,i})]$. Nếu MiniLM có 384 chiều, teacher có 1.024 chiều, mỗi $W_l$ có $384\times1024$ phần tử. Cùng một vector teacher làm đích cho các layer được chọn.
2. **Layer-aligned self-distillation, Eq. 4–5.** Tại layer $l$, normalize theo từng hàng: $R_l=\tilde E_l\tilde E_l^\top$. Tính $\frac1{L-1}\sum_l \lVert R_{l+1}-R_l\rVert_F^2/B^2$. Ví dụ batch có “drug cuts risk”, “drug lowers risk”, “weather today”. Nếu hai câu thuốc có cosine 0.80 ở layer trên và 0.50 ở layer dưới, phần tử đó góp sai số $(0.80-0.50)^2=0.09$ trước khi lấy trung bình. Nhìn hình “layer trên hướng dẫn layer dưới” giải thích ý tưởng, còn Eq. 5 tự nó đối xứng. PDF không ghi stop-gradient ngay trong Eq. 5, nên nếu cài nguyên phương trình, gradient đi vào cả hai $R$.
3. **SimCSE, Eq. 6–7.** Encode cùng câu hai lần với dropout khác nhau. Hai view của cùng câu là positive, các câu khác trong batch thành negatives. Cộng $L=\lambda_1L_{SimCSE}+\lambda_2L_{TAMD}+\lambda_3L_{LASD}$. SimCSE bảo vệ khả năng tách các câu trong batch khi anchor teacher quá tập trung thành cụm.
4. **ASAM, Algorithm 1.** Lấy gradient tại $w$, tìm một nhiễu nhạy theo scale trọng số trong bán kính $\rho$, rồi lấy gradient thứ hai tại $w+\epsilon$. Cập nhật $w$ gốc bằng gradient thứ hai. Trực giác với một trọng số: một điểm loss 0.9 nhưng nhích nhẹ lên 1.7 có thể kém bền hơn một điểm loss 0.95 chỉ tăng lên 1.05 trong cùng vùng. Hai lượt forward/backward làm train nặng hơn. Teacher target được cache và student chạy một mình khi dùng. [Method và limitations](https://aclanthology.org/2026.acl-long.1509.pdf)

**Thực nghiệm.** Nguồn train unlabeled lấy từ Emotion, WiC, STS-B. Teacher BGE-M3, Qwen3-Embedding 0.6B/4B và student MiniLMv2/BERT-base. Table 1 dùng 9 dataset F1/AP/Spearman. Ví dụ Qwen3 4B → BERT-base, TALAS average 78.83 và EMO 76.58. Table 2 cho thấy một số thành phần có tác động khác nhau theo backbone, trong khi full configuration tốt nhất ở các cấu hình được báo cáo trong bảng. Giới hạn được nêu: tiếng Anh, ngân sách scale, hai pass ASAM. **Suy luận GR2:** câu hỏi TALAS trả lời ở chỗ *layer nhận target và optimizer*. SciTail trong bài là sentence-pair NLI. Kết quả đó chưa đo doc evidence ở top-$k$ của SciFact. [§§4–7](https://aclanthology.org/2026.acl-long.1509.pdf)

## 2. EMO — Teacher và student chia câu thành những token khác nhau

**Bài toán.** Giả sử teacher đọc “anti-inflammatory” thành một token và student cắt thành nhiều token. Hai attention matrices có chiều khác nhau, và việc gán chỉ số 3 của teacher với chỉ số 3 của student có thể sai từ. EMO dùng hai đường KD song song: attention relation cho vài điểm khớp đáng tin, và final hidden states cho toàn chuỗi. [EMNLP 2025, Fig. 1, §3](https://aclanthology.org/2025.emnlp-main.385.pdf)

```text
Câu → tokenizer S/T → encoder S/T → attention và last hidden states
  ├→ MinED map token 1–1 → teacher attention xếp salience → top-m
  │    → attention từ m token đến toàn chuỗi ở mỗi model → CKA    (IRA)
  └→ importance làm mass cho mọi token → project teacher hidden
       → cost [S,T] → entropy-regularized transport               (OTIS)
label → task CE + IRA + OTIS → tối ưu student và projection
```

1. **MinED, Eq. 6.** Tìm $n\le\min(S,T)$ cặp token 1–1 đáng tin; $S,T$ là độ dài sau tokenizer. Ở layer cuối teacher lấy trung bình attention heads, rồi cộng cột: $a_j=\sum_i A^t_{ij}$ đo lượng attention token $j$ nhận. Chọn $m$ token có điểm cao nhất trong $n$ cặp, giữ cùng thứ tự hai phía. Ví dụ teacher có 4 token, student có 6 và $m=2$, hai ma trận con attention lần lượt là $2\times4$ và $2\times6$.
2. **IRA, Eq. 7–14.** Ghép layer theo độ sâu tương đối; ở $z$ layer cuối student, mỗi hàng là pattern token nổi bật nhìn toàn chuỗi. So **hai Gram matrices $m\times m$** bằng linear CKA. Loss paper dùng $\sum(1-\sqrt{\mathrm{CKA}})$. Chẳng hạn teacher có CKA scale chung bằng 0.81 với student thì hạng loss là 0.10 ở layer đó. Row-centering cần nhân ở phía trục $m$ để shape hợp lệ; ký hiệu ở Eq. 9–10 cần đọc cùng shape $m\times S$, $m\times T$. Gradient đi qua attention student ở các layer được dùng; chọn top-$m$ là quyết định rời rạc dựa vào teacher.
3. **OTIS, Eq. 15–21.** $H_s\in\mathbb R^{S\times d_s}$, $H_t\in\mathbb R^{T\times d_t}$. Chiếu $H_tP$ về $d_s$, lấy logits $H_s(H_tP)^\top/\sqrt{d_s}$, rồi cost $C=1-\operatorname{softmax}_{row}(\text{logits})\in\mathbb R^{S\times T}$. Normalize teacher salience thành mass $\mu_j$. Student token có cặp nhận mass đó; token thừa lấy mass nhỏ nhất, rồi normalize lại thành $\nu_i$. Entropy-regularized OT chọn $P^*\ge0$ với row sums $\nu$, column sums $\mu$, tối ưu $\langle P,C\rangle-\varepsilon H(P)$. Loss trả về $\langle P^*,C\rangle$. Ví dụ token quan trọng teacher có mass 0.6, OT có thể phân một phần về hai student pieces nếu chi phí phù hợp. Gradient của cost dẫn về $H_s,P$ (projector); việc có đạo hàm xuyên qua solver $P^*$ là chi tiết triển khai chưa xác nhận.
4. **Task training, Eq. 22.** $L=\alpha L_{CE}+(1-\alpha)(L_{IRA}+L_{OTIS})$. Teacher làm đích, student và projector học. OT chỉ chạy ở layer cuối vì tốn chi phí. [Method và Appendix C](https://aclanthology.org/2025.emnlp-main.385.pdf)

**Thực nghiệm.** LLM2Vec, BGE, với student nhóm BERT qua classification, sentence-pair và STS. Table 3 tháo IRA, OTIS và các biến thể để phân tích đóng góp. Tác giả ghi MinED + hard top-$m$ loại bớt token ở nhánh attention, dù OTIS dùng cả chuỗi. **Suy luận GR2:** cân trọng số theo teacher importance đã có ở **token**. Chuyển công thức đó sang selection theo confidence cũng phải đối chiếu DWA-KD và các retriever KD ngoài lab. Evidence relevance của abstract cho claim là biến khác token attention. [§§4–7](https://aclanthology.org/2025.emnlp-main.385.pdf)

## 3. PGA-KD — Giữ cấu trúc chính của batch và liên hệ giữa ảnh với chữ

**Bài toán.** Teacher có (d_t=1536), student (d_s=896). Một phần cấu trúc teacher có thể tốn capacity để bắt chước. Khi học ảnh + chữ, student còn có thể dựa quá nhiều vào một modality. PGA-KD đặt loss ở **quan hệ giữa embeddings của cả batch** và **quan hệ modality bên trong input**. [EMNLP 2026, §§3–4](https://aclanthology.org/2026.emnlp-main.257.pdf)

```text
Query/positive của MMEB → VLM teacher cố định / VLM student
    ├→ embedding cuối → Gram batch → lọc phổ teacher → centered CKA (PGA)
    ├→ query hidden states + last-token attention → pool image/text
    │                  → 4 đường teacher/student InfoNCE            (SCL)
    └→ query/doc student similarities + MSE anchor                  (base)
                                 → cập nhật LoRA và projection
```

1. **PGA, Eq. 7–10.** Gom $N$ embeddings thành $H_t\in\mathbb R^{N\times1536}$, $H_s\in\mathbb R^{N\times896}$. Tạo $G_t=H_tH_t^\top=V\Lambda V^\top$. Giữ $k$ nhỏ nhất sao cho $\sum_{i\le k}\lambda_i/\sum_i\lambda_i\ge\eta$. Với eigenvalues $[6,3,1]$, $\eta=.85$ giữ 6 và 3 vì $9/10\ge .85$. Dựng $\hat G_t=V_{:k}\Lambda_{:k}V_{:k}^\top$ vẫn là $N\times N$. Center hai Gram rồi dùng $1-\mathrm{CKA}(G_s,\hat G_t)$. Teacher cố định, gradient vào student Gram. Bước eigendecomposition trên teacher không cần qua backward.
2. **SCL, Eq. 11–16.** Chia token cuối của encoder thành tập image và text. Lấy hàng attention của token cuối, trung bình qua heads rồi normalize theo modality. Weighted pool tạo $v_s,t_s\in\mathbb R^{896}$, $v_t,t_t\in\mathbb R^{1536}$. Chiếu $(v_t,t_t)$ về 896 chiều. Tạo bốn bảng InfoNCE $B\times B$: $(v_s,v_t),(t_s,t_t),(v_s,t_t),(t_s,v_t)$. Ví dụ query có ảnh “hai con mèo” và text “What animals?”, student text của query này phải khớp teacher image của chính mẫu này hơn image của query khác trong batch. Gradient đi qua student features, attention/pooling và các teacher-to-student projectors, rồi dừng ở teacher model.
3. **Base, Eq. 17 và Appendix B/C.** Task InfoNCE + point-wise MSE với teacher đã project. Thêm $\lambda_{PGA}L_{PGA}+\lambda_{SCL}L_{SCL}$. Bản PDF báo AdamW, LoRA, bf16/DDP trên 8 A100. Encoder student sinh embedding khi phục vụ, không tính PGA/SCL lúc inference. [Method, Appendix C](https://aclanthology.org/2026.emnlp-main.257.pdf)

**Thực nghiệm.** B3-Qwen2-2B → FastVLM-0.5B hoặc LLaVA-OneVision-0.5B, MMEB. Local PDF Table 1 cho FastVLM ID retrieval trung bình 60.2 vs 55.8 student và 57.3 EM-KD. Table 5 cho VQA trung bình 54.0 ở $\eta=.85$, 52.7 ở full spectrum, 50.0 ở .50. Riêng DocVQA .95 cho 75.3 và .85 cho 74.6. Cần giữ điều kiện “trong thí nghiệm này” khi gọi tail là noise. **Suy luận GR2:** variance của batch và relevance của evidence cho một claim là hai đại lượng khác nhau. Các số DocVQA cho lý do kiểm tra việc loại thông tin theo một tiêu chuẩn global, không chứng minh tail gây lỗi SciFact. [Table 1, Table 5, Appendix G](https://aclanthology.org/2026.emnlp-main.257.pdf)

### Đối chiếu mã PGA-KD

- Entry point `main.py`, `src/distiller.py` load teacher với `requires_grad=False`, `src/criterions/pga.py` gọi teacher trong `no_grad`. Contrastive task loss có gather DDP. MSE dùng `t2s_txt` nếu projector có mặt, chỉ trên query. PGA nối query và positive thành (N=B_q+B_p) trên input cục bộ rồi tạo Gram, gọi `torch.linalg.eigh` float32, clamp eigenvalue âm, giữ top-energy, center và chuẩn hóa. Việc rank dựa vào **uncentered** Gram trước khi center là thứ tự trong code. [Training entry point](https://github.com/theanh-ktmt/PGA-KD/blob/main/main.py), [model wrapper](https://github.com/theanh-ktmt/PGA-KD/blob/main/src/distiller.py), [criterion 84–197](https://github.com/theanh-ktmt/PGA-KD/blob/main/src/criterions/pga.py#L84)
- SCL trong code chạy query, có bốn projection heads, dùng mean bốn CE, còn Eq. 16 cộng bốn term. Mỗi modality áp masked softmax lên attention đã trung bình và dùng EOS fallback nếu modality vắng. Criterion đọc `scl_loss_weight`, `mse_loss_weight` còn README ghi flags `pga_scl_loss_weight`, `pga_mse_loss_weight`. Không dùng README để khẳng định giá trị có hiệu lực của toàn CLI nếu chưa chạy và kiểm tra config/log. Việc optimizer thực tế cập nhật đủ các SCL heads được tạo ở forward đầu cũng cần kiểm tra bằng run. [Criterion 49–61 và 200–326](https://github.com/theanh-ktmt/PGA-KD/blob/main/src/criterions/pga.py#L199), [README](https://github.com/theanh-ktmt/PGA-KD)
- Repo công khai Apache-2.0, có scripts cho bốn nhóm MMEB, mô tả train/eval và bảng results. Đây là đọc tĩnh repo, chưa chạy các track A100. [Scripts](https://github.com/theanh-ktmt/PGA-KD/tree/main/scripts), [results](https://github.com/theanh-ktmt/PGA-KD/blob/main/docs/RESULTS.md)

## 4. HieRD — Chuyển hình học của cụm ảnh và cụm từ

**Bài toán.** Teacher dùng patch ảnh nhỏ, student có thể dùng patch lớn. Học quan hệ cấp cả ảnh bỏ qua object bên trong. HieRD gom token thành nhóm có nghĩa rồi distill theo nhóm tại một số layer. Đây cũng là một prior rất gần với ý tưởng chuyển “group-level relation”. [ICML 2026, §3 / Appendix D](https://proceedings.mlr.press/v306/le26b.html), [full text](https://openreview.net/pdf?id=ZyqAd4xpT5)

```text
Ảnh → teacher patches + tọa độ → DBSCAN → cụm vật thể → map qua vùng patch S
Chữ → span theo parser → word ở layer nông, noun/verb phrase ở layer sâu
        ↓ attention-weighted pooling → bảng group features ở các layer chọn
        ├→ image-image / text-text cosine distances → squared matching
        ├→ image-text cosine matrix → squared matching có teacher weights
        └→ chiếu group feature S qua W_l → cosine với group feature T
        + task embedding loss → fine-tune student LoRA
```

1. **Group construction.** Với $N_t$ teacher patches, xây $D^t_{ij}=1-\cos(h_i,h_j)+\lambda\lVert c_i-c_j\rVert_2$, size $N_t\times N_t$. DBSCAN chọn cụm dựa trên mật độ. Nếu tâm hai teacher patches rơi trong một ô student thì student có thể chỉ dùng một patch cho cụm đó. Với câu “a red cat sits on a chair”, layer sớm giữ word “cat”, “chair”, layer sâu có “a red cat”, “on a chair”. Parser quyết định span trước khi so loss. Ví dụ có 2 cụm ảnh, 3 span thì mỗi model trả $U_{img}\in\mathbb R^{2\times d}$, $U_{txt}\in\mathbb R^{3\times d}$. Attention-weighted average lấy hidden states của nhóm, ưu tiên token nhận nhiều attention trong nhóm. [§3.2](https://raw.githubusercontent.com/mlresearch/v306/main/assets/le26b/le26b.pdf)
2. **Within-modality, Eq. 6–10.** So lỗi bình phương cosine distances cho hai bảng $2\times2$ và $3\times3$, bỏ phần tử đường chéo. Ví dụ teacher thấy hai cụm ảnh cách 0.6, student cách 0.3, pair error $0.09$.
3. **Cross-modality, Eq. 11–12.** Tạo $2\times3$ scores giữa mỗi object và mỗi phrase. Giáo viên cho trọng số $\gamma$ từ attention văn bản → ảnh, normalize trên mọi cặp. Nếu similarity “cat patch ↔ a red cat” teacher .9, student .6, $\gamma=.5$, phần loss của cặp là .045. Định lý trong bài yêu cầu giả định mạnh về loss tối ưu bằng 0 và điều kiện span của các outer products để kết luận hai modality chia sẻ isometry. Đây là một phân tích lý thuyết có điều kiện.
4. **Hidden alignment, Eq. 13–15.** $W_l\in\mathbb R^{d_s\times d_t}$ đưa group vector student về chiều teacher rồi dùng cosine distance. Cộng $L_{base}+\lambda_{struct}(L_{intra}+L_{cross})+\lambda_{hid}L_{hid}$. Gradient đi qua số điểm nhóm/hidden student và $W_l$; DBSCAN, span parser, teacher target là phần xây mục tiêu. [§3.3–3.4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/le26b/le26b.pdf)

**Thực nghiệm.** MMEB mẫu chính CLS/VQA, Precision@1, B3-Qwen2-2B → FastVLM 0.5B / LLaVA-OneVision 0.5B. Local Table 1 FastVLM 67.11 CLS và 52.76 VQA, với SD báo qua nhiều runs. Appendix F còn thử grounding và retrieval, thêm OOD và teacher B3-Qwen2-7B. Table 5 báo khoảng 3.6 s/iteration và 63.5 GB trong setup của tác giả. **Suy luận GR2:** giữ cấu trúc span/entity là họ ý tưởng đã có; phần bằng chứng còn cần đo nếu đơn vị là *abstract cạnh tranh một slot top-$k$ cho scientific claim*. Có thể kiểm tra transfer ở layer output mà không cần parser hoặc DBSCAN. [§§4–5 và Appendix F](https://proceedings.mlr.press/v306/le26b.html)

## 5. SUGAR — Student học được prefix embedding nhỏ dùng chung một model

**Bài toán.** Task yêu cầu index nhiều kích thước. Một encoder Matryoshka sinh $D$ chiều mà ([0:d]) cũng có thể đem đi dùng. Model nhỏ có thể cần hiểu 16, 32, 64 chiều khác nhau ra sao. SUGAR distill nhiều prefix của teacher vốn đã học Matryoshka. [EMNLP 2026, §3](https://aclanthology.org/2026.emnlp-main.228.pdf)

```text
Câu → MRL teacher cố định [B,DT]
    └→ student [B,DS] → W [DS,DT] → [B,DT]
         → slices (S_d,T_d) ở nhiều d
           ├→ từng cặp câu cosine
           ├→ eRank từ phân bố eigenvalues
           ├→ QR → góc giữa hai subspaces
           └→ correlation prefix/band của student
        + base MRL → AdamW → student và projection
```

1. **Point-wise.** Với $d=32$, hai batch slices có shape $B\times32$. Cùng một câu có cosine .8 thì đóng góp .2 vào $1-\cos(s_{d,i},t_{d,i})$. Điểm loss này định vị từng câu.
2. **Effective rank, Eq. 8–9.** Lấy phổ eigenvalues của $HH^\top/B$, normalize thành $p_i$, tính $r_{eff}=\exp(-\sum_i p_i\log p_i)$. Cùng rank đại số 2: với $p=(.5,.5)$, $r_{eff}=2$. Với $p=(.9,.1)$, $r_{eff}\approx1.38$. Loss là $|r_s/d-r_t/d|$. Gradient nhằm sửa cách variance phân bố trên student, qua spectrum và projection nếu thực thi theo phương trình. Bound rời rạc $r_{eff}\le\min(B,d)$ và với projection tuyến tính còn $r_{eff}\le D_s$.
3. **Grassmannian, Eq. 10.** Thin QR của $H^\top$ tạo $U\in\mathbb R^{d\times r}$ với basis trực giao, bỏ cột có $|R_{jj}|\le10^{-6}$. $L_{grass}=\min(r_s,r_t)-\lVert U_s^\top U_t\rVert_F^2$, tổng $\sin^2$ của các góc chính. Hai đường song song có 0, vuông góc có 1. Khi subspace nhỏ nằm hẳn trong subspace lớn thì loss này cũng 0, do đó eRank kiểm tra khía cạnh khác. Nếu cả hai span đầy đủ $\mathbb R^d$, góc đều 0; xem rank/batch size mỗi prefix khi đánh giá component. Những nhận xét bound/containment là suy luận trực tiếp từ công thức.
4. **Band regularization, Eq. 12–15.** Khi tăng $d=32\to64$, tách $P=S_{:32}\in\mathbb R^{B\times32}$, $Q=S_{32:64}\in\mathbb R^{B\times32}$. Center và normalize theo cột, giảm $\lVert P^\top Q\rVert_F^2/(32\cdot32)$. Nếu một chiều mới lặp lại một chiều cũ, correlation xấp xỉ 1 và bị phạt. Cuối cùng $L=\alpha L_{MRL}+(1-\alpha)(L_{point}+L_{erank}+L_{grass}+L_{ortho})$. Teacher frozen; gradient đi qua student/projector. Tác giả nêu overhead computation QR/correlation ở train. Khi phục vụ, cần xác định hệ thống lưu prefix của representation nào, và tính giá projection nếu lấy đầu ra prefix sau $W$. [§§3, 7 và Appendix A](https://aclanthology.org/2026.emnlp-main.228.pdf)

**Thực nghiệm.** Qwen3-Embedding 0.6B/4B, student TinyBERT-6L, BERT-base; thêm BGE-M3 ở phụ lục. So MRL, Espresso/ESE và KD thường trên classification/NLI/STS, có phân tích ID/OOD và ablation. Tác giả thấy lợi ích rõ ở 16–32 chiều; chưa xác lập kết quả trên evidence ranking SciFact. **Suy luận GR2:** prefix-aware distillation, eRank/subspace matching và regularizer chống trùng đã có. Thử nhiều kích thước index để đo deployment có ích; riêng giảm số chiều + CKA chưa tạo novelty. [Tables 1–4, Limitations](https://aclanthology.org/2026.emnlp-main.228.pdf)

## 6. MIPIC — Một encoder tự dạy prefix ngắn và layer sớm

**Bài toán.** Khi cắt một vector 768 chiều còn 16 chiều, thông tin có thể nằm ở phần bị cắt. MIPIC đưa nội dung quan trọng về vài chiều đầu ngay ở một số layer. Nó đề xuất **self-distillation** trong cùng backbone, dùng full view hoặc later checkpoint làm target. [Findings ACL 2026, Fig. 1, §3](https://aclanthology.org/2026.findings-acl.676.pdf)

```text
Câu → Transformer L layers
    ├→ mỗi layer chọn: full token view [T,D] dạy prefix [T,d]
    │      ├→ [CLS]-token salience distributions → KL
    │      └→ nested top-k tokens → Gram [k,k] → CKA              (SIA)
    ├→ checkpoints (layer, chiều) tăng dần → project → InfoNCE     (PIC)
    └→ task MRL nhiều prefix
                             tổng có trọng số → AdamW → encoder
```

1. **SIA attention, Eq. 4–6.** Tại một layer, $h_{CLS}\in\mathbb R^D$, $H\in\mathbb R^{T\times D}$. $a_D=\operatorname{softmax}(Hh_{CLS}/(\sqrt D\tau))\in\mathbb R^T$. Với $h_{j,:d}$, learnable projector $P_d\in\mathbb R^{d\times D}$ đưa token prefix về $D$, rồi dùng cùng [CLS] anchor tính $a_d$. KL trong PDF là $D_{KL}(a_d\|a_D)$. Đây là distribution score từ [CLS] dot token, khác raw attention heads của EMO.
2. **SIA geometry, Eq. 7–14.** Lấy top-$k$ theo $a_D$, dùng cùng token rows cho full và prefix. Ví dụ priority $\text{drug} .55,\text{risk} .3,\text{today} .15$. $d=16,k=2$ chỉ giữ drug/risk. $d=32,k=3$ thêm today. Hai khối cho $d=16$ có $2\times16$ và $2\times D$, so bằng linear CKA trên Gram $2\times2$. $L_{SIA}$ cộng attention/CKA qua prefix và layer. Hard top-$k$ không có gradient trực tiếp qua chỉ số. Kiểm tra stop-gradient của nhánh full/context anchor trong code nếu tái hiện.
3. **PIC, Eq. 15–17.** Chọn checkpoints, ví dụ $(2,16),(4,32),(6,64)$. $Z_i\in\mathbb R^{B\times d_i}$ chứa [CLS] prefix, MLP $\phi_i$ đưa nó sang $d_{i+1}$. Similarity giữa $\phi_i(Z_i)$ và $Z_{i+1}$ tạo $B\times B$ logits, same sentence là positive. Loss là tổng InfoNCE trên các link. Vì hai view từ cùng encoder, nếu áp Eq. 16 như viết, các đường khả vi qua cả hai checkpoints. Mô tả “guide” chưa đủ để kết luận detach.
4. **Train/inference, Eq. 18.** $L=\alpha L_{MRL}+(1-\alpha)(L_{SIA}+L_{PIC})$. Appendix A báo AdamW. Các loss/projector phụ chỉ phục vụ train. Dùng prefix ngắn giảm lưu/search, cũng có thể khai thác checkpoint sớm khi kiến trúc và eval hỗ trợ. Đo riêng hai chi phí. [§3, §5, Appendix A](https://aclanthology.org/2026.findings-acl.676.pdf)

**Thực nghiệm.** TinyBERT-6L, BERT-base, thêm BGE-M3. In-domain/out-domain classification, pair/NLI, STS. MRL và ESE là comparators quan trọng; cải thiện rõ ở $d=16,32$ trong bài. Table 5 báo BERT-base throughput giảm và memory train tăng. Authors nêu sensitivity theo layer checkpoints và overhead CKA/InfoNCE. **Suy luận GR2:** novelty của “xếp prefix theo layer + nội bộ quan hệ token” đã bị MIPIC bao rất gần; thí nghiệm phân tích evidence theo rank ở corpus khác trục đó. [Tables 1–5, Limitations](https://aclanthology.org/2026.findings-acl.676.pdf)

## 7. MoL — Chọn một hỗn hợp teacher layers hợp với mỗi student layer

**Bài toán.** Cùng một câu, model khác tokenizer và layer count. Student layer 3 có thể giống một hỗn hợp teacher layers 10, 11, 12 hơn chỉ layer 12. MoL làm mềm việc chọn target ở bước **layer mapping**. Nguồn publisher có preview và trích dẫn, full text bị giới hạn truy cập. Nguồn đó đủ xác minh pipeline cấp cao dưới đây. [Knowledge-Based Systems 343, 2026](https://www.sciencedirect.com/science/article/pii/S0950705126007276)

```text
Câu → student/teacher tokenizers khác nhau
    → cross-layer attention dùng cả embedding lớp đầu và hidden lớp cuối
    → teacher hidden states trong token space của S
    → với mỗi S layer, tính CKA trong một cửa sổ T layers
    → soft mixture theo liên quan → KD → compact text encoder
```

- Ví dụ hình dung: cùng student layer có 4 token, ba teacher targets đã remap thành $[4,d]$. Nếu mixture weights minh họa là $(.1,.6,.3)$, target $\tilde H=.1H_{10}+.6H_{11}+.3H_{12}$ vẫn là $[4,d]$. Viết $L_{KD}=\mathrm{distance}(H_s,\tilde H)$ ở đây chỉ mô tả ý tưởng. Hàm distance đầy đủ, cách normalize CKA weights, optimizer và việc backprop qua weights chưa xác minh từ preview.
- LLM2Vec, BGE-M3, Qwen3-Embedding → TinyBERT-4L/6L và BERT-base, classification/sentence pair/STS. Publisher có mô tả ablation layer window, CLA, teacher variants. **Suy luận GR2:** một “soft target thích ứng với student” là khái niệm đã có ở *bên trong model*. Cần định nghĩa cụ thể liệu target ở GR2 là query-document list, và đối chiếu gần hơn với ranking KD ngoài lab. [Publisher preview](https://www.sciencedirect.com/science/article/abs/pii/S0950705126007276)

## 8. SAMD — Ghép token theo phần ký tự chung rồi dạy các prefix embedding

**Bài toán.** Một teacher và student có hai cách cắt token. Đồng thời, hệ thống cần lưu vector có nhiều kích thước. SAMD kết hợp việc ghép các mẩu chữ ở *token level* với *prefix outputs* sử dụng được ở nhiều budget. Publisher có preview và figure. Repo của tác giả có code MIT và notebooks. [Machine Learning 115:143, 2026](https://link.springer.com/article/10.1007/s10994-026-07076-0), [mã tác giả](https://github.com/Thang1703hrsh/SAMD)

1. **Character overlap.** Câu giống nhau có thể cùng ánh xạ về dải character offsets. Ví dụ teacher “biomarker” dài 9 ký tự, student có “bio” và “marker” sau khi bỏ special tokens. Mỗi student span có phần giao với cùng một teacher token. Với $S$ student tokens, $T$ teacher tokens, có thể viết bảng mapping $M\in\mathbb R^{S\times T}$, với $M_{ij}$ biểu diễn phần overlap theo quy ước normalize. Khi teacher attention có shape $T\times T$, một phép remap minh họa là $MA_tM^\top$ thành $S\times S$. Publisher Fig. 1 và README xác nhận projection attention từ teacher sang student token space bằng span overlap. Công thức của phép nhân ở đây để giải thích shapes.
2. **Attention KD.** So attention student với attention teacher đã remap bằng Span-CKA. Ví dụ hai student tokens cùng map về “biomarker”, chúng có thể chia sẻ quan hệ teacher dành cho cả từ với token “test”, thay vì loại một token do quy tắc 1–1. Gradient của nhánh loss này đi qua student attention; offsets là dữ liệu từ tokenizer.
3. **Multi-resolution KD và task.** Student pooling tạo một embedding cho mỗi câu. Ở mỗi budget $d$, lấy prefix student shape $B\times d$ và teacher target đã project cùng chiều để match. Lặp ở các $d$ khác nhau thúc đẩy giữ semantics ở đầu vector. README cho $L=w_{\mathrm{task}}L_{\mathrm{task}}+\alpha_{\mathrm{kd}}(\beta_{\mathrm{mrl}}L_{\mathrm{mrl}}+\alpha_{\mathrm{attn}}L_{\mathrm{att}})$, với task là SimCSE hoặc Matryoshka InfoNCE. Loss weights ramp theo steps và attention loss có thể cách vài steps. Gradient từ KD đi về student và trainable projections khi notebook khai báo chúng, teacher frozen. Output là encoder có thể lấy prefix.
4. **Thực nghiệm và gần GR2.** Repo ghi BGE-M3/Qwen3/LLM2Vec và TinyBERT/BERT, eval classification, pair, STS, ID/OOD. So EMO, MinED, DSKD, CDM, MRL, ESE. Publisher xác nhận nhóm thí nghiệm, chi tiết đầy đủ sau paywall. SUGAR/MIPIC đã rất gần việc học prefix. SAMD còn trực tiếp đặt prefix KD trong cross-tokenizer embedding compression. I: chỉ đổi lượng chiều hoặc thêm token CKA vào GR2 chưa tách được khỏi prior này. [Publisher preview và Figure 1](https://link.springer.com/article/10.1007/s10994-026-07076-0), [README objective và evaluation](https://github.com/Thang1703hrsh/SAMD)

## 9. DWA-KD — Chọn token mà teacher chắc và student cần giúp

**Bài toán.** Train một compact LLM tạo câu trả lời. Tại token tiếp theo, teacher có hàng logits chiều $|V_t|$, student có hàng chiều $|V_s|$. Nếu hai bên chọn tokenizer khác nhau thì vừa lệch token ID vừa lệch vị trí. DWA-KD xử lý **target weights và sequence alignment** riêng. [Findings EACL 2026](https://aclanthology.org/2026.findings-eacl.181/), [full text §3–4](https://arxiv.org/html/2602.21669v1)

1. Prompt và response qua hai tokenizer → cross-model mapping theo hướng teacher→student và student→teacher. Khi đã có hai phân phối trong cùng vocab mới tính KL theo từng vị trí. Ví dụ một hàng student-space có $p_s=(.4,.3,.3)$, mapped teacher $p_{t\to s}=(.9,.05,.05)$. Student uncertainty cao, teacher peak .9, nên hàng này đáng nhận KD hơn hàng mà cả hai đã rất chắc cùng đáp án.
2. Ở student space, đặt $w_s=H(p_s)\max p_{t\to s}$. Ở teacher space, đặt $w_t=1-H(p_t)/\log|V_t|$. Paper scale weights cho tổng bằng chiều dài sequence. $L_{W\text{-}KD}=\sum_iw_{s,i}KL(p_{t\to s,i}\|p_{s,i})+\sum_jw_{t,j}KL(p_{t,j}\|p_{s\to t,j})+L_{CE}^{t\to s}$. Gradient từ KL đi qua student và mapping khả vi. Tính weight từ student distribution mở thêm nhánh gradient nếu implementation giữ nó trong graph. Không đọc “uncertainty weighting” rồi mặc định có hay không detach.
3. Tại embedding layer và last hidden layer, tạo cosine cost $[S,T]$ cho mọi student–teacher token pair. Soft-DTW tính giá của các alignment paths giữ thứ tự chuỗi, với penalty ngoài vùng gợi ý bởi cross-attention. Ví dụ “bio marker” ở một model và “biomarker” ở model kia có thể đi qua nhiều ô gần nhau. Cộng $L=\lambda_{\mathrm{CE}}L_{\mathrm{CE}}+\lambda_{W\mathrm{KD}} L_{W\mathrm{KD}}+\lambda_{\mathrm{DTW}}L_{\mathrm{DTW}}$. Student decoder cuối cùng tự sinh text.
4. Paper so Qwen→GPT-2/OPT và Mistral→TinyLlama trên instruction following, audit riêng token weights và adaptive band. **Liên hệ GR2.** Ý tưởng bớt tin teacher thiếu tự tin đã có. Max probability trên vocabulary ở một token và câu hỏi “teacher có đúng tài liệu evidence trong một candidate set không” cho hai biến đích khác nhau. [Full text §3–4](https://arxiv.org/html/2602.21669v1), [mã tác giả](https://github.com/chiiipk/dwa-kd)

## 10. SRA và MTA — Chọn span chung và chọn span theo layer

### SRA

Input có cùng phần text nhưng mỗi model cắt mảnh từ khác nhau. SRA match common spans bằng LCS, pool từng nhóm token theo attention, thành $C_s\in\mathbb R^{M\times d_s}$, $C_t\in\mathbb R^{M\times d_t}$. Với “biomarker”, nếu student chia “bio” và “marker” có weights .2/.8, thì $C_s=.2h_{\mathrm{bio}}+.8h_{\mathrm{marker}}$ cho span đó. Teacher có thể chỉ cần một hàng.

CoM tables đi vào ba so sánh. $L_{\mathrm{cos}}$ giảm cosine distance từng hàng sau projection $W$, có teacher salience weights. $L_{\mathrm{geo}}$ giảm squared difference của cosine relationships giữa các span pairs, pattern $M\times M$. LM heads biến CoM thành logits rồi giữ vocab giao nhau $V_\cap$, thành bảng $M\times |V_\cap|$ để tính KL theo span. $L=\alpha L_{CE}+(1-\alpha)(L_{\mathrm{cos}}+\lambda L_{\mathrm{geo}}+L_{\mathrm{span\ KL}})$. Gradient về student hidden states, LM head và projector qua các nhánh khả vi. Span matching và teacher targets làm dữ liệu cho các nhánh này. Output là causal student.

SRA học trên Dolly-15k, đánh giá Dolly/S-NI/VicunaEval/DialogSum/SelfInst, lấy trung bình năm seeds, có comparison với ALM. Thay đơn vị token bằng span đã có bằng chứng method đầy đủ ở đây. [ACL 2026](https://aclanthology.org/2026.acl-long.1522/), [full text Fig. 2, Eq. 5–12, §4](https://arxiv.org/html/2605.01205v1)

### MTA

Input prompt+response → ở layer nông tách “red”, “cat”, “sits”; ở layer sâu dùng “red cat” và verb phrase “sits near the door”. Với $M_l$ spans ở layer $l$, attention-weighted pool tạo $[M_l,d_s]$, $[M_l,d_t]$ cho student và teacher layer được ghép. Dynamic Structural Alignment phạt $\sum_{i<j} w_iw_j[d_s(i,j)-d_t(i,j)]^2$ theo các pairs, với $d$ là cosine distance và $w$ lấy từ teacher. Hidden alignment chiếu token student từ $d_s$ lên $d_t$, dùng weighted $1-\cos$. Cộng hai term vào base KD như FDD/DistiLLM/DistiLLM-2. Gradient làm đổi các lớp encoder/decoder student được loss sử dụng và projection; tokenizer và parser quyết định units trước loss.

Kết quả đánh giá GPT-2 và Qwen pairs, instruction generation ở Dolly/SelfInst/Vicuna/S-NI và ablate cấu hình spans/loss. Phạm vi paper hỗ trợ framework cùng tokenizer. I: sửa depth-wise units theo salience/hierarchy đã có trước khi mang ý tưởng sang một compact retriever. [ACL 2026](https://aclanthology.org/2026.acl-long.1507/), [full text Eq. 8–14, Table 2](https://arxiv.org/html/2605.01374v1)

## 11. Vietnamese-English Cross-Lingual Retrieval — Dạy quan hệ query–document

Input có query Việt/Anh và tài liệu truy xuất tương ứng → tạo bản dịch hai phía, lọc và dedup → lấy positives từ labels và hard negatives → dùng BGE-M3 encode câu/doc → xếp theo similarity. Training bổ sung query–translation alignment và đối xứng cả query lẫn doc. Ví dụ “Khi nào được hưởng bảo hiểm?” và bản dịch Anh nên cho hướng embedding gần nhau để cùng tìm ra văn bản luật phù hợp khi corpus ở tiếng khác. Một batch $B$ pairs encode ra $Q,D\in\mathbb R^{B\times d}$; illustrative task InfoNCE lấy $Q D^\top\in\mathbb R^{B\times B}$ và hướng loss về hai nhánh encoder. Với thêm các hard negatives, số cột vượt $B$. Paper định nghĩa auxiliary loss và nhiều positive roles trong §4; không phải mỗi pair dịch làm một teacher score.

Tác giả dựng VNLAWQC và VNSYNLAWQC, thêm QA domain chung, đánh giá hai hướng ngôn ngữ. Liên quan gần ở phần *supervised retrieval*, so ba bước candidate data, positives và objective trước khi khẳng định lợi ích của KD. Đây là lý do giữ các điều kiện đó giống nhau giữa các phương pháp GR2. [NAACL 2025, §3–4](https://aclanthology.org/anthology-files/pdf/naacl/2025.naacl-short.12.pdf)

## Dùng các đối chiếu này khi bảo vệ

- TALAS điều chỉnh **đưa target vào layer nào** và **update ra sao**. EMO và MoL điều chỉnh **teacher/student token và layer correspondence**. HieRD điều chỉnh **đơn vị semantic group**. PGA-KD lọc **batch teacher geometry** dựa trên phổ. SUGAR, MIPIC và SAMD nhắm **nested prefixes**, với MIPIC còn học theo depth. Các bước này khác với việc đề xuất một đối tượng đánh giá cụ thể là lưu giữ thứ hạng của **evidence documents** khi nén retriever.
- So sánh “teacher văn bản khác student ở một số claim” cần matched control và kiểm tra nearest work về candidate selection, ranking KD, target trust và training-aware compression ngoài nhóm. Bằng chứng của lab cho thấy alignment có nhiều đơn vị, và PGA-KD Table 5 cho thấy filtering phụ thuộc task. Evidence nào quan trọng với SciFact, tín hiệu có lặp lại qua split/seed/teacher và có giúp student hay không là những câu hỏi thực nghiệm.
- EMO/MIPIC đã chọn token salient, HieRD đã cân theo teacher relevance, DWA-KD đã cân bằng confidence/uncertainty, và PGA-KD đã loại tín hiệu phổ. Tên “selective”, “importance-aware”, “adaptive” hay “geometry-aware” chỉ mô tả kỹ thuật. Tính mới phải đặt ở biến đo, thông tin dùng để ra quyết định, matched comparator và kết quả bác bỏ được.

