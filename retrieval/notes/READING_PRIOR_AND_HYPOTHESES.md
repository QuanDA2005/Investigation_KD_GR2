# Prior works phải kiểm tra trước khi tuyên bố research gap

- TALAS (ACL 2026): https://aclanthology.org/2026.acl-long.1509/
- EMO (EMNLP 2025): https://aclanthology.org/2025.emnlp-main.385/
- ADAM: Dense Retrieval Distillation with Adaptive Dark Examples (Findings ACL 2024): https://aclanthology.org/2024.findings-acl.692/
- Gradient Surgery / PCGrad (NeurIPS 2020): https://proceedings.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html
- Teaching Dense Retrieval Models to Specialize with Listwise Distillation and LLM Data Augmentation (2025): https://arxiv.org/abs/2502.19712
- Matryoshka Representation Learning (NeurIPS 2022): https://proceedings.nips.cc/paper_files/paper/2022/hash/c32319f4868da7613d78af9993100e42-Abstract-Conference.html
- SMEC: Rethinking Matryoshka Representation Learning for Retrieval Embedding Compression (EMNLP 2025): https://aclanthology.org/2025.emnlp-main.1332/
- MIPIC (ACL 2026 Findings): https://aclanthology.org/2026.findings-acl.676/
- SUGAR (EMNLP 2026): https://aclanthology.org/2026.emnlp-main.228/

## Câu hỏi đối chiếu

1. Teacher signal: logits, rank distribution, attention matrix, intermediate states hay sentence embeddings?
2. Candidate construction: random/dense/BM25, dark negatives, cross-encoder rescoring? Nếu proposal chỉ dùng confidence gate, ADAM là nearest prior.
3. Objective: MSE/InfoNCE/KL/pairwise rank/CKA/OT? Thêm loss nào không có problem chứng minh thì không đủ.
4. Optimizer: gradient conflict có đo thực không, hay chỉ thấy gradient cosine âm trong một batch?
5. Compression target: model params, encoder FLOPs, latency, vector index bytes, RAM, ANN overhead? Phải chọn một primary constraint.
6. Fairness: same training budget, device, seeds, data, model, inference behavior, external test?
7. Generalization: benefit persist across domains/hard queries, or only SciFact custom dev?

**Không dùng tài liệu này để tự tuyên bố các problems chưa từng được giải quyết.** Đây là checklist để tìm và bác bỏ novelty assumptions.
