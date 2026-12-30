# Recovery after structural pruning

Can a smaller Transformer recover the decisions it loses after layer removal while keeping the ones it already gets right? This project studies RoBERTa on MNLI using knowledge distillation (KD) and selective representation matching.

[Research report](reports/report.pdf) · [Model architecture](figures/Architecture.png) · [Training pipeline](figures/Training.png)

## Main experiment

The six-layer student learns from labels and teacher predictions. Repair pulls its representation toward an eight-layer reference on missed examples where both larger models are correct. Guard keeps it close to its starting representation on examples it already gets right.

Mean accuracy on the same 3,000 held-out MNLI pairs across three seeds:

| Model or recovery method | Accuracy |
|---|---:|
| 12-layer reference | 82.60% |
| 8-layer reference | 82.22% |
| 6-layer starting point | 76.60% |
| Continued KD | 77.61% |
| KD with Repair + Guard | 77.61% |
| Repair + Guard with per-example gap targets | 76.19% |
| Repair + Guard with a mean gap target | 76.24% |

Selective matching tied continued KD on average. Both gap penalties reduced accuracy relative to continued KD.

## Verification

Run `python results/verify.py` with Python 3 to check accuracy and count corrected and newly introduced errors against the saved summaries. No GPU or extra packages are needed.

## Repository

- [Retrieval](retrieval/), [SciFact experiments](GR2_Work/) and [diagnostics](GR2_NEXT_RESEARCH/) cover the initial retrieval and index compression studies.
- [Survey](survey/) and [related work](encoder/recovery/SURVEY.md) document the literature review.
- [Encoder](encoder/) contains layer removal, supervised recovery and KD experiments. [Final experiments](encoder/recovery/RECOVERY_V11/) include the loss functions and paired runs in `FINAL_PAIR.py`.
- [Results](results/) contains predictions keyed by hashed IDs, training logs and summaries. [Figures](figures/) includes editable diagrams.

Training requires the datasets and model checkpoints separately. Earlier experiment notes describe the original local setup. Some instructions are in Vietnamese.
