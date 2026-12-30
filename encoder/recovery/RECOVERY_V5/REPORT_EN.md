# Layer selection for RoBERTa after pruning

GR2 research progress · 29 December 2026

## 1. Problem

I study how to reduce the cost of a language model while keeping its accuracy. My model reads two sentences and predicts whether the first supports the second, contradicts it, or leaves the answer open. I remove four of the twelve Transformer blocks from RoBERTa-base. The model then has 96.30 million parameters, down from 124.65 million.

There are 495 ways to keep eight blocks in their original order. Training all of them again is expensive. My question is how much work we need to do before we can tell which choice will perform well after training.

## 2. Prior work

| Paper | Main finding | Role in this study |
|---|---|---|
| [On the Effect of Dropping Layers](https://arxiv.org/abs/2004.03844v3) | Removing the top four layers before task training gave 86.20% on MNLI, compared with 86.44% for the full model. | Keeping the first eight layers is a strong baseline. Our split and training order differ. |
| [Minitron](https://arxiv.org/abs/2407.14679v2) | The order of candidate models changed during early training. | Measure a candidate twice, immediately and after a short update. |
| [Repair Changes Which Layers to Remove](https://arxiv.org/abs/2610.30552v1) | A linear repair can change which groups of layers are best to remove. | State how we plan to repair the model before choosing a cut. |
| [Two Pitfalls of Block-Replacement Search](https://arxiv.org/html/2611.35558v4) | The authors already ranked candidates using accuracy after 100 recovery steps. The quality of the candidate pool also mattered. | This is a close precedent. We test how much a cheaper readout can tell us in an encoder. |
| [CoFi](https://aclanthology.org/2022.acl-long.107/) | Pruning and knowledge distillation can work together during training. | We measure the effect of distillation separately after removing layers. |

## 3. Method

1. I trained RoBERTa-base for 3,000 updates with cross-entropy (CE) on 40,000 examples from MNLI train. CE rewards a high probability for the true label.
2. I compared two cuts. Suffix removes blocks 9–12. Even removes blocks 2, 5, 8 and 11. The remaining blocks stay in order. The classifier initially keeps its old weights.
3. For each cut, I tested separate ways to recover. One trains only the classifier. A second trains all remaining weights with CE. A third adds knowledge distillation (KD) from the original twelve-layer model. Gated KD adds the teacher signal only on examples the teacher gets right. Every example still receives CE. Each branch starts from the newly cut model.
4. I measured accuracy on the same 2,000 internal selection examples. I also trained the uncut model for 1,000 extra CE updates as a control.

## 4. Results

| Condition | Suffix | Even |
|---|---:|---:|
| Immediately after removal | 32.85% | 44.90% |
| Classifier only, 1,000 updates | 74.68% | 64.33% |
| All weights, CE, 100 updates | 80.62% | 74.87% |
| All weights, CE, 1,000 updates | 83.05% | 77.92% |
| CE and KD, 1,000 updates | 83.17% | 78.28% |
| CE and gated KD, 1,000 updates | 83.32% | 77.90% |

The full model scored 81.50% before the extra training and 83.32% after it. The recovered scores are means over three training seeds. Immediately after removal, Even led by 12.05 percentage points. After 1,000 CE updates, Suffix led by 5.13 points. A paired 95% bootstrap interval for this final difference was 3.88 to 6.48 points across premise groups, with the training runs fixed.

Suffix initially predicted neutral for every example. I checked whether its three output scores still carried useful information. In a separate five-fold analysis, I subtracted the average score of each class estimated on the other folds. Suffix reached 54.40% and Even reached 60.65%. A linear classifier fitted to the three scores reached 60.40% and 60.95%. Both checks still ranked Even first. The original scores alone gave a poor guide to recovery in this pair.

Gated KD improved Suffix by 0.27 points over CE. Its paired interval ranged from −0.27 to +0.81 points. The matching rounded scores of gated KD and the full model do not establish equal performance. Layer choice had a larger observed effect than the choice of training loss in this experiment.

## 5. Contribution and next experiment

The main result is a measured reversal in the ranking of two cuts and a check of possible causes. A new classifier can recover part of the loss. Training the encoder as well gives a further gain. This result does not show that a short training run will always pick the best cut.

The next experiment compares eight cuts under the same training budget. It ranks them by initial accuracy, a linear classifier on frozen features, and accuracy after 100 updates. The choices are fixed before evaluation on 3,000 separate MNLI training examples with two new training schedules. The key comparisons are against the initial ranking and the fixed Suffix rule. If short training selects Suffix and ties the fixed rule, the search has added cost with no measured gain over that rule.

This report uses the completed earlier experiments and a new analysis of their predictions. Results for the eight-cut study are pending. The old selection set has been used repeatedly and the old seeds share many training batches. No official test data were used.

