# Layer pruning with matched training budgets

All nine cross entropy runs finished. We compared two eight-layer models with a twelve-layer model that received the same 1,000 additional updates. All three started from the same task-trained RoBERTa checkpoint. We evaluated 2,000 MNLI selection pairs from 1,896 premise groups. The official test was not used.

| Model | Start | 100 updates | 1,000 updates | Parameters | Median latency averaged across runs |
|---|---:|---:|---:|---:|---:|
| Full twelve layers | 81.50% | 82.52% | 83.32% | 124.65 M | 8.02 ms |
| First eight layers | 32.85% | 80.62% | 83.05% | 96.30 M | 5.63 ms |
| Spaced eight layers | 44.90% | 74.87% | 77.92% | 96.30 M | 5.92 ms |

The first eight layers started 12.05 percentage points behind the spaced model. They finished 5.13 points ahead, with a paired 95% interval of +3.88 to +6.39 points. Their mean difference from the continued full model was −0.27 points, with an interval of −1.10 to +0.57. This leaves open a loss greater than one point. We cannot claim equivalence. The smaller model used 22.75% fewer parameters. Timing includes tokenization and a single forward pass with batch size one. Ten measured examples per run give only a preliminary speed estimate.

## Changes in individual predictions

The original model answered 1,630 pairs correctly before additional training. Counts below are means across seeds 42, 73 and 101 relative to that fixed model.

| Model after training | Previously correct answers lost | Previous errors fixed | Correct answers retained |
|---|---:|---:|---:|
| Full twelve layers | 71.33 | 107.67 | 95.62% |
| First eight layers | 78.00 | 109.00 | 95.21% |
| Spaced eight layers | 169.67 | 98.00 | 89.59% |

Of the 78 losses for the first eight layers, 33 also occurred in the continued full model and 45 occurred only in the smaller model on average. Conversely, the smaller model kept 38.33 originally correct answers that the continued full model lost. Individual changes cannot be attributed to pruning alone.

| Label or length | Full twelve | First eight | Spaced eight |
|---|---:|---:|---:|
| Contradiction | 86.46% | 85.98% | 80.83% |
| Entailment | 84.49% | 83.05% | 83.36% |
| Neutral | 78.84% | 79.96% | 69.46% |
| Above 64 tokens | 77.30% | 79.35% | 74.85% |

The full model also lost entailment accuracy compared with its starting score of 87.71%. The difference between the first eight layers and the continued full model was −1.43 points using unrounded scores. The longer pairs overlap with the label groups.

## Distillation experiment

For each cut, compare cross entropy with standard and teacher-correct gated distillation. Keep the original twelve-layer teacher fixed. Measure whether distillation reduces lost answers without reducing the number of errors corrected. Report both cuts, including any negative results. No distillation results are included here.

## Verification

The audit checked the archive CRC, all 9,000 logged updates, shared configuration and local code hashes, and prediction hashes, IDs, labels and logits for 28 evaluations. We reproduced all three intervals with 5,000 paired bootstrap resamples of premise groups, conditional on these runs. The sampling schedules overlap across seeds. The selection set has been used repeatedly. Training data and checkpoint weights were absent from the archive, so we could not independently replay training or verify split overlap from raw inputs. The recorded RTX 3060 stage took 4,714 seconds.

Source files are GR2_SEND_1798310250211547600.zip, audit.py and verified.json. Recompute with Python and NumPy by running python audit.py within this folder in the original v2 workspace.
