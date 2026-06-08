# Module A Formal Experiment Summary

## Setup

- Data: FinTabNet.c 50-table subset.
- Weak-labeled cells: 3,055.
- Model: Char-CNN + MLP financial semantic role classifier.
- Labels: `header`, `item`, `amount`, `total`, `unit`, `other`.
- Split: by `table_id` / `image_id`, avoiding cell-level leakage across tables.
- Training: up to 30 epochs with early stopping on validation Macro-F1.
- Optimizer: Adam.
- Loss: class-weighted cross entropy.

## Weak Label Distribution

| Role | Count |
|---|---:|
| header | 344 |
| item | 413 |
| amount | 1,534 |
| total | 84 |
| unit | 45 |
| other | 635 |

## Feature Ablation

| Method | Accuracy | Macro-F1 | Weighted-F1 | Best Epoch |
|---|---:|---:|---:|---:|
| Text only DL | 0.981846 | 0.975947 | 0.982148 | 19 |
| Text + Position DL | 0.986384 | 0.981227 | 0.986274 | 7 |
| Text + Geometry DL | 0.978820 | 0.978443 | 0.978904 | 13 |
| Full A DL | 0.984871 | 0.981523 | 0.984936 | 12 |

## Full A Per-Class Test Metrics

| Role | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| header | 0.932203 | 0.932203 | 0.932203 | 59 |
| item | 0.954955 | 0.990654 | 0.972477 | 107 |
| amount | 1.000000 | 0.990937 | 0.995448 | 331 |
| total | 1.000000 | 1.000000 | 1.000000 | 20 |
| unit | 1.000000 | 1.000000 | 1.000000 | 7 |
| other | 0.992647 | 0.985401 | 0.989011 | 137 |

## TATR Baseline Role Prediction

- TATR predicted cells: 3,480.
- Cells with recovered text from FinTabNet.c word annotations: 2,990.
- Role output: `experiments/module_a/tatr_with_roles.json`.

| Predicted Role | Count |
|---|---:|
| header | 343 |
| item | 503 |
| amount | 1,768 |
| total | 100 |
| unit | 43 |
| other | 723 |

## Interpretation

Full A achieves the best Macro-F1, which is the preferred headline metric because the role classes are imbalanced. Text + Position gives the highest Accuracy and Weighted-F1, mainly because the majority classes dominate those metrics. The results support the claim that text, position, and geometry are all useful for financial semantic role classification, with the full fused model giving the strongest class-balanced performance.

