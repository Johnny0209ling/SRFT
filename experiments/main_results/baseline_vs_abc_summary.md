# Baseline vs Baseline + A + B + C Experiment Summary

## Setup

- Dataset: FinTabNet.c 50-table test subset.
- Baseline: local TATR-v1.1-Fin single-scale inference.
- A: Char-CNN + MLP financial semantic role classifier.
- B: MSF-B multi-scale structure fusion output.
- C: strength-preserving semantic re-ranking for header/spanning structures.

The ABC pipeline is:

```text
TATR baseline
-> B: MSF-B structure fusion
-> A: recover cell text and predict financial semantic roles
-> C: preserve raw TATR column headers and re-rank spanning candidates with A roles
```

## Main Cell-Structure Metrics

| Method | Cell Precision | Cell Recall | Cell F1 | Mean IoU | Row Pair F1 | Column Pair F1 | Pred Cells | Matched Cells |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TATR baseline | 0.859770 | 0.979378 | 0.915685 | 0.891072 | 1.000000 | 1.000000 | 3480 | 2992 |
| TATR + A + B + C | 0.907754 | 0.969558 | 0.937638 | 0.891440 | 1.000000 | 1.000000 | 3263 | 2962 |

## Interpretation

The ABC result improves the main cell-level structure quality over TATR baseline:

- Cell Precision: 0.859770 -> 0.907754
- Cell F1: 0.915685 -> 0.937638
- Mean IoU: 0.891072 -> 0.891440
- Row Pair F1 and Column Pair F1 remain 1.000000

Cell Recall decreases from 0.979378 to 0.969558. This is expected because B reduces redundant candidates and filters some cells that were still matchable to GT. Therefore, the main structural gain comes from higher precision and better overall F1, with a small recall trade-off.

## A Module Output on B Cells

- B cells: 3263.
- B cells with recovered text: 2797.
- Final ABC cells: 3263.

Predicted role distribution:

| Role | Count |
|---|---:|
| amount | 1653 |
| other | 661 |
| item | 473 |
| header | 344 |
| total | 89 |
| unit | 43 |

## Header / Spanning Comparison

| Method | Header P | Header R | Header F1 | Spanning P | Spanning R | Spanning F1 | Matched Spanning Colspan Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw B Header/Spanning Baseline | 1.000000 | 1.000000 | 1.000000 | 0.919540 | 0.919540 | 0.919540 | 1.000000 |
| TATR + A + B + C | 1.000000 | 1.000000 | 1.000000 | 0.930233 | 0.919540 | 0.924855 | 1.000000 |

## C Module Interpretation

C preserves the strong raw TATR/B column-header result, so Header F1 remains 1.000000. It uses A's financial roles to re-rank spanning-cell candidates:

- Spanning Precision: 0.919540 -> 0.930233
- Spanning Recall: 0.919540 -> 0.919540
- Spanning F1: 0.919540 -> 0.924855

This means C provides a small but measurable improvement for spanning-cell candidate quality without harming recall.

## Final Claim

Compared with TATR baseline, the integrated A+B+C pipeline improves cell-level structure quality mainly through B, adds financial semantic role information through A, and improves spanning-cell candidate precision/F1 through C. The final method is therefore stronger both in structure accuracy and in semantic interpretability.

