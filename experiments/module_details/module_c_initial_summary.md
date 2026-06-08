# Module C Initial Summary

## Purpose

Module C is a lightweight complex-header refinement module built after Module A. It does not retrain TATR. Instead, it reads TATR cells with Module A roles and adds header/spanning attributes:

- `is_column_header`
- `header_level`
- `colspan`
- `col_start`
- `col_end`
- `has_spanning_evidence`

The current version focuses on column header region detection and simple colspan inference.

## Inputs

- TATR + Module A output: `experiments/module_a/tatr_with_roles.json`
- GT reference: `data/FinTabNet.c/annotations/gt_test_converted.json`
- TATR raw objects used as evidence:
  - `table column`
  - `table column header`
  - `table spanning cell`

## Method

Header rows are inferred by combining:

1. Module A roles, especially `role=header` and `role=unit`.
2. TATR raw `table column header` objects.
3. Row-level role distribution, excluding rows dominated by `amount`, `item`, or `total`.

Colspan is estimated by counting how many detected column centers are covered by a header/spanning cell bbox.

## Outputs

- Refined JSON: `experiments/module_c/header_refined_predictions.json`
- Summary: `experiments/module_c/header_refinement_summary.json`
- Metrics: `experiments/module_c/header_metrics.csv`
- Per-table metrics: `experiments/module_c/header_metrics_by_table.csv`
- Visualizations: `figures/module_c_headers/`

## Initial Result

| Metric | Value |
|---|---:|
| Header Precision | 0.891473 |
| Header Recall | 0.898438 |
| Header F1 | 0.894942 |
| Header TP | 460 |
| Header FP | 56 |
| Header FN | 52 |
| Colspan Accuracy | 0.544068 |
| Colspan Evaluated Cells | 590 |

## Interpretation

The first usable version of Module C can identify column-header cells with a relatively strong F1 score of 0.895. This suggests that combining Module A semantic roles with TATR header objects is useful for locating complex financial table headers.

The current colspan accuracy is still modest at 0.544. This indicates that simple column-center coverage is not enough for reliable spanning-cell recovery. The next improvement should focus on colspan inference, especially for multi-level headers and wide spanning cells whose predicted boxes do not align perfectly with column centers.

