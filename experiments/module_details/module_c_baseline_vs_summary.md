# Module C Baseline Comparison

## Comparison Setup

Two methods are compared on the 50-table FinTabNet.c subset:

1. **Raw TATR Header/Spanning Baseline**
   - Directly uses TATR raw objects:
     - `table column header`
     - `table spanning cell`
   - Does not use Module A semantic roles.

2. **Module C: Strength-Preserving Semantic Re-ranking**
   - Preserves TATR raw `table column header` predictions because they are already highly reliable on this subset.
   - Uses Module A semantic roles only for `table spanning cell` candidate re-ranking.
   - Adds explicit fields such as `semantic_support`, `final_score`, `semantic_risk`, `colspan`, `col_start`, and `col_end`.

## Results

| Method | Header P | Header R | Header F1 | Spanning P | Spanning R | Spanning F1 | Matched Spanning Colspan Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw TATR Header/Spanning Baseline | 1.000000 | 1.000000 | 1.000000 | 0.919540 | 0.919540 | 0.919540 | 1.000000 |
| Module C: Strength-Preserving Semantic Re-ranking | 1.000000 | 1.000000 | 1.000000 | 0.930233 | 0.919540 | 0.924855 | 1.000000 |

## Module C Output Summary

| Item | Count |
|---|---:|
| Tables | 50 |
| Column-header cells | 512 |
| Cell-level colspan marks | 269 |
| Span-level annotations | 86 |
| Low-risk spans | 85 |
| Medium-risk spans | 1 |
| High-risk spans | 0 |

## Interpretation

The raw TATR column-header baseline is already perfect under the current evaluation protocol. Therefore, the final version of Module C preserves the raw TATR column-header result instead of overriding it with semantic rules. This avoids degrading a baseline component that is already strong.

For spanning cells, Module C uses Module A semantic roles as an auxiliary re-ranking signal. Compared with raw TATR, it improves precision and F1 while preserving recall:

- Spanning Precision: 0.919540 -> 0.930233
- Spanning Recall: 0.919540 -> 0.919540
- Spanning F1: 0.919540 -> 0.924855

For matched spanning cells, colspan accuracy remains 1.000000 for both methods. This means that once the correct spanning cell is retained, the current column coverage logic can infer its colspan correctly on this subset.

## Conclusion

Module C should be described as a **strength-preserving semantic re-ranking module**:

- It keeps the reliable raw TATR column-header output.
- It uses Module A semantic roles to re-rank spanning-cell candidates.
- It converts raw TATR header/spanning objects into explicit, interpretable structural fields.
- It improves spanning-cell precision and F1 without harming spanning recall.

The strongest claim is:

> Module C preserves the strong raw TATR header predictions and uses financial semantic roles from Module A to re-rank TATR spanning-cell candidates, improving Spanning Precision from 0.9195 to 0.9302 and Spanning F1 from 0.9195 to 0.9249 while maintaining Spanning Recall.

