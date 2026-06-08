# Runtime / Cost Analysis

| Method | TATR inference count | Relative cost | Cell Precision | Cell F1 | Mean IoU | Effect |
|---|---:|---:|---:|---:|---:|---|
| TATR baseline | 1x | 1.0 | 0.85977 | 0.915685 | 0.891076 | fast baseline |
| Cleaning only | 1x | 1.0 | 0.866493 | 0.919484 | 0.89065 | lightweight precision gain |
| MSF-B | 3x | 3.0 | 0.907754 | 0.937638 | 0.89144 | higher Precision/F1, higher offline cost |

MSF-B runs TATR three times for each image because it uses scales 0.85, 1.00, and 1.15. It is therefore more suitable for offline financial document processing where accuracy is more important than real-time speed. If inference speed is the primary requirement, Cleaning only can be used as a lightweight alternative.

