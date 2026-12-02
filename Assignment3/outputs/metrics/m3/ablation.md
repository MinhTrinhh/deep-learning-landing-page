| Configuration | Val macro-F1 | Test acc. | Test macro-F1 | Δ test macro-F1 vs. improved |
|---|---|---|---|---|
| Improved (gated, λ=0, p=0.3) | 82.58 ± 0.21 | 83.62 ± 0.26 | 81.94 ± 0.25 | +0.00 |
| – modality dropout (λ=0, p=0) | 81.73 ± 0.30 | 82.98 ± 0.15 | 81.29 ± 0.25 | -0.65 |
| Plain gated fusion (λ=0, p=0) | 81.73 ± 0.30 | 82.98 ± 0.15 | 81.29 ± 0.25 | -0.65 |
| Gate -> concatenation (M2 concat) | 81.06 ± 0.23 | 82.45 ± 0.25 | 80.79 ± 0.23 | -1.15 |
| Gate -> late fusion (no joint training) | 83.52 ± 0.23 | 84.82 ± 0.20 | 83.10 ± 0.31 | +1.17 |
| Image removed: text only | 82.66 ± 0.32 | 83.65 ± 0.24 | 82.04 ± 0.31 | +0.11 |
| Text removed: image only | 46.07 ± 0.17 | 48.61 ± 0.33 | 46.26 ± 0.21 | -35.68 |
