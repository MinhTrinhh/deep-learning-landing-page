| Model | Run | Val macro-F1 | Test acc. | Test macro-F1 | Head params | Train time (s) | Test inference, 5,915 articles (ms) |
|---|---|---|---|---|---|---|---|
| Text only (RoBERTa) | `text_roberta_mean` | 82.66 ± 0.32 | 83.65 ± 0.24 | 82.04 ± 0.31 | 407,576 | 12.2 | 2.6 |
| Image only (ViT) | `image_vit` | 46.07 ± 0.17 | 48.61 ± 0.33 | 46.26 ± 0.21 | 407,576 | 8.0 | 2.8 |
| Concat fusion (M2) | `concat_roberta_mean_vit` | 81.06 ± 0.23 | 82.45 ± 0.25 | 80.79 ± 0.23 | 802,328 | 9.5 | 3.6 |
| Late fusion (prob. average) | `late_text_roberta_mean+image_vit` | 83.52 ± 0.23 | 84.82 ± 0.20 | 83.10 ± 0.31 | 0 | 0 (no training) | – |
| Improved: gated (λ=0, p=0.3) | `gated_aux0_md0.3_roberta_mean_vit` | 82.58 ± 0.21 | 83.62 ± 0.26 | 81.94 ± 0.25 | 1,614,920 | 17.5 | 6.3 |

Values in %, mean ± std over seeds. Late fusion weight alpha on text chosen on val per seed: [0.7, 0.7, 0.75]. Improved model = best val gated run: aux weight 0, modality dropout 0.3.
