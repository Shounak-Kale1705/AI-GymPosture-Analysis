# Bicep Curl Posture Classification Evaluation Report

- **Selected Model**: `BicepCurlGRUClassifier` (`models/bicep_curl_gru.pth`)
- **CSV Export**: `reports/BicepCurl/posture_metrics.csv`
- **Charts**: `confusion_matrix.png`, `gru_loss_curve.png`, `class_distribution.png`, `model_comparison.png`

## Held-Out Participant Evaluation Comparison

| Model | Split | Accuracy | Balanced Acc | Macro Prec | Macro Rec | Macro F1 | INCORRECT Recall | CORRECT Recall | Confusion Matrix `[INC, COR]` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Random Forest | `val` | 0.7500 | 0.7500 | 0.7500 | 0.7500 | 0.7500 | 0.7500 | 0.7500 | `[[3, 1], [1, 3]]` |
| Random Forest | `test` | 0.3750 | 0.3750 | 0.3667 | 0.3750 | 0.3651 | 0.5000 | 0.2500 | `[[2, 2], [3, 1]]` |
| PyTorch GRU | `val` | 0.8750 | 0.8750 | 0.9000 | 0.8750 | 0.8730 | 1.0000 | 0.7500 | `[[4, 0], [1, 3]]` |
| PyTorch GRU | `test` | 0.3750 | 0.3750 | 0.3667 | 0.3750 | 0.3651 | 0.5000 | 0.2500 | `[[2, 2], [3, 1]]` |

## Known Limitations & Honest Assessment
- **Small Held-Out Sample Size**: Validation (`n=8` videos, `4` participants) and Test (`n=8` videos, `4` participants) are small; single-video flips change accuracy by `12.5%`.
- **Generalization Gap on Test Split**: While GRU reached `0.8750` on validation (and RF `0.7500`), both scored `0.3750` on the `4`-subject test split, showing overfitting (`train=1.000`) on only `32` video-level training samples.
- **Video-Level Weak Labels**: Fitness-7 does not provide per-repetition or per-frame ground truth.
- **Front-View Depth Compression**: Forward/backward sagittal torso lean relies on MediaPipe `z` depth and vertical torso shifts rather than a true side profile.
