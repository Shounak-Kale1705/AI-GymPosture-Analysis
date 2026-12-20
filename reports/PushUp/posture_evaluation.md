# Push-Up Posture Classification Evaluation Report

## Model Comparison (Held-Out Validation & Test)
| Model | Split | Accuracy | Balanced Acc | Macro Prec | Macro Rec | Macro F1 | INCORRECT Recall | CORRECT Recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | val | 0.5455 | 0.6033 | 0.6836 | 0.6033 | 0.5140 | 0.9565 | 0.2500 |
| Random Forest | test | 0.6301 | 0.5752 | 0.6244 | 0.5752 | 0.5550 | 0.2667 | 0.8837 |
| PyTorch GRU | val | 0.9455 | 0.9409 | 0.9470 | 0.9409 | 0.9436 | 0.9130 | 0.9688 |
| PyTorch GRU | test | 0.4658 | 0.4407 | 0.4384 | 0.4407 | 0.4388 | 0.3000 | 0.5814 |

## Confusion Matrices (Test Set)
- Random Forest: `[[8, 22], [5, 38]]` (rows=true `[INCORRECT, CORRECT]`, cols=pred)
- PyTorch GRU: `[[9, 21], [18, 25]]`

## Visualizations
- `reports/PushUp/confusion_matrix.png`
- `reports/PushUp/gru_loss_curve.png`
- `reports/PushUp/class_distribution.png`
- `reports/PushUp/model_comparison.png`

## Known Limitations
- Weak supervision: cycle labels are inherited from Fitness-7 video-level good/bad tags.
- Small participant sample size (3–4 participants in val/test splits can cause variance across splits).
- Side-profile viewpoint requirement: webcam users must perform push-ups in side profile.