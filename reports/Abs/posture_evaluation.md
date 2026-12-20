# Abs Posture Classification Evaluation Report

- **Movement**: Standing Lateral Side Bends (Oblique Crunches) (`front` view)
- **Extracted Cycles**: `582` across `46` clean videos (`0` excluded)
- **Selected Model**: `ExerciseGRUClassifier` -> `models/abs_gru.pth`

| Model | Split | Accuracy | Balanced Acc | Macro F1 | INCORRECT Recall | CORRECT Recall |
|---|---|---:|---:|---:|---:|---:|
| Random Forest | val | 0.5663 | 0.5691 | 0.5423 | 0.8049 | 0.3333 |
| Random Forest | test | 0.5088 | 0.5088 | 0.5082 | 0.4737 | 0.5439 |
| PyTorch GRU | val | 0.7952 | 0.7965 | 0.7933 | 0.9024 | 0.6905 |
| PyTorch GRU | test | 0.4561 | 0.4561 | 0.4519 | 0.3684 | 0.5439 |

## Test Confusion Matrices (`[[TN, FP], [FN, TP]]`)
- Random Forest: `[[27, 30], [26, 31]]`
- PyTorch GRU: `[[21, 36], [26, 31]]`