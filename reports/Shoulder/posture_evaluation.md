# Shoulders Posture Classification Evaluation Report

- **Movement**: Dumbbell Overhead Shoulder Press (`front` view)
- **Extracted Cycles**: `533` across `49` clean videos (`0` excluded)
- **Selected Model**: `RandomForestClassifier` -> `models/shoulder_form_classifier.joblib`

| Model | Split | Accuracy | Balanced Acc | Macro F1 | INCORRECT Recall | CORRECT Recall |
|---|---|---:|---:|---:|---:|---:|
| Random Forest | val | 0.6829 | 0.6615 | 0.6411 | 0.3684 | 0.9545 |
| Random Forest | test | 0.6190 | 0.6205 | 0.6188 | 0.6410 | 0.6000 |
| PyTorch GRU | val | 0.6829 | 0.6597 | 0.6339 | 0.3421 | 0.9773 |
| PyTorch GRU | test | 0.5238 | 0.5299 | 0.5227 | 0.6154 | 0.4444 |

## Test Confusion Matrices (`[[TN, FP], [FN, TP]]`)
- Random Forest: `[[25, 14], [18, 27]]`
- PyTorch GRU: `[[24, 15], [25, 20]]`