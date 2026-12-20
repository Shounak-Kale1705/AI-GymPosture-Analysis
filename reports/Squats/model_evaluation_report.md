# Squat Form Classifier Evaluation Report

- **Selected Model (by Validation Performance)**: `RandomForestClassifier` (`models/squat_form_classifier.joblib`)
- **Selection Criterion**: Held-out validation (macro F1, INCORRECT-class recall, accuracy)

## Participant-Independent Dataset Splits

| Split | Participants | Videos | Rep Cycles | Class Distribution |
| --- | ---: | ---: | ---: | --- |
| `train` | 16 (`subject_002, subject_003, subject_009, subject_010, subject_012, subject_013, subject_014, subject_015, subject_016, subject_017, subject_018, subject_019, subject_020, subject_021, subject_022, subject_024`) | 30 | 357 | `{'CORRECT': 178, 'INCORRECT': 179}` |
| `val` | 3 (`subject_007, subject_008, subject_011`) | 6 | 77 | `{'CORRECT': 39, 'INCORRECT': 38}` |
| `test` | 4 (`subject_001, subject_004, subject_005, subject_026`) | 6 | 59 | `{'CORRECT': 29, 'INCORRECT': 30}` |

## Validation vs. Held-Out Test Comparison

| Model | Split | Accuracy | Macro Precision | Macro Recall | Macro F1 | INCORRECT Precision | INCORRECT Recall | CORRECT Precision | CORRECT Recall | Confusion Matrix `[INC, COR]` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Random Forest | `val` | 0.7273 | 0.7312 | 0.7281 | 0.7265 | 0.6977 | 0.7895 | 0.7647 | 0.6667 | `[[30, 8], [13, 26]]` |
| Random Forest | `test` | 0.5763 | 0.6179 | 0.5810 | 0.5426 | 0.6923 | 0.3000 | 0.5435 | 0.8621 | `[[9, 21], [4, 25]]` |
| PyTorch GRU | `val` | 0.6494 | 0.6769 | 0.6518 | 0.6374 | 0.6038 | 0.8421 | 0.7500 | 0.4615 | `[[32, 6], [21, 18]]` |
| PyTorch GRU | `test` | 0.4576 | 0.4570 | 0.4598 | 0.4499 | 0.4545 | 0.3333 | 0.4595 | 0.5862 | `[[10, 20], [12, 17]]` |

## Key Limitations & Generalization Caveats
- **Small sample size**: Side-view clean subset contains limited participants across train/val/test.
- **Weakly supervised segment labels**: Repetition cycles inherit the parent video's `good`/`bad` label; an individual clean rep inside a `bad` video (or vice versa) introduces label noise.
- **Viewpoint constraint**: Trained exclusively on side-view squat videos (`side`); front or diagonal webcam angles are out-of-distribution.
- **Domain shift**: Fitness-7 clips are 15 FPS portrait videos; live webcams may differ in resolution, frame rate, lighting, and camera lens distortion.
