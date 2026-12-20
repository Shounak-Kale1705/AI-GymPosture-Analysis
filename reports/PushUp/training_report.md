# Push-Up Model Training Report

## 1. Preprocessing & Feature Extraction
- Extracted 438 segmented push-up cycles from 44 clean side-view videos (3 excluded).
- Temporal sequence tensor shape: `[438, 32, 14]` (14 normalized per-frame features resampled to 32 steps).
- Tabular sequence-summary shape: `[438, 78]` (78 cycle-level features).
- Weak supervision caveat: Labels on extracted push-up cycles are weak supervision inherited from video-level Fitness-7 good/bad labels, not cycle-level human annotations.

## 2. Participant-Wise Splits
| Split | Participants | Videos | Cycles | Class Distribution |
|---|---:|---:|---:|---|
| train | 15 | 28 | 310 | {'CORRECT': 183, 'INCORRECT': 127} |
| val | 3 | 6 | 55 | {'CORRECT': 32, 'INCORRECT': 23} |
| test | 4 | 7 | 73 | {'CORRECT': 43, 'INCORRECT': 30} |

## 3. Model Configurations & Training
- **Random Forest**: Grid search (36 trials) with inner `StratifiedGroupKFold`; best params `{'n_estimators': 100, 'max_depth': 3, 'min_samples_leaf': 3, 'max_features': 'sqrt', 'class_weight': 'balanced', 'random_state': 42}`; inner CV macro F1 `0.5751`; duration `26.365s`.
- **PyTorch GRU**: 2-layer GRU (`hidden_size=32`, `dropout=0.3`, Adam `lr=1e-3`, `weight_decay=1e-3`); best epoch `2` / `27`; duration `8.872s` on `cpu`.

## 4. Model Selection
- **Selected Model**: `PushUpGRUClassifier` -> `models/push_up_gru.pth`
- Reason: PyTorch GRU outperformed Random Forest on held-out validation (macro F1 0.9436 vs 0.5140, INCORRECT recall 0.9130 vs 0.9565).