# Bicep Curl Model Training Report

## Preprocessing & Feature Extraction
- **Pose Model**: `models/pose_landmarker_lite.task` (`RunningMode.VIDEO`, initialized once).
- **Selected Camera Viewpoint**: `front` (`48` deduplicated videos across `24` participants; `sample_stride=2` at `7.5 FPS`).
- **Required Landmarks**: `LEFT_SHOULDER`, `RIGHT_SHOULDER`, `LEFT_ELBOW`, `RIGHT_ELBOW`, `LEFT_WRIST`, `RIGHT_WRIST`, `LEFT_HIP`, `RIGHT_HIP`.
- **Coordinate Normalization**: Pixel-aspect-ratio corrected `(x*W, y*H)`, mid-hip centered, scaled by `max(shoulder_width, torso_height)`.
- **Extracted Features**: `18` chronological per-frame features (elbow angles, upper-arm angles, normalized elbow displacement, shoulder elevation/tilt, torso inclination/lateral lean/z-lean, visibility) resampled to `64` steps for GRU; `93` video-level statistical & angular-velocity features for Random Forest.

## Participant-Wise Dataset Splitting
- **Train**: `16` participants (`subject_003, subject_004, subject_005, subject_006, subject_007, subject_008, subject_011, subject_013, subject_015, subject_016, subject_018, subject_020, subject_021, subject_022, subject_024, subject_026`), `32` videos (`{'CORRECT': 16, 'INCORRECT': 16}`)
- **Validation**: `4` participants (`subject_009, subject_010, subject_012, subject_017`), `8` videos (`{'CORRECT': 4, 'INCORRECT': 4}`)
- **Test**: `4` participants (`subject_001, subject_002, subject_014, subject_019`), `8` videos (`{'CORRECT': 4, 'INCORRECT': 4}`)
- **Normalization Fit Scope**: `StandardScaler` (RF) and `(seq_mean, seq_std)` (GRU) fitted strictly on `train`.

## Random Forest Configuration & Results
- **Training Duration**: `25.784s` (`36` inner 4-fold `StratifiedGroupKFold` trials)
- **Best Parameters**: `{'n_estimators': 100, 'max_depth': 2, 'min_samples_leaf': 2, 'max_features': 'sqrt', 'class_weight': 'balanced_subsample', 'random_state': 42}`
- **Inner CV Macro F1**: `0.604` | **Validation Accuracy / Macro F1**: `0.75` / `0.75`

## PyTorch GRU Configuration & Results
- **Architecture**: `BicepCurlGRUClassifier` (`input_size=18`, `hidden_size=32`, `num_layers=2`, `dropout=0.3`, LayerNorm + last/mean pooling)
- **Training Setup**: Adam (`lr=0.001`, `weight_decay=1e-3`), class-weighted `CrossEntropyLoss`, gradient clip `1.0`, early stopping (`patience=25`)
- **Training Duration**: `8.854s` on `cpu` | **Best Epoch**: `43 / 68`
- **Validation Accuracy / Macro F1**: `0.875` / `0.873`
- **Loss Curve**: `reports/BicepCurl/gru_loss_curve.png`

## Model Selection
- **Selected Model**: `BicepCurlGRUClassifier` (`models/bicep_curl_gru.pth`)
- **Reason**: PyTorch GRU outperformed Random Forest on held-out validation (macro F1 0.8730 vs 0.7500).
