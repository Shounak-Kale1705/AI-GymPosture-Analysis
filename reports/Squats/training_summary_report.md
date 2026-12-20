# Squat Form Training Summary Report

## 1. Dataset Inspection Summary (`Fitness-7` Squat Subset)
- **Dataset Location**: `data/raw/Fitness7/Dataset Exercise-wise/squat/`
- **Total Squat Videos Inspected**: `150` `.mp4` files at `15.0` FPS (`123`–`580` frames, median `462`)
- **Raw Class Distribution**: `75` `good` (`CORRECT`) / `75` `bad` (`INCORRECT`) (`25` `side`, `25` `front`, `25` `diagonal` per class)
- **Corrupted / Unreadable Videos**: `0`
- **Participant Count**: `25` unique IDs (`subject_001`–`subject_024`, `subject_026`; `subject_025` absent)
- **Data Integrity Exclusions**:
  - `6` files (`3` MD5 pairs) excluded due to conflicting `good`/`bad` labels on byte-identical videos (`subject_003` diagonal, `subject_023` side, and `subject_015` good side vs. `subject_026` bad side).
  - `2` files (`subject_006` good/bad side) excluded as exact MD5 duplicates of `subject_005` side videos.
- **Usable Clean Side-View Squat Videos**: `44` (`22` `CORRECT`, `22` `INCORRECT`, across `23` unique participants).

## 2. Preprocessing & Cycle Segmentation Summary
- **Pose Estimator**: `MediaPipe PoseLandmarker` (`models/pose_landmarker_lite.task`, `RunningMode.VIDEO`).
- **Videos Yielding Valid Cycles**: `42` of `44` (`2` videos excluded for having zero reliable segmented cycles).
- **Anatomical Glitch Filtering**: Cycles with MediaPipe skeleton inversions (shoulder below hip or ankle above hip) were excluded, yielding **`493` clean squat cycles** (`246` `CORRECT`, `247` `INCORRECT`).
- **Sequence & Feature Shapes**:
  - Temporal sequences: `(493, 32, 14)` (chronologically resampled to `32` frames × `14` normalized pose/angle features).
  - Tabular summary features: `(493, 78)`.
- **Participant-Independent Splits** (`splits.json`):
  - **Train**: `16` participants, `30` videos, `357` cycles (`178 CORRECT`, `179 INCORRECT`)
  - **Validation**: `3` participants, `6` videos, `77` cycles (`39 CORRECT`, `38 INCORRECT`)
  - **Test**: `4` participants, `6` videos, `59` cycles (`29 CORRECT`, `30 INCORRECT`)

## 3. Model Training & Evaluation Results

| Model | Split | Accuracy | Macro Precision | Macro Recall | Macro F1 | INCORRECT Recall | CORRECT Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest (`max_depth=3, min_samples_leaf=5, n_estimators=150`) | Validation | `0.7273` | `0.7312` | `0.7281` | `0.7265` | `0.7895` | `0.6667` |
| Random Forest | Held-Out Test | `0.5763` | `0.6179` | `0.5810` | `0.5426` | `0.3000` | `0.8621` |
| PyTorch GRU (`hidden=48, layers=2, best_epoch=2`) | Validation | `0.6494` | `0.6769` | `0.6518` | `0.6374` | `0.8421` | `0.4615` |
| PyTorch GRU | Held-Out Test | `0.4576` | `0.4570` | `0.4598` | `0.4499` | `0.3333` | `0.5862` |

- **Selected Model**: `RandomForestClassifier` saved at `models/squat_form_classifier.joblib` (with metadata in `models/squat_model_metadata.json`).
- **Selection Basis**: Highest held-out validation macro F1 (`0.7265`) and accuracy (`0.7273`).

## 4. Known Limitations
1. **Weakly Supervised Cycle Labels**: Cycle labels are inherited from Fitness-7 video-level `good`/`bad` labels rather than rep-by-rep human annotations.
2. **Small Participant Sample**: Only `23` clean side-view participants (`3` validation, `4` test), so per-subject variability strongly affects held-out metrics.
3. **2D Side-View Constraint**: Models are trained exclusively on `side`-view videos; frontal-plane issues (such as knee valgus) are not captured, and the webcam user must stand in side profile.
4. **Domain Shift**: Fitness-7 clips are `15.0` FPS portrait videos; live desktop webcams differ in aspect ratio, FPS, lens, and lighting.
5. **Conservative Clinical Caution**: On the `4`-subject test split, `INCORRECT` recall dropped to `0.3000` (`9/30`), demonstrating that the trained classifier should be treated as an experimental baseline and further validated on live webcam recordings before relying on it in production.
