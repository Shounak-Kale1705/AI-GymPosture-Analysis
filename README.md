# AI-Based Gym Posture Correction and Repetition Counting System

A local, real-time computer vision and machine learning application built with Python, OpenCV, NumPy, MediaPipe Pose Landmarker, scikit-learn, and PyTorch. It captures live webcam video, extracts 33 human body landmarks, evaluates exercise posture, and increments the repetition counter **only** when a complete repetition is performed with acceptable form and reliable landmark visibility.

---

## 1. Project Description

- **Supported Live Exercises**:
  - **Squats (`1`)**: Evaluated via the trained Fitness-7 **Random Forest** sequence classifier (`models/squat_form_classifier.joblib`) integrated into `posture_analysis.py`, with automatic **rule-based fallback** if the model artifact is unavailable or fails to load.
  - **Bicep Curls (`2`)**: Dual-arm **front-view** tracking with the trained Fitness-7 **PyTorch GRU** classifier (`models/bicep_curl_gru.pth`) integrated into `posture_analysis.py` (with **rule-based fallback**), plus independent left-arm and right-arm 5-phase repetition counting (`EXTENDED/CURLING/PEAK/LOWERING/COMPLETED`) for alternating dumbbell curls.
  - **Push-Ups (`3`)**: Rule-based side-view assessment of elbow depth, shoulder-hip-ankle plank alignment, and horizontal body orientation.
- **Form-Gated Repetition Counting**:
  - Exercise-specific 5-phase state machines (`STANDING/DESCENDING/BOTTOM/ASCENDING/COMPLETED` for squats) ensure `rep_count += 1` occurs **only** when: (1) a full repetition cycle completes, (2) landmark visibility/confidence is sufficient, and (3) posture classification is `CORRECT`.
  - Incorrect, incomplete, or uncertain repetitions never increment or erase prior successful counts.
- **OpenCV Local UI (`cv2.imshow`)**: No web server, database, or cloud upload is used.

---

## 2. Dataset Location & Structure

Training and evaluation used the locally extracted **Fitness-7** dataset:

- **Dataset Location**: `data/raw/Fitness7/`
- **Observed Structure**:
  ```text
  data/raw/Fitness7/
  └── Dataset Exercise-wise/
      ├── abs/
      ├── back/
      ├── bicep_curl/
      ├── push_up/
      ├── shoulder/
      ├── squat/
      │   ├── good/
      │   │   ├── diagonal/
      │   │   ├── front/
      │   │   └── side/
      │   └── bad/
      │       ├── diagonal/
      │       ├── front/
      │       └── side/
      └── tricep/
  ```
- Filenames follow `subject_XXX_squat_<good|bad>_<view>.mp4` (no external CSV/JSON metadata files are included).

---

## 3. Dataset Inspection Findings

Full report: [reports/dataset_inspection_report.md](reports/dataset_inspection_report.md) | Manifest: [data/processed/Squat/manifest.csv](data/processed/Squat/manifest.csv)

- **Total Squat Videos**: `150` `.mp4` files (`75` `good`, `75` `bad`; `25` per class across `side`, `front`, and `diagonal` views).
- **Participants**: `25` unique IDs (`subject_001`–`subject_024`, `subject_026`; `subject_025` absent), `6` videos each.
- **Technical Properties**: `15.0` FPS across all `150` videos; frame counts `123`–`580` (median `462`); portrait resolutions (`810x1440`, `540x960`, `358x636`, `348x624`); `0` corrupted files.
- **Duplicate & Label Conflict Findings**:
  - `6` videos (`3` MD5 pairs) were **byte-identical files with conflicting `good` vs. `bad` labels** (`subject_003` diagonal, `subject_023` side, and `subject_015` good side == `subject_026` bad side). All `6` were excluded.
  - `2` side-view videos (`subject_006` good/bad) were exact MD5 duplicates of `subject_005`; canonical copies were retained and duplicates excluded to prevent cross-participant leakage.
- **Clean Side-View Subset**: `44` unique videos (`22` `CORRECT`, `22` `INCORRECT`, `23` unique participants).

---

## 4. Preprocessing & Feature Extraction Methodology

Shared logic lives in [training/inference_utils.py](training/inference_utils.py) and is reused identically during live webcam inference:

1. **Pose Extraction**: Every frame (`sample_stride=1` at `15.0` FPS) is converted BGR → RGB and passed through a single reused `PoseEstimator` (`models/pose_landmarker_lite.task`, `RunningMode.VIDEO`).
2. **Side Selection & Normalization**: Selects the most reliable visible side (`LEFT` or `RIGHT`: `SHOULDER`, `HIP`, `KNEE`, `ANKLE`, `visibility >= 0.5`). Coordinates are aspect-ratio corrected (`x * width, y * height`), hip-centered, normalized by total limb-chain length (`|shoulder-hip| + |hip-knee| + |knee-ankle|`), and canonicalized by horizontal facing direction.
3. **14 Per-Frame Sequence Features**: `knee_angle`, `hip_angle`, `torso_inclination`, `thigh_inclination`, `shin_inclination`, `hip_height_norm`, `shoulder_height_norm`, `shoulder_dx_norm`, `shoulder_dy_norm`, `knee_dx_norm`, `knee_dy_norm`, `ankle_dx_norm`, `ankle_dy_norm`, `mean_visibility`.
4. **Cycle Segmentation & Resampling**: Standing-to-standing squat cycles (`>= 20°` ROM, `>= 80%` frame coverage, anatomical glitch filtering) are resampled to `32` chronological time steps (`(32, 14)`), and summarized into `78` temporal tabular features (min, max, mean, std, range, bottom/start/end values, angular velocity statistics, duration, ascent/descent ratio, visibility).
5. **Participant-Independent Splitting**: Grouped strictly by `participant_id` (`16` train / `3` val / `4` test subjects; `357` train / `77` val / `59` test cycles; zero participant or video overlap). Feature scaling is fitted exclusively on `train`.

---

## 5. Model Architectures & Training Commands

- **Baseline Model (Selected)**: `StandardScaler` + `RandomForestClassifier` (`n_estimators=150`, `max_depth=3`, `min_samples_leaf=5`, `max_features='sqrt'`, `class_weight='balanced_subsample'`), tuned via 5-fold `StratifiedGroupKFold` within `train`.
- **Sequence Neural Model**: 2-layer PyTorch `SquatGRUClassifier` (`hidden_size=48`, `dropout=0.3`, LayerNorm + last/mean pooling, Adam `lr=1e-3`, `weight_decay=1e-3`, class-weighted `CrossEntropyLoss`, early stopping `patience=25`).

### Installation & Training Commands

```powershell
# 1. Install dependencies in .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Phase 1: Inspect Fitness-7 & generate manifest
.\.venv\Scripts\python.exe training/inspect_dataset.py

# 3. Phase 2 & 3: Extract MediaPipe features & participant splits
.\.venv\Scripts\python.exe training/preprocess_dataset.py

# 4. Phase 4 & 5: Train Random Forest & GRU models
.\.venv\Scripts\python.exe training/train_random_forest.py
.\.venv\Scripts\python.exe training/train_gru.py

# 5. Phase 6 & 7: Evaluate on val/test & save metadata
.\.venv\Scripts\python.exe training/evaluate_models.py
```

---

## 6. Evaluation Results & Model Artifacts

Full reports: [reports/model_evaluation_report.md](reports/model_evaluation_report.md) | [reports/training_summary_report.md](reports/training_summary_report.md)

| Model | Split | Accuracy | Macro F1 | INCORRECT Recall | CORRECT Recall |
| --- | --- | ---: | ---: | ---: | ---: |
| Random Forest | Validation (`n=77`) | `0.7273` | `0.7265` | `0.7895` | `0.6667` |
| Random Forest | Test (`n=59`) | `0.5763` | `0.5426` | `0.3000` | `0.8621` |
| PyTorch GRU | Validation (`n=77`) | `0.6494` | `0.6374` | `0.8421` | `0.4615` |
| PyTorch GRU | Test (`n=59`) | `0.4576` | `0.4499` | `0.3333` | `0.5862` |

- **Saved Artifacts (`models/`)**:
  - [models/pose_landmarker_lite.task](models/pose_landmarker_lite.task) — MediaPipe Pose Landmarker Lite model
  - [models/squat_form_classifier.joblib](models/squat_form_classifier.joblib) — Selected Random Forest pipeline
  - [models/squat_form_gru.pth](models/squat_form_gru.pth) — Trained PyTorch GRU checkpoint
  - [models/squat_model_metadata.json](models/squat_model_metadata.json) — Feature ordering, normalization spec, and evaluation metrics

---

## 7. Model Integration & Fallback

- Integrated directly into `SquatPostureAnalyzer` in [posture_analysis.py](posture_analysis.py) and gated inside [repetition_counter.py](repetition_counter.py).
- During a squat, `SquatPostureAnalyzer` collects the normalized `(N, 14)` feature trajectory using `training/inference_utils.py`. When a complete depth-reaching squat returns to standing, `classify_sequence()` predicts `CORRECT` or `INCORRECT` (or `UNCERTAIN` for invalid/low-confidence sequences).
- `SquatRepetitionCounter` increments `successful_reps` only when the complete movement cycle finishes, landmarks are reliable, and the classifier returns `CORRECT`.
- **Fallback**: If `models/squat_form_classifier.joblib` is missing or fails to load, `SquatPostureAnalyzer` automatically switches to `RULE_BASED_FALLBACK` mode (`Exercise: SQUAT [Rules]` in the HUD) without crashing.

---

## 8. Known Limitations

- **Weak Supervision**: Repetition segments inherit video-level `good`/`bad` labels from Fitness-7, not per-rep clinical labels.
- **Small Participant Count**: Only `23` unique side-view participants (`3` val / `4` test subjects), leading to variance across held-out subjects (`0.5763` test accuracy, `0.3000` test `INCORRECT` recall).
- **Side-View Requirement**: Trained strictly on `side`-view squat clips; frontal-plane issues (e.g., knee valgus) are not captured.
- **Prototype Heuristic Fallback Thresholds**: Fallback rule thresholds in `SquatThresholds` and thresholds for Bicep Curls / Push-Ups are adjustable prototype values, not universal medical standards.

---

## 9. Running & Live Webcam Testing Instructions

```powershell
.\.venv\Scripts\python.exe main.py
```

1. **Positioning**:
   - **Squats (`1`)**: Stand **sideways (~90° profile)** 2–3 meters from the webcam with your full body (`SHOULDER`, `HIP`, `KNEE`, `ANKLE`) inside the frame.
   - **Bicep Curls (`2`)**: Face the camera (works both full-body and upper-body desk framing) so shoulders, elbows, and wrists remain clearly visible.
   - **Push-Ups (`3`)**: Side profile on the floor so shoulder, elbow, wrist, hip, and ankle remain in view.
   - **Shoulders (`4`)**: Overhead shoulder press facing the camera (full-body or desk framing).
   - **Abs (`5`)**: Standing lateral side bends facing the camera (full-body or waist-up framing).
2. **Verify Mode**: Check that the top-left HUD displays `[TRAINED MODEL]` (or `[RULE FALLBACK]` if the model file is unavailable).
3. **Controls (Keyboard or Clickable On-Screen Buttons)**:
   - `1` = Squats, `2` = Bicep Curls, `3` = Push-Ups, `4` = Shoulders, `5` = Abs (or `N`/`Tab` to cycle, or click any `[1]`..`[5]` button in the top-right of the OpenCV window)
   - `R` = Reset repetition counter (or click `[R] Reset`)
   - `Q` / `ESC` = Quit and release camera/MediaPipe resources (or click `[Q] Quit`)
4. **Manual Verification**:
   - Test side-view squats and front-view alternating left/right curls; confirm left/right/total counts increment only on complete valid reps, incomplete/bad-form reps are rejected without erasing prior counts, and stepping out of frame displays `"PERSON NOT DETECTED - ADJUST POSITION"`.

---

## 10. Bicep Curl ML Pipeline, Artifacts & Reports

- **Training & Annotation Scripts**:
  - `training/inspect_bicep_curl.py` — Phase 1 inspection & `data/processed/BicepCurl/manifest.csv` (`48` clean `front`-view videos across `24` participants after excluding `10` label-conflicting and `2` duplicate files).
  - `training/preprocess_bicep_curl.py` — MediaPipe Pose Landmarker (`pose_landmarker_lite.task`) feature extraction (`18` bilateral normalized features, `64`-step sequence resampling, `93` video-level summary features) and participant-wise splits (`16` train / `4` val / `4` test).
  - `training/annotate_bicep_curl_reps.py` — Candidate repetition proposal (`--propose`) and interactive verification tool (`--review`) saving to `data/processed/BicepCurl/rep_annotations.csv`.
  - `training/train_bicep_curl_models.py` — Trains Random Forest (`models/bicep_curl_form_classifier.joblib`) and PyTorch GRU (`models/bicep_curl_gru.pth`), selects winner on held-out validation (`BicepCurlGRUClassifier`: `0.8750` val vs `0.7500` RF; `0.3750` test on `4` unseen participants), and writes `models/bicep_curl_metadata.json`.
  - `training/evaluate_bicep_curl.py` — Generates all reports, CSV exports, and plots under `reports/BicepCurl/`:
    - [reports/BicepCurl/dataset_inspection.md](reports/BicepCurl/dataset_inspection.md)
    - [reports/BicepCurl/training_report.md](reports/BicepCurl/training_report.md)
    - [reports/BicepCurl/posture_evaluation.md](reports/BicepCurl/posture_evaluation.md)
    - [reports/BicepCurl/repetition_evaluation.md](reports/BicepCurl/repetition_evaluation.md)
    - [reports/BicepCurl/final_model_report.md](reports/BicepCurl/final_model_report.md)

---

## 11. Push-Up ML Pipeline, Artifacts & Reports

- **Training & Feature Scripts**:
  - `training/inspect_push_up.py` — Phase 1 inspection & `data/processed/PushUp/manifest.csv` (`44` clean `side`-view videos across `23` participants after excluding `4` label-conflicting and `2` duplicate files from `144` total videos).
  - `training/push_up_utils.py` & `training/preprocess_push_up.py` — MediaPipe Pose Landmarker (`pose_landmarker_lite.task`) feature extraction (`14` normalized side-profile features, `32`-step cycle resampling, `78` cycle-level tabular features), yielding `438` cycles across `41` segmented videos (`15` train / `3` val / `4` test participants; `310` train / `55` val / `73` test cycles; zero participant overlap).
  - `training/train_push_up_models.py` — Trains Random Forest (`models/push_up_form_classifier.joblib`) and PyTorch GRU (`models/push_up_gru.pth`), selects winner on held-out validation (`PushUpGRUClassifier`: `0.9455` val accuracy / `0.9436` macro F1 vs `0.5455` / `0.5140` RF; `0.4658` GRU vs `0.6301` RF on `4` unseen test participants), and writes `models/push_up_metadata.json`.
  - **Integration**: `PushUpPostureAnalyzer` in `posture_analysis.py` loads `models/push_up_gru.pth` (falling back to `RULE_BASED_FALLBACK` if missing/corrupt) and works with `PushUpRepetitionCounter`.
  - **Reports & Charts (`reports/PushUp/`)**:
    - [reports/PushUp/dataset_inspection.md](reports/PushUp/dataset_inspection.md)
    - [reports/PushUp/training_report.md](reports/PushUp/training_report.md)
    - [reports/PushUp/posture_evaluation.md](reports/PushUp/posture_evaluation.md)
    - [reports/PushUp/final_model_report.md](reports/PushUp/final_model_report.md)
    - [reports/PushUp/evaluation_metrics.csv](reports/PushUp/evaluation_metrics.csv)

---

## 12. Shoulders & Abs ML Pipeline, Artifacts & Reports

- **Shared Pipeline & Utilities**:
  - [training/shoulder_utils.py](training/shoulder_utils.py) (`18` front-view bilateral shoulder-press features, `32`-step sequences, `109` cycle summary features).
  - [training/abs_utils.py](training/abs_utils.py) (`14` front-view lateral side-bend features, `32`-step sequences, `77` cycle summary features).
  - [training/train_shoulder_abs.py](training/train_shoulder_abs.py) — Phase 1–8 inspection, feature extraction (`sample_stride=2`), participant-independent splits, RF + PyTorch GRU training, and reporting.
- **Shoulders (Overhead Shoulder Press, `front` view)**:
  - `49` clean `front`-view videos (`24` `CORRECT`, `25` `INCORRECT`, `25` participants) -> `533` cycles (`367` train / `82` val / `84` test across `17` / `4` / `4` participants; `0` excluded).
  - **Selected Model**: `RandomForestClassifier` ([models/shoulder_form_classifier.joblib](models/shoulder_form_classifier.joblib)) — `0.6829` val accuracy (`0.6411` macro F1), `0.6190` test accuracy (`0.6188` macro F1, `0.6410` `INCORRECT` recall) vs. GRU `0.6829` val / `0.5238` test.
  - Reports: [reports/Shoulder/dataset_inspection.md](reports/Shoulder/dataset_inspection.md), [reports/Shoulder/posture_evaluation.md](reports/Shoulder/posture_evaluation.md), [reports/Shoulder/evaluation_metrics.csv](reports/Shoulder/evaluation_metrics.csv).
- **Abs (Standing Lateral Side Bends, `front` view)**:
  - `46` clean `front`-view videos (`23` `CORRECT`, `23` `INCORRECT`, `23` participants) -> `582` cycles (`385` train / `83` val / `114` test across `16` / `3` / `4` participants; `0` excluded).
  - **Selected Model**: `ExerciseGRUClassifier` ([models/abs_gru.pth](models/abs_gru.pth)) — `0.7952` val accuracy (`0.7933` macro F1, `0.9024` `INCORRECT` recall), `0.4561` test accuracy (`0.4519` macro F1) vs. Random Forest `0.5663` val / `0.5088` test.
  - Reports: [reports/Abs/dataset_inspection.md](reports/Abs/dataset_inspection.md), [reports/Abs/posture_evaluation.md](reports/Abs/posture_evaluation.md), [reports/Abs/evaluation_metrics.csv](reports/Abs/evaluation_metrics.csv).
- **Integration**: `ShoulderPostureAnalyzer` / `ShoulderRepetitionCounter` (`4`) and `AbsPostureAnalyzer` / `AbsRepetitionCounter` (`5`) in [posture_analysis.py](posture_analysis.py) and [repetition_counter.py](repetition_counter.py), both with automatic `RULE_BASED_FALLBACK`.
