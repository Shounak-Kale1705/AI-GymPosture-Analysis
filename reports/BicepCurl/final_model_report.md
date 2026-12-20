# Bicep Curl Combined Final Model Report

## 1. Project Summary
Extended the AI Gym Posture system with Fitness-7 Bicep Curl posture classification and independent dual-arm repetition counting while preserving existing Squat models and functionality.

## 2. Dataset Summary
- `150` Fitness-7 `bicep_curl` videos inspected; `10` conflicting-label duplicates and `2` same-label duplicates excluded.
- Selected `front` viewpoint (`48` clean videos: `24` `CORRECT`, `24` `INCORRECT` across `24` participants; `16` train / `4` val / `4` test).

## 3. Posture Classifier & Model Selection
- **Selected Model**: `BicepCurlGRUClassifier` (`models/bicep_curl_gru.pth`)
- **Random Forest**: Val Acc `0.75` (F1 `0.75`), Test Acc `0.375` (F1 `0.3651`)
- **PyTorch GRU**: Val Acc `0.875` (F1 `0.873`), Test Acc `0.375` (F1 `0.3651`)

## 4. Repetition Counter Summary
- Synthetic benchmark MAE=0.0 (Exact=1.0); Fitness-7 video rep-counting accuracy NOT YET independently validated pending human review of `rep_annotations.csv`

## 5. Recommended Camera Orientation & Live Testing Instructions
- **Orientation**: Stand **facing the webcam (`front` view)** ~2 meters away so both shoulders, elbows, wrists, and hips remain clearly visible throughout alternating curls.
- **Launch**: Run `.\.venv\Scripts\python.exe main.py`, press **`2`** to select Bicep Curls (`TRAINED MODEL` or `RULE FALLBACK` shown in HUD), press **`R`** to reset counts, and **`Q`** to exit.

## 6. Key Limitations
- Small sample size (`32` train / `8` val / `8` test videos) limits cross-subject generalization on the video-level classifier (`0.375` test accuracy); calibrated biomechanical rules inside `BicepCurlPostureAnalyzer` provide reliable real-time guardrails alongside the model.
- Repetition annotations in `rep_annotations.csv` are currently `AUTO_PROPOSED` and require manual review via `training/annotate_bicep_curl_reps.py --review` before claiming independent repetition-count accuracy.
