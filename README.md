# AI-Based Gym Posture Correction & Repetition Counting System

A real-time, local computer vision and machine learning fitness coach built with **Python**, **OpenCV**, **MediaPipe Pose Landmarker (Tasks API)**, **NumPy**, **scikit-learn**, and **PyTorch**.

The application analyzes your body posture live from your webcam, displays a color-coded skeleton and joint angles, detects posture mistakes in real time, and increments the repetition counter **only when a full repetition is completed with acceptable form**.

> Everything runs **100% locally** inside an OpenCV desktop window (`cv2.imshow`) — no web server, database, cloud API, or video upload is required.

---

## Table of Contents

1. [Key Features](#1-key-features)
2. [Supported Exercises & Correct Posture Guide](#2-supported-exercises--correct-posture-guide)
3. [How to Run & See It Yourself (Quick Start)](#3-how-to-run--see-it-yourself-quick-start)
4. [Try These Live Tests on Camera](#4-try-these-live-tests-on-camera)
5. [How Repetition Validation Works](#5-how-repetition-validation-works)
6. [Project Architecture](#6-project-architecture)
7. [Trained Models & Evaluation Results (Fitness-7)](#7-trained-models--evaluation-results-fitness-7)
8. [Optional: Re-Running Dataset Preprocessing & Training](#8-optional-re-running-dataset-preprocessing--training)
9. [Known Limitations & Troubleshooting](#9-known-limitations--troubleshooting)

---

## 1. Key Features

- **Real-Time Pose Estimation**: Uses Google's pretrained `pose_landmarker_lite.task` (33 body landmarks, `RunningMode.VIDEO`) initialized once for responsive live tracking.
- **5 Supported Exercises** (switchable live without restarting the webcam):
  - `1` — **Squats** (side profile)
  - `2` — **Bicep Curls** (front view, full-body or upper-body desk framing, independent Left/Right arm tracking)
  - `3` — **Push-Ups** (side profile on floor)
  - `4` — **Shoulders — Overhead Dumbbell Press** (front view, full-body or desk framing)
  - `5` — **Abs — Standing Lateral Side Bends** (front view, full-body or waist-up framing)
- **Form-Gated Repetition Counting**: Each exercise uses a 5-phase finite-state machine with hysteresis and debounce. Incorrect, shallow, or low-visibility attempts are rejected **without erasing** prior successful reps.
- **Hybrid ML + Biomechanical Guardrails with Automatic Fallback**: Uses trained **PyTorch GRU** and **Random Forest** models saved in `models/`, and automatically falls back to `RULE_BASED_FALLBACK` if a model artifact is missing.
- **Interactive OpenCV HUD**: Shows skeleton overlay, live joint angles, posture status (`CORRECT` / `INCORRECT` / `UNCERTAIN`), current phase, active mode (`[TRAINED MODEL]` or `[RULE FALLBACK]`), and clickable top-right buttons alongside keyboard shortcuts.

---

## 2. Supported Exercises & Correct Posture Guide

Follow the camera placement and form cues below so the system tracks your joints accurately and counts valid repetitions:

| Key / Button | Exercise | Camera Positioning | Required Landmarks in View | How a Rep Is Counted (`CORRECT`) | Common Mistakes Flagged (`INCORRECT`) |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **`1`** | **Squats** | Stand **sideways (~90° profile)**, 2–3 m from the webcam | Shoulder, Hip, Knee, Ankle (one full side) | Start standing (`knee >= 152°`), descend below `knee <= 115°`, return cleanly to standing | `Excessive forward torso lean` (`> 65°`), `Excessive hip collapse` (`< 25°`), `Insufficient squat depth` |
| **`2`** | **Bicep Curls** | **Face the camera** (works full-body or upper-body desk framing) | Left & Right Shoulders, Elbows, Wrists (Hips optional fallback) | Extend arm (`elbow >= 140°`), curl up cleanly to `<= 70°` (`ROM >= 50°`), lower back to extension (tracked independently for Left & Right arms) | `Excessive shoulder swinging`, `Excessive shoulder elevation`, `Excessive upper-arm movement`, `Incomplete curl range of motion` |
| **`3`** | **Push-Ups** | **Side profile on the floor** | Shoulder, Elbow, Wrist, Hip, Ankle (one full side) | Hold horizontal plank (`body inclination >= 50°`, straight `shoulder-hip-ankle >= 155°`), lower elbow to `<= 95°`, press back up to `>= 155°` | `Hip sagging - keep body straight`, `Hips too high - flatten plank`, `Insufficient push-up depth` (standing upright shows `Assume horizontal push-up position`) |
| **`4`** | **Shoulders** *(Overhead Press)* | **Face the camera** (full-body or desk framing) | Left & Right Shoulders, Elbows, Wrists (Hips optional) | Start racked (`abduction <= 112°`), press both arms overhead (`abduction >= 135°`, `elbow >= 132°`), lower symmetrically back to rack | `Uneven press - keep both arms balanced`, `Excessive torso lean - keep core tight`, `Press higher for full shoulder lockout` |
| **`5`** | **Abs** *(Standing Side Bends)* | **Face the camera** (full-body or waist-up framing) | Left & Right Shoulders and Hips (Wrists optional) | Start upright (`torso inclination <= 9°`), bend torso laterally (`>= 14°`) while keeping hips level, return upright | `Keep hips level - isolate obliques` (`hip tilt > 14°`), `Bend deeper to engage obliques` |

> **Uncertain / Missing Tracking Protection**: If you step out of view or key joints are occluded (`visibility < 0.4`), the banner displays `PERSON NOT DETECTED - ADJUST POSITION` or `LOW LANDMARK VISIBILITY - ADJUST POSITION` with status `UNCERTAIN`—never falsely counting a rep or flagging an error.

---

## 3. How to Run & See It Yourself (Quick Start)

### Prerequisites

- **Python 3.13** (verified with `Python 3.13.13` on Windows; other Python 3.10+ versions compatible with `mediapipe` and `torch` may also work via compatible package versions)
- A connected **webcam** (camera index `0` by default)
- Pretrained model assets are already included inside [`models/`](models/), including [`models/pose_landmarker_lite.task`](models/pose_landmarker_lite.task)

### Step 1 — Clone the Repository

```powershell
git clone <your-repo-url>
cd AIPostureCorrection
```

### Step 2 — Create & Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3 — Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> Note: `mediapipe==1.4.0` pairs with `opencv-python==5.1.0.95` and `numpy==2.5.5` in [`requirements.txt`](requirements.txt). Avoid installing conflicting OpenCV packages (such as `opencv-python-headless`) into the same environment.

### Step 4 — Launch the Live Webcam Application

```powershell
python main.py
```

*(On Windows without activating the shell first, you can also run directly with `.\.venv\Scripts\python.exe main.py`.)*

### Step 5 — Controls Inside the OpenCV Window

You can control the app using **either keyboard keys** (make sure the OpenCV window has focus) **or by clicking the top-right on-screen buttons**:

- **`1`** or click **`[1] Squats`** → Switch to Squats
- **`2`** or click **`[2] Bicep Curls`** → Switch to Bicep Curls
- **`3`** or click **`[3] Push-Ups`** → Switch to Push-Ups
- **`4`** or click **`[4] Shoulders`** → Switch to Shoulders (Overhead Press)
- **`5`** or click **`[5] Abs`** → Switch to Abs (Standing Side Bends)
- **`N`** or **`Tab`** → Cycle through all 5 exercises
- **`R`** or click **`[R] Reset`** → Reset repetition counter & posture state
- **`Q`**, **`ESC`**, or click **`[Q] Quit`** → Exit cleanly and release webcam + MediaPipe

---

## 4. Try These Live Tests on Camera

Once the OpenCV window opens, run through these quick checks to see every behavior in action:

1. **Confirm Active Mode**: Look at the top-left HUD (`AI GYM COACH`) — verify it displays `Exercise: SQUAT [TRAINED MODEL]`.
2. **Test a Valid Squat (`1`)**: Stand sideways (~90° profile) with your whole body visible. Perform one full squat below parallel and stand back up → HUD stays green (`CORRECT`), bottom alert flashes `GOOD REP! TOTAL: 01`, and `Repetitions: 01`.
3. **Test an Incomplete / Shallow Squat**: Squat halfway down and stand back up without reaching full depth → HUD flags `INSUFFICIENT SQUAT DEPTH` (`INCORRECT`) and **`Repetitions` stays `01`**.
4. **Test Alternating Bicep Curls (`2`)**: Click **`[2] Bicep Curls`** or press `2`. Face the webcam (standing or sitting at a desk). Perform one left-arm curl and one right-arm curl → `L:01 R:01` and `Repetitions: 02`. Try swinging your torso/upper arm backward (`Excessive shoulder swinging`) → attempted rep is rejected without reducing your valid count.
5. **Test Push-Ups (`3`)**: Press `3`. While standing upright, the banner instructs `ASSUME HORIZONTAL PUSH-UP POSITION` (`UNCERTAIN`). Drop into a side-profile plank, perform one full push-up → counts `01`. Let your hips sag → warns `HIP SAGGING - KEEP BODY STRAIGHT` (`INCORRECT`).
6. **Test Shoulders (`4`) & Abs (`5`)**: Press `4` (overhead press facing camera) and `5` (standing side bends left/right) to test balanced lockout detection and oblique bend depth tracking.
7. **Test Missing-Person Safety**: Step outside the camera view → banner shows `PERSON NOT DETECTED - ADJUST POSITION`, status turns amber (`UNCERTAIN`), and counts remain preserved.

---

## 5. How Repetition Validation Works

```text
Webcam Frame (BGR)
   └─> MediaPipe Pose Landmarker (RGB, VIDEO timestamps)
         └─> PostureAnalyzer (joint angles, normalization, smoothing, ML / rule check)
               └─> 5-Phase RepetitionCounter (hysteresis + minimum duration + ROM)
                     └─> OpenCV PostureVisualizer (skeleton, angles, HUD, alerts, clickable buttons)
```

`rep_count` increases by `+1` **only when all three conditions hold**:
1. The exercise's 5-phase state machine completes a full start → peak → return cycle (no premature reversals, duplicates, or bouncing).
2. Landmark visibility and tracking remain reliable (`>= 0.4` confidence).
3. Both real-time biomechanical checks and the trained classifier (when active) accept the form as `CORRECT`.

If a trained `.pth` or `.joblib` artifact is missing or fails to load, the analyzer logs a message and switches smoothly to `RULE_BASED_FALLBACK` without crashing.

---

## 6. Project Architecture

```text
AIPostureCorrection/
├── main.py                      # Application entry point, webcam loop, keyboard + mouse switching
├── camera.py                    # Reusable Camera wrapper with error handling & cleanup
├── pose_estimation.py           # MediaPipe Pose Landmarker (Tasks API, RunningMode.VIDEO)
├── angle_calculation.py         # Vector dot-product joint angles & vertical inclination
├── posture_analysis.py          # Exercise analyzers (Squat, Bicep Curl, Push-Up, Shoulders, Abs) + ML loading
├── repetition_counter.py        # 5-phase finite-state machines with hysteresis & form gating
├── visualization.py             # Skeleton overlay, HUD panel, posture banners & clickable buttons
├── requirements.txt             # Verified Python package versions
├── .gitignore                   # Excludes local data/ datasets, .venv/, caches & OS junk
├── README.md
│
├── models/                      # Pretrained MediaPipe + trained RF/GRU artifacts & metadata
│   ├── pose_landmarker_lite.task
│   ├── squat_form_classifier.joblib
│   ├── squat_form_gru.pth
│   ├── squat_model_metadata.json
│   ├── bicep_curl_gru.pth
│   ├── bicep_curl_form_classifier.joblib
│   ├── bicep_curl_metadata.json
│   ├── push_up_gru.pth
│   ├── push_up_form_classifier.joblib
│   ├── push_up_metadata.json
│   ├── shoulder_form_classifier.joblib
│   ├── shoulder_gru.pth
│   ├── shoulder_metadata.json
│   ├── abs_gru.pth
│   ├── abs_form_classifier.joblib
│   └── abs_metadata.json
│
├── training/                    # Dataset inspection, pose extraction, splitting & model training scripts
└── reports/                     # Saved evaluation reports, CSV metrics & plots per exercise
```

---

## 7. Trained Models & Evaluation Results (Fitness-7)

All 5 exercise classifiers were trained offline on the local **Fitness-7** dataset using **strict participant-independent train / validation / test splits** (exact MD5 duplicates and label-conflicting videos removed; zero participant overlap across splits):

| Exercise | Viewpoint | Clean Videos / Cycles | Selected Model (by Val) | Val Accuracy (F1) | Test Accuracy (F1) | Reports |
| --- | :---: | :---: | :--- | :---: | :---: | --- |
| **Squats** | `side` | `44` videos / `493` cycles | `RandomForestClassifier` ([`squat_form_classifier.joblib`](models/squat_form_classifier.joblib)) | `0.7273` (`0.7265`) | `0.5763` (`0.5426`) | [Squats Evaluation](reports/Squats/model_evaluation_report.md) · [Summary](reports/Squats/training_summary_report.md) |
| **Bicep Curls** | `front` | `48` videos (`32`/`8`/`8` split) | `BicepCurlGRUClassifier` ([`bicep_curl_gru.pth`](models/bicep_curl_gru.pth)) | `0.8750` (`0.8730`) | `0.3750` (`0.3651`) | [Bicep Curl Evaluation](reports/BicepCurl/posture_evaluation.md) · [Final Report](reports/BicepCurl/final_model_report.md) |
| **Push-Ups** | `side` | `44` videos / `438` cycles | `PushUpGRUClassifier` ([`push_up_gru.pth`](models/push_up_gru.pth)) | `0.9455` (`0.9436`) | `0.4658` (`0.4388`) | [Push-Up Evaluation](reports/PushUp/posture_evaluation.md) · [Final Report](reports/PushUp/final_model_report.md) |
| **Shoulders** | `front` | `49` videos / `533` cycles | `RandomForestClassifier` ([`shoulder_form_classifier.joblib`](models/shoulder_form_classifier.joblib)) | `0.6829` (`0.6411`) | `0.6190` (`0.6188`) | [Shoulders Evaluation](reports/Shoulder/posture_evaluation.md) · [Inspection](reports/Shoulder/dataset_inspection.md) |
| **Abs** | `front` | `46` videos / `582` cycles | `ExerciseGRUClassifier` ([`abs_gru.pth`](models/abs_gru.pth)) | `0.7952` (`0.7933`) | `0.4561` (`0.4519`) | [Abs Evaluation](reports/Abs/posture_evaluation.md) · [Inspection](reports/Abs/dataset_inspection.md) |

*(Note: For Push-Ups, Random Forest achieved `0.6301` test accuracy / `0.5550` macro F1 vs. GRU `0.4658` on the 4 unseen test subjects; for Abs, Random Forest achieved `0.5088` test accuracy vs. GRU `0.4561`. Full per-class metrics and confusion matrices are linked in each report.)*

---

## 8. Optional: Re-Running Dataset Preprocessing & Training

The raw Fitness-7 dataset is excluded from Git via [`.gitignore`](.gitignore) (`data/`). If you place Fitness-7 locally at `data/raw/Fitness7/Dataset Exercise-wise/`, you can re-run any training pipeline from scratch:

```powershell
# Squats
python training/inspect_dataset.py
python training/preprocess_dataset.py
python training/train_random_forest.py
python training/train_gru.py
python training/evaluate_models.py

# Bicep Curls
python training/inspect_bicep_curl.py
python training/preprocess_bicep_curl.py
python training/train_bicep_curl_models.py
python training/evaluate_bicep_curl.py

# Push-Ups
python training/inspect_push_up.py
python training/preprocess_push_up.py
python training/train_push_up_models.py

# Shoulders & Abs
python training/train_shoulder_abs.py --exercise all --sample-stride 2
```

---

## 9. Known Limitations & Troubleshooting

### Known Limitations
- **Weak Supervision**: Fitness-7 labels videos at the clip level (`good`/`bad`) rather than labeling every individual repetition clinically; single noisy reps inside a `bad` clip create label noise.
- **Small Participant Count in Held-Out Splits**: Validation and test splits contain 3–4 unseen participants each, causing accuracy variance across subjects (e.g., Bicep Curl, Push-Up, and Abs GRU models score `0.795–0.946` on validation but drop to `0.375–0.466` on unseen test participants). Real-time biomechanical guardrails (`posture_analysis.py`) protect against false acceptance/rejection during live use.
- **Viewpoint Sensitivity**: Models are trained on a single primary viewpoint per exercise (`side` for Squats & Push-Ups; `front` for Bicep Curls, Shoulders, & Abs). Standing at an unsupported angle degrades angle accuracy.
- **Prototype Thresholds**: Rule-based threshold defaults (`SquatThresholds`, `BicepCurlThresholds`, `PushUpThresholds`, `ShoulderThresholds`, `AbsThresholds`) are tunable heuristic prototypes, not clinical medical standards.

### Troubleshooting
- **Webcam fails to open (`CameraError`)**: Close other apps using your camera (Zoom, Teams, Browser), verify Windows/macOS camera privacy permissions, or pass a different camera index to `run_application(camera_index=1)` in `main.py`.
- **`1`–`5` keys don't switch exercises**: Click once inside the OpenCV video window to focus it, press **`N`** / **`Tab`** to cycle, or directly click the **`[1]`–`[5]` buttons** in the top-right corner of the video window.
- **`RULE FALLBACK` shown instead of `TRAINED MODEL`**: Verify that the corresponding `.joblib` or `.pth` file exists inside `models/` and that `scikit-learn`, `joblib`, and `torch` are installed in the active `.venv`.
- **Skeleton flickers or shows `LOW LANDMARK VISIBILITY`**: Improve front/side room lighting, wear contrasting clothing against the background, and step slightly farther back so required joints fit comfortably inside the frame.
