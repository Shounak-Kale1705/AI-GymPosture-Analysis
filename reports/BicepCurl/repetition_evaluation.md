# Bicep Curl Repetition-Counting Evaluation Report

## Independent Ground-Truth Validation Status
> **IMPORTANT**: `0` rows in `data/processed/BicepCurl/rep_annotations.csv` are currently marked `HUMAN_VERIFIED` (all `641` entries are `AUTO_PROPOSED` candidate intervals). Therefore, **repetition-counting MAE, RMSE, precision, and recall on Fitness-7 videos have NOT yet been independently validated against human ground truth.**

To establish human-verified ground truth and re-run this evaluation:
```powershell
.\.venv\Scripts\python.exe training/annotate_bicep_curl_reps.py --review
.\.venv\Scripts\python.exe training/evaluate_bicep_curl.py
```

## Controlled Synthetic Benchmark (Known Ground-Truth Sequences)
- **MAE**: `0.0` | **RMSE**: `0.0` | **Exact Count Accuracy**: `1.0` | **Within-1 Accuracy**: `1.0`

| Scenario | GT Valid | GT Raw | Pred Valid | Pred Raw | Pred Left | Pred Right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Alternating 2L+2R Valid | 4 | 4 | 4 | 4 | 2 | 2 |
| Mixed Valid/Bad/Incomplete | 2 | 3 | 2 | 3 | 1 | 1 |
| Brief Tracking Loss Recovery | 1 | 1 | 1 | 1 | 1 | 0 |

## Held-Out Fitness-7 Videos: Raw Cycle Detection vs. Form-Gated Valid Counts (Unverified)
*Note: These are raw vs. form-filtered counts produced by `BicepCurlRepetitionCounter` on cached landmarks; they are not ground-truth accuracy figures.*

| Video ID | Split | Parent Label | Raw Cycles | Valid Reps | Left Valid | Right Valid | Invalid Attempts |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `subject_001_bicep_curl_bad_front` | `test` | `INCORRECT` | 13 | 13 | 7 | 6 | 0 |
| `subject_002_bicep_curl_bad_front` | `test` | `INCORRECT` | 6 | 6 | 3 | 3 | 7 |
| `subject_009_bicep_curl_bad_front` | `val` | `INCORRECT` | 33 | 30 | 15 | 15 | 6 |
| `subject_010_bicep_curl_bad_front` | `val` | `INCORRECT` | 15 | 15 | 8 | 7 | 0 |
| `subject_012_bicep_curl_bad_front` | `val` | `INCORRECT` | 13 | 13 | 7 | 6 | 1 |
| `subject_014_bicep_curl_bad_front` | `test` | `INCORRECT` | 11 | 11 | 8 | 3 | 11 |
| `subject_017_bicep_curl_bad_front` | `val` | `INCORRECT` | 4 | 4 | 2 | 2 | 11 |
| `subject_019_bicep_curl_bad_front` | `test` | `INCORRECT` | 5 | 5 | 5 | 0 | 6 |
| `subject_001_bicep_curl_good_front` | `test` | `CORRECT` | 15 | 15 | 7 | 8 | 0 |
| `subject_002_bicep_curl_good_front` | `test` | `CORRECT` | 7 | 7 | 3 | 4 | 0 |
| `subject_009_bicep_curl_good_front` | `val` | `CORRECT` | 24 | 24 | 12 | 12 | 0 |
| `subject_010_bicep_curl_good_front` | `val` | `CORRECT` | 14 | 14 | 7 | 7 | 0 |
| `subject_012_bicep_curl_good_front` | `val` | `CORRECT` | 11 | 11 | 5 | 6 | 0 |
| `subject_014_bicep_curl_good_front` | `test` | `CORRECT` | 11 | 11 | 8 | 3 | 8 |
| `subject_017_bicep_curl_good_front` | `val` | `CORRECT` | 18 | 18 | 9 | 9 | 1 |
| `subject_019_bicep_curl_good_front` | `test` | `CORRECT` | 1 | 1 | 0 | 1 | 19 |
