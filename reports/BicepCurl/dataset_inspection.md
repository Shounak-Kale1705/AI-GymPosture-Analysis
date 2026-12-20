# Fitness-7 Bicep Curl Dataset Inspection Report

- **Dataset Root**: `data/raw/Fitness7`
- **Bicep Curl Directory**: `data/raw/Fitness7/Dataset Exercise-wise/bicep_curl`
- **Directory Hierarchy**: `<good|bad>/<diagonal|front|side>/subject_XXX_bicep_curl_<good|bad>_<view>.mp4`
- **Accompanying Metadata Files**: None (participant ID, label, and viewpoint encoded in paths/filenames)
- **Saved Manifest**: `data/processed/BicepCurl/manifest.csv`

## Video Counts & Class Distribution
- **Total Bicep Curl Videos**: `150`
- **Good-Form (`CORRECT`) Videos**: `75`
- **Bad-Form (`INCORRECT`) Videos**: `75`
- **Class Imbalance (Raw)**: Balanced (`50%` good / `50%` bad)
- **Corrupted / Unreadable Videos**: `0`

## Participant Distribution
- **Total Unique Participants**: `25` (`subject_001`–`subject_024`, `subject_026`; `subject_025` absent)
- **Videos per Participant**: `6` each (1 good + 1 bad across `front`, `diagonal`, `side`)

## Viewpoints, Formats & Video Properties
- **Camera Viewpoint Distribution (Raw)**: `{'diagonal': 50, 'front': 50, 'side': 50}`
- **Viewpoint × Label (Raw)**: `{'diagonal:CORRECT': 25, 'diagonal:INCORRECT': 25, 'front:CORRECT': 25, 'front:INCORRECT': 25, 'side:CORRECT': 25, 'side:INCORRECT': 25}`
- **Viewpoint × Label (Valid After Deduplication)**: `{'diagonal:CORRECT': 24, 'diagonal:INCORRECT': 24, 'front:CORRECT': 24, 'front:INCORRECT': 24, 'side:CORRECT': 21, 'side:INCORRECT': 21}`
- **Video Formats**: `{'mp4': 150}`
- **Resolutions**: `{'358x636': 8, '360x648': 2, '540x960': 24, '810x1440': 116}`
- **Frame Rates (FPS)**: `{'15.0': 150}`
- **Frame Counts (min / median / max)**: `353 / 465 / 652`

## Data Integrity & Duplicate Findings
- **Validation Status Breakdown**: `{'DUPLICATE_EXCLUDED': 2, 'DUPLICATE_LABEL_CONFLICT': 10, 'VALID': 138}`

### Conflicting-Label Identical Videos (Excluded)
- MD5 `afbef722d86953973c91a8b946bc4102` (`CORRECT, INCORRECT`): `data/raw/Fitness7/Dataset Exercise-wise/bicep_curl/bad/diagonal/subject_017_bicep_curl_bad_diagonal.mp4` vs `data/raw/Fitness7/Dataset Exercise-wise/bicep_curl/good/diagonal/subject_017_bicep_curl_good_diagonal.mp4`
- MD5 `b3c944e58f6a3bb053df7161a8007c81` (`CORRECT, INCORRECT`): `data/raw/Fitness7/Dataset Exercise-wise/bicep_curl/bad/front/subject_023_bicep_curl_bad_front.mp4` vs `data/raw/Fitness7/Dataset Exercise-wise/bicep_curl/good/front/subject_023_bicep_curl_good_front.mp4`
- MD5 `624e85d0ed32cb45da7044bd59597021` (`CORRECT, INCORRECT`): `data/raw/Fitness7/Dataset Exercise-wise/bicep_curl/bad/side/subject_021_bicep_curl_bad_side.mp4` vs `data/raw/Fitness7/Dataset Exercise-wise/bicep_curl/good/side/subject_021_bicep_curl_good_side.mp4`
- MD5 `770dc0ed13c34db396d16186fa1c57ee` (`CORRECT, INCORRECT`): `data/raw/Fitness7/Dataset Exercise-wise/bicep_curl/bad/side/subject_023_bicep_curl_bad_side.mp4` vs `data/raw/Fitness7/Dataset Exercise-wise/bicep_curl/good/side/subject_023_bicep_curl_good_side.mp4`
- MD5 `0107738976e10a8b01f43ba2f2d8e292` (`CORRECT, INCORRECT`): `data/raw/Fitness7/Dataset Exercise-wise/bicep_curl/bad/side/subject_024_bicep_curl_bad_side.mp4` vs `data/raw/Fitness7/Dataset Exercise-wise/bicep_curl/good/side/subject_024_bicep_curl_good_side.mp4`

### Same-Label Cross-Participant Duplicates (Canonical Kept, Extra Excluded)
- MD5 `e3e6bd6d22f93751b92d263f94594e24` (`INCORRECT`): `data/raw/Fitness7/Dataset Exercise-wise/bicep_curl/bad/side/subject_015_bicep_curl_bad_side.mp4` == `data/raw/Fitness7/Dataset Exercise-wise/bicep_curl/bad/side/subject_026_bicep_curl_bad_side.mp4`
- MD5 `33fb70fbc3be64eeacaa52c0a686878c` (`CORRECT`): `data/raw/Fitness7/Dataset Exercise-wise/bicep_curl/good/side/subject_015_bicep_curl_good_side.mp4` == `data/raw/Fitness7/Dataset Exercise-wise/bicep_curl/good/side/subject_026_bicep_curl_good_side.mp4`

## Selected Camera Viewpoint for Training & Inference
- **Selected Viewpoint**: `front`
- **Rationale**: Empirical MediaPipe visibility check across Fitness-7 viewpoints showed 'front' achieves 100% simultaneous visibility of both arms (vs ~51% in diagonal and ~3% in side due to far-arm occlusion), captures clear 2D elbow flexion/extension ROM (154-179 deg) for alternating dumbbell curls, captures shoulder elevation/asymmetry and torso swing, has only 1 duplicate conflict, and matches standard front-facing desktop webcam orientation with an exact 24 CORRECT / 24 INCORRECT balance.
- **Clean `front`-View Subset**: `48` videos (`{'CORRECT': 24, 'INCORRECT': 24}`) across `24` unique participants.
