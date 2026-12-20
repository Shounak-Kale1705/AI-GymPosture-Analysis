# Fitness-7 Squat Dataset Inspection Report

- **Dataset Root**: `data/raw/Fitness7`
- **Squat Folder**: `data/raw/Fitness7/Dataset Exercise-wise/squat`
- **Top-Level Exercises Found**: `abs, back, bicep_curl, push_up, shoulder, squat, tricep`
- **Accompanying Non-Video Metadata Files**: `0` (none present; participant IDs, form labels, and viewpoints are encoded in folder/filenames)
- **Manifest Saved**: `data/processed/Squat/manifest.csv`

## Video Counts & Class Balance
- **Total Squat Videos**: `150`
- **Good-Form (`CORRECT`) Videos**: `75`
- **Bad-Form (`INCORRECT`) Videos**: `75`
- **Corrupted / Unreadable Videos**: `0`

## Participant Distribution
- **Total Unique Participant IDs**: `25` (`subject_001`–`subject_024`, `subject_026`; note `subject_025` is absent)
- **Videos per Participant**: `6` each across all `25` IDs (1 good + 1 bad per viewpoint)

## Viewpoint, Format & Technical Properties
- **Viewpoints**: `{'diagonal': 50, 'front': 50, 'side': 50}`
- **Viewpoint × Label**: `{'diagonal:CORRECT': 25, 'diagonal:INCORRECT': 25, 'front:CORRECT': 25, 'front:INCORRECT': 25, 'side:CORRECT': 25, 'side:INCORRECT': 25}`
- **Formats**: `{'mp4': 150}`
- **Resolutions**: `{'348x624': 2, '358x636': 9, '540x960': 31, '810x1440': 108}`
- **Frame Rates (FPS)**: `{'15.0': 150}`
- **Frame Counts (min / median / max)**: `123 / 462 / 580`

## Data Integrity, Duplicates & Missing/Ambiguous Metadata
- **Validation Status Breakdown**: `{'DUPLICATE_EXCLUDED': 2, 'DUPLICATE_LABEL_CONFLICT': 6, 'VALID': 142}`

### Conflicting-Label Identical Videos (Excluded)
- MD5 `a121fa32571a5e144a14ba6a068e779f` (`CORRECT, INCORRECT`): `data/raw/Fitness7/Dataset Exercise-wise/squat/bad/diagonal/subject_003_squat_bad_diagonal.mp4` vs `data/raw/Fitness7/Dataset Exercise-wise/squat/good/diagonal/subject_003_squat_good_diagonal.mp4`
- MD5 `171e2178e9bda72367d0b891b92ae15c` (`CORRECT, INCORRECT`): `data/raw/Fitness7/Dataset Exercise-wise/squat/bad/side/subject_023_squat_bad_side.mp4` vs `data/raw/Fitness7/Dataset Exercise-wise/squat/good/side/subject_023_squat_good_side.mp4`
- MD5 `dc373096304c3b26100cf7f433ec9e9d` (`CORRECT, INCORRECT`): `data/raw/Fitness7/Dataset Exercise-wise/squat/bad/side/subject_026_squat_bad_side.mp4` vs `data/raw/Fitness7/Dataset Exercise-wise/squat/good/side/subject_015_squat_good_side.mp4`

### Same-Label Cross-Participant Duplicates (Canonical Kept, Extra Excluded)
- MD5 `d9ec1683176ab4daa63d8d32671adfdd` (`INCORRECT`): `data/raw/Fitness7/Dataset Exercise-wise/squat/bad/side/subject_005_squat_bad_side.mp4` == `data/raw/Fitness7/Dataset Exercise-wise/squat/bad/side/subject_006_squat_bad_side.mp4`
- MD5 `bc583249f7a343c666191e05389d0bd9` (`CORRECT`): `data/raw/Fitness7/Dataset Exercise-wise/squat/good/side/subject_005_squat_good_side.mp4` == `data/raw/Fitness7/Dataset Exercise-wise/squat/good/side/subject_006_squat_good_side.mp4`

### Ambiguity & Weak Supervision Notes
- Fitness-7 provides **video-level** `good`/`bad` labels only; no frame-level error annotations or failure-mode sub-labels (e.g., shallow depth vs. forward lean) are included.
- `subject_025` is missing from the squat directory (`25` IDs jumping from `024` to `026`).

## Clean Side-View Subset Selected for Phase 2
- **Usable Clean Side-View Videos**: `44`
- **Class Balance**: `{'CORRECT': 22, 'INCORRECT': 22}`
- **Unique Side-View Participants**: `23`
