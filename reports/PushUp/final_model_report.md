# Push-Up Final Model Report

- **Selected Model**: PyTorch GRU (`models/push_up_gru.pth`)
- **Selection Criterion (Held-Out Validation)**: PyTorch GRU outperformed Random Forest on held-out validation (macro F1 0.9436 vs 0.5140, INCORRECT recall 0.9130 vs 0.9565).
- **Test Performance**: Accuracy `0.4658`, Macro F1 `0.4388`, INCORRECT Recall `0.3000`, CORRECT Recall `0.5814`.
- **Recommended Webcam Orientation**: Side profile on the floor so shoulder, elbow, wrist, hip, and ankle remain visible.
- **Integration Note**: Integrated into `PushUpPostureAnalyzer` with `RULE_BASED_FALLBACK` if the artifact is missing or fails to load.