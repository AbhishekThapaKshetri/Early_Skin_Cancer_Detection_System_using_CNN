# AI Handoff Note

## User goal
Complete an Early Skin Cancer Detection System Using CNN according to the CAP report. Reference folders are for reference only. The real dataset is `D:\ISIC_2024_Training_Input`.

## Main project files
- Notebook: `Early_Skin_Cancer_Detection_System_Using_CNN.ipynb`
- Final app: `app.py`
- Launcher: `run_app.bat`
- Defence note: `DEFENCE_NOTE.md`
- Dependencies: `requirements.txt`
- Model artifacts: `skin_cancer_outputs/`

## CAP-report implementation
The final deployed app is report-aligned and image-only:
- ISIC 2024 dataset
- Binary target: Benign vs Malignant
- ResNet50 CNN (5-fold patient-disjoint ensemble) with ImageNet transfer learning
- Input: 224 x 224 RGB (`BICUBIC` resize + Shades-of-Gray `p=6` color constancy)
- Training augmentation: 90-degree rotations, horizontal/vertical flip, random crop, color jitter
- Epoch-wise non-test benign resampling (8,309 benign pool) + two-stage full-network fine-tuning
- Inference: CAP-report Image Readability Verification (blur, brightness, contrast, central lesion visibility) + 4x flip TTA
- Patient-disjoint train/validation/test split
- Metrics: accuracy, precision, sensitivity/recall, specificity, F1, ROC-AUC, confusion matrix
- Custom local Python HTTP server and browser upload interface; no web framework

## Current verified final metrics
Current `skin_cancer_outputs/test_metrics.json` records the Phase 2 5-fold ResNet50 ensemble at OOF validation threshold `0.43`:
- Accuracy: 85.44% (135/158)
- Precision: 88.89%
- Sensitivity/recall: 81.01% (64/79)
- Specificity: 89.87% (71/79)
- F1-score: 84.77%
- ROC-AUC: 93.38%
- Test images: 158
- TN=71, FP=8, FN=15, TP=64

Threshold `0.43` was selected strictly on the 628-image 5-fold out-of-fold validation predictions (`resnet50_validation_threshold.json`) by maximizing balanced accuracy with sensitivity >= 75%: OOF accuracy **85.51%**, OOF ROC-AUC **92.73%**, sensitivity **82.17%**, specificity **88.85%**. Earlier notebook iterations (`80.38%` at `0.50`, `81.65%`, `0.27`) are superseded. Because earlier cells reused the 158-image test split, report test scores alongside the 628-image OOF validation metrics.

## Model files
- `skin_cancer_outputs/early_skin_cancer_resnet50_binary.keras`
- `skin_cancer_outputs/early_skin_cancer_resnet50_binary_inference.h5`
The app prefers the HDF5 file because it is more reliable for local Windows inference.

## Optional experiments
The notebook also contains documented experiments that are NOT part of the final deployed report-only app:
- Metadata SVM, KNN, Random Forest comparison
- CNN + metadata SVM hybrid: 86.71% accuracy, 95.55% ROC-AUC
- Do not report hybrid accuracy as pure CNN accuracy.
- The final app does not accept metadata and does not use the hybrid path.

## Literature comparison
The CAP report's 94% ResNet estimate is an expected/literature comparison, not this project's measured result or a fixed target. The report itself does not specify a measured accuracy target. The identifiable SkinEHDLF paper reports 98.76% binary accuracy and 99.8% AUROC, but protocol differences prevent a direct superiority claim. Do not claim this project beats that paper.

## Notebook status
`Early_Skin_Cancer_Detection_System_Using_CNN.ipynb` is streamlined and executed end-to-end via Jupyter `ipykernel` around the Phase 2 5-fold pipeline (`RETRAIN_MODELS = False` by default so "Run All" evaluates safely without overwriting trained weights):
- 25 executed code cells (`execution_count` 1–25 with saved outputs and plots)
- 29 Markdown cells
- 0 Python syntax errors and 0 execution errors
- Valid JSON notebook structure

## App status
`app.py` runs via `run_app.bat` at `http://127.0.0.1:8765` with CAP-report Image Readability Verification, Shades-of-Gray color constancy, `BICUBIC` resizing, and 4x flip TTA. Both `early_skin_cancer_resnet50_binary_inference.h5` and `early_skin_cancer_resnet50_binary.keras` contain the float32 5-fold ensemble and load cleanly on Windows CPU. It reads threshold `0.43` from `resnet50_validation_threshold.json` (with `selection_split: validation`), falling back to `0.50` otherwise. `test_app.py` passes 8/8 unit tests.

## Important limitations
- Small malignant class in ISIC labels; experiment uses 393 malignant images and a balanced subset/expanded training experiment.
- Test set is only 158 images.
- No external clinical validation.
- Model is research screening support, not medical diagnosis.
- Do not tune on the test set or make unsupported >90% claims. Existing notebook outputs include repeated test-set comparisons.

## Recommended next action
If continuing, first read this note and inspect current `app.py` and notebook contents. Avoid retraining unless necessary. For UI work, preserve the report-only ResNet50 workflow. For notebook work, keep Markdown section cells separate from Python cells and validate JSON plus Python syntax after edits.
