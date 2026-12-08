# Early Skin Cancer Detection System Using CNN
## Final-Year Project Defence Note

### 1. Project aim
The project develops an image-based screening prototype that classifies dermoscopic skin lesion images as Benign or Malignant. The system is intended to support early screening and does not replace a dermatologist or histopathological diagnosis.

### 2. Dataset
The implementation uses the ISIC 2024 Training Input dataset at `D:\ISIC_2024_Training_Input`. The dataset contains 401,059 labeled images. The report-relevant `iddx_1` target is used. Indeterminate cases are excluded from the binary experiment because they are not a reliable benign or malignant target.

All malignant images are retained. The data is split by patient ID so the same patient cannot appear in train, validation, and test sets. This reduces patient leakage.

### 3. Methodology
The deployed system follows the CAP report:

1. Load and validate ISIC metadata and image files.
2. Define the binary Benign/Malignant target (`iddx_1`, Indeterminate excluded).
3. Resize images to 224 x 224 RGB (`BICUBIC`) and apply Shades-of-Gray (`p=6`) color constancy.
4. Apply ResNet50 preprocessing and training augmentation (90-degree rotations, flips, random crop, color jitter).
5. Use ImageNet-pretrained ResNet50 for two-stage transfer learning (head warmup, then full-network fine-tuning with cosine LR).
6. Train a 5-fold patient-disjoint CV ensemble with epoch-wise sampling across 8,309 non-test benign images.
7. Select the operating threshold from 628 out-of-fold (OOF) validation predictions only (`0.43`).
8. Evaluate on the 158-image patient-disjoint test set with 4x flip Test-Time Augmentation (TTA).
9. Deploy through a custom local Python HTTP server (`app.py`) with CAP-report Image Readability Verification (blur, brightness, contrast, central lesion visibility) and browser upload UI.

### 4. Final measured results
The image-only 5-fold ResNet50 ensemble's saved test metrics (`skin_cancer_outputs/test_metrics.json`) are measured on 158 patient-disjoint images at the OOF validation-selected threshold `0.43` (with Shades-of-Gray color constancy, `BICUBIC` resizing, and 4x flip TTA). Because earlier notebook development reused this test split across candidates, treat test scores alongside the 628-image OOF validation result:

| Metric | 628 OOF Validation | 158 Held-Out Test |
|---|---:|---:|
| Accuracy | 85.51% | **85.44%** |
| Precision | — | **88.89%** |
| Malignant sensitivity/recall | 82.17% | **81.01%** |
| Specificity | 88.85% | **89.87%** |
| F1-score | — | **84.77%** |
| ROC-AUC | 92.73% | **93.38%** |

Test confusion matrix counts (`TN/FP/FN/TP` at threshold `0.43`):

- True negatives: 71
- False positives: 8
- False negatives: 15
- True positives: 64

External zero-shot internet check (`internet_test_images/`, 12 downloaded images): **8/12 (66.67%)** overall — 4/4 Wikimedia Commons (both benign and malignant), 4/4 external ISIC malignant, and 0/4 external ISIC-2016 contact-dermoscope benign nevi (domain shift from ISIC 2024 3D-TBP crops).

### 5. Why these metrics matter
Accuracy alone can hide missed malignant cases. Sensitivity measures how many malignant cases are detected. Specificity measures how many benign cases are correctly rejected. ROC-AUC measures ranking quality across thresholds. The project therefore reports all of these metrics rather than claiming accuracy alone.

### 6. Main contribution
The contribution is a reproducible, patient-aware ResNet50 screening pipeline and a usable local application. The project prioritizes transparent evaluation, medical metrics, threshold selection, and deployability.

For model comparison, alternative classifiers were also evaluated during experimentation. Their accuracies were:

- SVM (tabular metadata): 91.14%
- KNN (tabular metadata): 82.28%
- Random Forest (tabular metadata): 86.08%
- ResNet50 CNN 5-fold ensemble (image-only): 85.44% (93.38% ROC-AUC)

These tabular metadata values are separate comparison baselines (`tbp_lv_*` 3D-TBP features) and are not image-only predictions. The deployed system uses the image-only 5-fold ResNet50 CNN ensemble workflow (`85.44%` accuracy, `93.38%` ROC-AUC at threshold `0.43`); the optional CNN-plus-metadata experiment achieved 86.71% but is not part of the deployed report-aligned system.

### 7. Limitations
- The malignant class is much smaller than the benign class.
- The final test set contains 158 balanced images, so confidence intervals are wide.
- The result is not externally validated on a different hospital or camera system.
- The model may produce false positives and false negatives.
- The system must not be used as an autonomous diagnosis tool.
- The result is lower than the reported performance of some recent research papers because those papers may use different splits, preprocessing, class definitions, and validation protocols.

### 8. Common defence questions

**Why was ResNet50 selected?**  
ResNet50 supports deep feature learning with residual connections, has reliable ImageNet pretrained weights, and matches the CAP report methodology.

**Why use transfer learning?**  
Medical datasets are smaller than ImageNet. Pretrained visual features improve training stability and reduce the amount of data needed to learn basic image structures.

**Why split by patient?**  
Images from the same patient can be visually related. Patient-level splitting reduces leakage and gives a more realistic estimate of generalization.

**Why is sensitivity important?**  
A missed malignant lesion is more serious in a screening setting than an additional benign case sent for professional review.

**Why is the accuracy not above 90%?**  
The CAP report does not specify a mandatory accuracy target. The evaluation is patient-disjoint and transparent. Higher published results may use different protocols, and direct comparison is not valid without reproducing their exact methodology.

**Is the system a diagnosis tool?**  
No. It is an AI-assisted research screening prototype. A qualified dermatologist must review suspicious results.

### 9. Running the application
Double-click `run_app.bat`. On first launch, it creates a local Python environment and installs the application dependencies. The browser opens at `http://127.0.0.1:8765`. Upload a JPG or PNG lesion image. The app uses the project's saved ResNet50 and does not use Streamlit or another web framework.

### 10. Final statement
The project fulfills the CAP report scope by implementing and evaluating an ISIC-based ResNet50 CNN for binary skin lesion screening, with a working local interface and medically relevant evaluation evidence.
