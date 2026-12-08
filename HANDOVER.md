# Project handover: ISIC skin lesion screening app

## What this project is

This is a final-year research/education project for binary **Benign vs Malignant** skin-lesion image screening. The data source is ISIC 2024; the image model is the project's ResNet50 model. This is not a medical diagnostic system.

## Workspace and important files

Project folder: `D:\Users\Abhishek\Desktop\ESK` (from Windows Explorer), or `/mnt/c/Users/Abhishek/Desktop/ESK` in WSL.

- `Early_Skin_Cancer_Detection_System_Using_CNN.ipynb` — training/evaluation notebook. Use the project copy in this folder, not the separate Desktop notebook or a read-only notebook attachment.
- `app.py` — custom local Python HTTP server and upload UI. It uses no web framework.
- `run_app.bat` — Windows launcher; creates `.venv` and installs the small app dependency list if needed, then starts the app and opens a browser.
- `requirements-app.txt` — runtime requirements used by the launcher.
- `requirements.txt` — project dependencies.
- `README.md` — app instructions and limitations.
- `DEFENCE_NOTE.md` — project methodology and report notes.
- `skin_cancer_outputs/` — trained model artifacts, threshold/configuration if produced by a new notebook run, evaluation metrics, and comparison CSV.
- `test_app.py` — small app unit tests.

## Run the web app

1. On Windows, open the `ESK` folder and double-click `run_app.bat`.
2. Keep its terminal window open.
3. Open `http://127.0.0.1:8765` if the browser does not open automatically.
4. Upload a JPG/JPEG or PNG image up to 10 MB.
5. Press Ctrl+C in the terminal to stop.

The app binds only to localhost (`127.0.0.1`). It processes images in memory and does not save the uploaded photos. It loads the saved HDF5 5-fold ResNet50 ensemble first and falls back to the Keras ensemble artifact (both verified identical float32 exports). It runs CAP-report Image Readability Verification (blur, brightness, contrast, central lesion visibility), applies Shades-of-Gray color constancy + `BICUBIC` resizing + 4x flip TTA, and uses threshold `0.43`, selected on 628 out-of-fold validation predictions by maximum balanced accuracy subject to at least 75% malignant sensitivity. Without a valid validation threshold artifact, it uses `0.50`.

## Model and accuracy status

The current `skin_cancer_outputs/test_metrics.json` records **85.44% accuracy** on 158 patient-disjoint images (135/158 correct) at threshold `0.43`, with:

- Precision: 88.89%
- Sensitivity: 81.01% (64/79)
- Specificity: 89.87% (71/79)
- F1: 84.77%
- ROC-AUC: 93.38%
- Confusion matrix: TN=71, FP=8, FN=15, TP=64

On the 628-image 5-fold OOF validation split (`resnet50_validation_threshold.json`), accuracy is **85.51%**, sensitivity is **82.17%**, specificity is **88.85%**, and ROC-AUC is **92.73%**. Because earlier notebook cells reused the 158-image test split across candidates, treat test scores alongside the 628-image OOF validation benchmark. On 12 external internet images (`internet_test_images/`), accuracy is **8/12 (66.67%)** (4/4 Wikimedia Commons, 4/4 external ISIC malignant, 0/4 external ISIC-2016 contact-dermoscope nevi due to domain shift from ISIC 2024 3D-TBP crops).

The reported SVM/KNN/Random Forest baselines use ISIC tabular metadata and are separate from the image-only ResNet50. Do not call their accuracy ResNet50/CNN accuracy. The user previously specified ISIC and ResNet50 as the core image model; preserve that constraint.

## Data and notebook

- Raw dataset is expected at `D:\ISIC_2024_Training_Input`; WSL generally accesses it as `/mnt/d/ISIC_2024_Training_Input`.
- The notebook supports an `ISIC_DATA_DIR` environment override.
- The label target is `iddx_1`, with Indeterminate cases excluded.
- The train/validation/test partition is patient-disjoint, but repeated test comparisons in the notebook mean the test results are exploratory.
- Before training, verify the model split and output files. Never use the held-out test set to choose checkpoints, thresholds, or experiment settings.
- Notebook code/output may be stale. Trust the latest successful run's JSON artifacts over saved cell outputs, and inspect timestamps/content before quoting results.

## Safety and product limitations

- A model output is a screening estimate, not a clinical diagnosis or calibrated medical probability.
- A benign estimate does not rule out cancer.
- The app has not been validated for arbitrary phone cameras, lighting, skin tones, or clinical use.
- Suspicious, changing, bleeding, painful, or concerning lesions should be assessed by a qualified healthcare professional.

## Recent app implementation notes

- `app.py` implements a stdlib HTTP server and inline HTML/CSS/JS UI with CAP-report Image Readability Verification (`verify_image_readability`, HTTP 422 retry guidance), Shades-of-Gray color constancy, `BICUBIC` resizing, and 4x flip TTA.
- `test_app.py` covers upload preprocessing, color constancy, invalid bytes, readability rejection (flat, dark, overexposed, blurred), 4x TTA prediction mapping, validation-only threshold configuration, and page title — **8/8 unit tests pass**.
- Live HTTP server verification passed for `/`, `/api/health`, `/api/predict` across 12 downloaded internet images, readability rejection cases, and both `.h5` and `.keras` Windows CPU model loading.

## Suggested starting point for future work

1. Read this file and `README.md`.
2. Inspect the current `app.py`, launcher, installed local Python environment, model files, and current metrics before changing anything.
3. Check whether app tests pass using the active environment.
4. Keep edits surgical, don't touch read-only attachment snapshots, and don't overwrite user changes without reviewing them.
