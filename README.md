# Early Skin Cancer Detection System Using CNN

A small, locally running upload page for the project's ISIC-trained ResNet50. The user interface and web server are written in this project; they do not use Streamlit or another web framework.

## Project files

- `Early_Skin_Cancer_Detection_System_Using_CNN.ipynb` — main training and evaluation workflow: prepares ISIC labels and patient-level splits, trains/evaluates ResNet50, and saves model and result artifacts.
- `Early_Skin_Cancer_Detection_System_Using_CNN_final.ipynb` — a separate/final notebook copy; check which notebook has the latest run before relying on saved outputs.
- `app.py` — local web server, browser page, image validation/preprocessing, model loading, and prediction endpoint.
- `run_app.bat` — Windows launcher that creates `.venv` if needed, installs app dependencies, and starts the web server.
- `requirements-app.txt` — smaller dependency set for running the app; `requirements.txt` includes project/notebook dependencies too.
- `test_app.py` — unit tests for the app's image handling, prediction mapping, threshold validation, and page title.
- `skin_cancer_outputs/` — trained model files and generated evaluation/configuration artifacts.
- `DEFENCE_NOTE.md` — methodology and project/report notes. `HANDOVER.md` and `AI_HANDOFF_NOTE.md` are continuation notes; check current artifacts when their results disagree.
- `referance/` — local reference material; not required by the app and not included in the public repository.
- Large `.keras` and `.h5` model files are stored with Git LFS. Install Git LFS before cloning to retrieve the model files.
- The image files in `demo_test_data/` and `internet_test_images/` are not included because their redistribution terms have not been verified; their manifests remain available.

## Processing pipeline

### Model training

1. Read the ISIC metadata and lesion images from `D:\ISIC_2024_Training_Input` (or set `ISIC_DATA_DIR`).
2. Use `iddx_1` to form the Benign/Malignant labels and exclude indeterminate labels.
3. Split by patient into training/validation (`628` balanced `train_val` images + `8,309` non-test benign pool images) and held-out test (`158` images) sets to prevent patient overlap.
4. Resize images to 224 × 224 RGB (`BICUBIC`), apply Shades-of-Gray (`p=6`) color constancy and ResNet50 preprocessing, and augment training images (90° rotations, flips, random crop, color jitter).
5. Train a 5-fold patient-disjoint ImageNet-pretrained ResNet50 ensemble with two-stage full-network fine-tuning; select the operating threshold (`0.43`) strictly from 628 out-of-fold validation predictions.
6. Export the unified float32 5-fold ensemble and metrics under `skin_cancer_outputs/`.

### Web app prediction

1. `run_app.bat` starts `app.py`, which serves the page locally at `http://127.0.0.1:8765`.
2. The browser accepts a JPG/PNG up to 10 MB and posts the image to `/api/predict` as JSON; `/api/health` reports model readiness.
3. `app.py` decodes the image, corrects EXIF orientation, runs CAP-report **Image Readability Verification** (blur, brightness, contrast, central lesion visibility; returning HTTP 422 with retry guidance if unreadable), resizes (`BICUBIC`) to 224 × 224, applies Shades-of-Gray color constancy, and builds a 4× flip TTA batch with ResNet50 preprocessing.
4. The app loads the inference HDF5 5-fold ensemble if present, otherwise the Keras copy, and averages predictions across the 4 TTA views.
5. It maps the averaged sigmoid score to Benign/Malignant using the validation-selected threshold (`0.43`) when configured, otherwise `0.50`; it returns both scores and readability telemetry to the page.

Uploads are processed in memory and are not saved. The output is a research screening estimate, not a diagnosis or calibrated medical probability.

## Start on Windows

Install Git LFS before cloning so the trained model files are downloaded instead of LFS pointer files.

1. Make sure the trained model exists at `skin_cancer_outputs/early_skin_cancer_resnet50_binary.keras` (or the HDF5 inference copy).
2. Double-click `run_app.bat`.
3. On first launch, the script creates `.venv` and installs the small app dependency list. This can take several minutes and needs an internet connection.
4. The app opens at `http://127.0.0.1:8765`. If it does not open automatically, paste that address into your browser.
5. Choose a JPG or PNG image (maximum 10 MB). Press **Ctrl+C** in the console window to stop the server.

The app processes the upload in memory and binds only to `127.0.0.1`, so it is not exposed as a public website. It does not save uploaded photos.

## What the result means

The app displays the model's Benign/Malignant screening estimate and its two output scores. These scores are not calibrated medical probabilities. The current OOF validation-selected threshold is `0.43`; the app uses `skin_cancer_outputs/resnet50_validation_threshold.json` only when it explicitly records `validation` as the selection split, otherwise it uses `0.50`. On the 158-image test split in `test_metrics.json`, the Phase 2 5-fold ensemble achieves **85.44% accuracy** and **93.38% ROC-AUC** (`85.51%` accuracy / `92.73%` ROC-AUC on 628 OOF validation images). Because earlier notebook experiments accessed this test split, treat test metrics as exploratory alongside the OOF validation benchmark.

This is a research demonstration, not a medical diagnosis. It has not been validated for arbitrary phone photos, lighting, skin tones, or clinical use. A benign estimate cannot rule out cancer; seek professional advice for any lesion that is changing or concerning.
