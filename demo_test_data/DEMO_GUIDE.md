# Live Demo Test Data Guide (`demo_test_data/`)

Run `run_app.bat` (or open `http://127.0.0.1:8765`), click **Choose File**, and pick files from this folder.
Decision threshold: **43%** (`0.43`, selected strictly on out-of-fold validation).

## Quick 3-Minute Demo Script
1. **Warm-up (10s before presenting):** Upload `01_malignant/01_clinical_melanoma.jpg` once so TensorFlow caches the graph (`~21s` cold, `<2s` warm afterwards).
2. **Malignant case:** Upload `01_malignant/01_clinical_melanoma.jpg` or `01_malignant/04_isic2024_test_malignant_ISIC_4591437.jpg` -> predicts **Malignant**.
3. **Benign case:** Upload `02_benign/01_dermoscopic_nevus_reticular.jpg` or `02_benign/04_isic2024_test_benign_ISIC_3934973.jpg` -> predicts **Benign**.
4. **Image Readability Gate (CAP Sections 5.3.4-5.3.6):** Upload `03_quality_gate_rejections/01_too_blurred_lesion.jpg` or `02_too_dark_photo.jpg` -> UI blocks unsafe prediction and asks for a clearer photo.
5. **Honest Q&A (optional):** Show `04_borderline_domain_shift_examples/` to explain 3D-TBP vs contact-dermoscopy domain shift and why clinical review remains essential.

## Verified File Inventory

| Folder | File | Lesion / Condition | Source | Verified Output |
| --- | --- | --- | --- | --- |
| `01_malignant` | `01_clinical_melanoma.jpg` | Melanoma (Malignant) | External online (clinical photography) | **Malignant** (Mal 95.1% / Ben 4.9%) |
| `01_malignant` | `02_clinical_bcc.jpg` | Basal cell carcinoma (Malignant) | Wikimedia Commons (clinical photography) | **Malignant** (Mal 87.7% / Ben 12.3%) |
| `01_malignant` | `03_dermoscopic_melanoma_invasive.jpg` | Melanoma Invasive (Malignant) | ISIC Archive v2 (dermoscopic) | **Malignant** (Mal 98.5% / Ben 1.5%) |
| `01_malignant` | `04_isic2024_test_malignant_ISIC_4591437.jpg` | Malignant::Malignant melanocytic proliferations (Melanoma)::Melanoma Invasive::Melanoma Invasive, Nodular (posterior torso) | ISIC 2024 held-out test split (3D-TBP crop) | **Malignant** (Mal 97.8% / Ben 2.2%) |
| `01_malignant` | `05_isic2024_test_malignant_ISIC_7655277.jpg` | Malignant::Malignant melanocytic proliferations (Melanoma)::Melanoma in situ::Melanoma in situ, Superficial spreading (anterior torso) | ISIC 2024 held-out test split (3D-TBP crop) | **Malignant** (Mal 95.2% / Ben 4.8%) |
| `01_malignant` | `06_isic2024_test_malignant_ISIC_0699524.jpg` | Malignant::Malignant adnexal epithelial proliferations - Follicular::Basal cell carcinoma::Basal cell carcinoma, Nodular (lower extremity) | ISIC 2024 held-out test split (3D-TBP crop) | **Malignant** (Mal 92.7% / Ben 7.3%) |
| `02_benign` | `01_dermoscopic_nevus_reticular.jpg` | Reticular nevus (Benign) | Wikimedia Commons (dermoscopic) | **Benign** (Mal 1.6% / Ben 98.4%) |
| `02_benign` | `02_dermoscopic_seborrheic_keratosis_1.jpg` | Seborrheic keratosis (Benign) | Wikimedia Commons (dermoscopic) | **Benign** (Mal 10.0% / Ben 90.0%) |
| `02_benign` | `03_dermoscopic_seborrheic_keratosis_2.jpg` | Seborrheic keratosis (Benign) | ISIC Archive v2 (dermoscopic) | **Benign** (Mal 25.4% / Ben 74.6%) |
| `02_benign` | `04_isic2024_test_benign_ISIC_3934973.jpg` | Benign (posterior torso) | ISIC 2024 held-out test split (3D-TBP crop) | **Benign** (Mal 2.5% / Ben 97.5%) |
| `02_benign` | `05_isic2024_test_benign_ISIC_1082158.jpg` | Benign (anterior torso) | ISIC 2024 held-out test split (3D-TBP crop) | **Benign** (Mal 4.5% / Ben 95.5%) |
| `02_benign` | `06_isic2024_test_benign_ISIC_9183472.jpg` | Benign (lower extremity) | ISIC 2024 held-out test split (3D-TBP crop) | **Benign** (Mal 4.5% / Ben 95.5%) |
| `03_quality_gate_rejections` | `01_too_blurred_lesion.jpg` | Out-of-focus / blurred photo | Synthetic out-of-focus blur (JPEG) from nevus photo | HTTP 422: Rejected (Readability Gate 422) |
| `03_quality_gate_rejections` | `02_too_dark_photo.jpg` | Underexposed / dark photo | Synthetic underexposure from Melanoma.jpg | HTTP 422: Rejected (Readability Gate 422) |
| `03_quality_gate_rejections` | `03_overexposed_washed_out.jpg` | Overexposed / glare-washed photo | Synthetic overexposure from Melanoma.jpg | HTTP 422: Rejected (Readability Gate 422) |
| `03_quality_gate_rejections` | `04_flat_low_contrast.jpg` | No visible lesion / zero contrast | Synthetic flat frame | HTTP 422: Rejected (Readability Gate 422) |
| `03_quality_gate_rejections` | `05_unsupported_format_sample.gif` | Unsupported file format (GIF) | Synthetic GIF export of Melanoma.jpg | HTTP 400: Rejected (Invalid Format 400) |
| `04_borderline_domain_shift_examples` | `01_false_positive_isic2016_nevus.jpg` | Benign nevus (ground truth) | ISIC-2016 Archive (contact dermoscopy) | **Malignant** (Mal 96.4% / Ben 3.6%) |
| `04_borderline_domain_shift_examples` | `02_false_negative_dermoscopic_bcc.jpg` | Basal cell carcinoma (ground truth) | ISIC Archive v2 (dermoscopic) | **Benign** (Mal 22.0% / Ben 78.0%) |
