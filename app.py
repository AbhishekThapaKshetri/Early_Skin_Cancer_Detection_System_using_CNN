"""Small local web app for the project's image-only ResNet50 model."""

from __future__ import annotations

import base64
import binascii
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError
from tensorflow.keras.applications.resnet50 import preprocess_input

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "skin_cancer_outputs"
MODEL_CANDIDATES = (
    OUTPUT_DIR / "early_skin_cancer_resnet50_binary_inference.h5",
    OUTPUT_DIR / "early_skin_cancer_resnet50_binary.keras",
)
THRESHOLD_PATH = OUTPUT_DIR / "resnet50_validation_threshold.json"
CLASS_NAMES = ("Benign", "Malignant")
IMAGE_SIZE = (224, 224)
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 40_000_000
MIN_LAPLACIAN_VARIANCE = 1.5
MIN_MEAN_LUMINANCE = 25.0
MAX_MEAN_LUMINANCE = 235.0
MAX_CLIPPED_FRACTION = 0.65
MIN_STD_LUMINANCE = 3.0
MIN_DYNAMIC_RANGE = 10.0
MIN_CENTER_STD_LUMINANCE = 2.0
MIN_CENTER_DYNAMIC_RANGE = 6.0
HOST = "127.0.0.1"
PORT = 8765

_model: Any = None
_model_path: Path | None = None
_model_lock = threading.Lock()
_inference_lock = threading.Lock()

PAGE = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="theme-color" content="#f4f7f4">
  <title>Early Skin Cancer Detection System Using CNN</title>
  <style>
    :root {
      color-scheme: light;
      --ink: #18332d;
      --muted: #61736d;
      --paper: #ffffff;
      --canvas: #f4f7f4;
      --line: #dce6df;
      --green: #23634e;
      --green-soft: #e9f4ed;
      --amber: #85550b;
      --amber-soft: #fff5df;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--canvas);
      color: var(--ink);
      font: 16px/1.55 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    main { width: min(900px, calc(100% - 32px)); margin: 44px auto; }
    header { margin-bottom: 24px; }
    .eyebrow { color: var(--green); font-size: .76rem; font-weight: 750; letter-spacing: .12em; text-transform: uppercase; }
    h1 { margin: 8px 0; font-size: clamp(2rem, 5vw, 3.15rem); line-height: 1.08; letter-spacing: -.04em; }
    header p, .muted { color: var(--muted); }
    .notice {
      margin: 22px 0;
      padding: 14px 17px;
      border: 1px solid #ecd49d;
      border-radius: 12px;
      background: var(--amber-soft);
      color: #68430a;
    }
    .panel {
      padding: clamp(20px, 4vw, 34px);
      border: 1px solid var(--line);
      border-radius: 18px;
      background: var(--paper);
      box-shadow: 0 12px 38px #18332d0b;
    }
    .drop {
      display: grid;
      min-height: 190px;
      place-items: center;
      padding: 24px;
      border: 2px dashed #a9beb2;
      border-radius: 14px;
      background: #fafcf9;
      text-align: center;
      cursor: pointer;
    }
    .drop:focus-within, .drop.drag { border-color: var(--green); background: var(--green-soft); }
    .drop strong { display: block; font-size: 1.05rem; }
    .drop small { display: block; margin-top: 5px; color: var(--muted); }
    input[type=file] { display: block; max-width: 100%; margin: 14px auto 0; }
    button {
      width: 100%;
      margin-top: 18px;
      padding: 14px 18px;
      border: 0;
      border-radius: 10px;
      background: var(--green);
      color: #fff;
      font: inherit;
      font-weight: 700;
      cursor: pointer;
    }
    button:hover { background: #174d3b; }
    button:disabled { cursor: wait; opacity: .65; }
    .result { margin-top: 24px; padding: 22px; border-radius: 14px; background: var(--green-soft); }
    .result.alert { background: var(--amber-soft); }
    .result h2 { margin: 4px 0 0; font-size: 1.7rem; }
    .probability { margin-top: 18px; }
    .probability-label { display: flex; justify-content: space-between; gap: 12px; margin: 11px 0 5px; }
    .track { height: 10px; overflow: hidden; border-radius: 8px; background: #e7ece8; }
    .fill { height: 100%; border-radius: inherit; background: var(--green); }
    .fill.malignant { background: #bd6625; }
    .error { margin-top: 16px; color: #a12b24; font-weight: 650; }
    .error-card {
      margin-top: 18px;
      padding: 16px 18px;
      border: 1px solid #e5b8b4;
      border-radius: 12px;
      background: #fdf2f2;
      color: #7d1e18;
    }
    .error-card strong { display: block; margin-bottom: 6px; }
    .error-card ul { margin: 8px 0 0 18px; padding: 0; font-weight: 450; }
    .quality-badge {
      display: inline-block;
      margin-top: 10px;
      padding: 4px 10px;
      border-radius: 999px;
      background: #ffffffb8;
      border: 1px solid #c9ddd1;
      font-size: .82rem;
      font-weight: 600;
      color: var(--ink);
    }
    .hidden { display: none !important; }
    #preview { display: block; max-width: min(100%, 420px); max-height: 340px; margin: 22px auto 0; border-radius: 12px; object-fit: contain; }
    footer { margin: 25px 2px; color: var(--muted); font-size: .9rem; }
    @media (max-width: 560px) { main { margin: 24px auto; } .drop { min-height: 160px; } }
  </style>
</head>
<body>
  <main>
    <header>
      <div class="eyebrow">Local ResNet50 screening tool</div>
      <h1>Early Skin Cancer Detection System Using CNN</h1>
      <p>Choose a clear, close-up lesion photo to see the model's Benign/Malignant estimate.</p>
    </header>
    <div class="notice"><strong>Not a diagnosis.</strong> This research prototype can make mistakes. A benign estimate does not rule out cancer. For a changing, bleeding, painful, or concerning lesion, contact a qualified healthcare professional.</div>
    <section class="panel" aria-label="Upload a lesion image">
      <form id="upload-form">
        <label class="drop" id="drop-zone">
          <span><strong>Choose or drop a lesion photo</strong><small>JPG or PNG · maximum 10 MB · image stays on this computer</small>
            <input id="image-file" type="file" accept="image/jpeg,image/png,.jpg,.jpeg,.png">
          </span>
        </label>
        <img id="preview" class="hidden" alt="Selected lesion image preview">
        <button id="analyze" type="submit" disabled>Analyze image</button>
      </form>
      <div id="error" class="error-card hidden" role="alert">
        <strong id="error-title"></strong>
        <span id="error-detail"></span>
        <ul id="error-tips" class="hidden"></ul>
      </div>
      <section id="result" class="result hidden" aria-live="polite">
        <div class="eyebrow">Model screening estimate</div>
        <h2 id="prediction"></h2>
        <p id="decision-copy" class="muted"></p>
        <div id="quality-badge" class="quality-badge hidden"></div>
        <div class="probability">
          <div class="probability-label"><span>Benign score</span><strong id="benign-score"></strong></div>
          <div class="track"><div id="benign-fill" class="fill"></div></div>
          <div class="probability-label"><span>Malignant score</span><strong id="malignant-score"></strong></div>
          <div class="track"><div id="malignant-fill" class="fill malignant"></div></div>
        </div>
        <p id="threshold-note" class="muted"></p>
      </section>
    </section>
    <footer>Runs locally at 127.0.0.1 using this project's trained ResNet50 and ISIC labels. Uploaded images are processed in memory and are not saved by this app. Scores are model outputs, not calibrated medical probabilities.</footer>
  </main>
  <script>
    const form = document.querySelector("#upload-form");
    const fileInput = document.querySelector("#image-file");
    const button = document.querySelector("#analyze");
    const errorBox = document.querySelector("#error");
    const errorTitle = document.querySelector("#error-title");
    const errorDetail = document.querySelector("#error-detail");
    const errorTips = document.querySelector("#error-tips");
    const resultBox = document.querySelector("#result");
    const qualityBadge = document.querySelector("#quality-badge");
    const preview = document.querySelector("#preview");
    const dropZone = document.querySelector("#drop-zone");
    let selectedFile = null;

    function showError(message, tips = [], title = "Unable to analyze image") {
      errorTitle.textContent = title;
      errorDetail.textContent = message;
      errorTips.innerHTML = "";
      if (Array.isArray(tips) && tips.length > 0) {
        for (const tip of tips) {
          const li = document.createElement("li");
          li.textContent = tip;
          errorTips.appendChild(li);
        }
        errorTips.classList.remove("hidden");
      } else {
        errorTips.classList.add("hidden");
      }
      errorBox.classList.remove("hidden");
      resultBox.classList.add("hidden");
    }

    function chooseFile(file) {
      selectedFile = file || null;
      errorBox.classList.add("hidden");
      resultBox.classList.add("hidden");
      button.disabled = !selectedFile;
      if (!selectedFile) {
        preview.classList.add("hidden");
        preview.removeAttribute("src");
        return;
      }
      if (!["image/jpeg", "image/png"].includes(selectedFile.type)) {
        showError("Please choose a JPG or PNG image.");
        button.disabled = true;
        return;
      }
      if (selectedFile.size > 10 * 1024 * 1024) {
        showError("This image is over the 10 MB limit.");
        button.disabled = true;
        return;
      }
      preview.src = URL.createObjectURL(selectedFile);
      preview.classList.remove("hidden");
    }

    fileInput.addEventListener("change", () => chooseFile(fileInput.files[0]));
    for (const eventName of ["dragenter", "dragover"]) {
      dropZone.addEventListener(eventName, event => {
        event.preventDefault();
        dropZone.classList.add("drag");
      });
    }
    for (const eventName of ["dragleave", "drop"]) {
      dropZone.addEventListener(eventName, event => {
        event.preventDefault();
        dropZone.classList.remove("drag");
      });
    }
    dropZone.addEventListener("drop", event => {
      const file = event.dataTransfer.files[0];
      chooseFile(file);
    });

    form.addEventListener("submit", async event => {
      event.preventDefault();
      if (!selectedFile || button.disabled) return;
      button.disabled = true;
      button.textContent = "Analyzing…";
      errorBox.classList.add("hidden");
      resultBox.classList.add("hidden");
      try {
        const dataUrl = await new Promise((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve(reader.result);
          reader.onerror = () => reject(new Error("Could not read the selected image."));
          reader.readAsDataURL(selectedFile);
        });
        const response = await fetch("/api/predict", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({image: dataUrl})
        });
        const payload = await response.json();
        if (!response.ok) {
          const tips = Array.isArray(payload.guidance) ? payload.guidance : [];
          const title = payload.readability_failed
            ? "Image quality check failed — please upload a new photo"
            : "Unable to analyze image";
          showError(payload.error || "The image could not be analyzed.", tips, title);
          return;
        }

        document.querySelector("#prediction").textContent = payload.prediction;
        document.querySelector("#decision-copy").textContent = payload.prediction === "Malignant"
          ? "The model score is above its screening threshold. Please arrange prompt assessment by a qualified healthcare professional."
          : "The model score is below its screening threshold. This does not rule out cancer or replace professional assessment.";
        if (payload.readability) {
          qualityBadge.textContent = `Readability verified · ${payload.tta_views || 1}x view evaluation`;
          qualityBadge.classList.remove("hidden");
        } else {
          qualityBadge.classList.add("hidden");
        }
        document.querySelector("#benign-score").textContent = `${(payload.benign_score * 100).toFixed(1)}%`;
        document.querySelector("#malignant-score").textContent = `${(payload.malignant_score * 100).toFixed(1)}%`;
        document.querySelector("#benign-fill").style.width = `${payload.benign_score * 100}%`;
        document.querySelector("#malignant-fill").style.width = `${payload.malignant_score * 100}%`;
        document.querySelector("#threshold-note").textContent = `Decision threshold: ${(payload.threshold * 100).toFixed(0)}% malignant score.`;
        resultBox.classList.toggle("alert", payload.prediction === "Malignant");
        resultBox.classList.remove("hidden");
      } catch (error) {
        showError(error.message);
      } finally {
        button.disabled = !selectedFile;
        button.textContent = "Analyze image";
      }
    });
  </script>
</body>
</html>
"""


class InvalidUploadError(ValueError):
    """The supplied bytes are not an acceptable lesion image."""


class UnreadableImageError(InvalidUploadError):
    """The uploaded image failed readability verification and needs recapture."""

    def __init__(self, message: str, issues: list[str], guidance: list[str]) -> None:
        super().__init__(message)
        self.issues = issues
        self.guidance = guidance


def get_model_path() -> Path:
    for candidate in MODEL_CANDIDATES:
        if candidate.is_file():
            return candidate
    expected = "\n".join(f"  - {candidate}" for candidate in MODEL_CANDIDATES)
    raise FileNotFoundError(f"Trained ResNet50 model not found. Expected one of:\n{expected}")


def get_threshold() -> float:
    if not THRESHOLD_PATH.is_file():
        return 0.5
    try:
        with THRESHOLD_PATH.open(encoding="utf-8") as file:
            settings = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read validation threshold file: {THRESHOLD_PATH}") from exc
    if settings.get("selection_split") != "validation":
        raise RuntimeError("The configured model threshold must be selected using validation data.")
    threshold = settings.get("threshold")
    if not isinstance(threshold, (int, float)) or not 0.0 < float(threshold) < 1.0:
        raise RuntimeError("The validation threshold must be a number between 0 and 1.")
    return float(threshold)


def load_model() -> tuple[Any, Path]:
    global _model, _model_path
    if _model is None:
        with _model_lock:
            if _model is None:
                _model_path = get_model_path()
                _model = tf.keras.models.load_model(_model_path, compile=False)
    if _model_path is None:
        raise RuntimeError("The model loaded without a model path.")
    return _model, _model_path


def _decode_pil_image(encoded_image: str) -> Image.Image:
    if not isinstance(encoded_image, str):
        raise InvalidUploadError("Please select an image to analyze.")
    if encoded_image.startswith("data:"):
        header, separator, encoded_image = encoded_image.partition(",")
        if not separator or not header.startswith(("data:image/jpeg;base64", "data:image/png;base64")):
            raise InvalidUploadError("Please upload a JPG or PNG image.")
    if len(encoded_image) > (MAX_IMAGE_BYTES * 4 // 3) + 8:
        raise InvalidUploadError("The image exceeds the 10 MB upload limit.")
    try:
        image_bytes = base64.b64decode(encoded_image, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InvalidUploadError("The uploaded image data is invalid. Please select the image again.") from exc
    if not image_bytes:
        raise InvalidUploadError("The selected image is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise InvalidUploadError("The image exceeds the 10 MB upload limit.")

    try:
        with Image.open(BytesIO(image_bytes)) as opened:
            if opened.format not in {"JPEG", "PNG"}:
                raise InvalidUploadError("Please upload a JPG or PNG image.")
            if opened.width < 32 or opened.height < 32:
                raise InvalidUploadError("Image dimensions are too small; use a clear lesion photo.")
            if opened.width * opened.height > MAX_PIXELS:
                raise InvalidUploadError("Image dimensions are too large to process safely.")
            opened.verify()
        with Image.open(BytesIO(image_bytes)) as opened:
            return ImageOps.exif_transpose(opened).convert("RGB")
    except InvalidUploadError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise InvalidUploadError("The image file is invalid or damaged. Please choose another JPG or PNG.") from exc


def verify_image_readability(image: Image.Image) -> dict[str, float]:
    """Verify focus, brightness, contrast, and central lesion visibility per CAP Sections 5.3.4-5.3.6."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    luminance = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    gray_pil = image.convert("L")
    width, height = gray_pil.size
    scale = 224.0 / max(width, height)
    scaled_w = max(32, int(round(width * scale)))
    scaled_h = max(32, int(round(height * scale)))
    gray_scaled = np.asarray(
        gray_pil.resize((scaled_w, scaled_h), resample=Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    laplacian = (
        gray_scaled[:-2, 1:-1]
        + gray_scaled[2:, 1:-1]
        + gray_scaled[1:-1, :-2]
        + gray_scaled[1:-1, 2:]
        - 4.0 * gray_scaled[1:-1, 1:-1]
    )
    laplacian_variance = float(np.var(laplacian))

    mean_luminance = float(np.mean(luminance))
    std_luminance = float(np.std(luminance))
    p5, p95 = np.percentile(luminance, [5, 95])
    dynamic_range = float(p95 - p5)
    dark_fraction = float(np.mean(luminance < 15.0))
    bright_fraction = float(np.mean(luminance > 245.0))

    y0, y1 = int(height * 0.2), max(int(height * 0.2) + 1, int(height * 0.8))
    x0, x1 = int(width * 0.2), max(int(width * 0.2) + 1, int(width * 0.8))
    center_lum = luminance[y0:y1, x0:x1]
    center_std = float(np.std(center_lum))
    cp5, cp95 = np.percentile(center_lum, [5, 95])
    center_dynamic_range = float(cp95 - cp5)

    issues: list[str] = []
    guidance: list[str] = []

    if mean_luminance < MIN_MEAN_LUMINANCE or dark_fraction > MAX_CLIPPED_FRACTION:
        issues.append("too dark / underexposed")
        guidance.append("Move to brighter, even indirect lighting without casting a shadow over the lesion.")
    elif mean_luminance > MAX_MEAN_LUMINANCE or bright_fraction > MAX_CLIPPED_FRACTION:
        issues.append("overexposed / washed out")
        guidance.append("Avoid direct camera flash or harsh glare so skin texture and colors remain visible.")

    if std_luminance < MIN_STD_LUMINANCE or dynamic_range < MIN_DYNAMIC_RANGE:
        issues.append("insufficient contrast")
        guidance.append("Ensure the lesion stands out clearly from surrounding skin without heavy haze or solid background.")
    elif center_std < MIN_CENTER_STD_LUMINANCE and center_dynamic_range < MIN_CENTER_DYNAMIC_RANGE:
        issues.append("lesion not clearly visible in center")
        guidance.append("Center the skin lesion in the frame so its borders and color variation are clearly visible.")

    if laplacian_variance < MIN_LAPLACIAN_VARIANCE:
        issues.append("excessive blur / low focus")
        guidance.append("Hold the camera steady and tap to focus directly on the lesion before capturing.")

    if issues:
        summary = "Please upload a clearer lesion photo (" + ", ".join(issues) + ")."
        raise UnreadableImageError(summary, issues=issues, guidance=guidance)

    return {
        "laplacian_variance": round(laplacian_variance, 2),
        "mean_luminance": round(mean_luminance, 2),
        "std_luminance": round(std_luminance, 2),
        "dynamic_range": round(dynamic_range, 2),
    }


def apply_color_constancy(image_array: np.ndarray, power: int = 6) -> np.ndarray:
    """Normalize scene lighting via Minkowski Shades-of-Gray color constancy (CAP Report Section 1)."""
    arr = image_array.astype(np.float32)
    channel_norms = np.power(
        np.mean(np.power(np.maximum(arr, 1e-6), power), axis=(0, 1)),
        1.0 / power,
    )
    mean_norm = np.mean(channel_norms)
    scale = mean_norm / np.maximum(channel_norms, 1e-6)
    return np.clip(arr * scale[None, None, :], 0.0, 255.0)


def preprocess_pil_image(image: Image.Image) -> np.ndarray:
    resized = image.resize(IMAGE_SIZE, resample=Image.Resampling.BICUBIC)
    array = apply_color_constancy(np.asarray(resized, dtype=np.float32))
    return preprocess_input(np.expand_dims(array, axis=0))


def build_tta_batch(image: Image.Image) -> np.ndarray:
    resized = image.resize(IMAGE_SIZE, resample=Image.Resampling.BICUBIC)
    base = apply_color_constancy(np.asarray(resized, dtype=np.float32))
    batch = np.stack(
        [
            base,
            base[:, ::-1, :],
            base[::-1, :, :],
            base[::-1, ::-1, :],
        ],
        axis=0,
    )
    return preprocess_input(batch)


def decode_image(encoded_image: str) -> np.ndarray:
    image = _decode_pil_image(encoded_image)
    return preprocess_pil_image(image)


def predict_image(encoded_image: str) -> dict[str, Any]:
    image = _decode_pil_image(encoded_image)
    readability = verify_image_readability(image)
    model_batch = build_tta_batch(image)
    threshold = get_threshold()
    model, _ = load_model()
    with _inference_lock:
        output = np.asarray(model.predict(model_batch, verbose=0))
    if output.ndim != 2 or output.shape[1] != 1 or output.shape[0] not in (1, len(model_batch)):
        raise RuntimeError(f"Expected sigmoid predictions, got model output shape {output.shape}.")
    scores = output[:, 0].astype(np.float64)
    if not np.isfinite(scores).all() or not ((scores >= 0.0) & (scores <= 1.0)).all():
        raise RuntimeError("The model returned an invalid score.")
    malignant_score = float(np.mean(scores))
    return {
        "prediction": CLASS_NAMES[int(malignant_score >= threshold)],
        "benign_score": 1.0 - malignant_score,
        "malignant_score": malignant_score,
        "threshold": threshold,
        "tta_views": int(len(model_batch)),
        "readability": readability,
    }


class SkinLesionHandler(BaseHTTPRequestHandler):
    server_version = "LocalLesionScreen/1.0"
    sys_version = ""

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self._send(status, "application/json; charset=utf-8", body)

    def do_GET(self) -> None:
        if self.path == "/":
            self._send(200, "text/html; charset=utf-8", PAGE.encode("utf-8"))
            return
        if self.path == "/api/health":
            try:
                _, model_path = load_model()
                threshold = get_threshold()
            except (FileNotFoundError, RuntimeError, OSError, tf.errors.OpError, ValueError) as exc:
                self._send_json(503, {"ready": False, "error": str(exc)})
                return
            self._send_json(200, {"ready": True, "model": model_path.name, "threshold": threshold})
            return
        self._send_json(404, {"error": "Page not found."})

    def do_POST(self) -> None:
        if self.path != "/api/predict":
            self._send_json(404, {"error": "Endpoint not found."})
            return
        content_type = self.headers.get("Content-Type", "")
        if not content_type.lower().startswith("application/json"):
            self._send_json(415, {"error": "Expected an image upload encoded as JSON."})
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Invalid request size."})
            return
        maximum_request_size = (MAX_IMAGE_BYTES * 4 // 3) + 16_384
        if content_length <= 0 or content_length > maximum_request_size:
            self._send_json(413, {"error": "The image exceeds the 10 MB upload limit or the request is empty."})
            return
        try:
            request_body = self.rfile.read(content_length)
            request_data = json.loads(request_body)
            prediction = predict_image(request_data.get("image"))
        except (UnicodeDecodeError, json.JSONDecodeError, AttributeError) as exc:
            self._send_json(400, {"error": "Invalid upload request. Choose a JPG or PNG image."})
            return
        except UnreadableImageError as exc:
            self._send_json(
                422,
                {
                    "error": str(exc),
                    "readability_failed": True,
                    "issues": exc.issues,
                    "guidance": exc.guidance,
                },
            )
            return
        except InvalidUploadError as exc:
            self._send_json(400, {"error": str(exc)})
            return
        except (FileNotFoundError, RuntimeError, OSError) as exc:
            print(f"Prediction unavailable: {exc}")
            self._send_json(503, {"error": "The model is not ready. Check that the trained model files are present."})
            return
        self._send_json(200, prediction)

    def log_message(self, format_string: str, *args: Any) -> None:
        # Do not log request bodies, uploaded content, or client filenames.
        print(f"{self.address_string()} - {format_string % args}")


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), SkinLesionHandler)
    server.daemon_threads = True
    url = f"http://{HOST}:{PORT}"
    print(f"Early Skin Cancer Detection System Using CNN: {url}")
    print("This is a research screening aid, not a medical diagnosis. Press Ctrl+C to stop.")
    threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping the local app.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
