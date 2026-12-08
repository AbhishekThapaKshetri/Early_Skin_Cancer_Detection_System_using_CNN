import base64
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import app


class FakeModel:
    def __init__(self, score: float) -> None:
        self.score = score
        self.input_shape = None

    def predict(self, model_input: np.ndarray, verbose: int = 0) -> np.ndarray:
        self.input_shape = model_input.shape
        return np.full((len(model_input), 1), self.score, dtype=np.float32)


def _encode_png(image: Image.Image) -> str:
    from io import BytesIO

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def png_data_url() -> str:
    return _encode_png(Image.new("RGB", (64, 64), color=(140, 70, 50)))


def lesion_png_data_url() -> str:
    arr = np.full((128, 128, 3), [195, 155, 135], dtype=np.uint8)
    yy, xx = np.ogrid[:128, :128]
    dist = np.sqrt((yy - 64) ** 2 + (xx - 64) ** 2)
    lesion_mask = dist <= 26
    arr[lesion_mask] = [95, 58, 45]
    inner_mask = dist <= 12
    arr[inner_mask] = [55, 34, 28]
    return _encode_png(Image.fromarray(arr, mode="RGB"))


class SkinLesionAppTests(unittest.TestCase):
    def test_page_uses_project_title(self) -> None:
        self.assertIn("<title>Early Skin Cancer Detection System Using CNN</title>", app.PAGE)
        self.assertIn("<h1>Early Skin Cancer Detection System Using CNN</h1>", app.PAGE)

    def test_preprocessing_returns_resnet_input_shape(self) -> None:
        model_input = app.decode_image(png_data_url())
        self.assertEqual(model_input.shape, (1, 224, 224, 3))
        self.assertTrue(np.isfinite(model_input).all())

    def test_color_constancy_balances_illuminant_cast(self) -> None:
        tinted = np.full((64, 64, 3), [200.0, 100.0, 100.0], dtype=np.float32)
        balanced = app.apply_color_constancy(tinted)
        self.assertEqual(balanced.shape, tinted.shape)
        self.assertTrue(np.isfinite(balanced).all())
        self.assertTrue(((balanced >= 0.0) & (balanced <= 255.0)).all())
        self.assertAlmostEqual(float(balanced[:, :, 0].mean()), float(balanced[:, :, 1].mean()), places=3)

    def test_rejects_non_image_data(self) -> None:
        with self.assertRaises(app.InvalidUploadError):
            app.decode_image("not base64 image data")

    def test_prediction_maps_sigmoid_to_binary_classes(self) -> None:
        fake_model = FakeModel(0.72)
        with (
            patch.object(app, "load_model", return_value=(fake_model, Path("model.keras"))),
            patch.object(app, "get_threshold", return_value=0.5),
        ):
            result = app.predict_image(lesion_png_data_url())
        self.assertEqual(result["prediction"], "Malignant")
        self.assertAlmostEqual(result["benign_score"], 0.28, places=5)
        self.assertAlmostEqual(result["malignant_score"], 0.72, places=5)
        self.assertEqual(result["tta_views"], 4)
        self.assertIn("laplacian_variance", result["readability"])
        self.assertEqual(fake_model.input_shape, (4, 224, 224, 3))

    def test_rejects_unreadable_flat_dark_and_overexposed_images(self) -> None:
        for img in [
            Image.new("RGB", (96, 96), color=(140, 70, 50)),
            Image.new("RGB", (96, 96), color=(10, 8, 8)),
            Image.new("RGB", (96, 96), color=(250, 250, 250)),
        ]:
            with self.assertRaises(app.UnreadableImageError) as ctx:
                app.predict_image(_encode_png(img))
            self.assertTrue(ctx.exception.issues)
            self.assertTrue(ctx.exception.guidance)

    def test_rejects_excessively_blurred_image(self) -> None:
        grad = np.tile(np.linspace(90, 170, 128, dtype=np.uint8), (128, 1))
        blurred = Image.fromarray(np.stack([grad, grad, grad], axis=-1), mode="RGB")
        with self.assertRaises(app.UnreadableImageError) as ctx:
            app.predict_image(_encode_png(blurred))
        self.assertIn("excessive blur / low focus", ctx.exception.issues)

    def test_rejects_a_threshold_not_selected_on_validation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "threshold.json"
            path.write_text(json.dumps({"threshold": 0.3, "selection_split": "test"}), encoding="utf-8")
            with patch.object(app, "THRESHOLD_PATH", path):
                with self.assertRaises(RuntimeError):
                    app.get_threshold()


if __name__ == "__main__":
    unittest.main()
