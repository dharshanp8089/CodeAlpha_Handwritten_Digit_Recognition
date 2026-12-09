"""Unit tests for Streamlit app helpers and rendering utilities."""

from __future__ import annotations

import base64
import io
import unittest

import cv2
import numpy as np
from PIL import Image

from app import (
    decode_data_url_to_array,
    encode_preview_data_url,
    render_probability_bars,
    run_inference,
)
from src.config import DEFAULT_MODEL_PATH
from src.model import load_trained_model


class TestAppHelpers(unittest.TestCase):
    """Tests for data URL decoding, probability bar HTML, and inference pipeline."""

    def test_decode_data_url_to_array(self) -> None:
        img = np.full((64, 64, 3), 255, dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        arr = decode_data_url_to_array(f"data:image/png;base64,{b64}")
        self.assertEqual(arr.shape, (64, 64, 4))
        self.assertEqual(arr.dtype, np.uint8)

    def test_encode_preview_data_url(self) -> None:
        preview = np.zeros((28, 28), dtype=np.uint8)
        url = encode_preview_data_url(preview)
        self.assertTrue(url.startswith("data:image/png;base64,"))

    def test_render_probability_bars_marks_winner(self) -> None:
        probs = [1.0] * 10
        probs[7] = 91.0
        html = render_probability_bars(probs, winner=7)
        self.assertIn("prob-row is-winner", html)
        self.assertIn("91.0%", html)

    @unittest.skipUnless(
        DEFAULT_MODEL_PATH.is_file(),
        "Trained model artifact not present on disk.",
    )
    def test_run_inference_end_to_end(self) -> None:
        model = load_trained_model(DEFAULT_MODEL_PATH)
        canvas = np.full((200, 200, 3), 255, dtype=np.uint8)
        cv2.line(canvas, (60, 40), (140, 40), (0, 0, 0), 10)
        cv2.line(canvas, (140, 40), (70, 160), (0, 0, 0), 10)

        result = run_inference(model, canvas, mode="light_bg", source_name="test")
        self.assertIn(result["digit"], range(10))
        self.assertEqual(len(result["probabilities"]), 10)
        self.assertTrue(result["preview_url"].startswith("data:image/png;base64,"))
        self.assertEqual(result["source"], "test")


if __name__ == "__main__":
    unittest.main()
