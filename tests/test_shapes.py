"""Shape and preprocessing tests (no model download required)."""

import numpy as np
import pytest

from src.config import INPUT_SHAPE, NUM_CLASSES
from src.preprocess import make_sample_image, preprocess_pil_image
from PIL import Image


def test_sample_image_shape():
    tensor = make_sample_image()
    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == np.float32


def test_preprocess_pil_image_shape():
    image = Image.new("RGB", (320, 240), color=(128, 64, 32))
    tensor = preprocess_pil_image(image)
    assert tensor.shape == (3, 224, 224)


def test_input_shape_config():
    assert INPUT_SHAPE == (1, 3, 224, 224)
    assert NUM_CLASSES == 1000


@pytest.mark.skipif(
    not __import__("pathlib").Path("models/mobilenet_v2_fp32.onnx").is_file(),
    reason="FP32 model not exported yet",
)
def test_fp32_onnx_io_shapes():
    import onnx

    model = onnx.load("models/mobilenet_v2_fp32.onnx")
    graph = model.graph
    assert graph.input[0].name == "input"
    assert graph.output[0].name == "output"
