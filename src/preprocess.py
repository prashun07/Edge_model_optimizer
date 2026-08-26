"""Image preprocessing matching MobileNetV2 ImageNet training."""

import numpy as np
import torchvision.transforms as T
from PIL import Image

from src.config import IMAGENET_MEAN, IMAGENET_STD


def inference_transform() -> T.Compose:
    return T.Compose(
        [
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def calibration_transform() -> T.Compose:
    return inference_transform()


def preprocess_pil_image(image: Image.Image) -> np.ndarray:
    """Return float32 CHW tensor for a single RGB image."""
    tensor = inference_transform()(image)
    return tensor.numpy().astype(np.float32)


def preprocess_image_path(path: str) -> np.ndarray:
    with Image.open(path) as image:
        return preprocess_pil_image(image.convert("RGB"))


def make_sample_image(seed: int = 42) -> np.ndarray:
    """Deterministic synthetic RGB image for tests and demos."""
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
    image = Image.fromarray(pixels, mode="RGB")
    return preprocess_pil_image(image)
