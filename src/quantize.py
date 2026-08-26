"""Static INT8 quantization for ONNX models."""

import argparse
from pathlib import Path

import numpy as np
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from PIL import Image
from torchvision import datasets

from src.config import (
    DEFAULT_CALIBRATION_SAMPLES,
    FP32_MODEL_PATH,
    INT8_MODEL_PATH,
    INPUT_NAME,
)
from src.preprocess import calibration_transform


class CalibrationReader(CalibrationDataReader):
    """Feeds calibration batches for static INT8 quantization."""

    def __init__(
        self,
        num_samples: int = DEFAULT_CALIBRATION_SAMPLES,
        image_dir: Path | None = None,
    ):
        transform = calibration_transform()
        batches: list[dict[str, np.ndarray]] = []

        if image_dir is not None and image_dir.is_dir():
            for path in sorted(image_dir.rglob("*")):
                if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                    continue
                if len(batches) >= num_samples:
                    break
                with Image.open(path) as img:
                    tensor = transform(img.convert("RGB"))
                batches.append(
                    {INPUT_NAME: np.expand_dims(tensor.numpy().astype(np.float32), axis=0)}
                )
        else:
            dataset = datasets.FakeData(
                size=num_samples,
                image_size=(3, 224, 224),
                transform=transform,
            )
            batches = [
                {INPUT_NAME: np.expand_dims(sample[0].numpy().astype(np.float32), axis=0)}
                for sample in dataset
            ]

        self._batches = batches
        self._index = 0

    def get_next(self):
        if self._index >= len(self._batches):
            return None
        batch = self._batches[self._index]
        self._index += 1
        return batch


def quantize_to_int8(
    fp32_path: Path = FP32_MODEL_PATH,
    int8_path: Path = INT8_MODEL_PATH,
    num_samples: int = DEFAULT_CALIBRATION_SAMPLES,
    image_dir: Path | None = None,
) -> Path:
    """Static quantization: weights and activations to INT8 (QDQ format)."""
    int8_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_static(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        calibration_data_reader=CalibrationReader(num_samples=num_samples, image_dir=image_dir),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QUInt8,
    )
    return int8_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize ONNX model to INT8")
    parser.add_argument("--input", type=Path, default=FP32_MODEL_PATH, help="FP32 ONNX path")
    parser.add_argument("--output", type=Path, default=INT8_MODEL_PATH, help="INT8 ONNX path")
    parser.add_argument(
        "--num-samples",
        type=int,
        default=DEFAULT_CALIBRATION_SAMPLES,
        help="Calibration sample count",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=None,
        help="Optional directory of real images for calibration",
    )
    args = parser.parse_args()

    path = quantize_to_int8(
        fp32_path=args.input,
        int8_path=args.output,
        num_samples=args.num_samples,
        image_dir=args.image_dir,
    )
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"Quantized INT8 ONNX: {path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
