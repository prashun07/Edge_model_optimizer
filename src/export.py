"""Export pretrained MobileNetV2 to FP32 ONNX."""

import argparse
from pathlib import Path

import onnx
import torch
import torchvision.models as models

from src.config import FP32_MODEL_PATH, INPUT_NAME, OUTPUT_NAME


def export_mobilenet_onnx(output_path: Path = FP32_MODEL_PATH) -> Path:
    """Export pretrained MobileNetV2 (ImageNet) to FP32 ONNX."""
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    model.eval()

    dummy = torch.randn(1, 3, 224, 224)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy,
        str(output_path),
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        dynamic_axes={INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}},
        opset_version=18,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(output_path)))
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export MobileNetV2 to ONNX FP32")
    parser.add_argument(
        "--output",
        type=Path,
        default=FP32_MODEL_PATH,
        help="Output ONNX path",
    )
    args = parser.parse_args()

    path = export_mobilenet_onnx(args.output)
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"Exported FP32 ONNX: {path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
