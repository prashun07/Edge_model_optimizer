"""Evaluate accuracy or FP32/INT8 prediction agreement."""

import argparse
import json
from pathlib import Path

import numpy as np
import torchvision.transforms as T
from PIL import Image
from torchvision import datasets

from src.config import (
    DEFAULT_EVAL_SAMPLES,
    FP32_MODEL_PATH,
    INT8_MODEL_PATH,
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_NAME,
    RESULTS_DIR,
)
from src.inference import create_session


def _eval_transform() -> T.Compose:
    return T.Compose(
        [
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def _predict_top5(session, batch: np.ndarray) -> list[int]:
    logits = session.run(None, {INPUT_NAME: batch})[0][0]
    return np.argsort(logits)[-5:][::-1].tolist()


def _agreement_metrics(
    fp32_path: Path,
    int8_path: Path,
    num_samples: int,
) -> dict:
    """
    Measure how closely INT8 predictions match FP32 on the same inputs.
    Used when labels are not meaningful (synthetic FakeData).
    """
    transform = _eval_transform()
    dataset = datasets.FakeData(
        size=num_samples,
        image_size=(3, 224, 224),
        transform=transform,
    )
    fp32_session = create_session(fp32_path)
    int8_session = create_session(int8_path)

    top1_match = 0
    top5_match = 0
    total = 0

    for image, _ in dataset:
        batch = image.numpy().astype(np.float32)[np.newaxis, ...]
        fp32_top5 = _predict_top5(fp32_session, batch)
        int8_top5 = _predict_top5(int8_session, batch)
        if fp32_top5[0] == int8_top5[0]:
            top1_match += 1
        if fp32_top5[0] in int8_top5 or int8_top5[0] in fp32_top5:
            top5_match += 1
        total += 1

    return {
        "mode": "fp32_int8_agreement",
        "top1_agreement": round(top1_match / total, 4),
        "top5_agreement": round(top5_match / total, 4),
        "samples": total,
    }


def _folder_accuracy(model_path: Path, image_dir: Path) -> tuple[float, float]:
    """Evaluate on ImageFolder layout (class subdirectories)."""
    transform = _eval_transform()
    session = create_session(model_path)
    class_dirs = sorted([p for p in image_dir.iterdir() if p.is_dir()])
    if not class_dirs:
        raise ValueError(f"No class subdirectories found in {image_dir}")

    top1_correct = 0
    top5_correct = 0
    total = 0

    for class_idx, class_dir in enumerate(class_dirs):
        for path in class_dir.rglob("*"):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            with Image.open(path) as img:
                tensor = transform(img.convert("RGB"))
            batch = tensor.numpy().astype(np.float32)[np.newaxis, ...]
            pred_top5 = _predict_top5(session, batch)
            pred_top1 = pred_top5[0]
            if pred_top1 == class_idx:
                top1_correct += 1
            if class_idx in pred_top5:
                top5_correct += 1
            total += 1

    if total == 0:
        raise ValueError(f"No images found under {image_dir}")

    return top1_correct / total, top5_correct / total


def evaluate_models(
    fp32_path: Path = FP32_MODEL_PATH,
    int8_path: Path = INT8_MODEL_PATH,
    num_samples: int = DEFAULT_EVAL_SAMPLES,
    image_dir: Path | None = None,
) -> dict:
    if image_dir is not None:
        fp32_top1, fp32_top5 = _folder_accuracy(fp32_path, image_dir)
        int8_top1, int8_top5 = _folder_accuracy(int8_path, image_dir)
        return {
            "mode": "classification_accuracy",
            "dataset": str(image_dir),
            "fp32": {"top1": round(fp32_top1, 4), "top5": round(fp32_top5, 4)},
            "int8": {"top1": round(int8_top1, 4), "top5": round(int8_top5, 4)},
            "top1_drop": round(fp32_top1 - int8_top1, 4),
            "top5_drop": round(fp32_top5 - int8_top5, 4),
        }

    agreement = _agreement_metrics(fp32_path, int8_path, num_samples)
    agreement["dataset"] = f"FakeData ({num_samples} samples)"
    return agreement


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FP32 vs INT8 models")
    parser.add_argument("--fp32", type=Path, default=FP32_MODEL_PATH)
    parser.add_argument("--int8", type=Path, default=INT8_MODEL_PATH)
    parser.add_argument("--num-samples", type=int, default=DEFAULT_EVAL_SAMPLES)
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=None,
        help="ImageFolder path for real validation images",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_DIR / "evaluation.json",
    )
    args = parser.parse_args()

    results = evaluate_models(
        fp32_path=args.fp32,
        int8_path=args.int8,
        num_samples=args.num_samples,
        image_dir=args.image_dir,
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2))

    print("--- Evaluation results ---")
    print(f"Mode: {results['mode']}")
    print(f"Dataset: {results['dataset']}")
    if results["mode"] == "classification_accuracy":
        print(
            f"FP32  top1={results['fp32']['top1']:.2%} top5={results['fp32']['top5']:.2%}"
        )
        print(
            f"INT8  top1={results['int8']['top1']:.2%} top5={results['int8']['top5']:.2%}"
        )
    else:
        print(f"Top-1 agreement: {results['top1_agreement']:.2%}")
        print(f"Top-5 agreement: {results['top5_agreement']:.2%}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
