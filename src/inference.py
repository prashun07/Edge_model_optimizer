"""ONNX Runtime inference helpers."""

from pathlib import Path

import numpy as np
import onnxruntime as ort

from src.config import DEFAULT_BENCHMARK_RUNS, INPUT_NAME, INPUT_SHAPE


def create_session(model_path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
    )


def predict(
    model_path: Path,
    input_tensor: np.ndarray,
    top_k: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run single-image inference.

    Returns (top_k_indices, logits).
    input_tensor: CHW float32 or NCHW float32.
    """
    session = create_session(model_path)
    if input_tensor.ndim == 3:
        batch = np.expand_dims(input_tensor, axis=0)
    else:
        batch = input_tensor

    outputs = session.run(None, {INPUT_NAME: batch})
    logits = outputs[0][0]
    top_k_idx = np.argsort(logits)[-top_k:][::-1]
    return top_k_idx, logits


def benchmark_latency(
    model_path: Path,
    runs: int = DEFAULT_BENCHMARK_RUNS,
    warmup: int = 3,
) -> float:
    """Return mean inference latency in milliseconds."""
    session = create_session(model_path)
    batch = np.random.randn(*INPUT_SHAPE).astype(np.float32)

    for _ in range(warmup):
        session.run(None, {INPUT_NAME: batch})

    import time

    start = time.perf_counter()
    for _ in range(runs):
        session.run(None, {INPUT_NAME: batch})
    return (time.perf_counter() - start) / runs * 1000


def main() -> None:
    import argparse

    from src.config import INT8_MODEL_PATH
    from src.preprocess import make_sample_image, preprocess_image_path

    parser = argparse.ArgumentParser(description="Run inference on one image")
    parser.add_argument("--model", type=Path, default=INT8_MODEL_PATH)
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    if args.image is not None:
        tensor = preprocess_image_path(str(args.image))
        source = str(args.image)
    else:
        tensor = make_sample_image()
        source = "synthetic sample"

    top_k, logits = predict(args.model, tensor, top_k=args.top_k)
    print(f"Model: {args.model}")
    print(f"Input: {source}")
    print(f"Top-{args.top_k} class indices: {top_k.tolist()}")
    print(f"Top-1 logit: {logits[top_k[0]]:.4f}")


if __name__ == "__main__":
    main()
