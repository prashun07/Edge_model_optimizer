"""Benchmark model size, latency, and peak memory."""

import argparse
import json
import tracemalloc
from pathlib import Path

from src.config import (
    BENCHMARK_JSON_PATH,
    DEFAULT_BENCHMARK_RUNS,
    FP32_MODEL_PATH,
    INT8_MODEL_PATH,
    RESULTS_DIR,
)
from src.inference import benchmark_latency, create_session, predict
from src.preprocess import make_sample_image


def model_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def peak_memory_kb(model_path: Path) -> float:
    tracemalloc.start()
    sample = make_sample_image()
    predict(model_path, sample, top_k=1)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / 1024


def benchmark_model(model_path: Path, label: str, runs: int) -> dict:
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    sample = make_sample_image()
    top5, _ = predict(model_path, sample, top_k=5)

    return {
        "label": label,
        "path": str(model_path),
        "size_mb": round(model_size_mb(model_path), 2),
        "latency_ms": round(benchmark_latency(model_path, runs=runs), 2),
        "peak_memory_kb": round(peak_memory_kb(model_path), 1),
        "sample_top5": top5.tolist(),
    }


def run_benchmark(
    fp32_path: Path = FP32_MODEL_PATH,
    int8_path: Path = INT8_MODEL_PATH,
    runs: int = DEFAULT_BENCHMARK_RUNS,
    output_json: Path = BENCHMARK_JSON_PATH,
) -> dict:
    results = {
        "fp32": benchmark_model(fp32_path, "FP32", runs),
        "int8": benchmark_model(int8_path, "INT8", runs),
    }
    fp32_size = results["fp32"]["size_mb"]
    int8_size = results["int8"]["size_mb"]
    results["size_reduction_x"] = round(fp32_size / int8_size, 2) if int8_size > 0 else 0.0

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(results, indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FP32 vs INT8 models")
    parser.add_argument("--fp32", type=Path, default=FP32_MODEL_PATH)
    parser.add_argument("--int8", type=Path, default=INT8_MODEL_PATH)
    parser.add_argument("--runs", type=int, default=DEFAULT_BENCHMARK_RUNS)
    parser.add_argument("--output", type=Path, default=BENCHMARK_JSON_PATH)
    args = parser.parse_args()

    results = run_benchmark(
        fp32_path=args.fp32,
        int8_path=args.int8,
        runs=args.runs,
        output_json=args.output,
    )

    print("--- Benchmark results ---")
    for key in ("fp32", "int8"):
        row = results[key]
        print(
            f"{row['label']}: size={row['size_mb']} MB, "
            f"latency={row['latency_ms']} ms, "
            f"peak_mem={row['peak_memory_kb']} KB, "
            f"top5={row['sample_top5']}"
        )
    print(f"Size reduction: {results['size_reduction_x']}x")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
