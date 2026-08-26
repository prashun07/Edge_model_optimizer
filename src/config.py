"""Shared paths and ImageNet preprocessing constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

FP32_MODEL_PATH = MODEL_DIR / "mobilenet_v2_fp32.onnx"
INT8_MODEL_PATH = MODEL_DIR / "mobilenet_v2_int8.onnx"
BENCHMARK_JSON_PATH = RESULTS_DIR / "benchmark.json"

INPUT_NAME = "input"
OUTPUT_NAME = "output"
INPUT_SHAPE = (1, 3, 224, 224)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

NUM_CLASSES = 1000
DEFAULT_CALIBRATION_SAMPLES = 50
DEFAULT_EVAL_SAMPLES = 200
DEFAULT_BENCHMARK_RUNS = 20
