# Edge Model Optimizer: MobileNetV2 FP32 → INT8 ONNX Pipeline

End-to-end model compression for edge deployment: export pretrained **MobileNetV2** to ONNX, apply **static INT8 quantization**, benchmark latency and size, and evaluate accuracy with **ONNX Runtime**. Includes a **C++ inference** reference for embedded targets.

## Problem

Edge devices have limited flash and RAM, and general-purpose CPUs may not speed up INT8 without dedicated kernels. This project measures the **size / latency / accuracy** tradeoffs when compressing a vision model for deployment.

## Architecture

```
PyTorch MobileNetV2
        │
        ▼
   export.py  ──►  models/mobilenet_v2_fp32.onnx
        │
        ▼
  quantize.py  ──►  models/mobilenet_v2_int8.onnx  (QDQ INT8)
        │
        ├─► benchmark.py  ──► results/benchmark.json
        ├─► evaluate.py   ──► results/evaluation.json
        └─► inference.py  ──► single-image predict

Embedded: `cpp_edge_runtime/infer` (ONNX Runtime C++) loads the same .onnx files
```

## Quick start

```bash
cd AI_quant
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
chmod +x scripts/run_pipeline.sh
./scripts/run_pipeline.sh
```

Skip re-export if models already exist:

```bash
SKIP_EXPORT=1 ./scripts/run_pipeline.sh
```

## Individual modules

| Command | Purpose |
|---------|---------|
| `python -m src.export` | Export FP32 ONNX |
| `python -m src.quantize` | Static INT8 quantization |
| `python -m src.benchmark` | Size, latency, memory |
| `python -m src.evaluate` | Top-1 / top-5 accuracy |
| `python -m src.inference --image photo.jpg` | Single-image inference |

Use real images for calibration and evaluation:

```bash
python -m src.quantize --image-dir /path/to/calib_images
python -m src.evaluate --image-dir /path/to/val_images  # ImageFolder layout
```

## C++ inference (embedded)

```bash
export ONNXRUNTIME_ROOT=/path/to/onnxruntime
cd cpp_edge_runtime && cmake -B build -DONNXRUNTIME_ROOT="$ONNXRUNTIME_ROOT" && cmake --build build
./build/infer ../models/mobilenet_v2_int8.onnx
```

See [`cpp_edge_runtime/README.md`](cpp_edge_runtime/README.md) and [`docs/deployment.md`](docs/deployment.md) for Pi, Jetson, and TFLite paths.

## Project structure

```
AI_quant/
├── src/
│   ├── config.py          # Paths and constants
│   ├── preprocess.py      # ImageNet preprocessing
│   ├── export.py          # ONNX export
│   ├── quantize.py        # INT8 static quant
│   ├── benchmark.py       # Latency + memory
│   ├── evaluate.py        # Accuracy on val set
│   └── inference.py       # Single-image predict
├── scripts/
│   └── run_pipeline.sh
├── tests/
│   └── test_shapes.py
├── notebooks/
│   └── analysis.ipynb
├── docs/
│   └── deployment.md
├── cpp_edge_runtime/      # C++ edge runtime (VP / embedded Linux)
│   ├── include/edge/      # model_config, preprocess, inference_engine, benchmark
│   ├── src/               # runtime + infer CLI
│   ├── tests/             # golden-vector preprocess tests
│   ├── cmake/             # ARM Linux cross-compile toolchain
│   ├── third_party/       # stb_image
│   └── CMakeLists.txt
├── models/                # Generated ONNX (not in git)
├── results/               # benchmark.json, evaluation.json
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Tests

```bash
pip install pytest
pytest
```

## Design decisions

- **Static INT8 (QDQ)** — activation ranges fixed at export time; better for fixed embedded deployments than dynamic quant.
- **MobileNetV2** — small, well-known baseline for edge vision; easy to compare against published numbers.
- **Python toolchain + C++ runtime** — quantize offline in Python; ship `.onnx` + C++ ORT on device.
- **FakeData default** — reproducible pipeline without ImageNet download; use `--image-dir` for production-quality calibration.

## Limitations

- Default calibration/eval uses synthetic `FakeData`; use real images for credible accuracy numbers.
- CPU-only benchmarking; INT8 speedup requires hardware-specific execution providers.
- ImageNet classification only; retrain and re-export for custom tasks.

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `ModuleNotFoundError: src` | Run from project root or `pip install -e .` |
| `ModuleNotFoundError: onnxscript` | `pip install onnxscript` |
| C++ build fails | Set `ONNXRUNTIME_ROOT` to an ORT install with C++ headers |
