# Edge deployment paths for ONNX models produced by this project.

This document describes how to deploy `models/mobilenet_v2_fp32.onnx` and `models/mobilenet_v2_int8.onnx` on embedded and edge targets.

## Model I/O contract

| Field | Value |
|-------|--------|
| Input name | `input` |
| Input shape | `[1, 3, 224, 224]` float32, NCHW |
| Output name | `output` |
| Output shape | `[1, 1000]` logits (ImageNet) |

**Preprocessing (must match training):**

1. Resize to 256×256
2. Center crop to 224×224
3. Normalize per channel: `(pixel/255 - mean) / std`
4. Mean: `(0.485, 0.456, 0.406)`, Std: `(0.229, 0.224, 0.225)`

Postprocessing: `argmax` or top-k on logits.

---

## Python on Linux SBC (Raspberry Pi, etc.)

```bash
pip install onnxruntime numpy pillow
scp models/mobilenet_v2_int8.onnx pi@raspberrypi:~/
python -m src.inference --model mobilenet_v2_int8.onnx --image photo.jpg
```

Use the INT8 model when flash/RAM is limited; FP32 when the board has no fast INT8 path.

---

## C++ with ONNX Runtime (this repo)

See [`cpp_edge_runtime/README.md`](../../cpp_edge_runtime/README.md) for building the reference `infer` binary.

```bash
cd cpp_edge_runtime
cmake -B build -DONNXRUNTIME_ROOT=/path/to/onnxruntime
cmake --build build
./build/infer ../models/mobilenet_v2_int8.onnx
```

Cross-compile for ARM (`aarch64-linux-gnu-g++`) with a matching ONNX Runtime build for the target ABI.

---

## NVIDIA Jetson (TensorRT)

1. Copy FP32 ONNX to the device.
2. Convert with `trtexec` or TensorRT Python API (FP16 or INT8).
3. INT8 on Jetson often beats FP32 when calibration data is representative.

```bash
trtexec --onnx=mobilenet_v2_fp32.onnx --saveEngine=mobilenet.engine --fp16
```

---

## Google Coral / ARM Ethos-U (TFLite path)

These accelerators do not run ONNX directly. Typical flow:

1. ONNX → TensorFlow → TFLite (`onnx-tf`, `tf2onnx` reverse, or export from PyTorch to TFLite)
2. Post-training INT8 quantize in TFLite
3. Compile for Edge TPU or Vela (Ethos-U)

Recalibrate on **real sensor images** from your deployment camera.

---

## Memory and latency expectations

| Artifact | Approx. file size | Notes |
|----------|-----------------|-------|
| FP32 ONNX | ~13 MB | Easier numerics, larger flash |
| INT8 ONNX | ~3.5 MB | Smaller flash; speed depends on EP |

MobileNetV2 at 224×224 needs tens of MB RAM at runtime on CPU. Profile on your board before committing.

---

## Production checklist

- [ ] Calibration images match deployment camera/lighting
- [ ] Preprocessing bit-exact between Python and C++
- [ ] Validate top-1/top-5 on a held-out set (`python -m src.evaluate --image-dir ...`)
- [ ] Benchmark latency on target hardware (`cpp_edge_runtime/infer` or `python -m src.benchmark`)
- [ ] Store models outside git (generate via `scripts/run_pipeline.sh`)
