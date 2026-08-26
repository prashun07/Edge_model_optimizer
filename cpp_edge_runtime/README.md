# C++ Edge Runtime (ONNX Runtime)

Cross-target inference runtime for embedded Linux and QEMU virtual platform guests. Mirrors the Python modules in `src/`:

| Python | C++ |
|--------|-----|
| `config.py` | `include/edge/model_config.hpp` |
| `preprocess.py` | `include/edge/preprocess.hpp` |
| `inference.py` | `include/edge/inference_engine.hpp` |
| `benchmark.py` | `include/edge/benchmark.hpp` |

## Layout

```text
cpp_edge_runtime/
├── include/edge/          # Public API
├── src/                   # Runtime implementation
├── tests/                 # Unit tests + golden fixtures
├── third_party/           # stb_image (image I/O)
├── cmake/                 # Cross-compile toolchain files
└── CMakeLists.txt
```

Build outputs:

- `libedge_runtime.a` — static library for integration into VP guest apps
- `infer` — CLI binary (`edge_infer` target)

## Prerequisites

- CMake 3.16+
- C++17 compiler
- ONNX Runtime with C++ headers and libraries

### Install ONNX Runtime (macOS example)

Download a release from [ONNX Runtime releases](https://github.com/microsoft/onnxruntime/releases) and set:

```bash
export ONNXRUNTIME_ROOT=/path/to/onnxruntime-osx-arm64-1.22.0
```

The directory should contain `include/` and `lib/`.

## Build (host)

```bash
cd cpp_edge_runtime
cmake -B build -DONNXRUNTIME_ROOT="$ONNXRUNTIME_ROOT"
cmake --build build
ctest --test-dir build
```

## Run

```bash
# Synthetic input (default INT8 model)
./build/infer

# Image file
./build/infer --model ../models/mobilenet_v2_int8.onnx --image photo.jpg

# Benchmark FP32 vs INT8 (VP / host comparison)
./build/infer --benchmark \
  --fp32 ../models/mobilenet_v2_fp32.onnx \
  --int8 ../models/mobilenet_v2_int8.onnx \
  --json ../results/benchmark_cpp.json
```

## Cross-compile (ARM Linux / QEMU VP guest)

1. Build or obtain ONNX Runtime for `aarch64-linux-gnu`.
2. Configure with the toolchain file:

```bash
cmake -B build-arm \
  -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-aarch64-linux-gnu.cmake \
  -DONNXRUNTIME_ROOT=/path/to/onnxruntime-linux-aarch64
cmake --build build-arm
```

3. Copy to the VP Linux rootfs:

```text
infer
libonnxruntime.so*
models/mobilenet_v2_int8.onnx
```

## VP integration checklist

- [ ] Linux boots on Cortex-A QEMU guest (`systemc-ps` or generic `virt`)
- [ ] `infer` and ORT shared library match guest ABI
- [ ] Model path on guest filesystem (e.g. `/opt/models/mobilenet_v2_int8.onnx`)
- [ ] Preprocessing matches `docs/deployment.md` (validated by `ctest`)
- [ ] Run `--benchmark` in guest; compare JSON to host `results/benchmark.json`

## Model I/O contract

| Field | Value |
|-------|--------|
| Input name | `input` |
| Input shape | `[1, 3, 224, 224]` float32 NCHW |
| Output shape | `[1, 1000]` logits |

Preprocessing: resize smaller edge to 256, center-crop 224, ImageNet normalize (see `src/preprocess.py`).

## Tests

`test_preprocess` validates C++ preprocessing against Python golden vectors in `tests/fixtures/`.

```bash
ctest --test-dir build --output-on-failure
```
