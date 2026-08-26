#!/usr/bin/env bash
# Full pipeline: export → quantize → benchmark → evaluate
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -d ".venv" ]]; then
  # shellcheck disable=SC1091
  source ".venv/bin/activate"
fi

export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

SKIP_EXPORT="${SKIP_EXPORT:-0}"
NUM_SAMPLES="${NUM_SAMPLES:-200}"
CALIB_SAMPLES="${CALIB_SAMPLES:-50}"

if [[ "$SKIP_EXPORT" != "1" ]]; then
  python3 -m src.export
  python3 -m src.quantize --num-samples "$CALIB_SAMPLES"
else
  echo "SKIP_EXPORT=1 — reusing existing models in models/"
fi

python3 -m src.benchmark
python3 -m src.evaluate --num-samples "$NUM_SAMPLES"

echo ""
echo "Pipeline complete."
echo "  models/  — ONNX artifacts"
echo "  results/ — benchmark.json, evaluation.json"
