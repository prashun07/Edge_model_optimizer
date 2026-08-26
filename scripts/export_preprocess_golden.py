#!/usr/bin/env python3
"""Compare C++ preprocess output against Python golden (dev helper)."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocess import preprocess_pil_image
rgb = np.fromfile(ROOT / "cpp_edge_runtime/tests/fixtures/synthetic_seed42_rgb.raw", dtype=np.uint8).reshape(224, 224, 3)
golden = preprocess_pil_image(Image.fromarray(rgb, "RGB"))
golden.tofile(ROOT / "cpp_edge_runtime/tests/fixtures/synthetic_seed42_chw.bin")
print("golden sum", float(golden.sum()))
