"""Shared pre/post/metric helpers for the scripts in THIS package.

Deliberately package-local: a REACTION package is copied into the compile container's bind
mount and may not import anything living outside itself (docs/PACKAGE_LAYOUT.md, rule 1). So this
file is duplicated per package by the template, and each package is free to edit its `decode()`.
"""

import os
import sys

import numpy as np
import yaml
from PIL import Image

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_model_yaml(path=None):
    """The package's single source of truth. Every script reads its defaults from here."""
    with open(path or os.path.join(PKG_DIR, "model.yaml")) as f:
        return yaml.safe_load(f)


CFG = load_model_yaml()
INPUT_NAME = CFG["input"]["name"]
INPUT_SIZE = tuple(CFG["input"]["resize"]["size"]) if isinstance(
    CFG["input"]["resize"]["size"], (list, tuple)
) else (CFG["input"]["resize"]["size"],) * 2
PAD_COLOR = tuple(CFG["input"]["resize"]["pad"])
ALIGN = CFG["input"]["resize"]["align"]
SCALE_255 = CFG["input"]["range"] == [0, 1]
CLASS_NAMES = CFG.get("classes") or []
NUM_CLASSES = len(CLASS_NAMES)


def resolve_dir(env_var, what):
    """Locate a dataset directory.

    Datasets are not shipped with the package, and their location is machine-specific, so the
    environment variable is the only source. See data/DATASETS.md for the link to download the
    dataset from.
    """
    d = os.environ.get(env_var)
    if not d:
        sys.exit(f"{what} dataset location is not set.\n"
                 f"  export {env_var}=/path/to/{what}\n"
                 f"  See data/DATASETS.md for the link to download it from.")
    if not os.path.isdir(d):
        sys.exit(f"{what} directory not found: {d!r} (from ${env_var})")
    return d
# --- preprocessing: must match preprocess.py and prepostproc.cc::preprocess_input() -----------

RESIZE_KIND = CFG["input"]["resize"].get("kind", "letterbox")


def letterbox(img: Image.Image):
    """-> (NCHW float32 blob, scale, pad_x, pad_y).

    Honours `input.resize.kind` from model.yaml. `stretch` does not preserve the aspect ratio,
    so it returns per-axis scales; the landmark mapping back to source pixels needs both.
    """
    tw, th = INPUT_SIZE
    ow, oh = img.size
    if RESIZE_KIND == "stretch":
        arr = np.asarray(img.resize((tw, th), Image.BILINEAR)).astype(np.float32)
        if SCALE_255:
            arr /= 255.0
        return np.ascontiguousarray(arr.transpose(2, 0, 1)[None]), (tw / ow, th / oh), 0, 0
    sc = min(tw / ow, th / oh)
    nw, nh = int(ow * sc), int(oh * sc)
    canvas = Image.new("RGB", (tw, th), PAD_COLOR)
    px, py = (((tw - nw) // 2, (th - nh) // 2) if ALIGN == "center" else (0, 0))
    canvas.paste(img.resize((nw, nh), Image.BILINEAR), (px, py))
    arr = np.asarray(canvas).astype(np.float32)
    if SCALE_255:
        arr /= 255.0
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None]), sc, px, py


def quantize_input(blob, scale, zero_point):
    """Re-apply the QuantizeLinear that `remove_input_quantize: true` stripped from the graph."""
    return np.clip(np.round(blob / scale) + zero_point, -128, 127).astype(np.int8)


def dequantize_outputs(outs, out_cfg):
    """int8 board outputs -> float, using the scales model.yaml records for each output.

    A build with `remove_output_dequantize: true` returns int8 and the stripped DequantizeLinear
    has to be re-applied here. This package compiles with it false, so this is normally a no-op.
    """
    done = []
    for i, a in enumerate(outs):
        if a.dtype == np.int8 and i < len(out_cfg):
            q = (out_cfg[i] or {}).get("dequantize") or {}
            if q.get("scale") is not None:
                a = (a.astype(np.float32) - q.get("zero_point", 0)) * q["scale"]
        done.append(np.asarray(a, dtype=np.float32))
    return done


# --- comparison -------------------------------------------------------------------------------
#
# This package regresses tensors rather than boxes, and ships no labelled set, so "accuracy" here
# means agreement between the host INT8 ONNX and the board artifact, per output tensor.

def tensor_agreement(ref, got):
    """Per-tensor agreement: cosine, mean/max absolute difference, and difference as % of range."""
    a = np.asarray(ref, dtype=np.float64).ravel()
    b = np.asarray(got, dtype=np.float64).ravel()
    d = np.abs(a - b)
    rng = float(a.max() - a.min()) or 1.0
    return dict(cosine=float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)),
                mean_abs=float(d.mean()), max_abs=float(d.max()),
                max_pct_of_range=float(100.0 * d.max() / rng),
                ref_min=float(a.min()), ref_max=float(a.max()))


def print_agreement_table(title, rows):
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)
    print(f"  {'output':<16}{'cosine':>10}{'mean|d|':>12}{'max|d|':>12}{'max % range':>14}")
    for name, r in rows:
        print(f"  {name:<16}{r['cosine']:>10.6f}{r['mean_abs']:>12.5g}"
              f"{r['max_abs']:>12.5g}{r['max_pct_of_range']:>13.2f}%")
    print("=" * 78)
