#!/usr/bin/env python3
"""Host reference run: the INT8 QDQ ONNX under onnxruntime.

This package regresses tensors rather than boxes and ships no labelled set, so the output is a
per-tensor summary. It is the REFERENCE that scripts/eval_board.py scores the board against.

    python3 scripts/eval_host.py --input <image dir> -ss 30
"""
import argparse
import os
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CFG, PKG_DIR, letterbox, resolve_dir  # noqa: E402


def list_images(data_dir, limit):
    files = sorted(f for f in os.listdir(data_dir)
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))
    step = max(1, len(files) // limit) if limit < len(files) else 1
    return [os.path.join(data_dir, f) for f in files[::step]][:limit]


def run_host(onnx_path, images):
    """-> (output names, list of per-image output lists). Shared with eval_board.py."""
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    names = [o.name for o in sess.get_outputs()]
    blobs, outs = [], []
    for p in images:
        blob, _, _, _ = letterbox(Image.open(p).convert("RGB"))
        blobs.append(blob)
        outs.append(sess.run(None, {in_name: blob}))
    return names, blobs, outs


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx", default=os.path.join(PKG_DIR, CFG["artifacts"]["int8_onnx"]))
    p.add_argument("--input", default=None, help="image dir ($VALID_DIR, else model.yaml)")
    p.add_argument("-ss", "--subset", type=int, default=30)
    a = p.parse_args()

    data_dir = a.input or resolve_dir("VALID_DIR", "validation")
    images = list_images(data_dir, a.subset)
    print(f"{len(images)} images from {data_dir}")

    names, _, outs = run_host(a.onnx, images)
    print(f"\nHOST {os.path.basename(a.onnx)}")
    print(f"  {'output':<16}{'shape':<18}{'min':>12}{'max':>12}{'mean':>12}")
    for i, n in enumerate(names):
        stack = np.concatenate([np.asarray(o[i]).ravel() for o in outs])
        print(f"  {n:<16}{str(np.asarray(outs[0][i]).shape):<18}"
              f"{stack.min():>12.5g}{stack.max():>12.5g}{stack.mean():>12.5g}")
    print("\n  No labels on record for this package, so this is a reference run, not accuracy.\n"
          "  scripts/eval_board.py scores the board against exactly these tensors.")


if __name__ == "__main__":
    main()
