#!/usr/bin/env python3
"""Draw this model's predictions on one image, a fast eyeball check, not a metric.

Run it on the FP32 and the INT8 ONNX and compare: if quantization broke the head, this shows it
in one look (zero boxes, or boxes with near-zero scores).

    python3 scripts/demo.py --onnx end2end_patched_quant.onnx --img test_data/<sample>
"""
import argparse
import os
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CLASS_NAMES, letterbox, postprocess  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx", required=True)
    p.add_argument("--img", required=True)
    p.add_argument("--out", default=None, help="output png (default: <img>_pred.png in $PWD)")
    p.add_argument("-conf", type=float, default=0.25)
    p.add_argument("-nms", type=float, default=0.45)
    a = p.parse_args()

    img = Image.open(a.img).convert("RGB")
    blob, sc, px, py = letterbox(img)
    sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    outs = sess.run(None, {sess.get_inputs()[0].name: blob})
    dets = postprocess(outs, sc, px, py, a.conf, a.nms)
    print(f"{len(dets)} detections at conf={a.conf}")

    draw = ImageDraw.Draw(img)
    for box, score, cid in dets:
        name = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else str(cid)
        draw.rectangle([float(v) for v in box], outline=(255, 0, 0), width=3)
        draw.text((box[0], max(0, box[1] - 12)), f"{name} {score:.2f}", fill=(255, 0, 0))
        print(f"  {name:<16} {score:.3f}  {[round(float(v), 1) for v in box]}")

    out = a.out or os.path.basename(os.path.splitext(a.img)[0]) + "_pred.png"
    img.save(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
