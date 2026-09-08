#!/usr/bin/env python3
"""Draw this model's predictions on one image, an eyeball check, not a metric.

By default it runs both the FP32 and the INT8 ONNX and writes one annotated copy each, so a
quantization collapse is visible in one look (zero boxes, or boxes with near-zero scores).
Pass `--onnx` to run a single model instead.

    python3 scripts/demo.py --img test_data/chess_pieces.png
    python3 scripts/demo.py --img test_data/chess_pieces.png --onnx end2end_patched_quant.onnx
"""
import argparse
import os
import sys

import onnxruntime as ort
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CFG, CLASS_NAMES, PKG_DIR, letterbox, postprocess  # noqa: E402

COLORS = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48),
          (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60),
          (250, 190, 190), (0, 128, 128), (170, 110, 40), (128, 0, 0)]


def run_one(tag, onnx_path, img, sc, px, py, conf, nms_thr, outdir, stem):
    if not os.path.isfile(onnx_path):
        print(f"[{tag}] skipped, not found: {onnx_path}")
        return
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    blob, *_ = letterbox(img)
    outs = sess.run(None, {sess.get_inputs()[0].name: blob})
    dets = postprocess(outs, sc, px, py, conf, nms_thr)
    print(f"[{tag}] {os.path.basename(onnx_path)}: {len(dets)} detections after NMS "
          f"(conf>{conf})")

    canvas = img.copy()
    draw = ImageDraw.Draw(canvas)
    for box, score, cid in sorted(dets, key=lambda d: -d[1]):
        name = CLASS_NAMES[cid]
        color = COLORS[cid % len(COLORS)]
        draw.rectangle([float(v) for v in box], outline=color, width=3)
        draw.text((box[0], max(0.0, box[1] - 12)), f"{name} {score:.2f}", fill=color)
        print(f"    {name:<14} {score:.3f}  {[round(float(v), 1) for v in box]}")

    out = os.path.join(outdir, f"{stem}_{tag}.jpg")
    canvas.save(out)
    print(f"    wrote {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--img", required=True)
    p.add_argument("--onnx", default=None, help="run just this ONNX instead of fp32+int8")
    p.add_argument("--fp32", default=os.path.join(PKG_DIR, CFG["artifacts"]["fp32_onnx"]))
    p.add_argument("--int8", default=os.path.join(PKG_DIR, CFG["artifacts"]["int8_onnx"]))
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--nms", type=float, default=0.45)
    p.add_argument("--outdir", default="output_verify")
    a = p.parse_args()

    os.makedirs(a.outdir, exist_ok=True)
    img = Image.open(a.img).convert("RGB")
    _, sc, px, py = letterbox(img)
    stem = os.path.splitext(os.path.basename(a.img))[0]
    print(f"image {a.img}  size={img.size}  letterbox scale={sc:.4f} pad=({px},{py})")

    todo = [("pred", a.onnx)] if a.onnx else [("fp32", a.fp32), ("int8", a.int8)]
    for tag, path in todo:
        run_one(tag, path, img, sc, px, py, a.conf, a.nms, a.outdir, stem)


if __name__ == "__main__":
    main()
