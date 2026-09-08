#!/usr/bin/env python3
"""Host accuracy for one ONNX of this package (FP32 or INT8 QDQ).

The gate before touching the board: run it on the FP32 export and on
`end2end_patched_quant.onnx` and compare. A large drop means quantization collapsed something,
usually an output Concat that needs to be in `nodes_to_exclude` (see the package README, section 5).

    python3 scripts/eval_host.py --onnx end2end_patched_quant.onnx
"""
import argparse
import os
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (CFG, PKG_DIR, compute_map, letterbox, load_image_label_pairs,  # noqa: E402
                    NUM_CLASSES, parse_yolo_label, postprocess, print_metric_table, resolve_dir)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx", required=True, help="ONNX to evaluate (FP32 or INT8 QDQ)")
    p.add_argument("--input", default=None, help="validation dir ($VALID_DIR, else model.yaml)")
    p.add_argument("-ss", "--subset", type=int, default=10**9)
    p.add_argument("-conf", type=float, default=0.25)
    p.add_argument("-nms", type=float, default=0.45)
    p.add_argument("-iou", type=float, default=0.5)
    a = p.parse_args()

    data_dir = a.input or resolve_dir("VALID_DIR", "validation")
    pairs = load_image_label_pairs(data_dir, a.subset)
    print(f"loaded {len(pairs)} labeled images from {data_dir}")

    sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    in_type = sess.get_inputs()[0].type
    print(f"{os.path.basename(a.onnx)}: input {in_name} {in_type}")

    all_preds = {c: [] for c in range(NUM_CLASSES)}
    all_gts = {c: {} for c in range(NUM_CLASSES)}
    ndet = 0
    for idx, (img_path, lbl_path) in enumerate(pairs):
        img = Image.open(img_path).convert("RGB")
        blob, sc, px, py = letterbox(img)
        outs = sess.run(None, {in_name: blob})
        dets = postprocess(outs, sc, px, py, a.conf, a.nms)
        ndet += len(dets)
        for box, score, cid in dets:
            all_preds[cid].append((score, idx, box))
        gt_boxes, gt_cids = parse_yolo_label(lbl_path, img.width, img.height)
        for box, cid in zip(gt_boxes, gt_cids):
            if 0 <= cid < NUM_CLASSES:
                all_gts[cid].setdefault(idx, []).append(box)

    print(f"total detections: {ndet}")
    mAP, per_class = compute_map(all_preds, all_gts, a.iou)
    print_metric_table(f"HOST {os.path.basename(a.onnx)}  (conf={a.conf}, IoU={a.iou})",
                       mAP, per_class, f"mAP@{a.iou}")


if __name__ == "__main__":
    main()
