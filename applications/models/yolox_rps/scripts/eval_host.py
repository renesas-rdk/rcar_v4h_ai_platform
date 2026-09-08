#!/usr/bin/env python3
"""Host reference run: the INT8 QDQ ONNX (or the FP32 source) under onnxruntime.

This package ships no labelled validation set, so the default output is a detection summary,
not mAP. Point --input at a YOLO-format directory (images/ + labels/) and mAP@0.5 is computed
as well; see data/DATASETS.md.

    python3 scripts/eval_host.py --onnx end2end_patched_quant.onnx --input <dir> -ss 40
"""
import argparse
import json
import os
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (CFG, CLASS_NAMES, NUM_CLASSES, PKG_DIR, compute_map,  # noqa: E402
                    letterbox, load_image_label_pairs, parse_yolo_label, postprocess,
                    print_metric_table, resolve_dir)


def list_images(data_dir, limit):
    """Either a YOLO images/+labels/ pair, or a flat folder of images with no ground truth.

    load_image_label_pairs() pairs every image with the label path it WOULD have, whether or not
    the file exists, so the existence check has to happen here. Without it an unlabelled folder
    reports mAP 0.00, which reads as a broken model rather than as missing ground truth.
    """
    pairs = load_image_label_pairs(data_dir, 10 ** 9)
    if pairs and any(os.path.isfile(lbl) for _, lbl in pairs[:50]):
        step = max(1, len(pairs) // limit) if limit < len(pairs) else 1
        return pairs[::step][:limit], True
    files = sorted(f for f in os.listdir(data_dir)
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))
    step = max(1, len(files) // limit) if limit < len(files) else 1
    return [(os.path.join(data_dir, f), None) for f in files[::step]][:limit], False


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx", default=os.path.join(PKG_DIR, CFG["artifacts"]["int8_onnx"]))
    p.add_argument("--input", default=None, help="image dir ($VALID_DIR, else model.yaml)")
    p.add_argument("-ss", "--subset", type=int, default=40)
    p.add_argument("-conf", type=float, default=0.25)
    p.add_argument("-nms", type=float, default=0.45)
    p.add_argument("-iou", type=float, default=0.5)
    p.add_argument("--json", default=None, help="also write the per-image detections here")
    a = p.parse_args()

    data_dir = a.input or resolve_dir("VALID_DIR", "validation")
    items, labelled = list_images(data_dir, a.subset)
    print(f"{len(items)} images from {data_dir}  (labels: {'yes' if labelled else 'no'})")

    sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    per_class = np.zeros(NUM_CLASSES, dtype=int)
    all_preds = {c: [] for c in range(NUM_CLASSES)}
    all_gts = {c: {} for c in range(NUM_CLASSES)}
    dump, total = [], 0
    for idx, (img_path, lbl_path) in enumerate(items):
        img = Image.open(img_path).convert("RGB")
        blob, sc, px, py = letterbox(img)
        outs = sess.run(None, {in_name: blob})
        dets = postprocess(outs, sc, px, py, a.conf, a.nms)
        total += len(dets)
        for box, score, cid in dets:
            per_class[cid] += 1
            all_preds[cid].append((score, idx, box))
        dump.append(dict(image=os.path.basename(img_path),
                         dets=[[[float(v) for v in b], float(s), int(c)] for b, s, c in dets]))
        if lbl_path:
            gb, gc = parse_yolo_label(lbl_path, img.width, img.height)
            for box, cid in zip(gb, gc):
                if 0 <= cid < NUM_CLASSES:
                    all_gts[cid].setdefault(idx, []).append(box)

    print(f"\nHOST {os.path.basename(a.onnx)}  (conf={a.conf}, nms={a.nms})")
    print(f"  detections: {total}")
    for c in range(NUM_CLASSES):
        print(f"    {CLASS_NAMES[c]:<12} {per_class[c]}")
    if labelled:
        mAP, pc = compute_map(all_preds, all_gts, a.iou)
        print_metric_table(f"HOST {os.path.basename(a.onnx)}", mAP, pc, f"mAP@{a.iou}")
    else:
        print("\n  No labels next to these images, so mAP is not computed. This run is the\n"
              "  REFERENCE for scripts/eval_board.py, which scores the board against it.")
    if a.json:
        json.dump(dump, open(a.json, "w"), indent=1)
        print(f"  wrote {a.json}")


if __name__ == "__main__":
    main()
