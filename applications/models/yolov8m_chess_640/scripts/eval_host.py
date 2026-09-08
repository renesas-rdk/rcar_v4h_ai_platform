#!/usr/bin/env python3
"""Host mAP@0.5 for a chess YOLOv8 ONNX (single-head [1,16,G]).

The accuracy gate before touching the board: proves INT8 quantization did not collapse the
class-score channel, which is what excluding /model.22/Concat_2 and /model.22/Concat_3 prevents
(see the nodes_to_exclude comment in model.yaml).

    python3 scripts/eval_host.py --onnx end2end_patched_quant.onnx
"""
import argparse
import os
import sys

import onnxruntime as ort
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (CFG, NC, compute_map, letterbox, load_image_label_pairs,  # noqa: E402
                    merge_outputs, parse_yolo_label, postprocess, print_metric_table,
                    resolve_dir)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--onnx", required=True)
    p.add_argument("--input", default=None, help="validation dir ($VALID_DIR, else model.yaml)")
    p.add_argument("-ss", "--subset", type=int, default=10**9)
    p.add_argument("-conf", type=float, default=0.25)
    p.add_argument("-nms", type=float, default=0.45)
    p.add_argument("-iou", type=float, default=0.5)
    a = p.parse_args()

    data_dir = a.input or resolve_dir("VALID_DIR", "validation")
    pairs = load_image_label_pairs(data_dir, a.subset)
    sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    print(f"eval {len(pairs)} images | {a.onnx}")
    print(f"  outputs: {[(o.name, o.shape) for o in sess.get_outputs()]}")

    all_preds = {c: [] for c in range(NC)}
    all_gts = {c: {} for c in range(NC)}
    ndet, score_max = 0, 0.0
    for n, (ip, lp) in enumerate(pairs):
        img = Image.open(ip).convert("RGB")
        gb, gc = parse_yolo_label(lp, img.width, img.height)
        for b, c in zip(gb, gc):
            if 0 <= c < NC:
                all_gts[c].setdefault(n, []).append(b)
        blob, sc, px, py = letterbox(img)
        outs = sess.run(None, {iname: blob})
        score_max = max(score_max, float(merge_outputs(outs)[4:].max()))
        dets = postprocess(outs, sc, px, py, a.conf, a.nms)
        ndet += len(dets)
        for b, s, c in dets:
            all_preds[c].append((s, n, b))
        if (n + 1) % 25 == 0:
            print(f"  {n + 1}/{len(pairs)} dets={ndet}")

    mAP, per_class = compute_map(all_preds, all_gts, a.iou)
    print_metric_table(f"HOST {os.path.basename(a.onnx)}  (conf={a.conf}, IoU={a.iou})",
                       mAP, per_class, f"mAP@{a.iou}")
    print(f"  dets={ndet}  max class-score={score_max:.4f}")


if __name__ == "__main__":
    main()
