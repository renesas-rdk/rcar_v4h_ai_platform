"""Host-side mAP@0.5 for a chess YOLOv8 ONNX (single-head [1,16,G] or 2-head).

Accuracy gate before touching the board: proves the rps-parity single-head INT8
quantization did not annihilate the class-score channel (the failure mode that
forced the 2-head split in the first place).

  .venv/bin/python models/yolov8m_chess_640/host_eval.py --onnx <model.onnx>
"""
import argparse
import glob
import os

import numpy as np
import onnxruntime as ort
from PIL import Image

CLASS_NAMES = ["black-bishop", "black-king", "black-knight", "black-pawn", "black-queen",
               "black-rook", "white-bishop", "white-king", "white-knight", "white-pawn",
               "white-queen", "white-rook"]
NC = len(CLASS_NAMES)
S = 640
DATA = "models/yolov8m_chess_640/valid"


def letterbox(img):
    ow, oh = img.size
    sc = min(S / ow, S / oh)
    nw, nh = int(ow * sc), int(oh * sc)
    canvas = Image.new("RGB", (S, S), (114, 114, 114))
    px, py = (S - nw) // 2, (S - nh) // 2
    canvas.paste(img.resize((nw, nh), Image.BILINEAR), (px, py))
    arr = np.asarray(canvas).astype(np.float32) / 255.0
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None]), sc, px, py


def nms(boxes, scores, thr=0.45):
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= thr]
    return keep


def decode(merged, sc, px, py, conf, nms_thr=0.45):
    """merged: [4+NC, G]"""
    pred = merged.T
    b, cls = pred[:, :4], pred[:, 4:]
    cids = np.argmax(cls, axis=1)
    confs = cls[np.arange(len(cls)), cids]
    m = confs > conf
    b, confs, cids = b[m], confs[m], cids[m]
    if len(b) == 0:
        return []
    x1 = (b[:, 0] - b[:, 2] / 2 - px) / sc; y1 = (b[:, 1] - b[:, 3] / 2 - py) / sc
    x2 = (b[:, 0] + b[:, 2] / 2 - px) / sc; y2 = (b[:, 1] + b[:, 3] / 2 - py) / sc
    xyxy = np.stack([x1, y1, x2, y2], axis=1)
    dets = []
    for c in range(NC):
        cm = cids == c
        if not np.any(cm):
            continue
        cb, cs = xyxy[cm], confs[cm]
        for k in nms(cb, cs, nms_thr):
            dets.append((cb[k], float(cs[k]), c))
    return dets


def parse_gt(path, w, h):
    boxes, cids = [], []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) < 5:
                continue
            c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:5])
            boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
            cids.append(c)
    return boxes, cids


def iou_mat(pb, gb):
    if len(pb) == 0 or len(gb) == 0:
        return np.zeros((len(pb), len(gb)))
    pb, gb = np.asarray(pb), np.asarray(gb)
    x1 = np.maximum(pb[:, None, 0], gb[None, :, 0]); y1 = np.maximum(pb[:, None, 1], gb[None, :, 1])
    x2 = np.minimum(pb[:, None, 2], gb[None, :, 2]); y2 = np.minimum(pb[:, None, 3], gb[None, :, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    pa = (pb[:, 2] - pb[:, 0]) * (pb[:, 3] - pb[:, 1]); ga = (gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1])
    return inter / (pa[:, None] + ga[None, :] - inter + 1e-9)


def ap_101(rec, prec):
    prec = np.asarray(prec, float); rec = np.asarray(rec, float)
    for i in range(len(prec) - 1, 0, -1):
        prec[i - 1] = max(prec[i - 1], prec[i])
    return sum((prec[rec >= t].max() if np.any(rec >= t) else 0.0) for t in np.linspace(0, 1, 101)) / 101.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", required=True)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--subset", type=int, default=10000)
    args = p.parse_args()

    pairs = []
    for ip in sorted(glob.glob(os.path.join(DATA, "images", "*"))):
        stem = os.path.splitext(os.path.basename(ip))[0]
        lp = os.path.join(DATA, "labels", stem + ".txt")
        if os.path.exists(lp):
            pairs.append((ip, lp))
    pairs = pairs[:args.subset]

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    iname = sess.get_inputs()[0].name
    print(f"eval {len(pairs)} images | {args.onnx}")
    print(f"  outputs: {[(o.name, o.shape) for o in sess.get_outputs()]}")

    all_preds = {c: [] for c in range(NC)}
    all_gts = {c: {} for c in range(NC)}
    n_det = 0
    score_max = 0.0
    for n, (ip, lp) in enumerate(pairs):
        img = Image.open(ip).convert("RGB")
        w, h = img.size
        gb, gc = parse_gt(lp, w, h)
        for b, c in zip(gb, gc):
            if 0 <= c < NC:
                all_gts[c].setdefault(n, []).append(b)
        blob, sc, px, py = letterbox(img)
        outs = sess.run(None, {iname: blob})
        if len(outs) == 1:
            merged = outs[0][0]
        else:
            by_ch = {o.shape[1]: o[0] for o in outs}
            merged = np.concatenate([by_ch[4], by_ch[NC]], axis=0)
        score_max = max(score_max, float(merged[4:].max()))
        dets = decode(merged, sc, px, py, args.conf)
        n_det += len(dets)
        for b, s, c in dets:
            all_preds[c].append((s, n, b))
        if (n + 1) % 25 == 0:
            print(f"  {n+1}/{len(pairs)} dets={n_det}")

    aps = []
    for c in range(NC):
        preds = sorted(all_preds[c], key=lambda x: -x[0])
        n_gt = sum(len(v) for v in all_gts[c].values())
        if n_gt == 0:
            continue
        matched = {im: np.zeros(len(b), bool) for im, b in all_gts[c].items()}
        tp = np.zeros(len(preds)); fp = np.zeros(len(preds))
        for i, (s, im, b) in enumerate(preds):
            gts = all_gts[c].get(im, [])
            if not gts:
                fp[i] = 1; continue
            ious = iou_mat([b], gts)[0]; j = int(np.argmax(ious))
            if ious[j] >= 0.5 and not matched[im][j]:
                tp[i] = 1; matched[im][j] = True
            else:
                fp[i] = 1
        tpc, fpc = np.cumsum(tp), np.cumsum(fp)
        aps.append(ap_101(tpc / (n_gt + 1e-9), tpc / (tpc + fpc + 1e-9)))

    mAP = float(np.mean(aps)) * 100 if aps else 0.0
    print(f"\n=== mAP@0.5 = {mAP:.2f}%  dets={n_det}  max class-score={score_max:.4f} ===")


if __name__ == "__main__":
    main()
