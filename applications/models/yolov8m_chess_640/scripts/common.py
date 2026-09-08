"""Shared pre/post/metric helpers for the yolov8m_chess_640 scripts.

Package-local on purpose: a REACTION package is copied into the compile container's bind mount
and may not import anything outside itself (docs/PACKAGE_LAYOUT.md, rule 1).

The decode and the AP implementation here are the ones that produced the numbers recorded in
model.yaml (host INT8 mAP@0.5 = 95.63 on the 93-image valid set). AP is 101-point
interpolated. A different interpolation changes the number, so do not replace it.
"""

import os
import sys

import numpy as np
import yaml
from PIL import Image

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_model_yaml(path=None):
    with open(path or os.path.join(PKG_DIR, "model.yaml")) as f:
        return yaml.safe_load(f)


CFG = load_model_yaml()
INPUT_NAME = CFG["input"]["name"]
S = CFG["input"]["resize"]["size"]                  # 640, square
PAD_COLOR = tuple(CFG["input"]["resize"]["pad"])
CLASS_NAMES = CFG["classes"]
NUM_CLASSES = NC = len(CLASS_NAMES)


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

def letterbox(img):
    """-> (NCHW float32 [0,1] blob, scale, pad_x, pad_y). Centred, gray-114 padding."""
    ow, oh = img.size
    sc = min(S / ow, S / oh)
    nw, nh = int(ow * sc), int(oh * sc)
    canvas = Image.new("RGB", (S, S), PAD_COLOR)
    px, py = (S - nw) // 2, (S - nh) // 2
    canvas.paste(img.resize((nw, nh), Image.BILINEAR), (px, py))
    arr = np.asarray(canvas).astype(np.float32) / 255.0
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None]), sc, px, py


def quantize_input(blob, scale, zero_point):
    """Re-apply the QuantizeLinear that `remove_input_quantize: true` stripped from the graph."""
    return np.clip(np.round(blob / scale) + zero_point, -128, 127).astype(np.int8)


# --- postprocessing ---------------------------------------------------------------------------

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


def merge_outputs(outs):
    """-> [4+NC, G]. One output0 [1,16,G] normally; a split head gives [1,4,G] + [1,NC,G]."""
    if len(outs) == 1:
        return outs[0][0]
    by_ch = {o.shape[1]: o[0] for o in outs}
    return np.concatenate([by_ch[4], by_ch[NC]], axis=0)


def postprocess(outputs, sc, px, py, conf=0.25, nms_thr=0.45):
    """-> [(box_xyxy_in_original_image, score, class_id), ...].

    Channels 0-3 are cx,cy,w,h in 640-px letterboxed space; 4..15 are per-class scores, already
    sigmoided in-graph. Undo the letterbox with (px, py, sc), then NMS per class.
    """
    merged = merge_outputs(outputs)
    pred = merged.T
    b, cls = pred[:, :4], pred[:, 4:]
    cids = np.argmax(cls, axis=1)
    confs = cls[np.arange(len(cls)), cids]
    m = confs > conf
    b, confs, cids = b[m], confs[m], cids[m]
    if len(b) == 0:
        return []
    x1 = (b[:, 0] - b[:, 2] / 2 - px) / sc
    y1 = (b[:, 1] - b[:, 3] / 2 - py) / sc
    x2 = (b[:, 0] + b[:, 2] / 2 - px) / sc
    y2 = (b[:, 1] + b[:, 3] / 2 - py) / sc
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


# --- dataset + metrics ------------------------------------------------------------------------

def parse_yolo_label(path, img_w, img_h):
    """YOLO txt: `cls cx cy w h`, normalized -> (boxes_xyxy_px, class_ids)."""
    boxes, cids = [], []
    if not os.path.isfile(path):
        return boxes, cids
    for line in open(path):
        p = line.split()
        if len(p) < 5:
            continue
        c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:5])
        boxes.append([(cx - bw / 2) * img_w, (cy - bh / 2) * img_h,
                      (cx + bw / 2) * img_w, (cy + bh / 2) * img_h])
        cids.append(c)
    return boxes, cids


def load_image_label_pairs(data_dir, limit=10**9):
    """`data_dir/images/*` paired with `data_dir/labels/<stem>.txt`. Unlabeled images skipped."""
    img_dir, lbl_dir = os.path.join(data_dir, "images"), os.path.join(data_dir, "labels")
    if not os.path.isdir(img_dir):
        img_dir = lbl_dir = data_dir
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    pairs = []
    for n in sorted(os.listdir(img_dir)):
        if not n.lower().endswith(exts):
            continue
        lp = os.path.join(lbl_dir, os.path.splitext(n)[0] + ".txt")
        if os.path.exists(lp):
            pairs.append((os.path.join(img_dir, n), lp))
    return pairs[:limit]


def iou_matrix(pred_boxes, gt_boxes):
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return np.zeros((len(pred_boxes), len(gt_boxes)))
    pb, gb = np.asarray(pred_boxes, float), np.asarray(gt_boxes, float)
    x1 = np.maximum(pb[:, None, 0], gb[None, :, 0]); y1 = np.maximum(pb[:, None, 1], gb[None, :, 1])
    x2 = np.minimum(pb[:, None, 2], gb[None, :, 2]); y2 = np.minimum(pb[:, None, 3], gb[None, :, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    pa = (pb[:, 2] - pb[:, 0]) * (pb[:, 3] - pb[:, 1])
    ga = (gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1])
    return inter / (pa[:, None] + ga[None, :] - inter + 1e-9)


def ap_101(rec, prec):
    """101-point interpolated AP. The recorded numbers use THIS, do not swap it out."""
    prec = np.asarray(prec, float).copy()
    rec = np.asarray(rec, float)
    for i in range(len(prec) - 1, 0, -1):
        prec[i - 1] = max(prec[i - 1], prec[i])
    return sum((prec[rec >= t].max() if np.any(rec >= t) else 0.0)
               for t in np.linspace(0, 1, 101)) / 101.0


def compute_map(all_preds, all_gts, iou_thr=0.5):
    """all_preds[c] = [(score, img_idx, box)]; all_gts[c][img_idx] = [box].

    -> (mAP, {class_name: AP or None}). A class with no ground truth is None, not 0.
    """
    per_class, aps = {}, []
    for c in range(NC):
        name = CLASS_NAMES[c]
        n_gt = sum(len(v) for v in all_gts.get(c, {}).values())
        if n_gt == 0:
            per_class[name] = None
            continue
        preds = sorted(all_preds.get(c, []), key=lambda x: -x[0])
        matched = {im: np.zeros(len(b), bool) for im, b in all_gts[c].items()}
        tp, fp = np.zeros(len(preds)), np.zeros(len(preds))
        for i, (_, im, b) in enumerate(preds):
            gts = all_gts[c].get(im, [])
            if not gts:
                fp[i] = 1
                continue
            ious = iou_matrix([b], gts)[0]
            j = int(np.argmax(ious))
            if ious[j] >= iou_thr and not matched[im][j]:
                tp[i] = 1
                matched[im][j] = True
            else:
                fp[i] = 1
        tpc, fpc = np.cumsum(tp), np.cumsum(fp)
        ap = ap_101(tpc / (n_gt + 1e-9), tpc / (tpc + fpc + 1e-9))
        per_class[name] = ap
        aps.append(ap)
    return (float(np.mean(aps)) if aps else 0.0), per_class


def print_metric_table(title, mAP, per_class, metric_name="mAP@0.5"):
    print("\n" + "=" * 55)
    print(f"  {title}")
    print("=" * 55)
    for name, ap in per_class.items():
        print(f"  {name:<20}: {'n/a' if ap is None else f'{ap * 100:6.2f}'}")
    print("-" * 55)
    print(f"  {metric_name:<20}: {mAP * 100:6.2f}")
    print("=" * 55)
