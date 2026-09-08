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

def letterbox(img: Image.Image):
    """-> (NCHW float32 blob, scale, pad_x, pad_y). Inverse-map boxes with these three."""
    tw, th = INPUT_SIZE
    ow, oh = img.size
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


def postprocess(outputs, sc, px, py, conf=0.25, nms_thr=0.45):
    """Decode the three cut YOLOX heads -> [(box_xyxy_in_original_image, score, class_id), ...].

    Each head is [1, 5+NC, H, W] with channels [tx, ty, tw, th, obj, cls0..]. The graph applies
    the sigmoid to obj and cls itself (that is what "cut before decode" leaves in), so this must
    not apply it again. The stride comes from the head's own width, so the heads may arrive in
    any order. Verbatim decode from prepostproc.cc.
    """
    boxes, scores, cids = [], [], []
    for o in outputs:
        a = o[0]
        _, height, width = a.shape
        stride = INPUT_SIZE[0] / width
        gy, gx = np.mgrid[0:height, 0:width]
        tx, ty, tw, th, obj = a[0], a[1], a[2], a[3], a[4]
        cls = a[5:5 + NUM_CLASSES]
        cid = np.argmax(cls, 0)
        best = cls[cid, gy, gx]
        s = obj * best
        m = s > conf
        if not np.any(m):
            continue
        cx = (tx[m] + gx[m]) * stride
        cy = (ty[m] + gy[m]) * stride
        bw = np.exp(np.clip(tw[m], -10, 10)) * stride
        bh = np.exp(np.clip(th[m], -10, 10)) * stride
        boxes.append(np.stack([cx, cy, bw, bh], 1))
        scores.append(s[m])
        cids.append(cid[m])
    if not boxes:
        return []
    b = np.concatenate(boxes)
    s = np.concatenate(scores)
    c = np.concatenate(cids)
    # letterbox -> original image coordinates
    xyxy = np.stack([(b[:, 0] - b[:, 2] / 2 - px) / sc, (b[:, 1] - b[:, 3] / 2 - py) / sc,
                     (b[:, 0] + b[:, 2] / 2 - px) / sc, (b[:, 1] + b[:, 3] / 2 - py) / sc], 1)
    dets = []
    for k in range(NUM_CLASSES):
        m = c == k
        if not np.any(m):
            continue
        cb, cs = xyxy[m], s[m]
        for i in nms(cb, cs, nms_thr):
            dets.append((cb[i], float(cs[i]), k))
    return dets


def dequantize_outputs(outs, out_cfg):
    """int8 board outputs -> float, using the scales model.yaml records for each output.

    A build with `remove_output_dequantize: true` returns int8, and the DequantizeLinear the
    compile stripped has to be re-applied here before the decode can read the tensor.
    """
    done = []
    for i, a in enumerate(outs):
        if a.dtype == np.int8 and i < len(out_cfg):
            q = (out_cfg[i] or {}).get("dequantize") or {}
            if q.get("scale") is not None:
                a = (a.astype(np.float32) - q.get("zero_point", 0)) * q["scale"]
        done.append(np.asarray(a, dtype=np.float32))
    return done


def agreement(host_dets, board_dets, iou_thr=0.5):
    """Board detections scored against the host INT8 ONNX as reference.

    Returns matched/recall/precision/mean IoU. This is the metric to use when the package has no
    labelled validation set: it answers "did the boxes survive compilation", not "is the model
    good". Add a labelled set and use compute_map() for the latter.
    """
    if not host_dets:
        return dict(host=0, board=len(board_dets), matched=0, recall=None,
                    precision=0.0 if board_dets else None, mean_iou=None, mean_score_delta=None)
    matched, ious, dscore, used = 0, [], [], set()
    hb = np.array([d[0] for d in host_dets], dtype=np.float32)
    bb = np.array([d[0] for d in board_dets], dtype=np.float32) if board_dets else np.zeros((0, 4), np.float32)
    M = iou_matrix(hb, bb) if len(bb) else np.zeros((len(hb), 0))
    for i, h in enumerate(host_dets):
        for j in np.argsort(-M[i]) if M.shape[1] else []:
            if j in used or M[i][j] < iou_thr:
                break
            if board_dets[j][2] == h[2]:
                matched += 1
                used.add(j)
                ious.append(float(M[i][j]))
                dscore.append(abs(board_dets[j][1] - h[1]))
                break
    return dict(host=len(host_dets), board=len(board_dets), matched=matched,
                recall=matched / len(host_dets),
                precision=matched / len(board_dets) if board_dets else None,
                mean_iou=float(np.mean(ious)) if ious else None,
                mean_score_delta=float(np.mean(dscore)) if dscore else None)


def iou_matrix(a, b):
    """Pairwise IoU between two sets of xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


# --- metrics ----------------------------------------------------------------------------------

def parse_yolo_label(path, img_w, img_h):
    """YOLO txt: `cls cx cy w h`, normalized -> (boxes_xyxy_px, class_ids)."""
    boxes, cids = [], []
    if not os.path.isfile(path):
        return boxes, cids
    for line in open(path):
        p = line.split()
        if len(p) < 5:
            continue
        c, cx, cy, w, h = int(p[0]), *(float(v) for v in p[1:5])
        boxes.append([(cx - w / 2) * img_w, (cy - h / 2) * img_h,
                      (cx + w / 2) * img_w, (cy + h / 2) * img_h])
        cids.append(c)
    return boxes, cids


def load_image_label_pairs(data_dir, limit=10**9):
    """`data_dir/images/*.jpg` + `data_dir/labels/*.txt`, or a flat dir with .txt siblings."""
    img_dir = os.path.join(data_dir, "images")
    lbl_dir = os.path.join(data_dir, "labels")
    if not os.path.isdir(img_dir):
        img_dir = lbl_dir = data_dir
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    names = sorted(n for n in os.listdir(img_dir) if n.lower().endswith(exts))
    pairs = [(os.path.join(img_dir, n), os.path.join(lbl_dir, os.path.splitext(n)[0] + ".txt"))
             for n in names]
    return pairs[:limit]


def _voc_ap(rec, prec):
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def compute_map(all_preds, all_gts, iou_thr=0.5):
    """all_preds[c] = [(score, img_idx, box_xyxy)]; all_gts[c][img_idx] = [box_xyxy].

    -> (mAP, {class_name: AP or None}). Classes with no ground truth are None, not 0.
    """
    per_class, aps = {}, []
    for c in range(NUM_CLASSES):
        name = CLASS_NAMES[c] if c < len(CLASS_NAMES) else str(c)
        gts = all_gts.get(c, {})
        n_gt = sum(len(v) for v in gts.values())
        if n_gt == 0:
            per_class[name] = None
            continue
        preds = sorted(all_preds.get(c, []), key=lambda t: -t[0])
        matched = {i: np.zeros(len(b), bool) for i, b in gts.items()}
        tp, fp = np.zeros(len(preds)), np.zeros(len(preds))
        for k, (_, img_idx, box) in enumerate(preds):
            g = gts.get(img_idx, [])
            best_iou, best_j = 0.0, -1
            for j, gb in enumerate(g):
                ix1, iy1 = max(box[0], gb[0]), max(box[1], gb[1])
                ix2, iy2 = min(box[2], gb[2]), min(box[3], gb[3])
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                union = ((box[2] - box[0]) * (box[3] - box[1])
                         + (gb[2] - gb[0]) * (gb[3] - gb[1]) - inter)
                iou = inter / union if union > 0 else 0.0
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_iou >= iou_thr and best_j >= 0 and not matched[img_idx][best_j]:
                matched[img_idx][best_j] = True
                tp[k] = 1
            else:
                fp[k] = 1
        ctp, cfp = np.cumsum(tp), np.cumsum(fp)
        ap = _voc_ap(ctp / n_gt, ctp / np.maximum(ctp + cfp, 1e-9))
        per_class[name] = ap
        aps.append(ap)
    return (float(np.mean(aps)) if aps else 0.0), per_class


def print_metric_table(title, mAP, per_class, metric_name="mAP"):
    print("\n" + "=" * 55)
    print(f"  {title}")
    print("=" * 55)
    for name, ap in per_class.items():
        print(f"  {name:<20}: {'n/a' if ap is None else f'{ap * 100:6.2f}'}")
    print("-" * 55)
    print(f"  {metric_name:<20}: {mAP * 100:6.2f}")
    print("=" * 55)
