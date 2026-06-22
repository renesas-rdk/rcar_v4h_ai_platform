"""Accuracy validation for the yolov8n_rps BYOM model (3 classes: paper, rock, scissor).

Dataset layout:
    <calibration_data>/
        images/   *.jpg / *.jpeg / *.png / *.bmp
        labels/   *.txt  (YOLO format: class cx cy w h  -- all values normalized [0, 1])

The model is cut before the decode stage, emitting 6 raw tensors (cv3 + cv2 per scale):
    cv3.0  [1,  3, 80, 80]  class logits,           stride  8
    cv2.0  [1, 64, 80, 80]  DFL box (4x16 bins),    stride  8
    cv3.1  [1,  3, 40, 40]  class logits,           stride 16
    cv2.1  [1, 64, 40, 40]  DFL box,                stride 16
    cv3.2  [1,  3, 20, 20]  class logits,           stride 32
    cv2.2  [1, 64, 20, 20]  DFL box,                stride 32

DFL box decoding (cv2 branch, reg_max=16):
    ltrb = sum(softmax(cv2.reshape(4, 16, HW)) * [0..15], axis=1) * stride
    anchor_cx = (col + 0.5) * stride
    x1 = anchor_cx - l,  x2 = anchor_cx + r
    score = sigmoid(max(cv3))   <-- always pass --sigmoid for this model

Input preprocessing: letterbox to 640x640, black padding (0,0,0), normalize /255 → [0, 1].

This script is the BYOM accuracy hook used by REACTION's sensitive search.
The search calls it as

    python3 accuracy_validation.py --subset N -onnx <candidate_model.onnx>

evaluates whatever model is given via -onnx, computes mAP@0.5 over the local
calibration dataset, and logs it through BYOMhelper().update_acc(...).
"""

import argparse
import glob
import os
import shutil

import numpy as np
import onnxruntime
from PIL import Image, ImageDraw, ImageFont

# ---- dataset / model defaults --------------------------------------------------
ROOT = "models/yolov8n_rps"
DEFAULT_ONNX = f"{ROOT}/yolov8n_rps_cut.onnx"
DEFAULT_DATA_DIR = "/opt/rcar-xos/v3.43.0/tools/hyco/reaction/models/yolov8n_rps/rps_calibration_data"
CLASS_NAMES = ["paper", "rock", "scissor"]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_COLORS = [(0, 200, 0), (0, 120, 255), (255, 50, 50)]  # green, blue, red
INPUT_W = INPUT_H = 640
PAD_COLOR = (0, 0, 0)          # preprocess.py uses black padding
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
REG_MAX = 16   # DFL bins: cv2 channels = 4 * REG_MAX = 64


# ---- argument parsing ----------------------------------------------------------
def _parse_arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLOv8-rps accuracy (mAP@0.5).")
    p.add_argument("-onnx", "--onnx_path", type=str, default=DEFAULT_ONNX,
                   help="Path to the ONNX model to evaluate (FP32 / INT8 / mixed).")
    p.add_argument("-ra", "--reaction", type=str, default=None,
                   help="REACTION backend: None or 'qdq'.")
    p.add_argument("-ss", "--subset", type=int, default=10000,
                   help="Number of validation images to evaluate.")
    p.add_argument("-input", "--input_path", type=str, default=DEFAULT_DATA_DIR,
                   help="Root folder containing images/ and labels/ subfolders.")
    p.add_argument("-conf", "--conf_thr", type=float, default=0.5,
                   help="Confidence threshold for candidate detections.")
    p.add_argument("-nms", "--nms_thr", type=float, default=0.45,
                   help="IoU threshold for per-class NMS.")
    p.add_argument("-iou", "--iou_thr", type=float, default=0.5,
                   help="IoU threshold for a true positive (mAP@iou_thr).")
    p.add_argument("-sigmoid", "--sigmoid", action="store_true", default=True,
                   help="Apply sigmoid to cls channels. Set this flag when the cut "
                        "model emits raw class logits; omit it when sigmoid is already "
                        "fused in the graph (most deployment cuts).")
    return p.parse_args()


# ---- pre-processing ------------------------------------------------------------
def letterbox(img_pil):
    """Letterbox-resize *img_pil* to INPUT_W x INPUT_H.

    Returns
    -------
    blob   : np.ndarray  shape [1, 3, INPUT_H, INPUT_W], float32, range [0, 1]
    scale  : float       uniform scale applied to the original image
    pad_x  : int         horizontal padding (pixels added on each side)
    pad_y  : int         vertical   padding (pixels added on each side)
    """
    ow, oh = img_pil.size
    scale = min(INPUT_W / ow, INPUT_H / oh)
    nw, nh = int(ow * scale), int(oh * scale)
    resized = img_pil.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (INPUT_W, INPUT_H), PAD_COLOR)
    pad_x, pad_y = (INPUT_W - nw) // 2, (INPUT_H - nh) // 2
    canvas.paste(resized, (pad_x, pad_y))
    arr = np.asarray(canvas).astype(np.float32) / 255.0   # HWC, [0, 1]
    arr = arr.transpose(2, 0, 1)[None, ...]        # NCHW
    return np.ascontiguousarray(arr), scale, pad_x, pad_y


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -88, 88)))


# ---- post-processing -----------------------------------------------------------
def _dfl_decode(cv2_out, stride):
    """Decode DFL box regression from one cv2 tensor [1, 4*REG_MAX, H, W].

    Each anchor encodes 4 distance distributions over REG_MAX=16 bins:
        decoded_distance = sum(softmax(logits) * [0, 1, ..., REG_MAX-1]) * stride

    Returns boxes_xyxy [H*W, 4] in 640x640 letterbox pixel coords.
    """
    o = cv2_out[0]                              # [4*REG_MAX, H, W]
    _, h, w = o.shape
    hw = h * w
    o = o.reshape(4, REG_MAX, hw)              # [4, REG_MAX, H*W]

    # softmax over the REG_MAX dimension (numerically stable)
    o = o - o.max(axis=1, keepdims=True)
    o = np.exp(o)
    o = o / o.sum(axis=1, keepdims=True)       # [4, REG_MAX, H*W]

    # weighted sum -> ltrb distances (in stride units), then scale to pixels
    weights = np.arange(REG_MAX, dtype=np.float32)  # [REG_MAX]
    ltrb = (o * weights[None, :, None]).sum(axis=1) * stride  # [4, H*W]

    # anchor centres: (col + 0.5) * stride
    rows, cols = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    anchor_cx = (cols.reshape(-1).astype(np.float32) + 0.5) * stride
    anchor_cy = (rows.reshape(-1).astype(np.float32) + 0.5) * stride

    x1 = anchor_cx - ltrb[0]
    y1 = anchor_cy - ltrb[1]
    x2 = anchor_cx + ltrb[2]
    y2 = anchor_cy + ltrb[3]

    return np.stack([x1, y1, x2, y2], axis=1)  # [H*W, 4]


def _decode_scale(cv3_out, cv2_out, apply_sigmoid):
    """Decode one (cv3, cv2) scale pair.

    cv3_out : [1, nc, H, W]          -- class logits
    cv2_out : [1, 4*REG_MAX, H, W]   -- DFL box regression

    Returns (boxes_xyxy [H*W, 4], scores [H*W], class_ids [H*W])
    all in 640x640 letterbox pixel coords.
    """
    h, w = cv3_out[0].shape[1], cv3_out[0].shape[2]
    stride = INPUT_W / w

    cls = cv3_out[0].reshape(cv3_out[0].shape[0], h * w)  # [nc, H*W]
    if apply_sigmoid:
        cls = _sigmoid(cls)

    boxes    = _dfl_decode(cv2_out, stride)                # [H*W, 4]
    cls_id   = np.argmax(cls, axis=0)                      # [H*W]
    cls_conf = cls[cls_id, np.arange(cls.shape[1])]        # [H*W]

    return boxes, cls_conf, cls_id


def _draw_boxes(img_pil, boxes, labels, colors, scores=None, line_width=2,
                label_align="left", font_size=18):
    """Return an annotated copy of *img_pil* with bounding boxes drawn.

    If *scores* is provided, each label is shown as "<label> <score:.2f>".
    *label_align* controls the horizontal anchor of the label text:
      "left"  -> text starts at the top-left corner of the box  (x1, y1-12)
      "right" -> text ends   at the top-right corner of the box (x2, y1-12)
    """
    out = img_pil.copy().convert("RGB")
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default(size=font_size)
    for i, (box, label, color) in enumerate(zip(boxes, labels, colors)):
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)
        text = label if scores is None else f"{label} {scores[i]:.2f}"
        if label_align == "right":
            draw.text((x2, max(0.0, y1 - 20)), text, fill=color, anchor="rt", font=font)
        else:
            draw.text((x1, max(0.0, y1 - 20)), text, fill=color, font=font)
    return out


def nms(boxes, scores, iou_thr):
    """Greedy NMS; returns kept indices."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou   = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


def postprocess(outputs, scale, pad_x, pad_y, conf_thr, nms_thr, apply_sigmoid):
    """Decode all (cv3, cv2) scale pairs, apply confidence threshold, run
    per-class NMS, and map detections back to original image coordinates.

    outputs order: cv3.0, cv2.0, cv3.1, cv2.1, cv3.2, cv2.2  (alternating pairs)
    Returns list of (box_xyxy_orig, score, class_id).
    """
    boxes_all, scores_all, cls_all = [], [], []
    # outputs come in (cv3, cv2) pairs at indices (0,1), (2,3), (4,5)
    for i in range(0, len(outputs), 2):
        cv3_out = outputs[i]       # class logits  [1, nc, H, W]
        cv2_out = outputs[i + 1]   # DFL box       [1, 4*REG_MAX, H, W]
        b, s, c = _decode_scale(cv3_out, cv2_out, apply_sigmoid)
        boxes_all.append(b)
        scores_all.append(s)
        cls_all.append(c)

    boxes   = np.concatenate(boxes_all,  0)
    scores  = np.concatenate(scores_all, 0)
    classes = np.concatenate(cls_all,    0)

    m = scores >= conf_thr
    boxes, scores, classes = boxes[m], scores[m], classes[m]

    if len(boxes) == 0:
        return []

    # map letterbox -> original image coords
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / scale

    dets = []
    for cid in range(NUM_CLASSES):
        idx = np.where(classes == cid)[0]
        if idx.size == 0:
            continue
        keep = nms(boxes[idx], scores[idx], nms_thr)
        for k in keep:
            j = idx[k]
            dets.append((boxes[j], float(scores[j]), cid))
    return dets


# ---- dataset loading -----------------------------------------------------------
def load_image_label_pairs(data_dir, subset):
    """Scan *data_dir*/images/ and match each image to its label in *data_dir*/labels/.

    Returns a sorted list of (image_path, label_path) up to *subset* items.
    Images without a matching label file are silently skipped.
    """
    img_dir = os.path.join(data_dir, "images")
    lbl_dir = os.path.join(data_dir, "labels")

    pairs = []
    for img_path in sorted(glob.glob(os.path.join(img_dir, "*"))):
        if os.path.splitext(img_path)[1].lower() not in IMG_EXTS:
            continue
        stem     = os.path.splitext(os.path.basename(img_path))[0]
        lbl_path = os.path.join(lbl_dir, stem + ".txt")
        if not os.path.exists(lbl_path):
            continue
        pairs.append((img_path, lbl_path))

    return pairs[:subset]


def parse_yolo_label(label_path, img_w, img_h):
    """Parse a YOLO-format label file and convert to pixel-space xyxy boxes.

    Returns (boxes [[x1,y1,x2,y2], ...], class_ids [int, ...]).
    """
    boxes, class_ids = [], []
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cid = int(parts[0])
            cx, cy, bw, bh = (float(parts[1]), float(parts[2]),
                              float(parts[3]), float(parts[4]))
            x1 = (cx - bw / 2) * img_w
            y1 = (cy - bh / 2) * img_h
            x2 = (cx + bw / 2) * img_w
            y2 = (cy + bh / 2) * img_h
            boxes.append([x1, y1, x2, y2])
            class_ids.append(cid)
    return boxes, class_ids


# ---- mAP@IoU -------------------------------------------------------------------
def iou_matrix(pred_boxes, gt_boxes):
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return np.zeros((len(pred_boxes), len(gt_boxes)), np.float32)
    pb, gb = np.asarray(pred_boxes), np.asarray(gt_boxes)
    x1 = np.maximum(pb[:, None, 0], gb[None, :, 0])
    y1 = np.maximum(pb[:, None, 1], gb[None, :, 1])
    x2 = np.minimum(pb[:, None, 2], gb[None, :, 2])
    y2 = np.minimum(pb[:, None, 3], gb[None, :, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    pa = (pb[:, 2] - pb[:, 0]) * (pb[:, 3] - pb[:, 1])
    ga = (gb[:, 2] - gb[:, 0]) * (gb[:, 3] - gb[:, 1])
    return inter / (pa[:, None] + ga[None, :] - inter + 1e-9)


def average_precision(recall, precision):
    """101-point interpolated AP (COCO style)."""
    rec_thr   = np.linspace(0, 1, 101)
    precision = np.asarray(precision, dtype=np.float64)
    recall    = np.asarray(recall,    dtype=np.float64)
    for i in range(len(precision) - 1, 0, -1):
        precision[i - 1] = max(precision[i - 1], precision[i])
    ap = 0.0
    for t in rec_thr:
        p = precision[recall >= t].max() if np.any(recall >= t) else 0.0
        ap += p / 101.0
    return ap


def compute_map(all_preds, all_gts, iou_thr):
    """Compute per-class AP and mAP.

    Parameters
    ----------
    all_preds : dict[int, list[(score, image_idx, box_xyxy)]]
    all_gts   : dict[int, dict[image_idx, list[box_xyxy]]]

    Returns (mAP float, per_class dict[class_name -> ap | None])
    """
    aps = []
    per_class = {}
    for cid in range(NUM_CLASSES):
        preds = sorted(all_preds[cid], key=lambda x: -x[0])
        n_gt  = sum(len(v) for v in all_gts[cid].values())
        if n_gt == 0:
            per_class[CLASS_NAMES[cid]] = None
            continue
        matched = {img: np.zeros(len(b), bool) for img, b in all_gts[cid].items()}
        tp = np.zeros(len(preds))
        fp = np.zeros(len(preds))
        for i, (score, img, box) in enumerate(preds):
            gts = all_gts[cid].get(img, [])
            if len(gts) == 0:
                fp[i] = 1
                continue
            ious = iou_matrix([box], gts)[0]
            j    = int(np.argmax(ious))
            if ious[j] >= iou_thr and not matched[img][j]:
                tp[i] = 1
                matched[img][j] = True
            else:
                fp[i] = 1
        tp_c = np.cumsum(tp)
        fp_c = np.cumsum(fp)
        recall    = tp_c / (n_gt + 1e-9)
        precision = tp_c / (tp_c + fp_c + 1e-9)
        ap = average_precision(recall, precision)
        per_class[CLASS_NAMES[cid]] = ap
        aps.append(ap)
    mAP = float(np.mean(aps)) if aps else 0.0
    return mAP, per_class


# ---- session builder -----------------------------------------------------------
def build_session(args):
    """Build an ONNX Runtime inference session.

    For the sensitive search, *reaction* is None and the model passed via -onnx
    is used directly.  In 'qdq' mode the quantised model is fetched from the
    REACTION artifact store instead.
    """
    onnx_path = args.onnx_path

    if args.reaction == "qdq":
        from reaction.get import initialize_reaction
        from reaction.manager import FetchArtifacts
        deploy_cfg, model_cfg = initialize_reaction()
        onnx_path = FetchArtifacts(deploy_cfg, model_cfg).quant_onnx[0]
        print(f"[yolov8n_rps] qdq mode, using quant onnx: {onnx_path}")

    print(f"[yolov8n_rps] ONNX Runtime session on: {onnx_path}")
    return onnxruntime.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])


# ---- main ----------------------------------------------------------------------
def main():
    args = _parse_arguments()

    # ------------------------------------------------------------------
    # 1. Collect image / label pairs
    # ------------------------------------------------------------------
    pairs = load_image_label_pairs(args.input_path, args.subset)
    if len(pairs) == 0:
        print(f"[yolov8n_rps] No image/label pairs found under {args.input_path}")
        return 0.0
    print(f"[yolov8n_rps] Evaluating {len(pairs)} images  (subset cap={args.subset})")

    # ------------------------------------------------------------------
    # 2. Build ground-truth index
    #    all_gts[class_id][image_idx] = [[x1,y1,x2,y2], ...]
    # ------------------------------------------------------------------
    all_gts = {c: {} for c in range(NUM_CLASSES)}
    for img_idx, (img_path, lbl_path) in enumerate(pairs):
        img_w, img_h = Image.open(img_path).size
        boxes, class_ids = parse_yolo_label(lbl_path, img_w, img_h)
        for box, cid in zip(boxes, class_ids):
            if 0 <= cid < NUM_CLASSES:
                all_gts[cid].setdefault(img_idx, []).append(box)

    # ------------------------------------------------------------------
    # 2b. Generate ground-truth visualizations (skip if folder exists)
    # ------------------------------------------------------------------
    gt_out_dir = os.path.join(ROOT, "output_gt")
    if os.path.exists(gt_out_dir):
        print(f"[yolov8n_rps] output_gt already exists, skipping GT visualization.")
    else:
        os.makedirs(gt_out_dir)
        print(f"[yolov8n_rps] Generating GT visualizations -> {gt_out_dir}")
        for img_path, lbl_path in pairs:
            img = Image.open(img_path).convert("RGB")
            img_w, img_h = img.size
            gt_boxes, gt_cids = parse_yolo_label(lbl_path, img_w, img_h)
            valid = [(b, c) for b, c in zip(gt_boxes, gt_cids) if 0 <= c < NUM_CLASSES]
            annotated = _draw_boxes(
                img,
                [b for b, _ in valid],
                [CLASS_NAMES[c] for _, c in valid],
                [CLASS_COLORS[c] for _, c in valid],
            )
            stem = os.path.splitext(os.path.basename(img_path))[0]
            annotated.save(os.path.join(gt_out_dir, stem + ".jpg"))
        print(f"[yolov8n_rps] Saved {len(pairs)} GT images to {gt_out_dir}")

    # ------------------------------------------------------------------
    # 3. Run inference
    # ------------------------------------------------------------------
    if args.reaction == "qdq":
        pred_out_dir = os.path.join(ROOT, "output_qdq")
    else:
        pred_out_dir = os.path.join(ROOT, "output_onnx")
    if os.path.exists(pred_out_dir):
        shutil.rmtree(pred_out_dir)
    os.makedirs(pred_out_dir)
    print(f"[yolov8n_rps] Prediction visualizations -> {pred_out_dir}")

    sess    = build_session(args)
    in_name = sess.get_inputs()[0].name

    all_preds = {c: [] for c in range(NUM_CLASSES)}
    for n, (img_path, lbl_path) in enumerate(pairs):
        img = Image.open(img_path).convert("RGB")
        blob, scale, pad_x, pad_y = letterbox(img)
        outputs = sess.run(None, {in_name: blob})
        dets = postprocess(outputs, scale, pad_x, pad_y,
                           args.conf_thr, args.nms_thr, args.sigmoid)
        for box, score, cid in dets:
            all_preds[cid].append((score, n, box))
        # Save prediction visualization (GT boxes first, then predictions on top)
        gt_boxes, gt_cids = parse_yolo_label(lbl_path, img.width, img.height)
        gt_valid = [(b, c) for b, c in zip(gt_boxes, gt_cids) if 0 <= c < NUM_CLASSES]
        annotated = _draw_boxes(
            img,
            [b for b, _ in gt_valid],
            [f"GT:{CLASS_NAMES[c]}" for _, c in gt_valid],
            [(255, 255, 255)] * len(gt_valid),  # white for ground truth
            label_align="right",
        )
        annotated = _draw_boxes(
            annotated,
            [box for box, _, _ in dets],
            [CLASS_NAMES[cid] for _, _, cid in dets],
            [CLASS_COLORS[cid] for _, _, cid in dets],
            scores=[score for _, score, _ in dets],
        )
        stem = os.path.splitext(os.path.basename(img_path))[0]
        annotated.save(os.path.join(pred_out_dir, stem + ".jpg"))
        if (n + 1) % 25 == 0:
            print(f"[yolov8n_rps] {n + 1}/{len(pairs)} images processed")

    # ------------------------------------------------------------------
    # 4. Compute mAP
    # ------------------------------------------------------------------
    mAP, per_class = compute_map(all_preds, all_gts, args.iou_thr)
    mAP_pct = mAP * 100.0

    print("\n================ yolov8n_rps mAP@%.2f ================" % args.iou_thr)
    for name, ap in per_class.items():
        print(f"  {name:8s}: " + ("n/a" if ap is None else f"{ap * 100:6.2f}"))
    print(f"  {'mAP':8s}: {mAP_pct:6.2f}")
    print("=====================================================\n")

    # ------------------------------------------------------------------
    # 5. Log accuracy back to REACTION (no-op in standalone runs)
    # ------------------------------------------------------------------
    try:
        from reaction.tools.utility.byom import BYOMhelper
        BYOMhelper().update_acc(mAP_pct, args.reaction)
        print(f"[yolov8n_rps] logged accuracy {mAP_pct:.2f} (reaction={args.reaction})")
    except Exception as e:
        print(f"[yolov8n_rps] skipped update_acc ({type(e).__name__}: {e})")

    return mAP_pct


if __name__ == "__main__":
    main()
