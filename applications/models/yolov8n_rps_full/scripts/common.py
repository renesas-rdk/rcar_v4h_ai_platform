"""Shared pre/post/metric helpers for the yolov8n_rps_full scripts.

Package-local on purpose: a REACTION package is copied into the compile container's bind mount
and may not import anything outside itself (docs/PACKAGE_LAYOUT.md, rule 1).

Extracted verbatim from the original val_yolov8n_rps_full.py, so the numbers recorded in
model.yaml still hold. AP is 101-point interpolated (COCO style); a different interpolation
gives a different number from the same detections.

NOTE the padding colour: this file and preprocess.py pad with BLACK (0,0,0), while
prepostproc.cc pads with gray (114,114,114). That is a real divergence,
left as-is because changing either side invalidates the recorded results.
"""
import glob
import os
import sys

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_model_yaml(path=None):
    with open(path or os.path.join(PKG_DIR, "model.yaml")) as f:
        return yaml.safe_load(f)


CFG = load_model_yaml()
INPUT_NAME = CFG["input"]["name"]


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
def quantize_input(blob, scale, zero_point):
    """Re-apply the QuantizeLinear that `remove_input_quantize: true` stripped from the graph."""
    return np.clip(np.round(blob / scale) + zero_point, -128, 127).astype(np.int8)


def print_metric_table(title, mAP, per_class, metric_name="mAP"):
    print("\n" + "=" * 55)
    print(f"  {title}")
    print("=" * 55)
    for name, ap in per_class.items():
        print(f"  {name:<20}: {'n/a' if ap is None else f'{ap * 100:6.2f}'}")
    print("-" * 55)
    print(f"  {metric_name:<20}: {mAP * 100:6.2f}")
    print("=" * 55)


ROOT = PKG_DIR
DEFAULT_ONNX = os.path.join(PKG_DIR, CFG["artifacts"]["fp32_onnx"])
# Dataset locations are machine-specific: set $VALID_DIR. See data/DATASETS.md.
DEFAULT_DATA_DIR = os.environ.get("VALID_DIR", "")
CLASS_NAMES = CFG["classes"]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_COLORS = [(0, 200, 0), (0, 120, 255), (255, 50, 50)]  # green, blue, red
INPUT_W = INPUT_H = 640
PAD_COLOR = tuple(CFG["input"]["resize"]["pad"])   # BLACK here; prepostproc.cc uses 114 gray
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
REG_MAX = 16   # DFL bins: cv2 channels = 4 * REG_MAX = 64


# ---- argument parsing ----------------------------------------------------------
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


# ---- visualization utilities ---------------------------------------------------
def add_banner(img_pil, text, color_rgb=(0, 0, 0)):
    """Add a colored banner at the top of image with text (PIL image)."""
    banner_h = 36
    banner = Image.new("RGB", (img_pil.width, banner_h), color_rgb)
    draw = ImageDraw.Draw(banner)
    font = ImageFont.load_default(size=16)
    draw.text((10, 8), text, fill=(255, 255, 255), font=font)
    # Stack banner above image
    new_img = Image.new("RGB", (img_pil.width, img_pil.height + banner_h))
    new_img.paste(banner, (0, 0))
    new_img.paste(img_pil, (0, banner_h))
    return new_img


def get_banner_color(reaction=None):
    """Return RGB tuple for banner color based on reaction mode."""
    if reaction == "qdq":
        return (0, 120, 255)  # blue for QDQ
    elif reaction == "tvm":
        return (255, 100, 0)  # orange for TVM
    else:
        return (100, 100, 100)  # gray for ONNX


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


# ---- post-processing -----------------------------------------------------------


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


def postprocess(outputs, scale, pad_x, pad_y, conf_thr, nms_thr):
    """Postprocess fully-decoded YOLOv8 output.

    Model output format: [1, 7, 8400]
      - channels 0-3: box (cx, cy, w, h) in 640x640 pixel space
      - channels 4-6: class scores (for 3 classes: paper, rock, scissor)

    Returns list of (box_xyxy_orig, score, class_id).
    """
    if len(outputs) != 1:
        raise ValueError(f"Expected 1 output tensor, got {len(outputs)}")

    predictions = outputs[0][0].T  # [8400, 7]
    if predictions.shape[1] != 7:
        raise ValueError(f"Expected 7 channels (4 box + 3 classes), got {predictions.shape[1]}")

    boxes = predictions[:, :4]      # [8400, 4] -> (cx, cy, w, h)
    scores = predictions[:, 4:]     # [8400, 3] -> per-class scores

    # Get class_id and confidence for each anchor
    class_ids = np.argmax(scores, axis=1)  # [8400]
    confidences = scores[np.arange(len(scores)), class_ids]  # [8400]

    # Apply confidence threshold
    mask = confidences > conf_thr
    boxes = boxes[mask]
    confidences = confidences[mask]
    class_ids = class_ids[mask]

    if len(boxes) == 0:
        return []

    # Convert xywh -> xyxy in 640x640 letterbox space
    x1 = boxes[:, 0] - boxes[:, 2] / 2
    y1 = boxes[:, 1] - boxes[:, 3] / 2
    x2 = boxes[:, 0] + boxes[:, 2] / 2
    y2 = boxes[:, 1] + boxes[:, 3] / 2

    # Undo letterbox transformation
    x1 = (x1 - pad_x) / scale
    y1 = (y1 - pad_y) / scale
    x2 = (x2 - pad_x) / scale
    y2 = (y2 - pad_y) / scale

    # Stack back to [N, 4]
    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

    # Apply class-aware NMS
    dets = []
    for cid in range(NUM_CLASSES):
        cls_mask = class_ids == cid
        if not np.any(cls_mask):
            continue
        cls_boxes = boxes_xyxy[cls_mask]
        cls_scores = confidences[cls_mask]

        keep = nms(cls_boxes, cls_scores, nms_thr)
        for k in keep:
            j = int(k)
            dets.append((cls_boxes[j], float(cls_scores[j]), cid))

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


# ---- inference engine -------------------------------------------------------
