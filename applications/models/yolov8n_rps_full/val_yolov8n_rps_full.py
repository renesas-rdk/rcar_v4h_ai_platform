"""Accuracy validation for the yolov8n_rps_full BYOM model (3 classes: paper, rock, scissor).

Dataset layout:
    <calibration_data>/
        images/   *.jpg / *.jpeg / *.png / *.bmp
        labels/   *.txt  (YOLO format: class cx cy w h  -- all values normalized [0, 1])

The model outputs fully-decoded predictions: [1, 7, 8400]
    - channels 0-3: box (cx, cy, w, h) in 640x640 pixel space
    - channels 4-6: per-class scores (3 classes: paper, rock, scissor)

Input preprocessing: letterbox to 640x640, black padding (0,0,0), normalize /255 → [0, 1].

This script is the BYOM accuracy hook used by REACTION's sensitive search.
The search calls it as

    python3 val_yolov8n_rps_full.py --subset N -onnx <candidate_model.onnx> -ra <onnx|qdq|tvm>

evaluates whatever model is given via -onnx, computes mAP@0.5 over the local
calibration dataset, and logs it through BYOMhelper().update_acc(...).

-ra modes:
  onnx : run -onnx model via onnxruntime (FP32 / candidate)
  qdq  : fetch int8 ONNX from FetchArtifacts(...).quant_onnx[0] and run via onnxruntime
  tvm  : run compiled model via REACTION's BackendTVM

Visualization:
  --save-vis      (default: True)  -> save both GT and PREDICTION images.
  --no-save-vis                    -> disable visualization writes.
"""

import argparse
import glob
import os
import shutil
import time

import numpy as np
import onnxruntime
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

# ---- dataset / model defaults --------------------------------------------------
ROOT = "models/yolov8n_rps_full"
DEFAULT_ONNX = f"{ROOT}/yolov8n_rps_full.onnx"
DEFAULT_DATA_DIR = "/opt/rcar-xos/v3.43.0/tools/hyco/reaction/models/yolov8n_rps_full/rps_calibration_data"
CLASS_NAMES = ["paper", "rock", "scissor"]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_COLORS = [(0, 200, 0), (0, 120, 255), (255, 50, 50)]  # green, blue, red
INPUT_W = INPUT_H = 640
PAD_COLOR = (0, 0, 0)          # preprocess.py uses black padding
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
REG_MAX = 16   # DFL bins: cv2 channels = 4 * REG_MAX = 64


# ---- argument parsing ----------------------------------------------------------
def _parse_arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLOv8-rps accuracy (mAP@0.5) for REACTION BYOM.")
    p.add_argument("-onnx", "--onnx_path", type=str, default=DEFAULT_ONNX,
                   help="Path to the ONNX model to evaluate (used when -ra is 'onnx' "
                        "or for sensitive search). Ignored in 'qdq' and 'tvm' modes.")
    p.add_argument("-ra", "--reaction", type=str, default="onnx",
                   choices=["onnx", "qdq", "tvm"],
                   help="REACTION backend: 'onnx' (ORT on -onnx), 'qdq' (ORT on "
                        "FetchArtifacts(...).quant_onnx[0]), or 'tvm'.")
    p.add_argument("-ss", "--subset", type=int, default=10000,
                   help="Number of validation images to evaluate.")
    p.add_argument("-input", "--input_path", type=str, default=DEFAULT_DATA_DIR,
                   help="Root folder containing images/ and labels/ subfolders.")
    p.add_argument("-conf", "--conf_thr", type=float, default=0.5,
                   help="Confidence threshold for candidate detections.")
    p.add_argument("-nms", "--nms_thr", type=float, default=0.45,
                   help="IoU threshold for per-class NMS.")
    p.add_argument("-iou", "--iou_thr", type=float, default=0.8,
                   help="IoU threshold for a true positive (mAP@iou_thr).")
    p.add_argument("-sigmoid", "--sigmoid", action="store_true", default=True,
                   help="Apply sigmoid to cls channels.")
    p.add_argument("--use-gpu", action="store_true", default=False,
                   help="Use GPU for inference if available.")
    p.add_argument("--verbose", action="store_true", default=False,
                   help="Print verbose output.")
    p.add_argument("--debug-tvm", dest="debug_tvm", action="store_true", default=False,
                   help="Print raw TVM output shape/dtype/score stats on first call.")

    # ── Visualization flag (GT and predictions; default ON) ──
    vis = p.add_mutually_exclusive_group()
    vis.add_argument("--save-vis", dest="save_vis", action="store_true",
                     help="Save GT and PREDICTION images (default: ON).")
    vis.add_argument("--no-save-vis", dest="save_vis", action="store_false",
                     help="Disable visualization-image saving.")
    p.set_defaults(save_vis=True)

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
# def postprocess(outputs, scale, pad_x, pad_y, conf_thr, nms_thr, apply_sigmoid,
#                 label_align="left", font_size=18):
#     """Return an annotated copy of *img_pil* with bounding boxes drawn.

#     If *scores* is provided, each label is shown as "<label> <score:.2f>".
#     *label_align* controls the horizontal anchor of the label text:
#       "left"  -> text starts at the top-left corner of the box  (x1, y1-12)
#       "right" -> text ends   at the top-right corner of the box (x2, y1-12)
#     """
#     out = img_pil.copy().convert("RGB")
#     draw = ImageDraw.Draw(out)
#     font = ImageFont.load_default(size=font_size)
#     for i, (box, label, color) in enumerate(zip(boxes, labels, colors)):
#         x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
#         draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)
#         text = label if scores is None else f"{label} {scores[i]:.2f}"
#         if label_align == "right":
#             draw.text((x2, max(0.0, y1 - 20)), text, fill=color, anchor="rt", font=font)
#         else:
#             draw.text((x1, max(0.0, y1 - 20)), text, fill=color, font=font)
#     return out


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
class InferenceEngine:
    """
    -ra onnx : run the user-supplied ONNX (-onnx) via onnxruntime
    -ra qdq  : fetch int8 ONNX from FetchArtifacts(...).quant_onnx[0],
               run via onnxruntime
    -ra tvm  : run the compiled model via REACTION's BackendTVM
    """

    def __init__(self, reaction, onnx_path, use_gpu=False, debug_tvm=False):
        self.reaction = reaction
        self.debug_tvm = debug_tvm
        self._debug_done = False

        if reaction == "tvm":
            from reaction.get import initialize_reaction
            from reaction.convert.tvm.evaluate_tvm import BackendTVM
            deploy_cfg, _ = initialize_reaction()
            backend = BackendTVM()
            self.model = backend.load(deploy_cfg)
            self.kind = "tvm"
            self.input_name = (self.model.inputs[0]
                               if hasattr(self.model, "inputs") and self.model.inputs
                               else "input")
            print(f"[yolov8n_rps_full] start inference using TVM backend")
            print(f"          TVM input name : {self.input_name}")
            return

        # ---- ORT-backed branches (onnx, qdq) -------------------------
        if reaction == "qdq":
            from reaction.get import initialize_reaction
            from reaction.manager import FetchArtifacts
            deploy_cfg, model_cfg = initialize_reaction()
            artifacts = FetchArtifacts(deploy_cfg, model_cfg)
            int8_onnx = artifacts.quant_onnx[0]
            print(f"[yolov8n_rps_full] qdq mode, int8_onnx = {int8_onnx}")
            session_path = int8_onnx
            tag = "quant int8 onnx (qdq)"

        elif reaction in ("onnx", None):
            session_path = onnx_path
            tag = "fp32 onnx"

        else:
            raise ValueError(f"Unsupported -ra value: {reaction}")

        providers = (['CUDAExecutionProvider', 'CPUExecutionProvider']
                     if use_gpu else ['CPUExecutionProvider'])
        self.session = onnxruntime.InferenceSession(session_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.kind = "onnx"
        print(f"[yolov8n_rps_full] start inference using onnxruntime ({tag})")
        print(f"          Model    : {session_path}")
        print(f"          Input    : {self.input_name}")
        print(f"          Provider : {self.session.get_providers()[0]}")

    def run(self, blob):
        if self.kind == "tvm":
            raw = self.model.predict({self.input_name: blob})

            def _to_numpy(x):
                if hasattr(x, "asnumpy"):    # TVM NDArray
                    return x.asnumpy()
                if hasattr(x, "numpy"):      # torch / other tensor
                    return x.numpy()
                return np.asarray(x)

            if isinstance(raw, (list, tuple)):
                outputs = [_to_numpy(o) for o in raw]
            else:
                outputs = [_to_numpy(raw)]

            # ── DEBUG: print raw output info on the first inference call ──
            if self.debug_tvm and not self._debug_done:
                self._debug_done = True
                print("\n[DEBUG-TVM] raw predict() type :", type(raw))
                print(f"[DEBUG-TVM] number of outputs  : {len(outputs)}")
                for i, o in enumerate(outputs):
                    print(f"[DEBUG-TVM]   outputs[{i}]  shape={o.shape}  dtype={o.dtype}")
                print()

            return outputs
        else:
            outputs = self.session.run(None, {self.input_name: blob})
            # Debug: print output info on first call
            if not self._debug_done:
                self._debug_done = True
                print(f"\n[DEBUG] Model outputs (first call):")
                print(f"        Number of outputs: {len(outputs)}")
                for i, o in enumerate(outputs):
                    shape_str = str(o.shape) if hasattr(o, 'shape') else 'unknown'
                    print(f"        outputs[{i}] shape={shape_str}")
                print()
            return outputs


# ---- main ----------------------------------------------------------------------
def main():
    args = _parse_arguments()

    print("=" * 60)
    print("  YOLOv8n-rps - Accuracy Evaluation (REACTION BYOM)")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Collect image / label pairs
    # ------------------------------------------------------------------
    pairs = load_image_label_pairs(args.input_path, args.subset)
    if len(pairs) == 0:
        print(f"[yolov8n_rps_full] No image/label pairs found under {args.input_path}")
        return 0.0
    print(f"\n[1/5] Loaded {len(pairs)} images (subset cap={args.subset})")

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
    if args.save_vis:
        if os.path.exists(gt_out_dir):
            print(f"[2/5] GT visualization already exists, skipping.")
        else:
            os.makedirs(gt_out_dir)
            print(f"[2/5] Generating GT visualizations -> {gt_out_dir}")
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
                annotated = add_banner(annotated, "GT", get_banner_color())
                stem = os.path.splitext(os.path.basename(img_path))[0]
                annotated.save(os.path.join(gt_out_dir, stem + ".jpg"))
            print(f"      Saved {len(pairs)} GT images")
    else:
        print(f"[2/5] Visualization disabled (--no-save-vis).")

    # ------------------------------------------------------------------
    # 3. Load inference engine
    # ------------------------------------------------------------------
    print(f"\n[3/5] Loading model (-ra {args.reaction}); -onnx={args.onnx_path}")
    engine = InferenceEngine(args.reaction, args.onnx_path, args.use_gpu, args.debug_tvm)

    # ------------------------------------------------------------------
    # 4. Run inference
    # ------------------------------------------------------------------
    if args.reaction == "qdq":
        pred_out_dir = os.path.join(ROOT, "output_qdq")
    elif args.reaction == "tvm":
        pred_out_dir = os.path.join(ROOT, "output_tvm")
    else:
        pred_out_dir = os.path.join(ROOT, "output_onnx")
    
    if args.save_vis:
        if os.path.exists(pred_out_dir):
            shutil.rmtree(pred_out_dir)
        os.makedirs(pred_out_dir)
        print(f"\n[4/5] Running inference with visualization -> {pred_out_dir}")
    else:
        print(f"\n[4/5] Running inference (no visualization)")

    all_preds = {c: [] for c in range(NUM_CLASSES)}
    inference_times = []
    errors = 0

    banner_color = get_banner_color(args.reaction)

    for n, (img_path, lbl_path) in enumerate(tqdm(pairs, desc="Processing")):
        try:
            img = Image.open(img_path).convert("RGB")
            blob, scale, pad_x, pad_y = letterbox(img)
            
            t0 = time.perf_counter()
            outputs = engine.run(blob)
            t1 = time.perf_counter()
            inference_times.append((t1 - t0) * 1000)
            
            dets = postprocess(outputs, scale, pad_x, pad_y,
                               args.conf_thr, args.nms_thr)
            for box, score, cid in dets:
                all_preds[cid].append((score, n, box))
            
            # Save prediction visualization (GT boxes first, then predictions on top)
            if args.save_vis:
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
                annotated = add_banner(annotated, f"PREDICTION | {len(dets)} detections", banner_color)
                stem = os.path.splitext(os.path.basename(img_path))[0]
                annotated.save(os.path.join(pred_out_dir, stem + ".jpg"))
        
        except Exception as e:
            errors += 1
            import traceback
            print(f"  ⚠ Error on image {n}: {type(e).__name__}: {e}")
            if args.verbose:
                traceback.print_exc()

    # ------------------------------------------------------------------
    # 5. Compute mAP and report results
    # ------------------------------------------------------------------
    print(f"\n[5/5] Computing metrics...")
    print(f"      Processed  : {len(pairs) - errors}/{len(pairs)} images")
    print(f"      Detections : {sum(len(v) for v in all_preds.values())}")
    # if inference_times:
    #     print(f"      Avg latency: {np.mean(inference_times):.1f} ms/image")
    #     print(f"      Throughput : {1000 / np.mean(inference_times):.1f} FPS")
    if args.save_vis:
        print(f"      Saved prediction images -> {pred_out_dir}")

    mAP, per_class = compute_map(all_preds, all_gts, args.iou_thr)
    mAP_pct = mAP * 100.0

    print("\n" + "=" * 55)
    print("  mAP Evaluation Results")
    print("=" * 55)
    for name, ap in per_class.items():
        ap_str = "n/a" if ap is None else f"{ap * 100:6.2f}"
        print(f"  {name:8s}: {ap_str}")
    print(f"  {'mAP@' + str(args.iou_thr):8s}: {mAP_pct:6.2f}   <-- reported to REACTION")
    print("=" * 55)

    # ------------------------------------------------------------------
    # 6. Log accuracy back to REACTION
    # ------------------------------------------------------------------
    try:
        from reaction.tools.utility.byom import BYOMhelper
        # For sensitive search, normalize "onnx" -> None so baseline_accuracy is used
        byom_reaction = None if args.reaction == "onnx" else args.reaction
        BYOMhelper().update_acc(mAP_pct, byom_reaction)
        print(f"\n[yolov8n_rps_full] logged mAP@{args.iou_thr} = {mAP_pct:.2f}%  (reaction={args.reaction})")
    except Exception as e:
        print(f"\n[yolov8n_rps_full] skipped update_acc ({type(e).__name__}: {e})")

    return mAP_pct


if __name__ == "__main__":
    main()
