"""Accuracy validation for the yolov8_chess BYOM model (12 chess-piece classes).

R-Car counterpart of val_yolov8n_rps_full.py, adapted for the 1024x1024 / 12-class chess model.

Dataset layout (default: models/yolov8m_chess_640/valid):
    <input>/
        images/   *.jpg / *.jpeg / *.png / *.bmp
        labels/   *.txt  (YOLO: class cx cy w h -- normalized [0,1])

Model output is fully-decoded: [1, 16, 21504]
    - channels 0-3 : box (cx, cy, w, h) in 1024x1024 pixel space
    - channels 4-15: per-class scores (12 chess classes, already sigmoid-activated)

Preprocessing: letterbox to 1024x1024, gray padding (114,114,114), normalize /255 -> [0,1].

-ra modes:
  onnx : run -onnx model via onnxruntime (FP32 / candidate / quant)
  qdq  : fetch int8 ONNX from FetchArtifacts(...).quant_onnx[0] and run via onnxruntime
  tvm  : run the compiled model on the board via REACTION's BackendTVM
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
ROOT = "models/yolov8m_chess_640"
DEFAULT_ONNX = f"{ROOT}/end2end_patched_quant.onnx"
DEFAULT_DATA_DIR = f"{ROOT}/valid"
CLASS_NAMES = ["black-bishop", "black-king", "black-knight", "black-pawn", "black-queen",
               "black-rook", "white-bishop", "white-king", "white-knight", "white-pawn",
               "white-queen", "white-rook"]
NUM_CLASSES = len(CLASS_NAMES)
# 12 distinct-ish RGB colors for visualization
CLASS_COLORS = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48),
                (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60),
                (250, 190, 190), (0, 128, 128), (170, 110, 40), (128, 0, 0)]
INPUT_W = INPUT_H = 640
PAD_COLOR = (114, 114, 114)     # standard YOLOv8 gray padding (matches prepostproc.cc)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


# ---- argument parsing ----------------------------------------------------------
def _parse_arguments() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLOv8-chess accuracy (mAP@0.5) for REACTION BYOM.")
    p.add_argument("-onnx", "--onnx_path", type=str, default=DEFAULT_ONNX,
                   help="ONNX model to evaluate (used when -ra is 'onnx').")
    p.add_argument("-ra", "--reaction", type=str, default="onnx",
                   choices=["onnx", "qdq", "tvm"],
                   help="Backend: 'onnx' (ORT on -onnx), 'qdq' (ORT on quant onnx), 'tvm' (board).")
    p.add_argument("-ss", "--subset", type=int, default=10000,
                   help="Number of validation images to evaluate.")
    p.add_argument("-input", "--input_path", type=str, default=DEFAULT_DATA_DIR,
                   help="Root folder containing images/ and labels/ subfolders.")
    p.add_argument("-conf", "--conf_thr", type=float, default=0.25,
                   help="Confidence threshold for candidate detections.")
    p.add_argument("-nms", "--nms_thr", type=float, default=0.45,
                   help="IoU threshold for per-class NMS.")
    p.add_argument("-iou", "--iou_thr", type=float, default=0.5,
                   help="IoU threshold for a true positive (mAP@iou_thr).")
    p.add_argument("--use-gpu", action="store_true", default=False)
    p.add_argument("--verbose", action="store_true", default=False)
    p.add_argument("--debug-tvm", dest="debug_tvm", action="store_true", default=False)

    vis = p.add_mutually_exclusive_group()
    vis.add_argument("--save-vis", dest="save_vis", action="store_true",
                     help="Save GT and PREDICTION images.")
    vis.add_argument("--no-save-vis", dest="save_vis", action="store_false",
                     help="Disable visualization-image saving.")
    p.set_defaults(save_vis=False)
    return p.parse_args()


# ---- pre-processing ------------------------------------------------------------
def letterbox(img_pil):
    ow, oh = img_pil.size
    scale = min(INPUT_W / ow, INPUT_H / oh)
    nw, nh = int(ow * scale), int(oh * scale)
    resized = img_pil.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (INPUT_W, INPUT_H), PAD_COLOR)
    pad_x, pad_y = (INPUT_W - nw) // 2, (INPUT_H - nh) // 2
    canvas.paste(resized, (pad_x, pad_y))
    arr = np.asarray(canvas).astype(np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)[None, ...]
    return np.ascontiguousarray(arr), scale, pad_x, pad_y


# ---- visualization -------------------------------------------------------------
def _draw_boxes(img_pil, boxes, labels, colors, scores=None, line_width=2, font_size=16):
    out = img_pil.copy().convert("RGB")
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default(size=font_size)
    for i, (box, label, color) in enumerate(zip(boxes, labels, colors)):
        x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_width)
        text = label if scores is None else f"{label} {scores[i]:.2f}"
        draw.text((x1, max(0.0, y1 - 18)), text, fill=color, font=font)
    return out


# ---- post-processing -----------------------------------------------------------
def nms(boxes, scores, iou_thr):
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
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


def postprocess(outputs, scale, pad_x, pad_y, conf_thr, nms_thr):
    """Decode YOLOv8 output [1, 4+NUM_CLASSES, G]. Returns list of (box_xyxy_orig, score, cid)."""
    if len(outputs) != 1:
        raise ValueError(f"Expected 1 output tensor, got {len(outputs)}")
    predictions = outputs[0][0].T  # [G, 4+NUM_CLASSES]
    if predictions.shape[1] != 4 + NUM_CLASSES:
        raise ValueError(f"Expected {4 + NUM_CLASSES} channels, got {predictions.shape[1]}")

    boxes = predictions[:, :4]
    scores = predictions[:, 4:]
    class_ids = np.argmax(scores, axis=1)
    confidences = scores[np.arange(len(scores)), class_ids]

    mask = confidences > conf_thr
    boxes = boxes[mask]
    confidences = confidences[mask]
    class_ids = class_ids[mask]
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0] - boxes[:, 2] / 2
    y1 = boxes[:, 1] - boxes[:, 3] / 2
    x2 = boxes[:, 0] + boxes[:, 2] / 2
    y2 = boxes[:, 1] + boxes[:, 3] / 2
    x1 = (x1 - pad_x) / scale
    y1 = (y1 - pad_y) / scale
    x2 = (x2 - pad_x) / scale
    y2 = (y2 - pad_y) / scale
    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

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


# ---- dataset -------------------------------------------------------------------
def load_image_label_pairs(data_dir, subset):
    img_dir = os.path.join(data_dir, "images")
    lbl_dir = os.path.join(data_dir, "labels")
    pairs = []
    for img_path in sorted(glob.glob(os.path.join(img_dir, "*"))):
        if os.path.splitext(img_path)[1].lower() not in IMG_EXTS:
            continue
        stem = os.path.splitext(os.path.basename(img_path))[0]
        lbl_path = os.path.join(lbl_dir, stem + ".txt")
        if not os.path.exists(lbl_path):
            continue
        pairs.append((img_path, lbl_path))
    return pairs[:subset]


def parse_yolo_label(label_path, img_w, img_h):
    boxes, class_ids = [], []
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cid = int(parts[0])
            cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            boxes.append([(cx - bw / 2) * img_w, (cy - bh / 2) * img_h,
                          (cx + bw / 2) * img_w, (cy + bh / 2) * img_h])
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
    rec_thr = np.linspace(0, 1, 101)
    precision = np.asarray(precision, dtype=np.float64)
    recall = np.asarray(recall, dtype=np.float64)
    for i in range(len(precision) - 1, 0, -1):
        precision[i - 1] = max(precision[i - 1], precision[i])
    ap = 0.0
    for t in rec_thr:
        p = precision[recall >= t].max() if np.any(recall >= t) else 0.0
        ap += p / 101.0
    return ap


def compute_map(all_preds, all_gts, iou_thr):
    aps, per_class = [], {}
    for cid in range(NUM_CLASSES):
        preds = sorted(all_preds[cid], key=lambda x: -x[0])
        n_gt = sum(len(v) for v in all_gts[cid].values())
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
            j = int(np.argmax(ious))
            if ious[j] >= iou_thr and not matched[img][j]:
                tp[i] = 1
                matched[img][j] = True
            else:
                fp[i] = 1
        tp_c, fp_c = np.cumsum(tp), np.cumsum(fp)
        recall = tp_c / (n_gt + 1e-9)
        precision = tp_c / (tp_c + fp_c + 1e-9)
        ap = average_precision(recall, precision)
        per_class[CLASS_NAMES[cid]] = ap
        aps.append(ap)
    return (float(np.mean(aps)) if aps else 0.0), per_class


# ---- inference engine ----------------------------------------------------------
class InferenceEngine:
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
                               if hasattr(self.model, "inputs") and self.model.inputs else "input")
            print("[yolov8_chess] inference via TVM backend (board)")
            print(f"          TVM input name : {self.input_name}")
            return

        if reaction == "qdq":
            from reaction.get import initialize_reaction
            from reaction.manager import FetchArtifacts
            deploy_cfg, model_cfg = initialize_reaction()
            artifacts = FetchArtifacts(deploy_cfg, model_cfg)
            session_path = artifacts.quant_onnx[0]
            tag = "quant int8 onnx (qdq)"
        else:
            session_path = onnx_path
            tag = "onnx"

        providers = (['CUDAExecutionProvider', 'CPUExecutionProvider']
                     if use_gpu else ['CPUExecutionProvider'])
        self.session = onnxruntime.InferenceSession(session_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.kind = "onnx"
        print(f"[yolov8_chess] inference via onnxruntime ({tag}): {session_path}")

    def run(self, blob):
        if self.kind == "tvm":
            raw = self.model.predict({self.input_name: blob})

            def _np(x):
                if hasattr(x, "asnumpy"):
                    return x.asnumpy()
                if hasattr(x, "numpy"):
                    return x.numpy()
                return np.asarray(x)
            outputs = [_np(o) for o in raw] if isinstance(raw, (list, tuple)) else [_np(raw)]
            if self.debug_tvm and not self._debug_done:
                self._debug_done = True
                for i, o in enumerate(outputs):
                    print(f"[DEBUG-TVM] outputs[{i}] shape={o.shape} dtype={o.dtype} "
                          f"score[min,max]=[{np.nanmin(o):.4g},{np.nanmax(o):.4g}]")
            return outputs
        return self.session.run(None, {self.input_name: blob})


# ---- main ----------------------------------------------------------------------
def main():
    args = _parse_arguments()
    print("=" * 60)
    print("  YOLOv8-chess - Accuracy Evaluation (REACTION BYOM)")
    print("=" * 60)

    pairs = load_image_label_pairs(args.input_path, args.subset)
    if len(pairs) == 0:
        print(f"[yolov8_chess] No image/label pairs under {args.input_path}")
        return 0.0
    print(f"[1/3] Loaded {len(pairs)} labeled images from {args.input_path}")

    all_gts = {c: {} for c in range(NUM_CLASSES)}
    for img_idx, (img_path, lbl_path) in enumerate(pairs):
        img_w, img_h = Image.open(img_path).size
        boxes, class_ids = parse_yolo_label(lbl_path, img_w, img_h)
        for box, cid in zip(boxes, class_ids):
            if 0 <= cid < NUM_CLASSES:
                all_gts[cid].setdefault(img_idx, []).append(box)

    print(f"[2/3] Loading model (-ra {args.reaction})")
    engine = InferenceEngine(args.reaction, args.onnx_path, args.use_gpu, args.debug_tvm)

    pred_out_dir = os.path.join(ROOT, f"output_{args.reaction}")
    if args.save_vis:
        shutil.rmtree(pred_out_dir, ignore_errors=True)
        os.makedirs(pred_out_dir)

    all_preds = {c: [] for c in range(NUM_CLASSES)}
    times, errors = [], 0
    for n, (img_path, lbl_path) in enumerate(tqdm(pairs, desc="eval")):
        try:
            img = Image.open(img_path).convert("RGB")
            blob, scale, pad_x, pad_y = letterbox(img)
            t0 = time.perf_counter()
            outputs = engine.run(blob)
            times.append((time.perf_counter() - t0) * 1000)
            dets = postprocess(outputs, scale, pad_x, pad_y, args.conf_thr, args.nms_thr)
            for box, score, cid in dets:
                all_preds[cid].append((score, n, box))
            if args.save_vis:
                gt_boxes, gt_cids = parse_yolo_label(lbl_path, img.width, img.height)
                gtv = [(b, c) for b, c in zip(gt_boxes, gt_cids) if 0 <= c < NUM_CLASSES]
                ann = _draw_boxes(img, [b for b, _ in gtv], [f"GT:{CLASS_NAMES[c]}" for _, c in gtv],
                                  [(255, 255, 255)] * len(gtv))
                ann = _draw_boxes(ann, [b for b, _, _ in dets], [CLASS_NAMES[c] for _, _, c in dets],
                                  [CLASS_COLORS[c] for _, _, c in dets],
                                  scores=[s for _, s, _ in dets])
                ann.save(os.path.join(pred_out_dir, os.path.splitext(os.path.basename(img_path))[0] + ".jpg"))
        except Exception as e:
            errors += 1
            print(f"  error on image {n}: {type(e).__name__}: {e}")
            if args.verbose:
                import traceback
                traceback.print_exc()

    print(f"[3/3] Processed {len(pairs) - errors}/{len(pairs)}  "
          f"detections={sum(len(v) for v in all_preds.values())}  "
          f"avg_latency={np.mean(times):.1f}ms" if times else "[3/3] no timings")

    mAP, per_class = compute_map(all_preds, all_gts, args.iou_thr)
    print("\n" + "=" * 55)
    print(f"  mAP@{args.iou_thr} results  (-ra {args.reaction}, conf={args.conf_thr})")
    print("=" * 55)
    for name, ap in per_class.items():
        print(f"  {name:14s}: {'n/a' if ap is None else f'{ap * 100:6.2f}'}")
    print("-" * 55)
    print(f"  {'mAP@' + str(args.iou_thr):14s}: {mAP * 100:6.2f}")
    print("=" * 55)
    return mAP * 100.0


if __name__ == "__main__":
    main()
