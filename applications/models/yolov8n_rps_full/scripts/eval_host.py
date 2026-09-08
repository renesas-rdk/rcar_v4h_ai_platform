#!/usr/bin/env python3
"""Host mAP for yolov8n_rps_full (-ra onnx | qdq).

    python3 scripts/eval_host.py -ra onnx --onnx_path end2end_patched_quant.onnx --no-save-vis

`-ra tvm` was removed: REACTION's BackendTVM feeds float32 into this build's int8 graph input and
returns mAP 0.00 (docs/KNOWN_ISSUES.md section 2). Use scripts/eval_board.py for board accuracy.
"""
import argparse
import glob
import os
import shutil
import sys
import time

import numpy as np
import onnxruntime
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: F401,F403,E402
from common import (CFG, CLASS_NAMES, CLASS_COLORS, DEFAULT_ONNX, IMG_EXTS,  # noqa: E402
                    INPUT_H, INPUT_W, NUM_CLASSES, PKG_DIR, ROOT, _draw_boxes, _sigmoid,
                    add_banner, compute_map, get_banner_color, iou_matrix, letterbox,
                    load_image_label_pairs, nms, parse_yolo_label, postprocess, resolve_dir)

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

            # -- DEBUG: print raw output info on the first inference call --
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
    p.add_argument("-input", "--input_path", type=str,
                   default=DEFAULT_DATA_DIR or None,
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

    # -- Visualization flag (GT and predictions; default ON) --
    vis = p.add_mutually_exclusive_group()
    vis.add_argument("--save-vis", dest="save_vis", action="store_true",
                     help="Save GT and PREDICTION images (default: ON).")
    vis.add_argument("--no-save-vis", dest="save_vis", action="store_false",
                     help="Disable visualization-image saving.")
    p.set_defaults(save_vis=True)

    return p.parse_args()


# ---- pre-processing ------------------------------------------------------------

def main():
    args = _parse_arguments()

    print("=" * 60)
    print("  YOLOv8n-rps - Accuracy Evaluation (REACTION BYOM)")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Collect image / label pairs
    # ------------------------------------------------------------------
    data_dir = args.input_path or resolve_dir("VALID_DIR", "validation")
    pairs = load_image_label_pairs(data_dir, args.subset)
    if len(pairs) == 0:
        print(f"[yolov8n_rps_full] No image/label pairs found under {data_dir}")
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
            print(f"  Warning: Error on image {n}: {type(e).__name__}: {e}")
            if args.verbose:
                traceback.print_exc()

    # ------------------------------------------------------------------
    # 5. Compute mAP and report results
    # ------------------------------------------------------------------
    print(f"\n[5/5] Computing metrics...")
    print(f"      Processed  : {len(pairs) - errors}/{len(pairs)} images")
    print(f"      Detections : {sum(len(v) for v in all_preds.values())}")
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
