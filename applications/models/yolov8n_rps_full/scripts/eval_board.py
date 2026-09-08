"""Board mAP over TVM RPC, feeding the int8 input itself.

Use this INSTEAD of REACTION's `action: eval`, which reports mAP 0.00 for this build --
docs/KNOWN_ISSUES.md section 2. It re-applies the QuantizeLinear that remove_input_quantize
stripped and reuses this package's own letterbox / postprocess / compute_map, so the number is
directly comparable to scripts/eval_host.py -ra onnx.

    python3 scripts/eval_board.py --artifact models/model_detect0.so \
        --quant-onnx end2end_patched_quant.onnx --host <board-ip>
"""
import os, sys, argparse, numpy as np, onnx, tvm
from onnx import numpy_helper
from tvm import rpc
from tvm.contrib import graph_executor
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (CFG, INPUT_NAME, compute_map, letterbox, load_image_label_pairs,
                    NUM_CLASSES, parse_yolo_label, postprocess, print_metric_table,
                    quantize_input, resolve_dir)

ap = argparse.ArgumentParser()
ap.add_argument("--artifact", "--tar", dest="artifact", required=True,
                help="compiled .so or .tar to upload")
ap.add_argument("--quant-onnx", required=True)
ap.add_argument("--host", default=os.environ.get("BOARD_IP"), required=not os.environ.get("BOARD_IP"),
                   help="board address (default: $BOARD_IP)"); ap.add_argument("--port", type=int, default=9090)
ap.add_argument("--input", default=None,
                help="validation dir ($VALID_DIR, else model.yaml)")
ap.add_argument("-ss", "--subset", type=int, default=10000)
ap.add_argument("-conf", type=float, default=0.5); ap.add_argument("-nms", type=float, default=0.45)
ap.add_argument("-iou", type=float, default=0.8)
a = ap.parse_args()

# input quant params straight from the compiled quant ONNX
m = onnx.load(a.quant_onnx)
init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
scale = zp = None
for n in m.graph.node:
    if n.op_type == "QuantizeLinear" and n.input[0] == INPUT_NAME:
        scale, zp = float(init[n.input[1]]), int(init[n.input[2]]); break
assert scale is not None, "no images QuantizeLinear found"
print(f"input quant: scale={scale!r} zero_point={zp}")

data_dir = a.input or resolve_dir("VALID_DIR", "validation")
pairs = load_image_label_pairs(data_dir, a.subset)
print(f"loaded {len(pairs)} labeled images from {data_dir}")

rem = rpc.connect(a.host, a.port)
rem.upload(a.artifact); mod = rem.load_module(os.path.basename(a.artifact))
dev = rem.cpu(0)
gm = graph_executor.GraphModule(mod["default"](dev))
print(f"module loaded on {a.host}:{a.port}")

all_preds = {c: [] for c in range(NUM_CLASSES)}
all_gts   = {c: {} for c in range(NUM_CLASSES)}
ndet = 0
for idx, (img_path, lbl_path) in enumerate(tqdm(pairs, desc="board eval")):
    img = Image.open(img_path).convert("RGB")
    blob, sc, px, py = letterbox(img)
    x8 = quantize_input(blob, scale, zp)
    gm.set_input(INPUT_NAME, tvm.nd.array(x8, dev)); gm.run()
    out = gm.get_output(0).numpy()
    dets = postprocess([out], sc, px, py, a.conf, a.nms)
    ndet += len(dets)
    for box, score, cid in dets:
        all_preds[cid].append((score, idx, box))
    gt_boxes, gt_cids = parse_yolo_label(lbl_path, img.width, img.height)
    for box, cid in zip(gt_boxes, gt_cids):
        if 0 <= cid < NUM_CLASSES:
            all_gts[cid].setdefault(idx, []).append(box)

print(f"total detections: {ndet}")
mAP, per_class = compute_map(all_preds, all_gts, a.iou)
print("\n" + "=" * 55)
print(f"  BOARD mAP@{a.iou}  ({a.host}, conf={a.conf})")
print("=" * 55)
for name, apv in per_class.items():
    print(f"  {name:<14}: {'n/a' if apv is None else f'{apv*100:6.2f}'}")
print("-" * 55)
print(f"  mAP           : {mAP*100:6.2f}")
print("=" * 55)
