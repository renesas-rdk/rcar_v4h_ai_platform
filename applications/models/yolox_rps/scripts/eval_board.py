#!/usr/bin/env python3
"""Board accuracy over TVM RPC, feeding the int8 input ourselves.

Use this INSTEAD of REACTION's `action: eval`, which reports 0.00 for any build with
`remove_input_quantize: true`, see docs/KNOWN_ISSUES.md section 2.

It re-applies the stripped QuantizeLinear (scale/zero read out of the quantized ONNX, never
hardcoded), re-applies the stripped output DequantizeLinear from model.yaml, and reuses this
package's own letterbox/postprocess, so the result is directly comparable to eval_host.py.

With no labelled set on record, the metric is agreement with the host INT8 ONNX: did the boxes
survive compilation. Point --input at a YOLO images/+labels/ directory and mAP@0.5 is reported
for both host and board as well.

    python3 scripts/eval_board.py --artifact models/<key>.so \
        --quant-onnx end2end_patched_quant.onnx --host <board-ip>
"""
import argparse
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
import tvm
from onnx import numpy_helper
from PIL import Image
from tvm import rpc
from tvm.contrib import graph_executor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (CFG, CLASS_NAMES, INPUT_NAME, NUM_CLASSES, PKG_DIR,  # noqa: E402
                    agreement, compute_map, dequantize_outputs, letterbox,
                    load_image_label_pairs, parse_yolo_label, postprocess, print_metric_table,
                    quantize_input, resolve_dir)
from eval_host import list_images  # noqa: E402


def read_input_quant(quant_onnx, input_name):
    """The scale/zero the compile stripped out of the graph. Never hardcode these."""
    m = onnx.load(quant_onnx, load_external_data=False)
    init = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    for n in m.graph.node:
        if n.op_type == "QuantizeLinear" and n.input[0] == input_name:
            return float(init[n.input[1]]), int(init[n.input[2]])
    sys.exit(f"no QuantizeLinear on input {input_name!r} in {quant_onnx}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--artifact", default=os.path.join(PKG_DIR, CFG["artifacts"]["compiled_so"]))
    p.add_argument("--quant-onnx", default=os.path.join(PKG_DIR, CFG["artifacts"]["int8_onnx"]))
    p.add_argument("--host", required=True)
    p.add_argument("--port", type=int, default=9090)
    p.add_argument("--input-name", default=INPUT_NAME,
                   help="graph input to feed. Never select it by index, see KNOWN_ISSUES section 1")
    p.add_argument("--input", default=None)
    p.add_argument("-ss", "--subset", type=int, default=40)
    p.add_argument("-conf", type=float, default=0.25)
    p.add_argument("-nms", type=float, default=0.45)
    p.add_argument("-iou", type=float, default=0.5)
    a = p.parse_args()

    scale, zp = read_input_quant(a.quant_onnx, a.input_name)
    print(f"input quant: scale={scale!r} zero_point={zp}")

    data_dir = a.input or resolve_dir("VALID_DIR", "validation")
    items, labelled = list_images(data_dir, a.subset)
    print(f"{len(items)} images from {data_dir}  (labels: {'yes' if labelled else 'no'})")

    sess = ort.InferenceSession(a.quant_onnx, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    remote = rpc.connect(a.host, a.port)
    remote.upload(a.artifact)
    gm = graph_executor.GraphModule(
        remote.load_module(os.path.basename(a.artifact))["default"](remote.cpu(0)))
    print(f"module loaded on {a.host}:{a.port}, feeding input {a.input_name!r}")

    out_cfg = CFG.get("outputs") or []
    agg = dict(host=0, board=0, matched=0, ious=[], dscore=[])
    hp = {c: [] for c in range(NUM_CLASSES)}
    bp = {c: [] for c in range(NUM_CLASSES)}
    gts = {c: {} for c in range(NUM_CLASSES)}
    for idx, (img_path, lbl_path) in enumerate(items):
        img = Image.open(img_path).convert("RGB")
        blob, sc, px, py = letterbox(img)
        host_dets = postprocess(sess.run(None, {in_name: blob}), sc, px, py, a.conf, a.nms)
        gm.set_input(a.input_name, tvm.nd.array(quantize_input(blob, scale, zp), remote.cpu(0)))
        gm.run()
        outs = dequantize_outputs([gm.get_output(i).numpy() for i in range(gm.get_num_outputs())],
                                  out_cfg)
        board_dets = postprocess(outs, sc, px, py, a.conf, a.nms)
        r = agreement(host_dets, board_dets, a.iou)
        agg["host"] += r["host"]; agg["board"] += r["board"]; agg["matched"] += r["matched"]
        if r["mean_iou"] is not None:
            agg["ious"].append(r["mean_iou"]); agg["dscore"].append(r["mean_score_delta"])
        for box, s, c in host_dets:
            hp[c].append((s, idx, box))
        for box, s, c in board_dets:
            bp[c].append((s, idx, box))
        if lbl_path:
            gb, gc = parse_yolo_label(lbl_path, img.width, img.height)
            for box, cid in zip(gb, gc):
                if 0 <= cid < NUM_CLASSES:
                    gts[cid].setdefault(idx, []).append(box)

    print("\n" + "=" * 62)
    print(f"  BOARD {a.host} vs HOST INT8 ONNX  (conf={a.conf}, IoU={a.iou})")
    print("=" * 62)
    print(f"  host detections : {agg['host']}")
    print(f"  board detections: {agg['board']}")
    print(f"  matched         : {agg['matched']}")
    if agg["host"]:
        print(f"  recall          : {100.0 * agg['matched'] / agg['host']:.2f} %")
    if agg["board"]:
        print(f"  precision       : {100.0 * agg['matched'] / agg['board']:.2f} %")
    if agg["ious"]:
        print(f"  mean IoU        : {np.mean(agg['ious']):.4f}")
        print(f"  mean |dscore|   : {np.mean(agg['dscore']):.4f}")
    if labelled:
        for tag, preds in (("HOST INT8", hp), ("BOARD", bp)):
            mAP, pc = compute_map(preds, gts, a.iou)
            print_metric_table(tag, mAP, pc, f"mAP@{a.iou}")
    print("\nFor latency use REACTION `action: latency`; time_evaluator over RPC is unreliable\n"
          "(host and board TVM disagree on runtime.RPCTimeEvaluator's arity).")


if __name__ == "__main__":
    main()
