#!/usr/bin/env python3
"""Board agreement over TVM RPC, feeding the int8 input ourselves.

Use this INSTEAD of REACTION's `action: eval`, which reports 0.00 for any build with
`remove_input_quantize: true`, see docs/KNOWN_ISSUES.md section 2.

The reference is the host INT8 QDQ ONNX under onnxruntime. The question this answers is whether
the tensors survive compilation, per output, because the package has no labelled set.

    python3 scripts/eval_board.py --host <board-ip> -ss 30
"""
import argparse
import os
import sys

import numpy as np
import onnx
import tvm
from onnx import numpy_helper
from tvm import rpc
from tvm.contrib import graph_executor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (CFG, INPUT_NAME, PKG_DIR, dequantize_outputs,  # noqa: E402
                    print_agreement_table, quantize_input, resolve_dir, tensor_agreement)
from eval_host import list_images, run_host  # noqa: E402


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
    p.add_argument("-ss", "--subset", type=int, default=30)
    a = p.parse_args()

    scale, zp = read_input_quant(a.quant_onnx, a.input_name)
    print(f"input quant: scale={scale!r} zero_point={zp}")

    data_dir = a.input or resolve_dir("VALID_DIR", "validation")
    images = list_images(data_dir, a.subset)
    print(f"{len(images)} images from {data_dir}")

    names, blobs, host_outs = run_host(a.quant_onnx, images)

    remote = rpc.connect(a.host, a.port)
    remote.upload(a.artifact)
    dev = remote.cpu(0)
    gm = graph_executor.GraphModule(
        remote.load_module(os.path.basename(a.artifact))["default"](dev))
    print(f"module loaded on {a.host}:{a.port}, feeding input {a.input_name!r}")

    out_cfg = CFG.get("outputs") or []
    board_outs = []
    for blob in blobs:
        gm.set_input(a.input_name, tvm.nd.array(quantize_input(blob, scale, zp), dev))
        gm.run()
        board_outs.append(dequantize_outputs(
            [gm.get_output(i).numpy() for i in range(gm.get_num_outputs())], out_cfg))

    rows = []
    for i, n in enumerate(names):
        ref = np.concatenate([np.asarray(o[i]).ravel() for o in host_outs])
        got = np.concatenate([np.asarray(o[i]).ravel() for o in board_outs])
        rows.append((n, tensor_agreement(ref, got)))
    print_agreement_table(f"BOARD {a.host} vs HOST INT8 ONNX  ({len(images)} images)", rows)
    print("\nFor latency use REACTION `action: latency`; time_evaluator over RPC is unreliable\n"
          "(host and board TVM disagree on runtime.RPCTimeEvaluator's arity).")


if __name__ == "__main__":
    main()
