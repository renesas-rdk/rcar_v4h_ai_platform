#!/usr/bin/env python3
"""Print the compiled artifact's real input list, read straight out of the .so.

A `tvm_cch` build materializes the CPU tail's constants as graph-level params, and
`graph_executor` counts params as inputs, so the graph usually has more inputs than the model
does, in an unordered map. Run this before deploying, and put the image input's name into
`exec_config.json` as `"input_name"`. See docs/KNOWN_ISSUES.md section 1.

    python3 scripts/verify_graph.py --so models/<key>.so
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CFG, INPUT_NAME, PKG_DIR  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--so", default=os.path.join(PKG_DIR, CFG["artifacts"]["compiled_so"]))
    a = p.parse_args()

    data = open(a.so, "rb").read()
    i = data.find(b'"arg_nodes"')
    if i < 0:
        sys.exit(f"no embedded graph JSON found in {a.so}")
    s = data.rfind(b'{\n  "nodes"', 0, i)
    graph, _ = json.JSONDecoder().raw_decode(data[s:].decode("utf8", "replace"))
    names = [graph["nodes"][n]["name"] for n in graph["arg_nodes"]]

    print(f"{a.so}")
    print(f"  nodes : {len(graph['nodes'])}")
    print(f"  inputs: {names}")
    if INPUT_NAME not in names:
        sys.exit(f"\nFAIL: model.yaml input.name = {INPUT_NAME!r} is not a graph input.")
    extra = [n for n in names if n != INPUT_NAME]
    print(f"\n  image input : {INPUT_NAME!r}  (index {names.index(INPUT_NAME)})")
    if extra:
        print(f"  params-as-inputs: {extra}")
        print("  -> exec_config.json must carry \"input_name\". Selecting by index or by shape "
              "will break.")
    print("\nOK")


if __name__ == "__main__":
    main()
