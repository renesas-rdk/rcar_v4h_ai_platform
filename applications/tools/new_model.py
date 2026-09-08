#!/usr/bin/env python3
"""Create a new model package from applications/_template/.

    python3 applications/tools/new_model.py my_model \
        --onnx /path/to/my_model.onnx --key model_my --type OD --classes cat,dog

Everything derivable from the ONNX (input name/shape, output name/shape, image size) is filled
in. Everything that must be *measured*, accuracy, latency, quantization scales, is left as
`null` or a `TODO`, on purpose: docs/PACKAGE_LAYOUT.md forbids writing a number you did not
measure.

The package is created but not registered and not compiled. Next steps are printed at the end.
"""
import argparse
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
APPS = os.path.dirname(HERE)
TEMPLATE = os.path.join(APPS, "_template")
MODELS = os.path.join(APPS, "models")

TEXT_EXTS = (".md", ".py", ".yaml", ".yml", ".json", ".txt", ".cc", ".sh", ".gitignore")


def probe_onnx(path):
    """-> (input_name, input_shape, output_name, output_shape). Empty dict if onnx is missing."""
    try:
        import onnx
    except ImportError:
        print("  (onnx not importable, skipping I/O probe, fill model.yaml by hand)")
        return {}
    g = onnx.load(path, load_external_data=False).graph

    def shape(v):
        return [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]

    return {
        "input_name": g.input[0].name,
        "input_shape": shape(g.input[0]),
        "output_name": g.output[0].name,
        "output_shape": shape(g.output[0]),
        "n_outputs": len(g.output),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", help="package / app model_name, for example yolov8s_cards_640")
    p.add_argument("--key", help="model_key: CMakeLists model(), exec_config key, and .so "
                                 "basename. Match the name the ROS2 configuration uses for "
                                 "this artifact, for example model_detect0 or model. "
                                 "(default: model_<first word of name>)")
    p.add_argument("--type", default="OD", help="CSV type column: OD, SS, CLS ... (default OD)")
    p.add_argument("--onnx", help="FP32 ONNX to probe and copy into the package")
    p.add_argument("--classes", default="", help="comma-separated class names in id order")
    p.add_argument("--test-image", default="sample.jpg",
                   help="filename you will put in test_data/ (default sample.jpg)")
    p.add_argument("--force", action="store_true", help="overwrite an existing package")
    a = p.parse_args()

    if not re.fullmatch(r"[a-z0-9_]+", a.name):
        sys.exit(f"name must be lowercase [a-z0-9_]: {a.name!r}")
    dest = os.path.join(MODELS, a.name)
    if os.path.exists(dest):
        if not a.force:
            sys.exit(f"{dest} already exists (use --force to overwrite)")
        shutil.rmtree(dest)

    key = a.key or "model_" + a.name.split("_")[0]
    classes = [c.strip() for c in a.classes.split(",") if c.strip()]
    fp32 = os.path.basename(a.onnx) if a.onnx else f"{a.name}.onnx"

    info = probe_onnx(a.onnx) if a.onnx else {}
    in_shape = info.get("input_shape", [1, 3, 640, 640])
    size = in_shape[2] if len(in_shape) == 4 else 640

    subs = {
        "MODEL_NAME": a.name,
        "MODEL_KEY": key,
        "TYPE": a.type,
        "FP32_ONNX": fp32,
        "INT8_ONNX": "end2end_patched_quant.onnx",
        "TEST_IMAGE": a.test_image,
        "INPUT_NAME": info.get("input_name", "images"),
        "INPUT_SHAPE": str(in_shape),
        "INPUT_SIZE": str(size),
        "INPUT_SIZE_WH": f"({size}, {size})",
        "OUTPUT_NAME": info.get("output_name", "output0"),
        "OUTPUT_SHAPE": str(info.get("output_shape", "TODO")),
        "NUM_CLASSES": str(len(classes)) if classes else "TODO_NUM_CLASSES",
        "CLASS_NAMES_CC": ", ".join(f'"{c}"' for c in classes) or "/* TODO */",
    }

    shutil.copytree(TEMPLATE, dest)
    n_sub = 0
    for root, _, files in os.walk(dest):
        for fn in files:
            fp = os.path.join(root, fn)
            if not fn.endswith(TEXT_EXTS):
                continue
            text = open(fp, encoding="utf8").read()
            new = text
            for k, v in subs.items():
                new = new.replace("{{%s}}" % k, v)
            if new != text:
                open(fp, "w", encoding="utf8").write(new)
                n_sub += 1

    # classes list into model.yaml
    if classes:
        my = os.path.join(dest, "model.yaml")
        t = open(my).read().replace(
            "classes: []", "classes: [" + ", ".join(classes) + "]")
        open(my, "w").write(t)

    if a.onnx:
        shutil.copy(a.onnx, os.path.join(dest, fp32))

    print(f"created {dest}  ({n_sub} files substituted)")
    if info:
        print(f"  probed {fp32}: input {info['input_name']} {in_shape} -> "
              f"{info['output_name']} {info['output_shape']} ({info['n_outputs']} output(s))")

    remaining = []
    for root, _, files in os.walk(dest):
        for fn in files:
            fp = os.path.join(root, fn)
            if fn.endswith(TEXT_EXTS) and re.search(r"\{\{|TODO|TBD", open(fp, encoding="utf8",
                                                                          errors="replace").read()):
                remaining.append(os.path.relpath(fp, dest))

    print("\nstill to do by hand:")
    for r in sorted(remaining):
        print(f"  {r}")
    print(f"""
then:
  1. put a sample image in test_data/{a.test_image}
  2. fill data/DATASETS.md and point $CALIB_DIR at the calibration images
  3. models/{a.name}/scripts/install.sh
  4. models/{a.name}/scripts/compile.sh
  5. measure, then write the measured numbers into model.yaml `verified:` and README section 2""")


if __name__ == "__main__":
    main()
