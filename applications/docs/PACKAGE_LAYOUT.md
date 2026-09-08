# Model package layout

This document is the normative reference for everything under `applications/models/`. A package
that does not follow it is a defect, not a variant.

Two constraints explain most of the design:

1. A package must be self-contained. REACTION bind-mounts `<reaction-root>/models` at
   `/workspace/models` inside the compile container. A symbolic link that points outside that
   mount does not resolve inside the container. A package is therefore copied into place as a
   real directory, and must not import a shared library that lives outside itself. Boilerplate
   is duplicated by template rather than shared.
2. REACTION fixes some file names, and this document fixes the rest. See Table 2 before you
   rename anything.

## Backend

Every package compiles with `task: tvm_cch`, which places the convolutions on the Convolutional
Neural Network Intellectual Property (CNNIP) block and runs the remainder on Arm A76 threads.
`tvm_cdh` is not part of the standard: the template does not emit it, `model.yaml` has no field
to select it, and a new package must not introduce it.

A package that predates this rule and still ships a `tvm_cdh` build records that fact in
`model.yaml` as `compile.task: tvm_cdh` and carries a migration note in its README. The recorded
results of such a package are as-built. Recompiling one to `tvm_cch` requires a fresh board
verification, not a configuration edit.

## Directory layout

```
applications/models/<model_name>/
|-- README.md                     from docs/templates/README.md.tmpl, fixed section order
|-- model.yaml                    single source of truth, see below
|
|-- reaction.yaml                 REACTION experiment: compile and app, in one file
|-- exec_config.json              app execution graph        [name fixed by REACTION]
|-- CMakeLists.txt                app build, only the model() line varies  [fixed by REACTION]
|-- prepostproc.cc                board-side C++ preprocessing and postprocessing
|-- preprocess.py                 host-side calibration reader (QuantDataReader)
|-- app_models_requirements.txt   application row for register/application/config/
|-- byom_requirements.txt         compile row for register/configs/byom/
|
|-- scripts/                      everything runnable, same names in every package
|   |-- common.py                 preprocessing, postprocessing, and metrics for this package
|   |-- eval_host.py              accuracy of an ONNX file on the host
|   |-- eval_board.py             accuracy of the compiled artifact over TVM RPC
|   |-- verify_graph.py           print the compiled graph's real input list
|   |-- install.sh                copy into the REACTION tree and register the CSV rows
|   |-- compile.sh                quantize, compile, and link the .so file
|   `-- demo.py                   optional, draw predictions on one image
|
|-- models/                       compiled artifacts. May be empty, because the app flow
|   `-- model_<model_key>.so      builds this from the .tar file. Ship it once it is verified.
|-- <model_name>.onnx             FP32 source, the compile input
|-- <something>_quant.onnx        INT8 QDQ. The name must end with `quant.onnx`, see below.
|-- test_data/                    sample inputs referenced by exec_config.json
`-- data/DATASETS.md              link to download the calibration and validation sets
```

## Naming rules

Two Comma-Separated Values (CSV) rows register a package: an application row
and a Bring Your Own Model (BYOM) row. Table 1 lists the naming rules for both, and for the
files in the package.

Table 1. Naming rules

| Path | Rule |
| --- | --- |
| `<model_name>` | Package directory name. Identical to the `model_name` field of the application row. |
| `<model_name>_cch` | The `model_name` field of the BYOM row. It must differ from the application name, because `model_registry()` scans both trees and identical names collide. |
| The compiled `.so` | Named after `model_key` in `model.yaml`, which must also equal the `model()` argument in `CMakeLists.txt` and the key under `models` in `exec_config.json`. Choose `model_key` so that the file name matches the name the ROS2 configuration under `cong_ws/ros2_ws/src` already uses for the same artifact, so that deploying is a copy and never a rename. Single-model applications there use `model_detect0.so`, or a descriptive name such as `model_chess.so`. Cascades use `model.so` inside a per-model directory. |
| `scripts/*` | Fixed, generic names. You may add model-specific extras such as `scripts/fen.py`, but you must not rename the standard scripts. |
| INT8 QDQ ONNX | The file name must end with `quant.onnx`. `reaction/manager.py:483` skips quantization only for a weights path that ends with that suffix, and copies the file straight into `work_dir/<name>/quant/`. Any other name makes REACTION quantize an already-quantized model, which fails in the per-channel weight check with `AssertionError: Failed to get weight initializer`. |
| Sample images | Always under `test_data/`, never at the package root. |

## Files that you must not rename

Table 2 lists the file names that REACTION requires.

Table 2. File names fixed by REACTION

| File | Reason |
| --- | --- |
| `exec_config.json` | Hard-coded in `reaction/app/app.py:402` and `reaction/app/utils.py:337`. |
| `CMakeLists.txt` | Asserted by `assert cmakelists.is_file()` in `reaction/app/app.py:235`. |
| The compiled `.so` | Downstream consumers reference it by path. Every package here already uses the name its ROS2 configuration expects, so renaming one means renaming it in `cong_ws/ros2_ws/src` too. |

REACTION receives `prepostproc.cc` and `preprocess.py` as paths, through the `preprocess` column
of the CSV row, so those two names could be changed. This document fixes them anyway, for
consistency across packages.

## Compile input: FP32 export or INT8 QDQ

A package compiles from one of two inputs, and the choice changes two files.

Compiling from an FP32 export runs the full pipeline: `quantize_onnx` calibrates with
`preprocess.py`, then `onnx2tvm` compiles the result. The BYOM CSV row must carry the
`preprocess` column, and the calibration set must be reachable through `CALIB_DIR`.

Compiling from the shipped INT8 QDQ file skips quantization: REACTION copies the file into
`work_dir/<name>/quant/` and runs `onnx2tvm` only. The BYOM row leaves the `preprocess` column
empty, and no calibration data is needed. This path requires the `quant.onnx` file-name suffix
described in Table 1.

Prefer the QDQ input when reproducing a deployed artifact, because it removes calibration from
the comparison. Use the FP32 input when changing quantization settings.

## model.yaml

`model.yaml` is the one place where a fact is written down. The README header, the two CSV rows,
and the quantization parameters in `exec_config.json` must all agree with it. Where they
disagree, treat `model.yaml` as correct and fix the other file.

See `docs/templates/model.yaml.tmpl` for the schema. The fields that matter most:

- `input.name` must equal the `"input_name"` field in `exec_config.json`. On a `tvm_cch` build
  the compiled graph has more inputs than you expect. See
  [KNOWN_ISSUES.md](KNOWN_ISSUES.md), section 1. Selecting the image input by index or by shape
  is a common cause of package failure.
- `input.quantize` must equal the `QuantizeLinear` parameters in `end2end_patched_quant.onnx`
  and the `inputs.in0.quantize` block of `exec_config.json`.
- `compile.remove_output_dequantize` must equal the `quant_options` field of both CSV rows.
- `verified` records one measured build. Write `null` for any value that you did not measure.
  Never write an estimate, and never copy a number from a sibling model.

## Binary artifacts

Git Large File Storage (LFS) tracks these patterns, as declared in `.gitattributes`: `*.onnx`,
`*.pt`, `*.so`, `*.png`, `*.jpg`, and `*.jpeg`.

Do not commit datasets, and do not record their location on disk. A location is specific to
one machine, so it is wrong for every other reader. Record in `data/DATASETS.md` only the link to
download each set from, and how many images the recorded run used. The scripts read the location
from `CALIB_DIR` and `VALID_DIR`, and `model.yaml` carries the link under `datasets.<set>.url`.
The board address comes from `BOARD_IP` for the same reason, and `model.yaml` records only the
board model, not its address.

The directory that `CALIB_DIR` points to resolves inside the compile container, so it must sit
under a bind-mounted root. The path `/opt/rcar-xos` is bind-mounted, and arbitrary host paths are
not.

## Adding a model

1. Generate the package:

   ```bash
   python3 applications/tools/new_model.py my_model --key model_my --type OD \
       --onnx /path/to/my_model.onnx --classes cat,dog
   ```

   The script copies `_template/`, substitutes the placeholders, reads the input and output
   names and shapes out of the ONNX file, and prints every file that still contains a
   placeholder, a `TODO` marker, or a `TBD` marker.

2. Complete the marked work: the decode function in `prepostproc.cc`, the `postprocess()`
   function in `scripts/common.py`, the "Recipe" section of the README, and each `null` in
   `model.yaml`.
3. Run `scripts/install.sh`.
4. Run `scripts/compile.sh`.
5. Measure the accuracy and the latency, then write the measured values into the `verified`
   block of `model.yaml` and into section 2 of the README.
