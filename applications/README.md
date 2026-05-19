# `applications/` — Model Application Packages

## Overview

This folder holds **per-model application packages** consumed by REACTION's
`action: app` flow for R-Car V4H. Each subfolder under `models/` is a
self-contained package describing one inference application that REACTION
compiles into a TVM `.so` artifact, bundles with its pre/post-processing
code, deploys to the V4H board, and runs end-to-end.

## Folder layout

```
applications/
├── README.md                                   (this file)
└── models/
    └── <model_name>/
        ├── reaction.yaml                       REACTION experiment definition
        ├── app_models_requirements.txt         One CSV row registered into the global requirements CSV
        ├── exec_config.json                    Runtime DAG (inputs, outputs, models, connections, workers)
        ├── CMakeLists.txt                      Builds rcar_app_prepostproc and unpacks TVM .tar into .so
        ├── prepostproc.cc                      On-board C++ pre/post-processing
        ├── preprocess.py                       Host-side Python preprocessing (used for quant calibration)
        ├── <model>.onnx/<model>_quant.onnx     Source / quantized ONNX file(s)
        └── <sample>.jpg                        Demo input image
```

## File-by-file reference

| File | Purpose |
| --- | --- |
| `reaction.yaml` | REACTION experiment definition. Sets `task: tvm_cdh`, `action: app`, `target: v4h2`, plus the board IP / user / SSH port for the TVM RPC server. Driving config for `reaction run`. |
| `app_models_requirements.txt` | Single CSV row that gets registered into `register/application/config/app_models_requirements.csv`. Declares model type (`SS`, `OD`, …), name, ONNX path, and onnx/quant options such as `remove_input_quantize` and `remove_output_dequantize`. |
| `*.onnx` | Source and/or quantized ONNX file(s) for the model. The path referenced from `app_models_requirements.txt` is the one compiled to the DSP `.so`; other variants (full / pre-quant / tail) live alongside it for reproducibility. |
| `exec_config.json` | Runtime DAG loaded by the deployed binary. Declares `inputs` (file path + quantize params), `outputs` (dequantize params), `models` (`dsp0`, `idf0`, …), `connections` (`in0[0] -> dsp0[0]`), and the `workers` schedule. |
| `CMakeLists.txt` | Builds the `rcar_app_prepostproc` static library from `prepostproc.cc`, and for each `model(name)` call extracts the matching `model_<name>.tar` produced by TVM into a linkable `.so` under `${MODEL_HOME}`. Expects `TARGET_SOC`, `MODEL_ROOT`, `TARGET_MODEL` in the environment. |
| `prepostproc.cc` | C++ pre/post-processing for on-board inference. `preprocess_input()` resizes, letterboxes, and quantizes the input image into the model's input tensor; `postprocess_output()` decodes the model outputs (NMS, sigmoid, ROI, …) and writes annotated results. Linked into the final app binary. |
| `preprocess.py` | Python equivalent of the preprocessing. Used by REACTION for quantization calibration (`QuantDataReader`) and host-side verification. **Must produce the same tensors as `prepostproc.cc::preprocess_input()`** — they are calibration vs. runtime for the same quantization, so any divergence silently degrades accuracy on the board. |
| `*.jpg` | Sample input image referenced from `exec_config.json` `inputs.in0.file`. Used as the demo input on the V4H board. |

## How to use the folder

### Build & run an existing package

1. Copy the desired model package from `applications/models/` to `tools/hyco/reaction/models` (for example, `mediapipe_hand_detector/`).

2. Add the package’s `app_models_requirements.txt` entry to `register/application/config/app_models_requirements.csv` so that REACTION can detect it.

3. Register the input image in `tools/hyco/reaction/reaction/app/app.py` so that REACTION copies it to the board.

   See: `/opt/rcar-xos/v3.43.0/tools/hyco/reaction/reaction/app/app.py` **line 32** for where the sample images are registered.

4. Copy the package’s `reaction.yaml` to `tools/hyco/reaction/reaction.yaml`, and edit the `<board_ip>` value under `experiment` so that it matches the target board.

5. Run `reaction start` from the `reaction/` folder. REACTION reads `reaction.yaml`, compiles the ONNX model into a TVM `.so`, bundles it with the pre/post-processing code and sample image, and deploys it to the board.

6. The app then runs on the board. Annotated output images are written to `/home/root/output_images/` on the target.

### Add a new model package

1. Create `applications/models/<your_model>/` and drop in your ONNX
   file(s) plus one sample image.
2. Copy `reaction.yaml`, `CMakeLists.txt`, `app_models_requirements.txt`,
   `exec_config.json`, `preprocess.py`, and `prepostproc.cc` from the
   closest existing package (single-stage vs. multi-stage) and edit
   names, ONNX paths, quantize/dequantize params, and pre/post logic.
3. Append the new `app_models_requirements.txt` row into
   `register/application/config/app_models_requirements.csv` so REACTION
   picks the model up.
4. Keep `preprocess.py` and `prepostproc.cc::preprocess_input()` in lockstep
   — they must produce numerically identical tensors.