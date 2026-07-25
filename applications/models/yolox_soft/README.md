# `yolox_soft` — YOLOX-m soft-object detector (5 classes) on R-Car V4H2

YOLOX-m cut before the decode stage, detecting 5 soft objects:
`carrot, coke, egg, pp_cup, sponge`.

| | |
| --- | --- |
| Input | `images` `[1, 3, 640, 640]`, **RGB CHW float32 in [0, 255]** (no `/255`, no mean/std) |
| Letterbox | 640×640, pad colour `(114, 114, 114)`, **top-left aligned** |
| Outputs | 3 raw heads `[1, 10, 80, 80]` / `[1, 10, 40, 40]` / `[1, 10, 20, 20]` (strides 8 / 16 / 32) |
| Channels | `[tx, ty, tw, th, obj, cls0..cls4]` — **`obj`/`cls` are already sigmoid-activated in-graph** |
| Decode | `cx=(tx+gx)*stride`, `cy=(ty+gy)*stride`, `bw=exp(tw)*stride`, `bh=exp(th)*stride`, `score=obj*max(cls)` |
| Backend | `tvm_cdh` (CNNIP + DSP) |

Class order is the alphabetical roboflow order taken from the dataset's
`_annotations.coco.json` (category ids 1–5 → model class ids 0–4).

## Files

| File | Notes |
| --- | --- |
| `yolox_m_soft_cut.onnx` | Source FP32 model, **opset 11** (as exported) |
| `end2end_patched_quant.onnx` | INT8 QDQ, plugin-patched — this is what gets compiled |
| `reaction.yaml` | `action: app` config (this repo's standard flow) |
| `reaction_compile.yaml` | Config used to produce the shipped artifacts (`convert_only`, DSP core 0) |
| `reaction_compile_dsp2.yaml` | Same, re-pinned to **DSP core 2** (reuses the quantized onnx, skips PTQ) |
| `app_models_requirements.txt` | CSV row for `register/application/config/app_models_requirements.csv` |
| `exec_config.json` | Runtime DAG — 1 input, 3 dequantized outputs, 1 DSP worker |
| `CMakeLists.txt` | Copied verbatim from `yolox_rps` (fully generic; only `model(model_dsp0)`) |
| `prepostproc.cc` | On-board C++ pre/post — adapted from `yolox_rps`, see caveat below |
| `preprocess.py` | Calibration preprocessing (`QuantDataReader`) |
| `pc_verify.py` | Host FP32-vs-INT8 detection comparison |
| `calib200.txt` | The exact 200 calibration filenames used (seed 1337) |
| `test_soft_objects.jpg` | Demo input (640×480, contains egg / sponge / 2× pp_cup) |

## Quantization parameters

Read from `end2end_patched_quant.onnx`; these are what `exec_config.json` carries.

| Tensor | scale | zero |
| --- | --- | --- |
| input `images` | `1.0` | `-128` |
| out0 (80×80) | `0.020663779228925705` | `-56` |
| out1 (40×40) | `0.018724771216511726` | `-60` |
| out2 (20×20) | `0.01949669048190117` | `-58` |

## Reproducing the artifacts

The source ONNX is opset 11; HyCo wants 13–17, so convert first (the intermediate
is not shipped — it is one line):

```python
import onnx
from onnx import version_converter
m = version_converter.convert_version(onnx.load("yolox_m_soft_cut.onnx"), 13)
m.ir_version = 8
onnx.save(m, "yolox_m_soft_cut_op13.onnx")
```

Then, from the REACTION root, with the package copied to `models/yolox_soft/` and
`calib200/` populated from `calib200.txt`:

```bash
reaction start --ryaml models/yolox_soft/reaction_compile.yaml       # DSP core 0
reaction start --ryaml models/yolox_soft/reaction_compile_dsp2.yaml  # DSP core 2
```

Both need a BYOM row in `register/configs/byom/byom_requirements.csv`, keyed on
`yolox_soft_byom` / `yolox_soft_byom_dsp2`. The BYOM name **must differ from the app
name** `yolox_soft`: `model_registry()` scans `register/configs/**`, which includes
the BYOM CSV, so a shared name collides. The `action: app` flow (`reaction.yaml`)
uses `app_models_requirements.txt` instead.

> These two yamls were run as `yolox_soft_v2` / `yolox_soft_v2_dsp2` with paths under
> `models/yolox_soft_v2/`; only the names and paths were repointed to this package's
> layout. The compile settings that determine the artifacts are unchanged.

Link the resulting `.tar` into a loadable `.so` for an **Ubuntu** board:

```bash
tar -xf end2end_patched_quant.tar -C /tmp/link && cd /tmp/link
aarch64-linux-gnu-g++ -shared -o model_dsp0.so devc.o lib0.o
```