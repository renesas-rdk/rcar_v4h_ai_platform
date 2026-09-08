<!--
  README template for a model package. A package README has exactly three sections, in this
  order. See docs/PACKAGE_LAYOUT.md.

  Rules:
    - All three sections restate model.yaml. Where they disagree, model.yaml is correct.
    - Keep it short. Recipes, reproduction steps, and deployment notes belong in model.yaml
      comments, in docs/PACKAGE_LAYOUT.md, or in docs/KNOWN_ISSUES.md, not here.
    - Never write a number that you did not measure. "Not measured" is a valid cell value.
    - Follow the Renesas technical writing rules: plain ASCII only, no em dash, no arrow
      glyphs, no emoji or status symbols, and no Latin abbreviations.

  Delete this comment and every {{PLACEHOLDER}} and TODO marker before you commit.
-->
# {{MODEL_NAME}}

{{TWO_SENTENCE_DESCRIPTION}}

For layout and conventions, see [PACKAGE_LAYOUT.md](../../docs/PACKAGE_LAYOUT.md). For
machine-readable facts, see [model.yaml](model.yaml). Where this README and `model.yaml`
disagree, `model.yaml` is correct.

## 1. Specification

Table 1 describes the model interface.

Table 1. Model interface

| Property | Value |
| --- | --- |
| Input | `{{INPUT_NAME}}`, shape `{{INPUT_SHAPE}}`, {{INPUT_LAYOUT_AND_RANGE}} |
| Preprocessing | {{PREPROCESS_SUMMARY}} |
| Output | {{OUTPUT_SUMMARY}} |
| Decoding | {{DECODE_SUMMARY}} |
| Backend | `tvm_cch` |
| Classes | {{CLASS_LIST_OR_NA}} |

## 2. Results

Measured on {{BOARD_DESCRIPTION}}.

{{METRIC_EXPLANATION}}

Table 2 gives the measured result.

Table 2. Measured accuracy and board latency

| Configuration | {{METRIC_NAME}} | Board inference |
| --- | --- | --- |
| Host FP32 (`{{FP32_ONNX}}`) | {{HOST_FP32}} | - |
| Host INT8 (`{{INT8_ONNX}}`) | {{HOST_INT8}} | - |
| Board `tvm_cch` (`{{SO_PATH}}`) | {{BOARD_METRIC}} | {{BOARD_LATENCY}} |

Verified paths: {{PATHS_VERIFIED}}. Not verified: {{PATHS_NOT_VERIFIED}}.

## 3. Package layout

```
{{MODEL_NAME}}/
|-- README.md, model.yaml
|-- reaction.yaml                    compile and app recipe
|-- exec_config.json                 app execution graph
|-- CMakeLists.txt                   declares model({{MODEL_KEY}})
|-- prepostproc.cc                   board-side preprocessing and postprocessing
|-- preprocess.py                    INT8 calibration reader
|-- app_models_requirements.txt      application CSV row
|-- byom_requirements.txt            BYOM CSV row
|-- scripts/                         install.sh, compile.sh, verify_graph.py
|-- models/{{MODEL_KEY}}.so          compiled artifact
|-- {{FP32_ONNX}}
|-- {{INT8_ONNX}}
|-- test_data/
`-- data/DATASETS.md
```
