# yolov8m_chess_640 — chess-piece detector for R-Car V4H2

YOLOv8m detecting **12 chess piece classes** at **640×640**, compiled with REACTION for R-Car
V4H2 (HyCo/TVM). Includes an end-to-end **image → detection → FEN board-state** pipeline.

Classes (alphabetical, ids 0–11):
`black-bishop, black-king, black-knight, black-pawn, black-queen, black-rook, white-bishop,
white-king, white-knight, white-pawn, white-queen, white-rook`

## Results

| Backend | mAP@0.5 (93 valid imgs) | board inference |
|---|---|---|
| Host FP32 (`yolov8m_chess_640.onnx`) | 96.05 % | — |
| Host INT8 (`end2end_patched_quant.onnx`) | **95.63 %** | — |
| **Board `tvm_cdh` (`models/model_dsp0.so`)** | — | **16.65 ms (~60 fps)** |

Board output is identical to host: on `test_data/chess_pieces.png` the board, the host INT8 ONNX
and the host FP32 ONNX all produce the same FEN with 32/32 pieces mapped
(`3BN3/P2P2PP/R1b1PN2/1P1pkPrB/P1K2pnp/2rp2q1/ppp2nRp/2Q1b3`).

## Recipe — same shape as the reference `yolov8n_rps_full`

This model uses the **standard** pipeline: stock single-head export, `task: tvm_cdh`, and the
**exact 13-node `nodes_to_exclude` list from `yolov8n_rps_full`**. The compiled graph is
structurally identical to rps:

| | nodes | graph inputs | tail |
|---|---|---|---|
| `yolov8n_rps_full` | 3 | 1 — `['images']` | `rcar_main_11` → `[1,7,8400]` |
| **`yolov8m_chess_640`** | 3 | 1 — `['images']` | `rcar_main_11` → `[1,16,8400]` |

Two things that are easy to get wrong, and why they matter:

**1. `tvm_cdh`, not `tvm_cch` — otherwise the graph grows extra "inputs".**
`tvm_cch` has no DSP, so the DFL/decode/sigmoid tail falls back to TVM's generic CPU codegen
(`tvmgen_default_fused_*`). TVM materializes that tail's constants (the DFL conv weight, the anchor
grids, the strides) as **graph-level params**, and `graph_executor` counts params as inputs — so
`get_input_info()` returns 5 entries (`images`, `p1425`…`p1428`) instead of 1, in an **unordered**
map. Any consumer that selects the model input by positional index then lands on a param
(empty shape) instead of the image. `tvm_cdh` keeps the tail on the Renesas backend
(`rcar_main_*`), where those constants stay inside the compiled blob. It is also faster
(16.65 ms vs 21.6 ms) because the tail runs on the DSP instead of one ARM A76 thread.

**2. `/model.22/Concat_3` + `/model.22/Concat_2` must be in `nodes_to_exclude`.**
The stock head ends in `Concat(boxes[0..640], scores[0..1]) → output0[1,16,G]`. If that Concat is
quantized, one shared INT8 output scale is fitted to both ranges and **the entire class channel
collapses to ~0** (zero detections). Keeping it FP32 fixes it. This is what makes a 2-head output
split unnecessary — see `legacy_2head_cch/` for the older workaround.
Note `/model.22/dfl/Softmax` is deliberately **not** excluded: an FP32 Softmax falls back to
"sample software" on the CNNIP and is ~100× slower.

## Directory contents

```
yolov8m_chess_640/
├── README.md
├── reaction.yaml                    # compile recipe (task tvm_cdh, single-head weights)
├── app_models_requirements.txt      # REACTION registration row (engine: custom)
├── exec_config.json                 # app exec graph: 1 input, 1 output, scale 1/255
├── preprocess.py                    # INT8 calibration reader (640, gray-114 letterbox)
├── prepostproc.cc                   # app-side letterbox + 16-channel decode + NMS + draw
├── CMakeLists.txt                   # model-specific app cmake
├── pc_verify.py                     # PC sanity: draw boxes from FP32 + INT8 onnx
├── host_eval.py                     # mAP@0.5 for any chess onnx (single- or 2-head)
├── static_fen.py                    # detection -> 8x8 square mapping -> FEN string
├── val_yolov8m_chess.py             # REACTION-style mAP validation (-ra onnx|qdq|tvm)
├── best.pt                          # training output (source of truth)
├── yolov8m_chess_640.onnx           # FP32 export, single-head [1,16,8400]  (compile input)
├── end2end_patched_quant.onnx       # INT8 quant, single-head              (deployable)
├── models/
│   └── model_dsp0.so                # COMPILED tvm_cdh module (aarch64, 1 input, 16.65 ms)
└──  test_data/
    └── chess_pieces.png             # test board image (1920×1080)

```

## Reproduce the pipeline

Run from the REACTION root (`tools/hyco/reaction`). This dir must also exist at
`models/yolov8m_chess_640/` — as a **real directory, not a symlink**: the byom container
bind-mounts `models/` at `/workspace/models`, and a symlink pointing outside that mount does not
resolve inside the container (`FileNotFoundError: /workspace/models/.../preprocess.py`). Hardlink
the big artifacts so the copy is free:

```bash
P=rcar_v4h_ai_platform/applications/models/yolov8m_chess_640
mkdir -p models/yolov8m_chess_640/models
cp -l $P/{yolov8m_chess_640.onnx,best.pt,end2end_patched_quant.onnx} models/yolov8m_chess_640/
cp -l $P/models/model_dsp0.so models/yolov8m_chess_640/models/
cp $P/*.py $P/*.yaml $P/*.json $P/*.cc $P/*.txt $P/README.md models/yolov8m_chess_640/
cp -r $P/{test_data,valid} models/yolov8m_chess_640/
```

Registration (already applied): the app row from `app_models_requirements.txt` in
`register/application/config/app_models_requirements.csv`, plus a `yolov8m_chess_640_docker` row
in `register/configs/byom/byom_requirements.csv` (engine `byom:v3.43.0`) for the compile.

```bash
# 1. (re)export from the .pt — trained with numpy 2.x, so use a venv with numpy>=2 + ultralytics:
yolo export model=best.pt format=onnx imgsz=640 opset=13 simplify=True   # -> yolov8m_chess_640.onnx

# 2. quantize + compile for the board. Use the *_docker model_name and a convert-only latency run:
#      model_name: yolov8m_chess_640_docker
#      action: latency
#      convert_only: true
reaction start --ryaml models/yolov8m_chess_640/reaction.yaml
# -> work_dir/yolov8m_chess_640_docker/quant/end2end_patched_quant.onnx
# -> work_dir/yolov8m_chess_640_docker/tvm-v4h2/tvm_cdh/end2end_patched_quant.tar

# 3. link the compiled .tar objects into model_dsp0.so (fast board load; TVM re-links a .tar
#    on-board, which stalls and can blow the RPC session timeout). Use the board-ABI cross g++:
mkdir -p /tmp/m && tar xf work_dir/yolov8m_chess_640_docker/tvm-v4h2/tvm_cdh/end2end_patched_quant.tar -C /tmp/m
aarch64-linux-gnu-g++ -shared -o models/model_dsp0.so /tmp/m/devc.o /tmp/m/lib0.o
```

The byom container writes `work_dir/yolov8m_chess_640_docker` as **root**, which makes the next
run's cleanup fail. Reclaim it with:

```bash
docker run --rm -v $PWD/work_dir:/wd --entrypoint chown reaction/byom-v4h2-cpu:v3.43.0 \
    -R $(id -u):$(id -g) /wd/yolov8m_chess_640_docker
```

Reproducibility: step 2 regenerates `end2end_patched_quant.onnx` **bit-identically**. The linked
`.so` is not byte-identical (the CEVA link embeds a BuildID and temp paths) but the graph is:
3 nodes, one input `images`, head `rcar_main_11 [1,16,8400]`.

`preprocess.py` reads its calibration images from
if the dataset lives elsewhere.

Input quantization: **scale 1/255 (0.003921568859368563), zero-point -128** (int8 input; the
compile removed the input QuantizeLinear via `remove_input_quantize: true`).

## Verify

```bash
# Confirm the compiled graph really has ONE input (the whole point of tvm_cdh):
python3 - <<'EOF'
import json
d = open("models/yolov8m_chess_640/models/model_dsp0.so", "rb").read()
i = d.find(b'"arg_nodes"'); s = d.rfind(b'{\n  "nodes"', 0, i)
g, _ = json.JSONDecoder().raw_decode(d[s:].decode("utf8", "replace"))
print("inputs:", [g["nodes"][n]["name"] for n in g["arg_nodes"]])   # -> ['images']
EOF

# PC — mAP@0.5 of the deployable INT8 onnx:
python3 models/yolov8m_chess_640/host_eval.py --onnx models/yolov8m_chess_640/end2end_patched_quant.onnx

# PC — draw boxes from FP32 + INT8 onnx onto an image:
python3 models/yolov8m_chess_640/pc_verify.py --img models/yolov8m_chess_640/test_data/chess_pieces.png

# PC — full image -> FEN (needs the board's 4 playing-area corners for the homography):
python3 models/yolov8m_chess_640/static_fen.py \
    --onnx models/yolov8m_chess_640/end2end_patched_quant.onnx \
    --img models/yolov8m_chess_640/test_data/chess_pieces.png \
    --corners "600,150,1550,108,1548,1002,478,1010"        # a8,h8,h1,a1 for chess_pieces.png
# -> FEN: 3BN3/P2P2PP/R1b1PN2/1P1pkPrB/P1K2pnp/2rp2q1/ppp2nRp/2Q1b3   (32/32 mapped)
```
