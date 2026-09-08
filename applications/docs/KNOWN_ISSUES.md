# Known issues that apply to every model in this repository

Model-specific traps belong in that model's README, under "Recipe". This file covers the ones
that occur regardless of which model you build. Link to this file from a package README instead
of copying the text, because copied text has already drifted once.

## 1. Select the model input by name, because a tvm_cch graph has extra inputs

The parts of a graph that fall back to the generic CPU code generator of Tensor Virtual Machine
(TVM), such as a YOLOv8 Distribution Focal Loss (DFL) decode tail, have their constants
(convolution weights, anchor grids, and strides) materialized as graph-level parameters.
`graph_executor` counts those parameters as graph inputs and returns them in an unordered map:

```
yolov8m_chess_640   inputs = ['images', 'p1425', 'p1426', 'p1427', 'p1428']   (10 nodes)
yolov8n_rps_full    inputs = ['images', 'p1107', 'p1108', 'p1109', 'p1110']   (10 nodes)
```

Two rules follow:

- Select the input by name. Set `"input_name": "<graph input>"` on the model entry in
  `exec_config.json`. The `rcar_model` loader honors it and calls `get_input(name)` and
  `set_input(name)` instead of using the port index. If you omit it, the loader falls back to
  the index path, lands on a parameter with an empty shape, and the model silently produces no
  output.
- Never detect the input by shape. `yolov8n_rps_full` is the counter-example that settles this:
  its parameter `p1107` has shape `[1,3,80,80]`, which has rank 4 and three channels, and is
  therefore indistinguishable from an image.

The failure is quiet, which is what makes it expensive. A consumer that omits `input_name`
still loads the module, still runs, and still reports timing. It simply produces no output. In a
cascade, only the stages whose graph has extra inputs fail, so the remaining stages keep
producing correct results and the pipeline looks partially healthy rather than broken.

Preprocessing is usually where the empty-shaped parameter surfaces:

```
preprocess_input[<model>:0]: adapter_preprocess threw:
  OpenCV resize.cpp:4055: error: (-215:Assertion failed) inv_scale_x > 0
```

Treat that assertion as a missing `input_name`, not as an image-size problem.

Run `scripts/verify_graph.py` to see what you actually built before you deploy it.

## 2. The eval action reports mAP 0.00 when remove_input_quantize is true

This is a REACTION harness defect, not a model or board defect.
`reaction/convert/tvm/evaluate_tvm.py:142` applies the input-quantize session only when
`cut_ends` is true, but the generated summary YAML sets `cut_ends: false` while
`remove_input_quantize: true` has already made the graph input `int8`. The harness then pushes a
raw float32 blob in the range `[0, 1]` into an `int8` input.

The diagnostic signal is exactness: class scores come back as exactly `0.000000`. This is not a
Convolutional Neural Network Intellectual Property (CNNIP) score collapse. When the same `.tar`
receives `int8` data directly over Remote Procedure Call (RPC), it returns sensible values.

Apply one of these fixes, in order of preference:

1. Run the package script `scripts/eval_board.py`. It re-applies the stripped `QuantizeLinear`
   operator and reuses the package's own preprocessing and postprocessing, so its result is
   directly comparable to the host ONNX score.
2. Set `cut_ends: true`.
3. Recompile with `remove_input_quantize: false`.

The `latency` action is unaffected, because it benchmarks with dummy input and never reaches
this code path.

## 3. A SIGKILL during model load wedges the CNNIP for every process

While the CNNIP is being programmed, a signal that cannot be caught leaves it half-initialized.
Every later load then hangs at `load_module`, for every process on the board including the TVM
RPC path, until you run `sudo reboot`.

Table 1 shows the resulting CNNIP state for each combination.

Table 1. CNNIP state after a signal during and after model load

| Signal | Timing | CNNIP state afterwards |
| --- | --- | --- |
| SIGKILL | After initialization | Operational |
| SIGINT | During initialization | Operational, because delivery is deferred past initialization in both Python and C++ rclcpp |
| SIGKILL | During initialization | Wedged |

Ctrl-C is therefore always safe, because a catchable signal cannot terminate the process inside
the non-interruptible initialization call. The trap is that `ros2 launch` escalates on your
behalf: it sends SIGINT, then SIGTERM after 5 s, then SIGKILL after 10 s
(`launch/actions/execute_local.py`, parameters `sigterm_timeout` and `sigkill_timeout`, both
default 5). A node blocked in a CNNIP call therefore receives a SIGKILL from launch itself.
Raise both timeouts:

```bash
ros2 launch <package> <launch file> sigterm_timeout:=60 sigkill_timeout:=60
```

Any signal whose default disposition is to terminate behaves the same way. A broken pipe at
startup delivers SIGPIPE and produces the same result.

## 4. The compile container writes work_dir as root

Root ownership makes cleanup fail on the next run. Reclaim the directory:

```bash
docker run --rm -v $PWD/work_dir:/wd --entrypoint chown \
    reaction/custom-v4h2-cpu:v3.43.0 -R $(id -u):$(id -g) /wd/<name>
```

The package script `scripts/compile.sh` performs this step automatically.

## 5. Set the engine to custom, not byom

The image `reaction/byom:v3.43.0` is not present on this host. Set the `engine` column of both
Comma-Separated Values (CSV) rows to `reaction/custom-v4h2-cpu:v3.43.0`. That image runs
`onnx_patch`, `quantize_onnx`, and `onnx2tvm` correctly.

## 6. Install the package as a real directory, not a symbolic link

The compile container bind-mounts `<reaction-root>/models` at `/workspace/models`. A symbolic
link that points outside that mount does not resolve inside the container, and quantization
fails with `FileNotFoundError`. The package script `scripts/install.sh` copies the package and
creates hard links for the large artifacts, so the ONNX files are not duplicated on disk.

## 7. Give the Bring Your Own Model row a different name from the application row

`model_registry()` scans both `register/configs/**`, which holds the Bring Your Own Model (BYOM)
rows, and `register/application/config/**`, which holds the application rows. The same
`model_name` in both trees causes a collision. The convention in this repository is
`<model_name>` for the application row and `<model_name>_cch` for the BYOM row.

## 8. Start the TVM RPC server manually on an Ubuntu board

Setting `rpc_server_auto: true` makes the host connect over SSH and run
`python3 -m tvm.exec.rpc_server`, which selects the board's system Python 3.12. TVM is not
installed for that interpreter. Set `rpc_server_auto: false` and start the server on the board
from the Python 3.10 virtual environment instead, with
`bash ~/rpc_server/start_rpc_server.sh`. The server does not start at boot, so start it again
after every reboot. See
[UBUNTU_BOARD_REACTION_SETUP.md](../UBUNTU_BOARD_REACTION_SETUP.md) for the one-time install.
