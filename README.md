# rcar_v4h_ai_platform

AI inference applications for the Renesas R-Car V4H2 (Sparrow Hawk) board. Each application is a
self-contained model package that REACTION compiles into a Tensor Virtual Machine (TVM) shared
object, bundles with its preprocessing and postprocessing code, deploys to the board, and runs
end to end.

## Repository layout

Table 1. Top-level contents

| Path | Purpose |
| --- | --- |
| [applications/](applications) | Model packages, the package template, tooling, and documentation. Start with [applications/README.md](applications/README.md). |
| [applications/models/](applications/models) | One directory per model package (YOLOv8, YOLOX, MediaPipe hand detection and landmarks). |
| [applications/_template/](applications/_template) | The package skeleton that `applications/tools/new_model.py` copies. |
| [applications/docs/](applications/docs) | The package standard ([PACKAGE_LAYOUT.md](applications/docs/PACKAGE_LAYOUT.md)) and [KNOWN_ISSUES.md](applications/docs/KNOWN_ISSUES.md). |
| [applications/UBUNTU_BOARD_REACTION_SETUP.md](applications/UBUNTU_BOARD_REACTION_SETUP.md) | How to set up and start the board-side RPC server on Ubuntu. |

## Getting started

1. Install [Git LFS](https://git-lfs.com) before you clone. Model weights (`*.onnx`, `*.pt`),
   compiled artifacts (`*.so`), and images are stored in LFS (see [.gitattributes](.gitattributes)).

   ```bash
   git lfs install
   git lfs pull
   ```

2. Read [applications/README.md](applications/README.md) for the model list, measured board
   latencies, and the steps to add a new model.

## License

GNU Affero General Public License v3.0. See [LICENSE](LICENSE).
