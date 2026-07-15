# Running REACTION eval on an Ubuntu R-Car V4H board

How to set up the REACTION board-side runtime on the **Ubuntu** V4H board and run a model eval from the x86 host over TVM RPC.

## 1. Why Ubuntu needs a different board install

| | Yocto board (stock installer) | This Ubuntu board |
|---|---|---|
| OS | Yocto/poky | Ubuntu 24.04.4 (aarch64, Yocto kernel) |
| System Python | 3.10 via `python310-*.noarch.rpm` (`rpm -Uvh`) | **3.12** only, **no pip**, no `rpm` |
| Wheels needed | `cp310` aarch64 | same `cp310` aarch64 => **need Python 3.10** |

The runtime wheels are ABI-locked to CPython 3.10 (`cp310-cp310`); they will not install on
the system's 3.12. Instead of the RPM, we install a private, relocatable **CPython 3.10**
with `uv` (no root, no conflict with system 3.12).

---

## 2. One-time board install (Python 3.10 + RPC runtime)

The board has internet, `gcc`/`make`/`curl`. Run from the **host**.

**Set these for your environment first** (the values below are this lab's V4H board — replace with
your own). All commands in this guide use them:

```bash
export BOARD=ubuntu@10.5.4.115     # your board's <user>@<ip>
export BOARD_PW=ubuntu             # your board's SSH password
export PKG=/path/to/hyco-install   # dir where you unpacked the HyCo installation package
                                   # (it contains packages/v4x/*.whl, *tar.gz, installation)
```

### 2a. Stage the aarch64 cp310 wheels and copy them to the board

The following command assumes the SDK1 version is **v3.43.0**. Adjust the path if you have a different version.

```bash
# On the host
STAGE=/tmp/rpc_wheels_stage; mkdir -p $STAGE
# deps (numpy/scipy/pyzmq/tornado/...) from the installer package:
cp "$PKG"/packages/v4x/*.whl $STAGE/        # NOT the .rpm
# matching v4h2 runtime (1.0.2) + artifact helper, from the reaction install dir:
INST=/opt/rcar-xos/v3.43.0/tools/hyco/reaction/dockerfiles/install
cp $INST/R_Car_V4x_HyCo_L_TVM_v4h2_runtime-1.0.2-cp310-cp310-linux_aarch64.whl $STAGE/
cp $INST/R_Car_V4x_HyCo_L_Artifact_Helper_v4h2-1.0.0-cp310-cp310-linux_aarch64.whl $STAGE/

sshpass -p "$BOARD_PW" ssh -o StrictHostKeyChecking=no "$BOARD" 'mkdir -p ~/rpc_server/wheels'
sshpass -p "$BOARD_PW" scp -o StrictHostKeyChecking=no $STAGE/*.whl "$BOARD":rpc_server/wheels/
```

### 2b. On the board: install uv -> CPython 3.10 -> venv -> wheels

```bash
sshpass -p "$BOARD_PW" ssh -o StrictHostKeyChecking=no "$BOARD" 'bash -lc "
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH=\$HOME/.local/bin:\$PATH
  uv python install 3.10
  cd ~/rpc_server
  uv venv --python 3.10 .venv
  uv pip install --python .venv/bin/python --no-index --find-links wheels \
     numpy scipy ml_dtypes cloudpickle decorator psutil attrs tornado packaging \
     typing_extensions pyzmq \
     R_Car_V4x_HyCo_L_TVM_v4h2_runtime R_Car_V4x_HyCo_L_Artifact_Helper_v4h2
"'
```

### 2c. Verify

```bash
sshpass -p "$BOARD_PW" ssh "$BOARD" \
  '~/rpc_server/.venv/bin/python -c "import tvm,artifact_helper;print(tvm.__version__)"'
# -> 0.18.0
```

Installs into `~/rpc_server/.venv` (Python 3.10.20). System Python 3.12 is untouched.

---

## 4. Start the TVM RPC server on the board

The stock `rpc_server_auto: true` (host SSHes in and runs `python3 -m tvm.exec.rpc_server`)
**does not work here**, because the board's default `python3` is 3.12 without TVM. Start the
server manually from the 3.10 venv instead (`rpc_server_auto: false` in the yaml):

```bash
sshpass -p "$BOARD_PW" ssh "$BOARD" 'bash -lc "
  cd ~/rpc_server
  fuser -k 9090/tcp 2>/dev/null
  nohup .venv/bin/python -m tvm.exec.rpc_server --host 0.0.0.0 --port 9090 --no-fork \
        > rpc_server.log 2>&1 &
  sleep 2; tail -2 rpc_server.log; ss -ltn | grep :9090
"'
```

`--no-fork` is recommended by the runtime (forking the HW-backed runtime is fragile).

> Note:
> - The RPC server is **not** started automatically on boot. If the board reboots, you must restart it manually.
> - Do not start the RPC server automatically with `rpc_server_auto: true` in the yaml, as it will try to run `python3 -m tvm.exec.rpc_server` with the system Python 3.12, which does not have TVM installed and will fail. Always start the RPC server manually from the 3.10 venv as shown above.