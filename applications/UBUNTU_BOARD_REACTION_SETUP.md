# Set up the Remote Procedure Call (RPC) server on the target board

REACTION runs compiled models on the board through a Tensor Virtual Machine (TVM) RPC server,
which makes the setup hardware-in-the-loop. The TVM runtime wheels work only with CPython 3.10,
marked `cp310`, while the R-Car V4H SH board ships Ubuntu 24.04 with Python 3.12 and provides
neither `pip` nor `rpm`. The `python310-*.rpm` package from the Yocto guide therefore does not
apply here. Install a private CPython 3.10 with `uv` instead: it needs no root privileges, and
it leaves the system Python unchanged.

## Install the server

The whole installation is a one-time job, driven from the host machine by the
`setup_sh_rpc_server.sh` script of the `ros2_demo_workspace` repository. Download the script on
the host machine:

```bash
# Run this command on the host machine
wget https://raw.githubusercontent.com/renesas-rdk/ros2_demo_workspace/main/common_utils/setup_sh_rpc_server.sh
```

If you already cloned the repository, use the copy in `ros2_demo_workspace/common_utils` instead.

> Important: open the script and adapt the settings at the top to your setup before you run it.
> The address, the credentials, and the paths below are examples only.

```bash
BOARD=ubuntu@192.168.1.100   # <user>@<ip> of the board
BOARD_PW=ubuntu              # SSH password of the board
PKG=/path/to/hyco-install    # Root directory of the unpacked HyCo package, i.e. the
                             # directory that contains both installation/install.sh and
                             # packages/v4x/*.whl
XOS_VERSION=v3.43.0          # Installed xOS SDK version, adjust if different
```

The script needs `sshpass` on the host machine, and the board needs working internet access for
this one run: the bootstrap that the script pushes to the board fetches `uv` from
`https://astral.sh/uv/install.sh`, and lets `uv` download CPython 3.10 there. The script copies
the TVM runtime and Artifact Helper wheels from the host and installs them without a package
index. It checks every setting before it changes anything on the board.

Run it once:

```bash
# Run this command on the host machine
bash setup_sh_rpc_server.sh
```

## Start the server

Start the server on the board from that virtual environment before every evaluation session,
using the script that the installation deployed to `~/rpc_server`. Press Ctrl-C to stop the
server.

```bash
# Run this command on the target board
bash ~/rpc_server/start_rpc_server.sh
```

> Important: do not set `rpc_server_auto: true` in `reaction.yaml`. The automatic start makes the
> host run `python3 -m tvm.exec.rpc_server` over SSH, which resolves to the system Python 3.12
> where TVM is not installed, and the run fails. The server does not start at boot either, so
> start it manually again after the board reboots.
