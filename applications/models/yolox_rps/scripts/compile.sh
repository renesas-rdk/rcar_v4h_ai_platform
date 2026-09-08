#!/usr/bin/env bash
# Quantize + compile this package for V4H2 (tvm_cch), then link the .tar into a loadable .so.
#
#   scripts/compile.sh              # compile only (convert_only), no board needed
#   scripts/compile.sh --latency    # compile + board benchmark (needs a board + RPC server)
#
# Linking the .tar ourselves is deliberate: TVM re-links a .tar on-board, which stalls and can
# blow the RPC session timeout. We use the board-ABI cross g++ instead.
source "$(dirname "$(readlink -f "$0")")/_lib.sh"

BYOM_NAME="$(myaml byom_name)"
MODEL_KEY="$(myaml model_key)"
ACTION="latency"
CONVERT_ONLY="true"
[ "${1:-}" = "--latency" ] && CONVERT_ONLY="false"

cd "$REACTION_ROOT"
WORK="work_dir/$BYOM_NAME"
YAML="$(mktemp /tmp/reaction_${BYOM_NAME}_XXXX.yaml)"
trap 'rm -f "$YAML"' EXIT

# Derive the compile yaml from the package's own reaction.yaml: same settings, BYOM row, no app.
python3 - "$PKG_DIR/reaction.yaml" "$YAML" "$BYOM_NAME" "$ACTION" "$CONVERT_ONLY" <<'PY'
import sys, yaml
src, dst, byom, action, convert_only = sys.argv[1:6]
cfg = yaml.safe_load(open(src))
e = cfg["experiment"]
e["model_name"] = byom
e["name"] = byom
e["action"] = action
if convert_only == "true":
    e["convert_only"] = True
else:
    e.pop("convert_only", None)
yaml.safe_dump(cfg, open(dst, "w"), sort_keys=False, default_flow_style=False)
PY

# A previous failed run can leave work_dir root-owned, which makes this run's cleanup fail
# before it starts. Reclaim it first. See docs/KNOWN_ISSUES.md, section 4.
# Test recursively: the container leaves nested directories root-owned even when the top one
# stays writable, and a shallow test misses that.
if [ -d "$WORK" ] && [ -n "$(find "$WORK" ! -writable -print -quit 2>/dev/null)" ]; then
    echo "=== reclaiming root-owned $WORK from an earlier run"
    docker run --rm -v "$PWD/work_dir:/wd" --entrypoint chown \
        reaction/custom-v4h2-cpu:v3.43.0 -R "$(id -u):$(id -g)" "/wd/$BYOM_NAME"
fi

echo "=== reaction start (model_name=$BYOM_NAME, action=$ACTION, convert_only=$CONVERT_ONLY)"
reaction start --ryaml "$YAML"

# The container writes work_dir as root, which breaks the next run's cleanup (KNOWN_ISSUES section 4).
if [ -d "$WORK" ] && [ -n "$(find "$WORK" ! -writable -print -quit 2>/dev/null)" ]; then
    echo "=== reclaiming root-owned $WORK"
    docker run --rm -v "$PWD/work_dir:/wd" --entrypoint chown \
        reaction/custom-v4h2-cpu:v3.43.0 -R "$(id -u):$(id -g)" "/wd/$BYOM_NAME"
fi

# The .tar is named after the weights file, not always end2end_patched_quant.tar, so glob it.
TVM_DIR="$WORK/tvm-v4h2/tvm_cch"
TAR="$(ls -1 "$TVM_DIR"/*.tar 2>/dev/null | head -1)"
[ -n "$TAR" ] && [ -f "$TAR" ] || { echo "ERROR: no .tar under $TVM_DIR" >&2; exit 1; }

OUT="$PKG_DIR/models/$MODEL_KEY.so"
TMP="$(mktemp -d)"; trap 'rm -f "$YAML"; rm -rf "$TMP"' EXIT
tar xf "$TAR" -C "$TMP"

# Link with the Ubuntu 24.04 aarch64 cross g++. The linker identity is part of the artifact: the
# .so deployed in ros2_ws/src was produced by aarch64-linux-gnu-g++ 13.3.0, and only that linker
# reproduces its md5 from the same object files. The compile container does not carry a cross
# toolchain, so fall back to the ROS2 cross-build container, streaming objects in and the .so out
# (it only bind-mounts ros2_ws, and it runs as uid 1000).
XBUILD_CONTAINER="${XBUILD_CONTAINER:-cong_v4h_xbuild_latest}"
if command -v aarch64-linux-gnu-g++ >/dev/null 2>&1; then
    aarch64-linux-gnu-g++ -shared -o "$OUT" "$TMP"/devc.o "$TMP"/lib*.o
elif docker exec "$XBUILD_CONTAINER" bash -lc 'command -v aarch64-linux-gnu-g++' >/dev/null 2>&1; then
    echo "=== linking inside $XBUILD_CONTAINER (no cross g++ on this host)"
    D="/tmp/link_$BYOM_NAME"
    docker exec "$XBUILD_CONTAINER" bash -lc "rm -rf $D && mkdir -p $D"
    tar -C "$TMP" -cf - devc.o $(cd "$TMP" && ls lib*.o) \
        | docker exec -i "$XBUILD_CONTAINER" bash -lc "tar -C $D -xf -"
    docker exec "$XBUILD_CONTAINER" bash -lc \
        "cd $D && aarch64-linux-gnu-g++ -shared -o out.so devc.o lib*.o"
    docker exec "$XBUILD_CONTAINER" bash -lc "cat $D/out.so" > "$OUT"
    docker exec "$XBUILD_CONTAINER" bash -lc "rm -rf $D"
    chmod 755 "$OUT"
else
    echo "ERROR: no aarch64-linux-gnu-g++ on PATH and no container $XBUILD_CONTAINER" >&2
    exit 1
fi
echo "=== linked $OUT"
md5sum "$TAR" "$OUT"

echo
echo "verify what you built:"
echo "  python3 $PKG_DIR/scripts/verify_graph.py --so $OUT"
