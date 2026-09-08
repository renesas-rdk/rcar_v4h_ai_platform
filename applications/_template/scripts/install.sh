#!/usr/bin/env bash
# Copy this package into <reaction-root>/models/ and register both CSV rows.
#
# The copy must be a real directory: the compile container bind-mounts models/ at
# /workspace/models and a symlink out of that mount does not resolve inside it
# (docs/KNOWN_ISSUES.md section 6). Large artifacts are hardlinked, so they are not duplicated on disk.
source "$(dirname "$(readlink -f "$0")")/_lib.sh"

DEST="$REACTION_ROOT/models/$PKG_NAME"

if [ "$PKG_DIR" = "$DEST" ]; then
    echo "already installed at $DEST, nothing to copy"
elif [ -d "$DEST" ] && [ ! -w "$DEST" ]; then
    # Shared host: models/<name> can belong to another user. The copy is only there so the compile
    # container can see the weights, so check for them and carry on instead of aborting the install.
    echo "WARNING: $DEST exists and is not writable by $(id -un), skipping the copy"
    miss=0
    for f in "$PKG_DIR"/*.onnx; do
        [ -e "$f" ] || continue
        b="$(basename "$f")"
        if [ -f "$DEST/$b" ] && cmp -s "$f" "$DEST/$b"; then
            echo "  ok: $b already there and identical"
        else
            echo "  MISSING or DIFFERENT: $DEST/$b"; miss=1
        fi
    done
    [ "$miss" = 0 ] || echo "  -> compile will fail until the owner of $DEST copies those files in"
else
    echo "installing $PKG_NAME -> $DEST"
    mkdir -p "$DEST/models" "$DEST/test_data" "$DEST/scripts" "$DEST/data"
    # hardlink the big stuff, copy the rest
    for f in "$PKG_DIR"/*.onnx "$PKG_DIR"/*.pt "$PKG_DIR"/models/*.so; do
        [ -e "$f" ] || continue
        cp -l -f "$f" "$DEST/$(realpath --relative-to="$PKG_DIR" "$f")" 2>/dev/null \
            || cp -f "$f" "$DEST/$(realpath --relative-to="$PKG_DIR" "$f")"
    done
    cp -f "$PKG_DIR"/*.py "$PKG_DIR"/*.yaml "$PKG_DIR"/*.json "$PKG_DIR"/*.cc \
          "$PKG_DIR"/*.txt "$PKG_DIR"/*.md "$DEST/" 2>/dev/null || true
    cp -rf "$PKG_DIR"/scripts/. "$DEST/scripts/"
    cp -rf "$PKG_DIR"/test_data/. "$DEST/test_data/" 2>/dev/null || true
    cp -rf "$PKG_DIR"/data/. "$DEST/data/" 2>/dev/null || true
    echo "  copied (onnx/pt/so hardlinked)"
fi

echo "registering CSV rows"
register_row "$APP_CSV"  "$(cat "$PKG_DIR/app_models_requirements.txt")" "$(myaml name)"
register_row "$BYOM_CSV" "$(cat "$PKG_DIR/byom_requirements.txt")"       "$(myaml byom_name)"

cat <<EOF

next:
  1. put the calibration data where data/DATASETS.md says (or export CALIB_DIR)
  2. edit models/$PKG_NAME/reaction.yaml -> convert_configs.tvm.host = your board IP
  3. models/$PKG_NAME/scripts/compile.sh
EOF
