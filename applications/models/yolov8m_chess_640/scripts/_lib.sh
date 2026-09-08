# Shared shell helpers. Sourced by install.sh and compile.sh.
set -euo pipefail

PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PKG_NAME="$(basename "$PKG_DIR")"

# Walk up until we find the REACTION root. Works both from the git package
# (rcar_v4h_ai_platform/applications/models/<name>) and from the installed copy (models/<name>).
find_reaction_root() {
    local d="$PKG_DIR"
    while [ "$d" != "/" ]; do
        if [ -d "$d/register" ] && [ -d "$d/reaction" ]; then echo "$d"; return 0; fi
        d="$(dirname "$d")"
    done
    echo "ERROR: could not locate the REACTION root above $PKG_DIR" >&2
    return 1
}

REACTION_ROOT="${REACTION_ROOT:-$(find_reaction_root)}"
# The reaction CLI usually comes from the repository virtual environment, which is not on PATH
# unless it has been activated. Fall back to it so the scripts work from a plain shell.
if ! command -v reaction >/dev/null 2>&1 && [ -x "$REACTION_ROOT/.venv/bin/reaction" ]; then
    PATH="$REACTION_ROOT/.venv/bin:$PATH"
    export PATH
fi

APP_CSV="$REACTION_ROOT/register/application/config/app_models_requirements.csv"
BYOM_CSV="$REACTION_ROOT/register/configs/byom/byom_requirements.csv"

# Read one scalar out of model.yaml without needing pyyaml in the caller's env.
myaml() { grep -E "^\s*$1\s*:" "$PKG_DIR/model.yaml" | head -1 | sed 's/^[^:]*:\s*//; s/\s*#.*$//; s/^["'\'']//; s/["'\'']$//'; }

# Append a CSV row unless an identical one is already there. Never rewrites an existing row.
register_row() {
    local csv="$1" row="$2" key="$3"
    [ -f "$csv" ] || { echo "ERROR: CSV not found: $csv" >&2; return 1; }
    if grep -qF "$row" "$csv"; then
        echo "  already registered in $(basename "$csv"): $key"
    elif grep -q ",$key," "$csv"; then
        echo "  WARNING: $(basename "$csv") already has a DIFFERENT row for '$key', left alone."
        echo "           wanted: $row"
        return 0
    else
        [ -n "$(tail -c1 "$csv")" ] && echo >> "$csv"
        echo "$row" >> "$csv"
        echo "  registered in $(basename "$csv"): $key"
    fi
}
