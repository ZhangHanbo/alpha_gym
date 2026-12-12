#!/usr/bin/env bash
set -euo pipefail

project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
runtime=${1:-"$project_root/outputs/libero-pro-runtime"}
mkdir -p "$runtime"
runtime=$(cd "$runtime" && pwd)

pin_source() {
    local directory=$1 url=$2 revision=$3
    if [[ ! -d "$directory/.git" ]]; then
        git init -q "$directory"
    fi
    if ! git -C "$directory" rev-parse --verify HEAD >/dev/null 2>&1; then
        git -C "$directory" fetch --depth=1 "$url" "$revision"
        git -C "$directory" checkout --detach --quiet "$revision"
    fi
    if [[ $(git -C "$directory" rev-parse HEAD) != "$revision" ]] \
        || [[ -n $(git -C "$directory" status --porcelain --untracked-files=no) ]]; then
        printf 'Expected a clean checkout at %s in %s\n' "$revision" "$directory" >&2
        exit 1
    fi
}

pin_source "$runtime/libero-pro" https://github.com/uynitsuj/LIBERO-PRO.git 47aaa8038930bcdc84ab9ea2867e2ffc8039ab4a
pin_source "$runtime/robosuite" https://github.com/Max-Fu/robosuite.git a498b087d4bc5a3981e3d27030d09bc537a537f3

if [[ ! -x "$runtime/.venv/bin/python" ]]; then
    uv venv --python 3.11 "$runtime/.venv"
fi
uv pip install --python "$runtime/.venv/bin/python" -r "$project_root/tools/libero_pro/requirements.txt"

"$runtime/.venv/bin/python" - "$runtime" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
benchmark = root / "libero-pro/libero/libero"
paths = {
    "benchmark_root": benchmark,
    "bddl_files": benchmark / "bddl_files",
    "init_states": benchmark / "init_files",
    "assets": benchmark / "assets",
    "datasets": root / "datasets",
}
paths["datasets"].mkdir(exist_ok=True)
missing = [str(path) for path in paths.values() if not path.is_dir()]
if missing:
    raise SystemExit("LIBERO-Pro source is missing: " + ", ".join(missing))
config = root / "config/config.yaml"
config.parent.mkdir(exist_ok=True)
config.write_text(json.dumps({key: str(value) for key, value in paths.items()}, indent=2) + "\n")
PY

launcher="$runtime/alpha-gym-libero-python"
{
    printf '#!/usr/bin/env bash\nset -euo pipefail\nproject_root=%q\n' "$project_root"
    cat <<'SH'
runtime=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export LIBERO_CONFIG_PATH="$runtime/config"
export PYTHONPATH="$project_root:$runtime/libero-pro/libero:$runtime/robosuite"
export PYTHONNOUSERSITE=1
if [[ $(uname -s) == Darwin ]]; then
    export MUJOCO_GL="${MUJOCO_GL:-cgl}"
else
    export MUJOCO_GL="${MUJOCO_GL:-egl}"
fi
exec "$runtime/.venv/bin/python" "$@"
SH
} > "$launcher"
chmod +x "$launcher"
printf 'LIBERO-Pro Python launcher: %s\n' "$launcher"
