#!/usr/bin/env bash
# Shared by the two edition-specific installation entry points.
set -euo pipefail

edition=$1
project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
runtime=${2:-"$project_root/outputs/libero-$edition-runtime"}
mkdir -p "$runtime"
runtime=$(cd "$runtime" && pwd)

if [[ "$edition" == classic && -e "$runtime/libero-pro" ]] \
    || [[ "$edition" == pro && -e "$runtime/libero-classic" ]]; then
    echo 'Install Classic and Pro into separate runtime directories.' >&2
    exit 1
fi

pin_source() {
    local directory=$1 url=$2 revision=$3
    if [[ ! -e "$directory/.git" ]]; then
        if [[ -d "$directory" && -n "$(ls -A "$directory")" ]]; then
            printf 'Expected an empty directory or pinned checkout at %s\n' "$directory" >&2
            exit 1
        fi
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

case "$edition" in
    classic)
        checkout=libero-classic
        launcher="$runtime/alpha-gym-libero-classic-python"
        pin_source "$runtime/$checkout" https://github.com/Lifelong-Robot-Learning/LIBERO.git f78abd68ee283de9f9be3c8f7e2a9ad60246e95c
        ;;
    pro)
        checkout=libero-pro
        launcher="$runtime/alpha-gym-libero-python"
        pin_source "$runtime/$checkout" https://github.com/uynitsuj/LIBERO-PRO.git 47aaa8038930bcdc84ab9ea2867e2ffc8039ab4a
        pin_source "$runtime/robosuite" https://github.com/Max-Fu/robosuite.git a498b087d4bc5a3981e3d27030d09bc537a537f3
        ;;
    *) echo 'Expected classic or pro' >&2; exit 2 ;;
esac

if [[ ! -x "$runtime/.venv/bin/python" ]]; then
    uv venv --python 3.11 "$runtime/.venv"
fi
uv pip install --python "$runtime/.venv/bin/python" -r "$project_root/tools/libero_$edition/requirements.txt"

"$runtime/.venv/bin/python" - "$runtime" "$checkout" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
benchmark = root / sys.argv[2] / "libero/libero"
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
    raise SystemExit("LIBERO source is missing: " + ", ".join(missing))
config = root / "config/config.yaml"
config.parent.mkdir(exist_ok=True)
expected = {key: str(value) for key, value in paths.items()}
if config.exists():
    import yaml

    if yaml.safe_load(config.read_text()) != expected:
        raise SystemExit(f"Existing configuration differs at {config}. Select a separate runtime directory.")
else:
    config.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
PY

{
    printf '#!/usr/bin/env bash\nset -euo pipefail\nproject_root=%q\n' "$project_root"
    cat <<'SH'
runtime=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export LIBERO_CONFIG_PATH="$runtime/config"
export PYTHONNOUSERSITE=1
SH
    if [[ "$edition" == classic ]]; then
        cat <<'SH'
export PYTHONPATH="$project_root"
export ALPHA_GYM_LIBERO_CLASSIC_ROOT="$runtime/libero-classic"
export ALPHA_GYM_LIBERO_CLASSIC_CONFIG_ROOT="$LIBERO_CONFIG_PATH"
SH
    else
        cat <<'SH'
export PYTHONPATH="$project_root:$runtime/libero-pro/libero:$runtime/robosuite"
if [[ $(uname -s) == Darwin ]]; then
    export MUJOCO_GL="${MUJOCO_GL:-cgl}"
else
    export MUJOCO_GL="${MUJOCO_GL:-egl}"
fi
SH
    fi
    echo 'exec "$runtime/.venv/bin/python" "$@"'
} > "$launcher"
chmod +x "$launcher"
printf 'LIBERO %s Python launcher: %s\n' "$edition" "$launcher"
