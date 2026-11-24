#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: install.sh --prefix ABSOLUTE_PATH [--profile service|shared] [--check-kit] [--dry-run]

Install MobilePush and BEHAVIOR in a fresh Python 3.11.15 environment.
The shared profile also installs and runs a CPU smoke check for ManiSkill 3.0.1.
Use --check-kit on a configured GPU host with OMNI_KIT_ACCEPT_EULA=YES.
EOF
}

fail() {
    printf '%s\n' "$1" >&2
    exit 2
}

profile=service
prefix=
dry_run=false
check_kit=false
while (($#)); do
    case "$1" in
        --prefix)
            (($# >= 2)) || fail '--prefix requires an absolute path'
            prefix=$2
            shift 2
            ;;
        --profile)
            (($# >= 2)) || fail '--profile requires service or shared'
            profile=$2
            shift 2
            ;;
        --check-kit) check_kit=true; shift ;;
        --dry-run) dry_run=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) fail "Unknown option: $1" ;;
    esac
done

[[ "$profile" == service || "$profile" == shared ]] || fail 'Choose --profile service or shared'
[[ "$prefix" == /* ]] || fail '--prefix requires an absolute path for a new environment'

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo_root=$(cd -- "$script_dir/../.." && pwd -P)
lock="$script_dir/$profile.lock"
[[ -f "$lock" ]] || fail "Missing dependency lock: $lock"

run() {
    if "$dry_run"; then
        printf '%q ' "$@"
        printf '\n'
    else
        "$@"
    fi
}

if ! "$dry_run"; then
    [[ ! -e "$prefix" && ! -L "$prefix" ]] || fail "Environment prefix already exists: $prefix"
    [[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || fail 'Native Linux x86-64 is required'
    if [[ "$(uname -r),$(cat /proc/version)" =~ [Mm]icrosoft ]]; then
        fail 'Isaac Sim needs a native Linux host for this profile. Use --dry-run to inspect the install on WSL.'
    fi
    glibc=$(getconf GNU_LIBC_VERSION 2>/dev/null || true)
    if [[ ! "$glibc" =~ ^glibc\ ([0-9]+)\.([0-9]+)$ ]] ||
        ((BASH_REMATCH[1] < 2 || (BASH_REMATCH[1] == 2 && BASH_REMATCH[2] < 35))); then
        fail 'glibc 2.35 or newer is required by the Linux Isaac Sim wheels'
    fi
    command -v uv >/dev/null || fail 'Install uv before running this script'
    if "$check_kit"; then
        [[ "${OMNI_KIT_ACCEPT_EULA:-}" == YES ]] || fail 'Set OMNI_KIT_ACCEPT_EULA=YES after accepting the Isaac Sim license'
    fi
fi

python="$prefix/bin/python"
run uv --no-config --system-certs venv --python 3.11.15 "$prefix"
run uv --no-config --system-certs pip sync --python "$python" \
    --index https://pypi.nvidia.com --torch-backend cu128 --link-mode copy \
    --build-constraints "$script_dir/build-constraints.txt" "$lock"
run uv --no-config --system-certs pip install --python "$python" --no-deps \
    --build-constraints "$script_dir/build-constraints.txt" \
    "$repo_root[isaac-integration]"
run "$prefix/bin/alpha-gym-isaac-mobile-push" --help
run "$python" -I "$script_dir/verify_environment.py" --profile "$profile" --configure-kit
if [[ "$profile" == shared ]]; then
    run "$python" -I "$script_dir/verify_environment.py" --profile shared --maniskill cpu
fi
if "$check_kit"; then
    run "$python" -I "$script_dir/verify_environment.py" --profile "$profile" --kit
fi
