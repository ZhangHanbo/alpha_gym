#!/usr/bin/env bash
set -euo pipefail

if (($# == 0)) || [[ "$1" == --help || "$1" == -h ]]; then
    printf 'Usage: %s ENV_PREFIX [MobilePush service arguments]\n' "${0##*/}"
    if (($# == 0)); then
        exit 2
    fi
    exit 0
fi

python="$1/bin/python"
shift
if [[ ! -x "$python" ]]; then
    printf 'MobilePush environment has no interpreter at %s\n' "$python" >&2
    exit 2
fi
exec "$python" -I -m alpha_gym.simulations.isaac.mobile_push.serve "$@"
