"""Index a MobilePush v1 manifest locally for offline selection."""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
from pathlib import Path

from .mobile import parse_manifest


def read_manifest(path: str, ssh: str | None) -> bytes:
    if not ssh:
        return Path(path).expanduser().read_bytes()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.@-]*", ssh):
        raise ValueError("Expected a configured SSH alias")
    if not path.startswith("/"):
        raise ValueError("Supply an absolute remote POSIX path to the manifest")
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", ssh, "cat -- " + shlex.quote(path)],
        check=True,
        timeout=60,
        stdout=subprocess.PIPE,
    )
    return result.stdout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", help="Local or remote path to the original manifest.json")
    parser.add_argument("--ssh", help="Read only the manifest from a POSIX SSH host")
    parser.add_argument("--sha256", help="Require this digest of the original bytes")
    parser.add_argument("--output", type=Path, help="Create an index file. Defaults to standard output.")
    args = parser.parse_args()
    try:
        data = parse_manifest(read_manifest(args.manifest, args.ssh))
        if args.sha256 and data["sha256"] != args.sha256:
            raise ValueError("Archive hash does not match the expected version")
        content = json.dumps(data, ensure_ascii=False, indent=2)
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                print(content, file=stream)
        else:
            print(content)
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
