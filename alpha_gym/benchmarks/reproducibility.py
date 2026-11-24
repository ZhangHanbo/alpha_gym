"""Identity of the implementation and native dependencies actually imported."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import platform
import sys
from importlib.metadata import distribution as installed_distribution
from importlib.metadata import version
from pathlib import Path
from typing import Any


def loaded_source_root(expected_root: Path | None = None) -> Path:
    import alpha_gym

    package = Path(alpha_gym.__file__).resolve().parent
    root = package.parent
    if expected_root is not None and Path(expected_root).resolve() != root:
        raise ValueError("source root does not match the actually loaded alpha_gym implementation")
    for name, module in tuple(sys.modules.items()):
        if name == "alpha_gym" or name.startswith("alpha_gym."):
            origin = getattr(module, "__file__", None)
            if origin is not None and not Path(origin).resolve().is_relative_to(package):
                raise ValueError(f"loaded alpha_gym module comes from another source tree: {name}")
    return root


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_identity(expected_root: Path | None = None) -> dict[str, Any]:
    root = loaded_source_root(expected_root)
    files = {
        path.relative_to(root).as_posix(): file_sha256(path)
        for path in sorted((root / "alpha_gym").rglob("*.py"))
    }
    digest = hashlib.sha256()
    for relative, value in files.items():
        digest.update(relative.encode())
        digest.update(value.encode())
    return {"loaded_root": str(root), "source_sha256": digest.hexdigest(), "files": files}


def dependency_identity(*, include_data: bool = False) -> dict[str, Any]:
    """Pin loaded native code as well as distribution version metadata."""
    dependencies = [
        ("pybullet", "pybullet"),
        ("numpy", "numpy.core._multiarray_umath"),
        ("Pillow", "PIL._imaging"),
    ]
    if include_data:
        dependencies.append(("pyarrow", "pyarrow.lib"))
        if importlib.util.find_spec("cv2") is not None:
            dependencies.append(("opencv-python-headless", "cv2"))
    result: dict[str, Any] = {"python": platform.python_version(), "packages": {}}
    for distribution, module_name in dependencies:
        module = importlib.import_module(module_name)
        if module.__file__ is None:
            raise ValueError(f"loaded dependency has no inspectable implementation: {module_name}")
        origin = Path(module.__file__).resolve()
        if module_name == "cv2":
            origin = next(origin.parent.glob("cv2*.so"), origin)
        result["packages"][distribution] = {
            "version": version(distribution),
            "loaded_file": str(origin),
            "loaded_file_sha256": file_sha256(origin),
        }
        installed = installed_distribution(distribution)
        result["packages"][distribution]["implementation_files_sha256"] = {
            str(relative): file_sha256(path)
            for relative in (installed.files or [])
            if (str(relative).endswith((".py", ".so", ".pyd", ".dll", ".dylib")) or ".so." in str(relative))
            and (path := Path(str(installed.locate_file(relative)))).is_file()
        }
    import pybullet_data

    model = Path(pybullet_data.getDataPath()) / "franka_panda" / "panda.urdf"
    result["panda_urdf_sha256"] = file_sha256(model)
    result["panda_asset_sha256"] = {
        path.relative_to(model.parent).as_posix(): file_sha256(path)
        for path in sorted(model.parent.rglob("*"))
        if path.is_file()
    }
    return result
