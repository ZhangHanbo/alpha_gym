"""Ship the same dashboard snapshot used in a source checkout."""

from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py


class DashboardBuild(build_py):
    def run(self):
        super().run()
        destination = Path(self.build_lib) / "alpha_gym" / "dashboard" / "web"
        self.mkpath(str(destination))
        for asset in Path("web").rglob("*"):
            if asset.suffix in {".js", ".css", ".html"}:
                target = destination / asset.relative_to("web")
                self.mkpath(str(target.parent))
                self.copy_file(str(asset), str(target))


setup(cmdclass={"build_py": DashboardBuild})
