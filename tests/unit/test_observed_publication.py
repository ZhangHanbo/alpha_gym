import errno
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from alpha_gym.data_engine.observed.publication import publish


class TestPublish(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def _exdev_patch(self, target, retry=None):
        real_link, first = os.link, [True]

        def link(src, dst, *args, **kwargs):
            if Path(dst) == target and first[0]:
                first[0] = False
                raise OSError(errno.EXDEV, "simulated cross-device")
            if Path(dst) == target and retry:
                return retry(src, dst, *args, **kwargs)
            return real_link(src, dst, *args, **kwargs)

        return mock.patch("os.link", side_effect=link)

    def test_regular_file_is_hardlinked(self):
        source, target = self.root / "source", self.root / "target"
        data = b"payload\x00" * 64
        source.write_bytes(data)
        publish(source, target)
        self.assertEqual(target.read_bytes(), data, "target bytes differ")
        self.assertTrue(os.path.samefile(source, target), "target is not hardlinked")

    def test_forbids_symlink_and_nonregular_sources(self):
        real = self.root / "real"
        real.write_bytes(b"data")
        symlink = self.root / "symlink"
        symlink.symlink_to(real)
        directory = self.root / "directory"
        directory.mkdir()
        for label, source in (("symlink", symlink), ("nonregular", directory)):
            target = self.root / f"out-{label}"
            with self.subTest(source=label), self.assertRaises((OSError, ValueError), msg=label):
                publish(source, target)
            self.assertFalse(os.path.lexists(target), "forbidden source was published")

    def test_preserves_existing_file_and_dangling_symlink(self):
        source = self.root / "source"
        source.write_bytes(b"new")
        prior = self.root / "prior"
        prior.write_bytes(b"old")
        with self.assertRaises(FileExistsError, msg="existing target was accepted"):
            publish(source, prior)
        self.assertEqual(prior.read_bytes(), b"old", "existing target was replaced")
        dangling, missing = self.root / "dangling", self.root / "missing"
        dangling.symlink_to(missing)
        with self.assertRaises(FileExistsError, msg="dangling target was accepted"):
            publish(source, dangling)
        self.assertTrue(dangling.is_symlink(), "dangling target was replaced")
        self.assertEqual(os.readlink(dangling), str(missing), "dangling link was changed")

    def test_exdev_fallback_copies_private_file_and_cleans_temp(self):
        src_dir, dst_dir = self.root / "src", self.root / "dst"
        src_dir.mkdir()
        dst_dir.mkdir()
        source, target = src_dir / "source", dst_dir / "target"
        data = b"cross-device" * 128
        source.write_bytes(data)
        source.chmod(0o640)
        with self._exdev_patch(target):
            publish(source, target)
        self.assertEqual(target.read_bytes(), data, "fallback bytes differ")
        self.assertFalse(os.path.samefile(source, target), "fallback must copy")
        self.assertEqual(target.stat().st_mode & 0o777, 0o600, "target mode is not 0600")
        self.assertEqual(source.stat().st_mode & 0o777, 0o640, "source mode changed")
        self.assertEqual(list(dst_dir.iterdir()), [target], "temporary file leaked")

    def test_exdev_race_preserves_winner_and_cleans_temp(self):
        src_dir, dst_dir = self.root / "src", self.root / "dst"
        src_dir.mkdir()
        dst_dir.mkdir()
        source, target = src_dir / "source", dst_dir / "target"
        source.write_bytes(b"new")

        def raced(*args, **kwargs):
            target.write_bytes(b"winner")
            raise FileExistsError(errno.EEXIST, "simulated race")

        with (
            self._exdev_patch(target, raced),
            self.assertRaises(FileExistsError, msg="race error did not propagate"),
        ):
            publish(source, target)
        self.assertEqual(target.read_bytes(), b"winner", "racing destination was removed")
        self.assertEqual(list(dst_dir.iterdir()), [target], "temporary file leaked")
