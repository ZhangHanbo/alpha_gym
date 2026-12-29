"""Guard the public summaries independently of renderer and simulator availability."""

import shutil

import pytest

from tools.rua.reproduce_observed import FILES, ROOT, reproduce


def test_observed_public_record():
    result = reproduce()
    assert result["diagnostic"]["eligible"]
    panels = {(r["repeat"], r["arm"]): r for r in result["diagnostic"]["panels"]}
    for repeat in (0, 1):
        assert panels[(repeat, "structure")]["semantic"] == 0
        assert panels[(repeat, "replay")]["semantic"] == 12
    assert set(result["scale"]) == {"robot_rgbd", "benchmark_rgb"}
    for row in result["scale"].values():
        assert row["matched"] == row["denominator"] == 4
        assert row["reference"] == [1, 5.35, 3.7]
        assert all(
            operations == 15 and public > 24 and expert > 18 for operations, public, expert in row["ratios"]
        )


@pytest.mark.parametrize("name", list(FILES))
def test_changed_observations_refused(tmp_path, name):
    for source in FILES:
        shutil.copyfile(ROOT / source, tmp_path / source)
    with (tmp_path / name).open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(ValueError, match="Unexpected pilot bytes"):
        reproduce(tmp_path)
