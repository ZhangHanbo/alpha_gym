"""Independent host checks through the same public API used by the trainee."""

import pytest

from alpha_gym.data_engine.rua.archive import Episode, pack
from alpha_gym.data_engine.rua.roundtrip import compare

from .test_rua_training import tiny_episode


@pytest.mark.parametrize("rgbd", [True, False])
def test_alignment_compares_only_the_issued_prefix_and_every_observation(tmp_path, rgbd):
    source = tmp_path / "public"
    profile = tiny_episode(source, rgbd=rgbd)
    pack(source, tmp_path / "data.rua", profile)
    with Episode(tmp_path / "data.rua") as episode:
        assert compare(source, episode) == dict(
            pairs=1, decisions=2, segments=2, observations=6, public_steps=5
        )


@pytest.mark.parametrize("mutation", ["history", "actions", "rgb", "window", "receipt", "plan", "sensor"])
def test_bad_training_view_is_detected_even_when_both_archives_are_intact(tmp_path, monkeypatch, mutation):
    source = tmp_path / "public"
    profile = tiny_episode(source)
    pack(source, tmp_path / "data.rua", profile)
    with Episode(tmp_path / "data.rua") as episode:
        decisions, windows, observation = episode.decisions, episode.action_windows, episode.observation

        def future():
            for sample in decisions():
                if mutation == "history":
                    sample["input"]["history"].append({"future": True})
                elif mutation == "plan":
                    sample["target"]["plan"] = ["post-hoc outcome"]
                else:
                    sample["input"]["observation"]["cameras"]["agentview"]["mask"] = True
                yield sample

        def changed(size):
            for sample in windows(size):
                if mutation == "actions":
                    sample["target"][0, 0] += 1
                elif mutation == "window":
                    sample["input"]["observation"]["cameras"]["agentview"]["rgb"][0, 0, 0] ^= 1
                else:
                    sample["input"]["receipt"] = {"future": True}
                yield sample

        def corrupt(step):
            out = observation(step)
            if step == len(episode):
                out["cameras"]["agentview"]["rgb"][0, 0, 0] ^= 1
            return out

        if mutation in {"history", "plan", "sensor"}:
            monkeypatch.setattr(episode, "decisions", future)
        elif mutation in {"actions", "window", "receipt"}:
            monkeypatch.setattr(episode, "action_windows", changed)
        else:
            monkeypatch.setattr(episode, "observation", corrupt)
        with pytest.raises(ValueError, match="causal history|Changed action|RGB pixels|model sensor"):
            compare(source, episode)
