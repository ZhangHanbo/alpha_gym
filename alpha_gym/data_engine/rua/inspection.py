"""An operator's read-only view of one public training decision and its action span."""

from __future__ import annotations

from itertools import islice

from .dataset import Dataset


def inspect_sample(root, *, episode=0, decision=0):
    dataset = Dataset(root)
    if type(episode) is not int or not 0 <= episode < len(dataset):
        raise ValueError(f"Episode must be in [0,{len(dataset)})")
    with dataset.open(episode) as item:
        if type(decision) is not int or not 0 <= decision < item.decision_count:
            raise ValueError(f"Decision must be in [0,{item.decision_count})")
        sample = next(islice(item.decisions(history_limit=1), decision, None))
        observation = sample["input"]["observation"]
        cameras = {
            k: dict(rgb=list(v["rgb"].shape), depth="depth" in v) for k, v in observation["cameras"].items()
        }
        calls = []
        for call in item.tool_calls(decision, include_results=True):
            outcome = call["outcome"]
            calls.append(
                dict(
                    id=call["call_id"],
                    parent=call["parent_call_id"],
                    tool=call["tool"],
                    span=[call["start_step"], outcome["end_step"]],
                    status=outcome["result"]["status"],
                )
            )
        actions = 0
        segments = []
        for segment in item.controller_segments(decision):
            start = segment["start_step"]
            end = segment["end_step"]
            actions += end - start
            segments.append(
                dict(
                    phase=segment["phase"],
                    call_id=segment["call_id"],
                    span=[start, end],
                    stop=segment["stop"],
                )
            )
        return dict(
            dataset=dataset.summary(),
            episode=episode,
            decision=decision,
            decision_count=item.decision_count,
            robot=item.robot,
            control_hz=item.control_hz,
            action_dim=item.action_dim,
            prior=dict(
                instruction=observation["instruction"],
                step=observation["step"],
                cameras=cameras,
                last_turn=sample["input"]["history"],
            ),
            target=sample["target"],
            after=dict(calls=calls, controller_segments=segments, actions=actions),
            episode_end=item.ending(),
        )
