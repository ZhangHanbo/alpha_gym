"""Run in the pinned BEHAVIOR Python. Uses the BDDL knowledge base, never starts Isaac."""

from __future__ import annotations

import hashlib
import json
from importlib import import_module


def build():
    kb = import_module("bddl.knowledge_base").KnowledgeBase(verbose=False)
    scenes = sorted(s.name for s in kb.all_scenes())
    matches = {task.name: sorted(s.name for s in task.matched_scenes) for task in kb.all_tasks()}
    if not matches or len(matches) != len(kb.all_tasks()) or len(set(scenes)) != len(scenes):
        raise ValueError("Unexpected task or scene identity")
    conditions = import_module("bddl.activity").Conditions
    goals = {}
    for name in sorted(matches):
        problem = conditions(name.removesuffix("-0"), 0, "behavior-1k")
        encoded = json.dumps(problem.parsed_goal_conditions, separators=(",", ":")).encode()
        goals[name] = hashlib.sha256(encoded).hexdigest()
    return dict(scenes=scenes, matches=matches, goals=goals)


if __name__ == "__main__":
    print(json.dumps(build(), sort_keys=True, separators=(",", ":")))
