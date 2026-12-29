"""Private episode-local physical evidence shared by the two manipulation curricula."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from ..verification import Verifier


def confirmation(metrics):
    """Host-only progress and contact evidence for expert replay and horizon audits."""
    return dict(
        completed=metrics["verified_operations"],
        verdict=metrics["training_task"],
        native=metrics["native_success"],
        supported=sorted(key for key, value in metrics["facts"].items() if value and key.startswith("on(")),
    )


class Handoffs:
    plate: int | None = None

    def __init__(self, env, task):
        self.env, self.task = env, task

    def __getattr__(self, key):
        return getattr(self.env, key)

    def _begin(self):
        self.verifier = Verifier(self.task)
        self.lifted = set()
        self.released = {}
        self.transitions = []

    def _project(self, obs):
        return {**obs, "instruction": self.task["instruction"]}

    def observe(self):
        return self._project(self.env.observe())

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        return self._project(obs), reward, term, trunc, self._check(info)

    def _check(self, info):
        d = self.data
        contacts: dict[int, set[int]] = {i: set() for i in self.bodies.values()}
        safe = True
        for contact in d.contact[: d.ncon]:
            a, b = self.model.geom_bodyid[contact.geom1], self.model.geom_bodyid[contact.geom2]
            if a in contacts:
                contacts[a].add(b)
            if b in contacts:
                contacts[b].add(a)
            safe &= bool(contact.dist >= -0.01)
        facts = {"native": bool(info["success"]), "safe": safe}
        for name, idx in self.bodies.items():
            p = d.xpos[idx]
            facts[f"intact({name})"] = bool(np.isfinite(p).all() and p[2] > self.floor[name] - 0.045)
            touching = contacts[idx]
            held = bool(touching & self.fingers)
            if held and p[2] > self.floor[name] + 0.048 and self.table not in touching:
                self.lifted.add(name)
                self.released.pop(name, None)
            support = self.plate if self.plate in touching else self.table
            if not held and support in touching and name in self.lifted:
                self.lifted.remove(name)
                self.released[name] = p.copy()
            stable = (
                not held
                and support in touching
                and name in self.released
                and np.linalg.norm(self.released[name] - p) < 0.035
                and d.xmat[idx, 8] > 0.93
            )
            locations = self.centres if self.plate is None else {**self.centres, "plate": d.xpos[self.plate]}
            for station, xyz in locations.items():
                facts[f"on({name},{station})"] = bool(
                    stable
                    and (station == "plate") == (support == self.plate)
                    and np.linalg.norm(p[:2] - xyz[:2]) < 0.039
                )
        before = self.verifier.index
        verdict = self.verifier.check(facts)
        if before != self.verifier.index:
            self.transitions.append(info["control_step"])
        metrics = dict(
            native_success=facts["native"],
            training_task=asdict(verdict),
            facts=facts,
            verified_operations=self.verifier.index,
            transition_steps=list(self.transitions),
        )
        return {**info, "success": verdict.success, "native_metrics": metrics}
