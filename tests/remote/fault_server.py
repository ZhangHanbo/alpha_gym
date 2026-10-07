"""Test-only delay after an actual PyBullet step, before the RPC reply."""

import json
import sys
import time
from pathlib import Path

from alpha_gym.remote import pybullet_server

OriginalProvider = pybullet_server.PyBulletProvider
marker = Path(sys.argv[sys.argv.index("--ready-file") + 1]).with_name("executed.jsonl")


class SlowReplyProvider(OriginalProvider):
    def step(self, values, contract, frame):
        result = super().step(values, contract, frame)
        with marker.open("a") as output:
            state = {"control_step": self.clock()[0], "physics_step": self.clock()[1]}
            output.write(json.dumps(state) + "\n")
        time.sleep(0.6)
        return result


pybullet_server.PyBulletProvider = SlowReplyProvider
pybullet_server.main()
