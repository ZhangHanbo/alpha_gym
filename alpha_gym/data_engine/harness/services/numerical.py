"""Pure computations using caller supplied data. No environment lookup."""

import numpy as np


def numeric(name, args):
    def array(key):
        v = np.asarray(args[key], float)
        if not np.isfinite(v).all():
            raise ValueError("Nonfinite input")
        return v

    a, b = array("a"), array("b")
    if name == "vector_math":
        operations: dict = {"add": np.add, "subtract": np.subtract, "dot": np.dot, "cross": np.cross}
        value = operations[args["op"]](a, b)
    elif name == "interpolate":
        steps = args["count"]
        if type(steps) is not int or not 2 <= steps <= 1024:
            raise ValueError("Invalid waypoint count")
        value = np.linspace(a, b, steps)
    else:
        if a.shape != (4, 4) or not np.allclose(a[3], [0, 0, 0, 1]):
            raise ValueError("Expected a homogeneous transform")
        if name == "compose_pose" and b.shape == (4, 4):
            value = a @ b
        elif name == "transform_pose" and b.shape == (3,):
            value = a[:3, :3] @ b + a[:3, 3]
        else:
            raise ValueError("Incompatible coordinates")
    if not np.isfinite(value).all():
        raise ValueError("Nonfinite output")
    return dict(status="success", value=value)


def back_project(frame, pixel):
    x, y = pixel
    depth = frame["depth"]
    if not (type(x) is type(y) is int and 0 <= x < depth.shape[1] and 0 <= y < depth.shape[0]):
        raise ValueError("Invalid pixel")
    z = depth[y, x]
    if not np.isfinite(z) or z <= 0 or ("depth_valid" in frame and not frame["depth_valid"][y, x]):
        return dict(status="uncertain", reason="invalid_depth")
    ray = np.linalg.solve(frame["intrinsics"], [x + 0.5, y + 0.5, 1])
    point = frame["extrinsics"] @ np.r_[ray * z, 1]
    return dict(status="success", position=point[:3], frame=frame["frame"])
