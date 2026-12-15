"""Environment descriptions shared by discovery, control and isolated dashboard probes."""

FRANKA = "playground.franka"
FLEXIV = "playground.flexiv"
AUTOLIFE = "playground.autolife"
CLASSIC_LIBERO = "benchmark.libero"
LIBERO = "benchmark.libero_pro"
BEHAVIOR = "benchmark.behavior_1k"
ROBOCASA = "benchmark.robocasa365"

DISPLAY = {
    FRANKA: ("Franka playground", "dual-franka", "Dual Franka Panda"),
    FLEXIV: ("Flexiv playground", "dual-flexiv", "Dual Flexiv R1 + UMI3"),
    AUTOLIFE: ("Autolife playground", "autolife", "Autolife"),
    CLASSIC_LIBERO: ("LIBERO Classic", "libero-classic-panda", "Franka Panda (LIBERO Classic)"),
    LIBERO: ("LIBERO-Pro", "libero-panda", "Franka Panda (LIBERO-Pro)"),
    BEHAVIOR: ("BEHAVIOR-1K", "r1pro", "R1Pro"),
    ROBOCASA: ("RoboCasa365", "panda-omron", "PandaOmron"),
}
_PRESET_LABELS = {
    "free_play": "Free play",
    "block_transfer": "Block transfer",
    "composition": "Pick-and-place composition",
    "t08": "T08 rearrangement",
    "mobile_push": "MobilePush",
}
_SPLIT_LABELS = {
    "train": "Training",
    "validation": "Validation",
    "test_id": "In-distribution",
    "test_composition": "Held-out compositions",
    "test_paraphrase": "Paraphrases",
    "test_semantic": "Semantic macros",
    "test_visual": "Visual shift",
}

PLAYGROUNDS = (FRANKA, FLEXIV, AUTOLIFE)
BENCHMARKS = {
    CLASSIC_LIBERO: "alpha_gym.benchmarks.libero_classic.adapter",
    LIBERO: "alpha_gym.benchmarks.libero_pro.adapter",
    BEHAVIOR: "alpha_gym.benchmarks.behavior_1k.adapter",
    ROBOCASA: "alpha_gym.benchmarks.robocasa365.adapter",
}


def choice(identifier, label, **metadata):
    return {"id": identifier, "label": label, **metadata}


def _select(name, label, choices, *, default=None):
    field = {"name": name, "label": label, "type": "select", "choices": choices, "required": True}
    if default is not None:
        field["default"] = default
    return field


def _integer(name, label, *, default=0, maximum=2**32 - 1, **metadata):
    return {
        "name": name,
        "label": label,
        "type": "integer",
        "min": 0,
        "max": maximum,
        "default": default,
        "required": True,
        **metadata,
    }


def _text(name, label):
    return {"name": name, "label": label, "type": "text", "required": True}


def _fields(env_id, task_id, programs):
    if env_id == FRANKA and task_id in {"free_play", "block_transfer", "composition"}:
        modes = [choice("position", "Joint position"), choice("velocity", "Joint velocity")]
        if task_id == "composition":
            return [
                _select("task_id", "Composition program", programs, default="train_pair_00"),
                _integer("replica_index", "Replica", maximum=49),
                _select("control_mode", "Control mode", modes, default="position"),
            ]
        fields = [
            _integer("seed", "Scene seed"),
            _select(
                "control_mode",
                "Control mode",
                [choice("cartesian", "Cartesian"), *modes],
                default="cartesian",
            ),
        ]
        if task_id == "block_transfer":
            fields.append(
                _select(
                    "direction",
                    "Direction",
                    [choice("left_to_right", "Left to right"), choice("right_to_left", "Right to left")],
                    default="left_to_right",
                )
            )
        return fields
    if env_id == AUTOLIFE and task_id == "mobile_push":
        return [_text("instance_id", "Archived task instance"), _text("archive_sha256", "Archive SHA-256")]
    if env_id == CLASSIC_LIBERO:
        return [_integer("instance", "Saved instance"), _integer("seed", "Scene seed")]
    if env_id == LIBERO:
        return [
            _select(
                "init_mode",
                "Initialization",
                [choice("saved", "Saved state"), choice("seeded", "Seeded")],
                default="saved",
            ),
            _integer("instance", "Saved instance", when={"field": "init_mode", "value": "saved"}),
            _integer("seed", "Scene seed", when={"field": "init_mode", "value": "seeded"}),
        ]
    if env_id == BEHAVIOR:
        return [
            _select(
                "split",
                "Split",
                [choice("public_test", "Public test"), choice("train", "Training")],
                default="public_test",
            ),
            _integer("instance", "Instance"),
        ]
    if env_id == ROBOCASA:
        return [
            _select(
                "split",
                "Kitchen split",
                [choice("pretrain", "Pretrain"), choice("target", "Target")],
                default="pretrain",
            ),
            _integer("seed", "Scene seed"),
        ]
    return []


def describe_task(env_id, task_id, programs=()):
    task = choice(task_id, _PRESET_LABELS.get(task_id, task_id.replace("_", " ").capitalize()))
    agent = agent_capability(env_id, task_id)
    if agent:
        task["agent"] = agent
    return {**task, "fields": _fields(env_id, task_id, programs)}


def agent_capability(env_id, task_id):
    if env_id == AUTOLIFE and task_id in {"free_play", "mobile_push"}:
        return {"available": True}
    if env_id == FRANKA and task_id in {"free_play", "block_transfer"}:
        return {"available": True, "when": {"field": "control_mode", "value": "cartesian"}}
    return None


def dashboard_catalog(env_ids, list_tasks, programs):
    """Build case descriptors in the isolated discovery interpreter.

    Upstream catalogs with dedicated interpreters supply their own IDs and labels.
    The star entry describes the options shared by every case in such a suite.
    """
    choices = [choice(task.task_id, task.task_name_en, group=_SPLIT_LABELS[task.split]) for task in programs]
    isolated = (CLASSIC_LIBERO, LIBERO, ROBOCASA)
    tasks = {env_id: [] if env_id in isolated else list_tasks(env_id) for env_id in env_ids}
    return {
        "envs": tasks,
        "display": DISPLAY,
        "tasks": {
            env_id: {
                task: describe_task(env_id, task, choices) for task in (["*"] if env_id in isolated else ids)
            }
            for env_id, ids in tasks.items()
        },
    }
