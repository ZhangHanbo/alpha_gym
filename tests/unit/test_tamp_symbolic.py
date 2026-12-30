"""Planning regressions without a running simulator or a teacher channel."""

from types import SimpleNamespace

import pytest

from alpha_gym import resolve_case
from alpha_gym.data_engine.harness.registry import registry
from alpha_gym.data_engine.planning.regression import arguments, programs, public_goal
from alpha_gym.data_engine.planning.symbolic import Operator, Problem, SearchStats, search
from alpha_gym.data_engine.planning.tamp import normal_choices, refinements
from alpha_gym.data_engine.privileged.evaluate import evaluate_teacher


def _drawer():
    closed = frozenset({("closed", "top")})
    opened = frozenset({("opened", "top")})
    inside = frozenset({("inside", "bowl", "top")})
    return Problem(
        {"bowl": "item", "top": "drawer"},
        closed,
        inside,
        (
            Operator("open", closed, opened, closed),
            Operator("close", opened, closed, opened),
            Operator("insert", opened, inside),
        ),
    )


def test_problem_validates_types_and_renders_the_searched_domain():
    p = _drawer()
    grammar = p.pddl()
    assert "(:action insert" in grammar["domain"]
    assert "(not (closed top))" in grammar["domain"]
    assert "(:goal (and (inside bowl top)))" in grammar["problem"]
    for part in grammar.values():
        assert part.count("(") == part.count(")")
    with pytest.raises(ValueError, match="Ill-typed"):
        Problem(p.objects, p.initial, frozenset({("inside", "top", "bowl")}), p.operators)
    with pytest.raises(ValueError, match="PDDL identifier"):
        Problem({**p.objects, "bad)": "item"}, p.initial, p.goal, p.operators)


def test_lazy_binding_backtracks_geometric_prefixes_and_never_reopens_a_cycle():
    def ground(op, prefix):
        if op.name == "open":
            yield "short_pull"
            yield "long_pull"
        elif op.name == "insert":
            if prefix[-1] == "long_pull":
                yield "rim_grasp"
        else:
            pytest.fail("Should never revisit the starting state")

    stats = SearchStats()
    plans = search(_drawer(), ground, stats=stats)
    assert plans == [(("open", "insert"), ("long_pull", "rim_grasp"))]
    assert stats.queries == 3
    assert stats.infeasible == [dict(prefix=(("open", 0),), operator="insert")]
    limited = SearchStats()
    assert not search(_drawer(), ground, stats=limited, max_expansions=1)
    assert limited.exhausted_budget and not limited.queries


def test_geometric_nogoods_only_reused_under_equivalent_configurations():
    stats = SearchStats()

    def ground(op, prefix):
        if op.name == "open":
            yield from [("left", 0.05), ("right", 0.05), ("center", 0.12)]
        elif prefix[-1][1] > 0.09:
            yield "pinch"

    plans = search(
        _drawer(),
        ground,
        stats=stats,
        cache_key=lambda op, prefix: (op.name, prefix[-1][1] if prefix else None),
    )
    assert stats.cache_hits == 1 and stats.queries == 3 and len(stats.infeasible) == 1
    assert plans == [(("open", "insert"), (("center", 0.12), "pinch"))]


@pytest.mark.parametrize("profile", ["robot_rgbd", "benchmark_rgb"])
def test_inside_program_contains_only_public_instruction_arguments(profile):
    instruction = "Open the top drawer and put the bowl inside."
    env_id = "libero_classic"
    goal = public_goal(instruction, env_id)
    assert goal == "inside"
    specs = registry(env_id, profile)
    (program,) = programs(goal, profile, specs, {})
    assert program.calls == ("open", "carry")
    ctx = SimpleNamespace(obs={"instruction": instruction}, env_id=env_id)
    assert [arguments(t, ctx, program) for t in program.calls] == [
        {"object": "top drawer"},
        {"object": "bowl", "target": "open top drawer"},
    ]
    for hidden in (0.15, 0.01):
        moves = [
            dict(operator="open", slide_m=hidden),
            dict(operator="carry", relation="inside", source=hidden),
        ]
        teacher = dict(goal=goal, selected=0, alternatives=[dict(moves=moves)])
        teacher["refinement"] = refinements(teacher, instruction)
        assert list(normal_choices(teacher, profile, specs, {})) == [program]
    # Both camera modes use their own registry. Neither may synthesize a missing skill.
    assert program.profile == profile
    for required in ("open", "carry", "locate", "move_to_pose", "set_gripper"):
        assert not list(programs(goal, profile, {k: v for k, v in specs.items() if k != required}, {}))
    assert not list(programs(goal, profile, registry(env_id, profile, toolset="minimal"), {}))


def test_private_teacher_rejects_heldout_resets_before_opening_a_simulator():
    case = resolve_case("libero_classic", task="libero_goal/3", instance=0)
    with pytest.raises(ValueError, match="training"):
        evaluate_teacher(case, open_env=lambda _: pytest.fail("protected state accessed"))
    with pytest.raises(ValueError, match="trials"):
        evaluate_teacher(case, k=4)


def test_teacher_rejects_unlabelled_or_heldout_seeded_cases():
    from alpha_gym.data_engine.cases import example, validate

    heldout = example(3, 24)
    case = validate(heldout)
    for row in (None, heldout, example(3, 4)):
        with pytest.raises(ValueError, match="training"):
            evaluate_teacher(case, row=row, open_env=lambda _: pytest.fail("protected state accessed"))


def test_uncertain_dispatch_is_never_resent(monkeypatch, tmp_path):
    from alpha_gym import StepUncertainError
    from alpha_gym.data_engine.privileged import evaluate
    from alpha_gym.data_engine.util import read, rows

    class Interrupted:
        tick = 0
        env = SimpleNamespace(
            case=SimpleNamespace(env_id="dual_franka"), action_spec=SimpleNamespace(prepare=lambda x: x)
        )

        def step(self, command):
            raise StepUncertainError("Lost confirmation")

    monkeypatch.setattr(evaluate, "_franka", lambda *_: iter([("grip", [1]), ("lift", [2])]))
    with pytest.raises(StepUncertainError):
        evaluate._execute(Interrupted(), {}, tmp_path)
    assert len(list(rows(tmp_path / "dispatch.jsonl"))) == 1
    assert read(tmp_path / "uncertain.json") == {"confirmed": 0, "phase": "grip"}
    assert not (tmp_path / "confirmed.jsonl").exists()


def test_mixed_program_has_only_public_dependencies():
    from alpha_gym.data_engine.planning.ordered import PULL_AND_CARRY, pull_and_carry

    instruction = "Open the middle drawer, keep it open and then put the bowl on the plate."
    profile = "robot_rgbd"
    env = "libero_classic"
    specs = registry(env, profile)
    teacher = dict(
        selected=0,
        goal="open_then_place",
        alternatives=[{"moves": [{"operator": "open"}, {"operator": "carry", "relation": "on"}]}],
    )
    teacher["refinement"] = refinements(teacher, instruction)
    assert [p.calls for p in normal_choices(teacher, profile, specs, {})] == [
        ("open", "carry"),
        PULL_AND_CARRY,
    ]
    assert not list(normal_choices(teacher, "benchmark_rgb", registry(env, "benchmark_rgb"), {}))
    assert not list(normal_choices(teacher, profile, registry(env, profile, toolset="atomic"), {}))

    def run(height, width):
        log = []

        def act(calls):
            [call] = calls
            log.extend(calls)
            return [dict(status="success", position=[0, 0, height], measurements=dict(gripper_width_m=width))]

        session = SimpleNamespace(
            observe=lambda: dict(instruction=instruction),
            describe=lambda: dict(profile=profile),
            act=act,
            finish=lambda: None,
        )
        pull_and_carry(session)
        return log

    log = run(0.93, 0.018)
    assert tuple(c["tool"] for c in log) == PULL_AND_CARRY
    assert log[2]["arguments"]["position"] == [0, 0.055, 0.93]
    assert run(1.0, 0.018)[2]["arguments"]["position"] == [0, 0.055, 1.0]
    assert run(0.93, 0.001) == log[:-1]
