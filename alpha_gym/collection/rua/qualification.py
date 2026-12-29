"""Independent reference and adversarial traces for authored training curricula."""

from __future__ import annotations

from pathlib import Path

from ..cases import validate
from ..privileged.evaluate import evaluate_teacher
from ..tasks.language import VERIFIER as LANGUAGE
from ..util import write


def service_examples():
    """Specify the requested procedure independently of the scene recipe and the private planner."""
    return _examples(("red", "green", "blue", "yellow"), ("cyan", "violet", "plate"), drawer=False)


def restock_examples():
    """The terminal close must follow all three complete routes."""
    return _examples(
        ("red", "green", "blue", "yellow", "cyan", "purple"), ("near", "middle", "far"), drawer=True
    )


def _examples(checkpoints, bins, *, drawer):
    bowls = ("first", "second", "third")
    stations = (*checkpoints, *bins)
    effects = [
        (item, station) for item, end in zip(bowls, bins, strict=True) for station in (*checkpoints, end)
    ]
    length = len(checkpoints) + 1
    if drawer:
        effects.append(("drawer", "closed"))

    def frames(events):
        placed = {}
        result = []
        for event in [None, *events]:
            if event is not None:
                placed[event[0]] = event[1]
            facts = {
                "safe": True,
                "native": placed.get("drawer") == "closed" if drawer else placed.get("third") == "plate",
            }
            for b in bowls:
                facts[f"intact({b})"] = True
                for s in stations:
                    facts[f"on({b},{s})"] = placed.get(b) == s
            result.append(facts)
        return result

    penetration = frames(effects)
    penetration[5]["safe"] = False
    return {
        "reference": frames(effects),
        "alternative": frames([None, *effects[:4], None, None, *effects[4:]]),
        "noop": frames([None, None]),
        "reset": frames([]),
        "near_miss_1": frames([*effects[:2], *effects[3:]]),
        "near_miss_2": frames([*effects[length : 2 * length], *effects[:length], *effects[2 * length :]]),
        "transient": frames([*effects, ("first", "red")]),
        "penetration": penetration,
    }


def language_examples():
    reset = dict(native=False, aligned=True, safe=True)
    reached = dict(reset, native=True)
    return {
        "reference": [reset, reached],
        "alternative": [reset, reset, reached],
        "noop": [reset, reset],
        "reset": [reset],
        "near_miss_1": [reset, dict(reached, aligned=False)],
        "near_miss_2": [reset, dict(reset, aligned=False), reached],
        "transient": [reset, reached, reset],
        "penetration": [reset, dict(reset, safe=False), reached],
    }


def qualify_curriculum(engine, manifest, run: Path):
    """Require reset checks, independently labeled traces and exact replay before screening."""
    tasks = manifest["tasks"]
    suites = {
        "three_place_service/v1": service_examples,
        "spice_restock/v1": restock_examples,
        LANGUAGE: language_examples,
    }
    if len(tasks) != 1 or tasks[0]["verifier"] not in suites:
        raise ValueError("For generated tasks provide a bundle with independent verifier qualification")
    examples = suites[tasks[0]["verifier"]]()
    write(run / "verifier_examples.json", examples)
    evidence = {}
    for row in manifest["records"]:
        if row["role"] != "pilot":
            continue
        target = run / "qualification_teacher" / row["id"]
        evaluation = evaluate_teacher(validate(row), row=row, directory=target, k=1)
        if evaluation["success"]:
            evidence[row["id"]] = {"teacher": str(target), "examples": examples}
            break
        if evaluation["status"] not in ("failed", "no_witness"):
            raise RuntimeError(f"Physical qualification failed for {row['id']} ({evaluation['status']})")
    if not evidence:
        raise RuntimeError("No replay candidate solved a training pilot")
    report = engine.qualify(manifest, evidence=evidence, checkpoints=run / "reset_checks")
    write(run / "qualification_report.json", report)
    if (
        report["conflicts"]
        or report["shortfalls"]
        or not all(r["verifier_valid"] for r in report["records"] if r["role"] in ("search", "validation"))
    ):
        raise RuntimeError(f"Curriculum qualification failed. Inspect {run / 'qualification_report.json'}")
