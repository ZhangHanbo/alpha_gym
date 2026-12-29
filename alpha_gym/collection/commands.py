"""Config-driven commands alongside the original pilot CLI."""

import argparse
from pathlib import Path

from .engine import DataEngine, _publish
from .evaluation.report import discover
from .util import encode, read, write

MODES = (
    "generate-pairs",
    "compare-programs",
    "audit-decisions",
    "compare",
    "readiness",
    "generate",
    "qualify",
    "freeze",
    "metrics",
    "failures",
    "teacher",
    "derive",
)


def main(argv):
    parser = argparse.ArgumentParser(prog="alpha-gym-data")
    modes = parser.add_subparsers(dest="command", required=True)
    for name in (*MODES, "search", "collect"):
        p = modes.add_parser(name)
        p.add_argument("--output", type=Path)
        if name in ("generate", "search", "collect", "qualify"):
            p.add_argument("--config", required=name != "qualify")
        if name in ("qualify", "teacher", "search"):
            p.add_argument("--manifest", type=Path, required=name != "search")
        if name == "qualify":
            p.add_argument("--limit", type=int)
            p.add_argument("--evidence", type=Path)
        if name == "teacher":
            p.add_argument("--case", required=True)
            p.add_argument("--k", type=int, default=3)
        if name == "freeze":
            p.add_argument("--run", type=Path, required=True)
        if name in ("metrics", "failures", "derive"):
            p.add_argument("dataset", type=Path)
        if name in ("compare-programs", "audit-decisions"):
            p.add_argument("dataset", type=Path)
            p.add_argument("--qualification", type=Path)
            p.add_argument("--workers", type=int, default=1)
        if name == "compare-programs":
            p.add_argument("--environment", choices=("dual_franka", "libero_classic"), required=True)
            p.add_argument("--teachers", type=Path)
            p.add_argument("--stage", choices=("all", "develop", "evaluate"), default="all")
        if name == "compare":
            p.add_argument("baseline", type=Path)
            p.add_argument("candidate", type=Path)
            p.add_argument("--baseline-times", type=Path)
            p.add_argument("--candidate-times", type=Path)
            p.add_argument("--manifest", type=Path)
        if name == "readiness":
            p.add_argument("roots", type=Path, nargs="+")
            p.add_argument("--require-all", action="store_true")
            p.add_argument("--teachers", type=Path, action="append", default=[])
        if name == "metrics":
            p.add_argument("--index", type=Path)
            p.add_argument("--teachers", type=Path, action="append", default=[])
        if name == "collect":
            p.add_argument("--resume", action="store_true")
            p.add_argument("--shard")
        if name in ("search", "collect"):
            p.add_argument("--workers", type=int)
    a = parser.parse_args(argv)
    engine = DataEngine.from_config(a.config) if getattr(a, "config", None) else DataEngine()
    cfg = engine.config
    code = 0
    if a.command == "generate-pairs":
        manifest = engine.generate_pairs()
        path = _publish(a.output or engine.root / "manifest.json", manifest)
        result = dict(manifest=str(path), cases=len(manifest["records"]), sha256=manifest["sha256"])
    elif a.command == "compare-programs":
        path = engine.compare_programs(
            read(a.dataset / "manifest.json"),
            a.environment,
            qualification=a.qualification or a.dataset / "qualification/qualification.json",
            output=a.output or a.dataset,
            workers=a.workers,
            stage=a.stage,
            teachers=a.teachers,
        )
        result = dict(run=str(path), stage=a.stage)
    elif a.command == "audit-decisions":
        path = a.output or a.dataset / "reports/audit.json"
        report = engine.audit_decisions(
            a.dataset, qualification=a.qualification, output=path, workers=a.workers
        )
        result = dict(report=str(path), **report["coverage"])
        code = int(bool(result["errors"] or result["missing"]))
    elif a.command == "generate":
        selected = engine.generate_tasks(cfg["environment"], cfg.get("families"))
        manifest = engine.generate_cases(selected, cfg.get("scenes_per_task", 100))
        path = _publish(Path(a.output or cfg.get("manifest", engine.root / "cases.json")), manifest)
        result = dict(
            manifest=str(path),
            cases=len(manifest["records"]),
            tasks=len(selected),
            shortfalls=manifest["shortfalls"],
        )
    elif a.command == "qualify":
        data = engine.qualify(
            read(a.manifest), limit=a.limit, evidence=read(a.evidence) if a.evidence else None
        )
        path = _publish(a.output or a.manifest.with_name("qualification.json"), data)
        result = dict(
            path=str(path), counts=data["counts"], untested=data["untested"], shortfalls=data["shortfalls"]
        )
        code = int(any(r["status"] != "valid" for r in data["records"]))
    elif a.command == "search":
        manifest = read(a.manifest or cfg.get("manifest", engine.root / "cases.json"))
        run = engine.search(manifest, run=a.output or cfg.get("run"), workers=a.workers)
        result = read(run / "search.json")
        code = int(any(r["status"] != "frozen" for r in result["results"].values()))
    elif a.command == "freeze":
        result = dict(bundle=str(engine.freeze(a.run)))
    elif a.command == "collect":
        split = cfg.get("split", "production")
        shard = a.shard or cfg.get("shard", "0/1")
        path = engine.collect(
            cfg.get("frozen", engine.root / "search/bundle.json"),
            workers=a.workers if a.workers is not None else cfg.get("workers", 1),
            split=split,
            shard=shard,
            resume=a.resume,
            output=a.output or cfg.get("output"),
        )
        records = read(path / "reports" / (split + "-" + shard.replace("/", "-") + ".json"))
        result = dict(dataset=str(path), records=records)
        code = int(any(r["status"] in ("error", "unsupported") for r in records))
    elif a.command == "teacher":
        from .cases import validate
        from .privileged.evaluate import evaluate_teacher
        from .tasks import validate_manifest

        manifest = validate_manifest(read(a.manifest))
        row = next((r for r in manifest["records"] if r["id"] == a.case), None)
        if not row or row["role"] not in ("pilot", "search", "validation"):
            raise ValueError("Expected a training case")
        result = evaluate_teacher(
            validate(row), k=a.k, row=row, directory=a.output or engine.root / "teachers" / a.case
        )
    else:
        if a.command == "compare":
            from .evaluation.comparison import compare

            result = compare(
                a.baseline,
                a.candidate,
                baseline_times=read(a.baseline_times) if a.baseline_times else None,
                candidate_times=read(a.candidate_times) if a.candidate_times else None,
                manifest=read(a.manifest) if a.manifest else None,
            )
        elif a.command == "readiness":
            from .evaluation.readiness import readiness

            result = readiness(discover(a.roots), teacher_roots=a.teachers)
            code = int(a.require_all and result["ready"] != result["total"])
        elif a.command == "metrics":
            result = engine.report(a.dataset, output=a.index, teacher_roots=a.teachers)
        elif a.command == "failures":
            from .failures import failure_index

            result = failure_index(discover([a.dataset]))
        else:
            from .failures import derive

            result = derive(a.dataset)
        if a.output:
            write(a.output, result)
            return code
    print(encode(result))
    return code
