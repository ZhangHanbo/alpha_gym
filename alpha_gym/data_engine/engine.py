"""Training orchestration. Only the host opens environments or reads private evidence."""

from __future__ import annotations

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

from alpha_gym.simulations.pool.threads import configure_worker

from . import tasks
from .datasets.export import export
from .datasets.verify import verify
from .evaluation.metrics import measure
from .evaluation.report import discover
from .execution.host import attempt
from .planning import backtracking
from .util import digest, read, write


def _blocked_case(root, row, profile, toolset, transfer, resume):
    """A missing source is an unmet manifest slot, never a simulator attempt."""
    from .recording.trace import SCHEMA

    path = root / "episodes" / row["id"]
    phase = "transfer" if transfer else ("test" if row["role"] == "test_scene" else "collection")
    metadata = dict(schema=SCHEMA, row=row, profile=profile, toolset=toolset, phase=phase, producer="agent")
    failure = dict(
        case=row["id"], status="unsupported", reason="no_validated_source", error_type="Unsupported"
    )
    if resume and path.exists():
        if read(path / "metadata.json") != metadata or read(path / "failure.json") != failure:
            raise ValueError("Blocked case changed since previous run")
    else:
        path.mkdir(parents=True, exist_ok=False)
        _publish(path / "metadata.json", metadata)
        _publish(path / "failure.json", failure)
    return failure


def _collection_job(job):
    row, folder, kwargs, resume = job
    if not folder.exists() or not resume:
        result = attempt(row, folder, **kwargs)
    else:
        result = verify(folder)
        locked = backtracking.load_frozen(
            kwargs["lock"], row["task_ref"], kwargs["profile"], transfer=kwargs["transfer"]
        )
        phase = {"test_task": "transfer", "test_transfer": "transfer", "test_scene": "test"}.get(
            row["role"], "collection"
        )
        if (
            read(folder / "metadata.json")["row"] != row
            or result.get("freeze_digest") != digest(locked)
            or result["phase"] != phase
            or result["profile"] != kwargs["profile"]
        ):
            raise ValueError("Cannot resume a different release")
    return {k: v for k, v in result.items() if k != "checksums"}


def _publish(path, record):
    """Exclusive creation for run-level indexes. Sealed episodes are never reused as scratch space."""
    from .util import encode

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as out:
        out.write(encode(record) + "\n")
    return path


def _check_evidence(root, frozen, records, *, check_success=None):
    """Check real trial receipts, including failures, against the winner's summary."""
    from .tasks.kitchen_screen import screened_row

    for trial in frozen["evidence"]:
        original = trial["reset_losses"][0]["case"] if trial.get("reset_losses") else trial["case"]
        row = screened_row(
            records[original],
            trial,
            root=root,
            profile=frozen["program"]["profile"],
            toolset=frozen["toolset"],
        )
        trial = {k: v for k, v in trial.items() if k != "reset_losses"}
        if row["task_ref"] != frozen["task"] or row["role"] not in ("search", "validation"):
            raise ValueError("Evidence outside manifest")
        if trial.get("failure") == "PhysicsClockError":
            from .execution.divergence import failed_screen

            program = frozen["program"]
            for path in (root / "episodes" / row["id"]).glob("*/failure.json"):
                if digest(read(path)) != trial["receipt"]:
                    continue
                if (
                    failed_screen(path.parent, row, digest(program), program["profile"], frozen["toolset"])
                    != trial
                ):
                    raise ValueError("Invalid clock failure evidence")
                break
            else:
                raise ValueError("Missing clock failure evidence")
            continue
        for path in (root / "episodes" / row["id"]).glob("*/result.json"):
            if read(path)["digest"] != trial["receipt"]:
                continue
            result = verify(path.parent)
            audit = read(path.parent / "audit.json")
            if row["case"]["env_id"].startswith("libero") and not audit.get("cross_edition_checked"):
                raise ValueError("Freeze requires both LIBERO archives")
            if (
                result["program"] != digest(frozen["program"])
                or result["phase"] != row["role"]
                or read(path.parent / "metadata.json")["row"] != row
                or backtracking._evidence(path.parent, result, row) != trial
            ):
                raise ValueError("Invalid screening evidence")
            if check_success is not None and result["success"]:
                check_success(path.parent / "public", result["profile"])
            break
        else:
            raise ValueError("Missing validation receipt")


class DataEngine:
    """A config selects one simulator installation and observation protocol per batch."""

    def __init__(self, config=None):
        self.config = dict(config or {})
        keys = {
            "root",
            "profile",
            "toolset",
            "models",
            "managed",
            "environment",
            "families",
            "holdout",
            "transfer",
            "scenes_per_task",
            "manifest",
            "qualification",
            "workers",
            "branches",
            "run",
            "split",
            "shard",
            "frozen",
            "sources",
            "output",
        }
        if unknown := self.config.keys() - keys:
            raise ValueError(f"Unknown collection options {sorted(unknown)}")
        self.root = Path(self.config.get("root", "runs"))
        self.profile = self.config.get("profile", "robot_rgbd")
        self.toolset = self.config.get("toolset", "skills")
        models = self.config.get("models", {})
        self.options = dict(
            models=read(models) if isinstance(models, str) else models, managed=self.config.get("managed")
        )

    @classmethod
    def from_config(cls, path):
        cfg = yaml.safe_load(Path(path).read_text(encoding="utf8"))
        if not isinstance(cfg, dict):
            raise ValueError("Expected a YAML mapping")
        return cls(cfg)

    generate_tasks = staticmethod(tasks.generate_tasks)
    generate_pairs = staticmethod(tasks.generate_pairs)

    def compare_programs(
        self,
        manifest,
        environment=None,
        *,
        qualification=None,
        output=None,
        workers=None,
        stage="all",
        teachers=None,
    ):
        """Run one family using its simulator interpreter and the common paired manifest."""
        from .execution.pair_trials import compare_programs

        root = Path(output or self.root)
        return compare_programs(
            manifest,
            root,
            environment or self.config.get("environment"),
            qualification or self.config.get("qualification") or root / "qualification/qualification.json",
            workers=workers if workers is not None else self.config.get("workers", 1),
            profile=self.config.get("profile", "robot_rgbd"),
            stage=stage,
            teachers=teachers,
        )

    @staticmethod
    def audit_decisions(dataset, *, qualification=None, output=None, workers=1):
        from .evaluation.decision_audit import audit_decisions

        return audit_decisions(dataset, qualification=qualification, output=output, workers=workers)

    def generate_cases(self, selected, scenes_per_task=100, **kwargs):
        if kwargs.keys() - {"holdout", "transfer"}:
            raise ValueError("Unexpected split option")
        return tasks.generate_cases(
            selected,
            scenes_per_task,
            **{k: kwargs.get(k, self.config.get(k, ())) for k in ("holdout", "transfer")},
        )

    def qualify(self, cases, *, limit=None, evidence=None, checkpoints=None):
        result = tasks.qualify(
            cases, managed=self.options["managed"], limit=limit, evidence=evidence, checkpoints=checkpoints
        )
        self.qualification = result
        return result

    def rollout(self, row, producer_fn, *, producer="agent", output=None, recipe=None):
        return attempt(
            row,
            output or self.root / "diagnostics" / row["id"],
            phase="diagnostic",
            producer_fn=producer_fn,
            producer=producer,
            profile=self.profile,
            toolset=self.toolset,
            recipe=recipe,
            **self.options,
        )

    def search(self, cases, *, teacher="tamp", profile=None, run=None, workers=None, resume=False):
        tasks.validate_manifest(cases)
        if teacher != "tamp" or cases["scenes_per_task"] < 24:
            raise ValueError("TAMP needs 4 search and 16 validation scenes following the pilot")
        root = Path(run or self.root / "search")

        def register(path, value):
            if not resume:
                _publish(path, value)
            elif path.exists():
                if digest(read(path)) != digest(value):
                    raise ValueError("Screening manifest or qualification changed")
            else:
                write(path, value)

        mode = profile or self.profile
        references = sorted({r["task_ref"] for r in cases["records"] if r["role"] == "search"})
        if not references:
            raise ValueError("No training tasks")
        qualification = self.config.get("qualification")
        if qualification or hasattr(self, "qualification"):
            approval = read(qualification) if qualification else self.qualification
            if (
                approval["manifest_sha256"] != cases["sha256"]
                or approval["conflicts"]
                or approval["sha256"] != digest({k: v for k, v in approval.items() if k != "sha256"})
            ):
                raise ValueError("Qualification does not match this manifest or contains conflicts")
            qualification = root / "qualification.json"
            register(qualification, approval)
        register(root / "manifest.json", cases)
        results = {}
        for ref in references:
            try:
                if qualification and any(e["task"] == ref for e in approval["shortfalls"]):
                    raise ValueError("Insufficient valid search or validation scenes")
                results[ref] = backtracking.search(
                    ref,
                    root / digest(ref),
                    profile=mode,
                    budget=self.config.get("branches", 8),
                    workers=workers if workers is not None else self.config.get("workers", 1),
                    toolset=self.toolset,
                    qualification=qualification,
                    resume=resume,
                    **self.options,
                )
            except (RuntimeError, ValueError, OSError) as error:
                results[ref] = dict(status="error", reason=str(error)[:512])
            write(root / "search.json", dict(profile=mode, results=results))
        return root

    @staticmethod
    def freeze(run):
        root = Path(run)
        manifest = tasks.validate_manifest(read(root / "manifest.json"))
        records = {r["id"]: r for r in manifest["records"]}
        search = read(root / "search.json")
        locks = {}
        for ref, trial in search["results"].items():
            if trial["status"] != "frozen":
                continue
            folder = root / digest(ref)
            frozen = backtracking.load_frozen(folder / "frozen.json", ref, search["profile"])
            if digest(frozen) != trial["digest"]:
                raise ValueError("Program has changed")
            if frozen.get("approved") and read(root / "qualification.json")["sha256"] != frozen["approved"]:
                raise ValueError("Verifier qualification changed")
            _check_evidence(folder, frozen, records)
            locks[ref] = trial["digest"]
        if not locks:
            raise ValueError("No programs passed validation")
        bundle = dict(
            schema="alpha_gym.bundle/v2", profile=search["profile"], manifest=manifest["sha256"], locks=locks
        )
        return _publish(root / "bundle.json", dict(**bundle, sha256=digest(bundle)))

    def collect(self, frozen, *, split="production", workers=1, shard="0/1", resume=False, output=None):
        path = Path(frozen)
        bundle = read(path)
        manifest = tasks.validate_manifest(read(path.parent / "manifest.json"))
        if (
            bundle.pop("sha256") != digest(bundle)
            or bundle["schema"] != "alpha_gym.bundle/v2"
            or bundle["manifest"] != manifest["sha256"]
        ):
            raise ValueError("Invalid frozen bundle")
        profile = bundle["profile"]
        if self.config.get("profile", profile) != profile:
            raise ValueError("Profile differs from frozen program")
        self.profile = profile
        part, total = map(int, shard.split("/"))
        if (
            not 0 <= part < total
            or workers < 1
            or split not in ("production", "pilot", "test_task", "test_transfer", "test_scene")
        ):
            raise ValueError("Invalid split, workers or shard")
        rows = [r for r in manifest["records"] if r["role"] == split][part::total]
        if not rows or (workers > 1 and any(r["case"]["env_id"] == "behavior_1k" for r in rows)):
            raise ValueError("Empty shard or multiple writers to Isaac")
        root = Path(output or self.root / split)
        stamp = root / "splits" / f"{split}-{part}-{total}.json"
        record = dict(bundle=digest(bundle), cases=rows)
        if not resume or not stamp.exists():
            _publish(stamp, record)
        elif read(stamp) != record:
            raise ValueError("Shard changed")
        jobs = []
        results = []
        transfer = split in ("test_task", "test_transfer")
        for row in rows:
            ref = row["task_ref"]
            source = self.config.get("sources", {}).get(ref) if transfer else ref
            if source not in bundle["locks"]:
                results.append(_blocked_case(root, row, profile, self.toolset, transfer, resume))
                continue
            lock = path.parent / digest(source) / "frozen.json"
            if read(lock)["digest"] != bundle["locks"][source]:
                raise ValueError("Program changed after freeze")
            jobs.append(
                (
                    row,
                    root / "episodes" / row["id"],
                    dict(lock=lock, profile=profile, transfer=transfer, **self.options),
                    resume,
                )
            )
        if workers == 1:
            results.extend(map(_collection_job, jobs))
        else:
            with ProcessPoolExecutor(
                max_workers=workers, mp_context=mp.get_context("spawn"), initializer=configure_worker
            ) as pool:
                results.extend(pool.map(_collection_job, jobs))
        write(root / "reports" / stamp.name, results)
        return root

    @staticmethod
    def verify(dataset):
        paths = discover([dataset])
        if not paths:
            raise ValueError("No episodes")
        for folder in paths:
            verify(folder)
        return {"verified": len(paths)}

    @staticmethod
    def report(dataset, *, output=None, teacher_roots=()):
        return measure(discover([dataset]), output=output, teacher_roots=teacher_roots)

    def export(
        self,
        dataset,
        view="agent_tool_call",
        *,
        output=None,
        diagnostic=False,
        publish=False,
        teacher_roots=(),
        evidence=(),
    ):
        return export(
            discover([dataset]),
            output or Path(dataset) / "exports" / view,
            view,
            self.profile,
            diagnostic=diagnostic,
            publish=publish,
            teacher_roots=teacher_roots,
            evidence=discover(evidence),
        )
