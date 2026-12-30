"""Local inspection of actual RUA targets. No directory listing, filesystem routes or writes."""

from __future__ import annotations

import argparse
import io
import json
import re
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from alpha_gym.data_engine.recording.records import content_hash
from alpha_gym.data_engine.rua.archive import Episode
from alpha_gym.data_engine.rua.corpus import _metadata, _read_group
from alpha_gym.data_engine.rua.dataset import Dataset
from alpha_gym.data_engine.rua.private_store import TeacherDataset
from alpha_gym.data_engine.tasks.restock import REFERENCE as RESTOCK
from alpha_gym.data_engine.tasks.service import REFERENCE as SERVICE
from alpha_gym.data_engine.util import digest, file_hash, read

SITE = Path(__file__).with_name("review_site")
LONG_TASKS = (SERVICE, RESTOCK)
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/review.js": ("review.js", "text/javascript; charset=utf-8"),
    "/review.css": ("review.css", "text/css; charset=utf-8"),
}
ROUTE = re.compile(r"/v1/([a-f0-9]{32})/(student|expert|frame/(\d{1,7})/(\d{1,2}))")


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def _public(ep):
    decisions = []
    tools = None
    for sample in ep.decisions(history_limit=3):
        if tools is None:
            tools = sample["input"]["tools"]
        obs = sample["input"]["observation"]
        decisions.append(
            dict(
                id=sample["decision_id"],
                step=obs["step"],
                target=sample["target"],
                cameras=[dict(name=name, depth="depth" in v) for name, v in obs["cameras"].items()],
                proprioception=obs["proprioception"],
                recent=sample["input"]["history"],
            )
        )
    actions: list[list[float]] = []
    windows = []
    for chunk in ep.action_windows(size=16):
        if chunk["step"] != len(actions):
            raise ValueError("Missing public action")
        windows.append(dict(start=chunk["step"], size=len(chunk["target"]), segment=chunk["segment_id"]))
        actions.extend(chunk["target"].tolist())
    if len(actions) != len(ep):
        raise ValueError("Incomplete public stream")
    return dict(
        actor="student",
        hz=ep.control_hz,
        contract=ep.contract,
        tools=tools,
        calls=list(ep.tool_calls(include_results=True)),
        segments=list(ep.controller_segments()),
        decisions=decisions,
        actions=actions,
        windows=windows,
    )


def _expert(dataset, index):
    options = dict(rank=index, workers=len(dataset))
    context = next(dataset.samples("context", **options))
    actions: list[list[float]] = []
    phases: list[dict] = []
    for step in dataset.samples("actions", **options):
        phase = step["input"]["phase"]
        if not phases or phase != phases[-1]["phase"]:
            phases.append(dict(phase=phase, start_step=len(actions)))
        actions.append(step["target"].tolist())
        phases[-1]["end_step"] = len(actions)
    # Never send simulator state arrays, reset IDs or storage paths to the browser.
    return dict(
        actor="expert",
        goal=context["input"]["goal"],
        target=context["target"],
        segments=phases,
        actions=actions,
    )


def _sealed(pointer):
    doc = read(pointer)
    if doc.pop("sha256") != digest(doc):
        raise ValueError("Invalid review index")
    return doc


def _same_teacher(original, selected):
    return content_hash(original) == content_hash(selected)


def _selection(root, doc, name="strict"):
    """Join a host-only screening receipt without putting resets or private paths on the wire."""
    receipt = root / name / "selection.json"
    if not receipt.is_file():
        return {}
    directory = receipt.parent / "corpus"
    if receipt.resolve() != receipt or directory.resolve() != directory:
        raise ValueError("Indirect selection")
    proof = _sealed(receipt)
    if name == "screened":
        original = _sealed(root / "strict/selection.json")
        if any(proof[k] != original[k] for k in ("audit", "replay", "attempts", "paired")) or proof[
            "contact_report"
        ] != file_hash(root / "contacts-all.json"):
            raise ValueError("Contact selection does not match the strict review")
    if (
        proof["schema"] != "alpha_gym.rua.long_selection/v1"
        or proof["wheel"] != doc["wheel"]
        or proof["corpus"] != file_hash(directory / "manifest.json")
        or proof["attempts"] != len(proof["decisions"])
    ):
        raise ValueError("Unrelated selection report")
    manifest = _metadata(directory)
    if not manifest["pairs_only"]:
        raise ValueError("Expected paired selection")
    entries = {}
    for group, summary in manifest["groups"].items():
        if not summary["paired"]:
            continue
        public, teachers = _read_group(directory, group, summary, True)
        for i, row in enumerate(teachers._items):
            key = public.profile, row["task"], row["reset"]
            if key in entries:
                raise ValueError("Repeated strict sample")
            entries[key] = public._items[teachers.public_index(i)]["sha256"], teachers.root / row["file"]
    if len(entries) != proof["selected"]:
        raise ValueError("Incorrect strict count")
    marks = {}
    attempts = set()
    for record in proof["decisions"]:
        slot = record["profile"], record["task"], record["slot"]
        if (
            slot in attempts
            or record["task"] not in LONG_TASKS
            or type(record["slot"]) is not int
            or type(record["paired"]) is not bool
            or type(record["admitted"]) is not bool
        ):
            raise ValueError("Invalid strict attempt")
        attempts.add(slot)
        if not record["paired"]:
            if record["admitted"]:
                raise ValueError("Unpaired strict sample")
            continue
        key = record["profile"], record["task"], record["reset"]
        sample = entries.pop(key, None)
        if (
            key in marks
            or record["admitted"] != (sample is not None)
            or bool(sample) == bool(record["excluded_by"])
        ):
            raise ValueError("Inconsistent strict membership")
        marks[key] = record["slot"], sample
    if entries or len(marks) != proof["paired"]:
        raise ValueError("Incomplete strict membership")
    return marks


class Snapshot:
    def __init__(self, root, doc, *, reference=None):
        archived = doc is None
        if archived:
            self.root = root
            key = file_hash(root / "manifest.json")
        elif reference is None:
            key = doc["snapshot"]
            if doc["schema"] != "alpha_gym.rua.review/v1" or not re.fullmatch("[0-9a-f]{64}", key):
                raise ValueError("Invalid snapshot")
            self.root = root / "snapshots" / key
            if self.root.resolve() != self.root or file_hash(self.root / "manifest.json") != doc["manifest"]:
                raise ValueError("Stale snapshot")
        else:
            self.root = Path(reference).resolve(strict=True)
            if str(self.root) != doc["root"]:
                raise ValueError("Reference dataset does not match the inspection index")
            key = file_hash(self.root / "manifest.json")
        manifest = _metadata(self.root)
        if not manifest["pairs_only"]:
            raise ValueError("Expected paired records")
        self.bindings: dict[str, tuple[Dataset, int, TeacherDataset, int]] = {}
        self.archives: dict[str, Path] = {}
        records = [] if archived else doc["records"]
        tasks = {(r["profile"], r["task"], r["reset"]): r for r in records}
        marks = _selection(root, doc) if not archived and reference is None else {}
        # Independent selectors publish by atomic rename. A smaller contact
        # subset can finish before its baseline. Until both have arrived
        # serve the unlabelled snapshot, never a provisional admission.
        screened = _selection(root, doc, "screened") if marks else {}
        if screened and screened.keys() != marks.keys():
            raise ValueError("Mismatched contact cohort")
        rows = []
        totals = dict(pairs=0, decisions=0, segments=0, public_steps=0, expert_steps=0, observations=0)
        attempts = 0
        for group, info in manifest["groups"].items():
            attempts += info["attempts"]
            if not info["paired"]:
                continue
            public = self.root / "public" / group
            private = self.root / "private" / group
            learner, teacher = _read_group(self.root, group, info, True)
            for i, pair in enumerate(teacher._items):
                identity = learner.profile, pair["task"], pair["reset"]
                pid = teacher.public_index(i)
                if pid is None:
                    raise ValueError("Missing public episode")
                item = learner._items[pid]
                if archived:
                    with learner.open(pid) as episode:
                        record = dict(
                            id=digest([group, item["sha256"]])[:32],
                            task=pair["task"],
                            profile=learner.profile,
                            instruction=episode.instruction,
                            steps=item["steps"],
                            teacher_steps=pair["steps"],
                            seed=None,
                            slot="",
                        )
                else:
                    record = tasks.pop(identity)
                rid = record["id"]
                if rid in self.bindings or not re.fullmatch("[0-9a-f]{32}", rid):
                    raise ValueError("Invalid episode mapping")
                if (
                    record["steps"] != item["steps"]
                    or record["teacher_steps"] != pair["steps"]
                    or record.get("public_index", pid) != pid
                    or record.get("teacher_index", i) != i
                ):
                    raise ValueError("Inconsistent inspection record")
                totals["pairs"] += 1
                totals["public_steps"] += item["steps"]
                totals["observations"] += item["steps"] + 1
                totals["expert_steps"] += pair["steps"]
                for name in ("segments", "decisions"):
                    totals[name] += item[name]
                self.bindings[rid] = (learner, pid, teacher, i)
                self.archives[rid] = public / item["file"]
                row = {
                    k: record[k]
                    for k in (
                        "id",
                        "profile",
                        "task",
                        "instruction",
                        "steps",
                        "teacher_steps",
                        "seed",
                        "slot",
                    )
                }
                for name, membership in (("strict", marks), ("screened", screened)):
                    if identity not in membership:
                        continue
                    slot, admitted = membership.pop(identity)
                    if int(record["slot"]) != slot or (
                        admitted
                        and (
                            item["sha256"] != admitted[0]
                            or not _same_teacher(private / pair["file"], admitted[1])
                        )
                    ):
                        raise ValueError("Different strict episode")
                    row[name] = admitted is not None
                if row.get("screened") and not row.get("strict"):
                    raise ValueError("Contact selection cannot admit a rejected sample")
                rows.append(
                    dict(
                        **row,
                        public_index=pid,
                        teacher_index=i,
                        public_file=item["file"],
                        teacher_file=pair["file"],
                        group=group,
                        after_failure=record.get("after_failure", []),
                        teacher_attempt_steps=record.get("teacher_attempt_steps"),
                    )
                )
        if tasks or marks or screened or (not archived and len(rows) != len(records)):
            raise ValueError("Missing episode mapping")
        if not archived and reference is None and (doc["alignment"] != totals or doc["attempts"] != attempts):
            raise ValueError("Inconsistent inspection counts")
        self.index = dict(
            snapshot=key,
            wheel=None if archived else doc.get("wheel"),
            archived=archived,
            reference=reference is not None,
            attempts=attempts,
            alignment=totals,
            omitted=0 if archived else len(doc.get("omitted", [])),
            records=rows,
        )

    def fetch(self, rid, kind):
        dataset, index, teacher, expert_index = self.bindings[rid]
        if kind == "expert":
            return _json(_expert(teacher, expert_index))
        if kind != "student":
            raise KeyError(kind)
        with dataset.open(index) as ep:
            return _json(_public(ep))


class _Frames:
    """One public episode per local server. A changed file must pass Dataset.open again."""

    def __init__(self):
        self.lock = Lock()
        self.key: tuple | None = None
        self.episode: Episode | None = None
        self.tick = -1
        self.images: tuple = ()

    def _clear(self):
        if self.episode is not None:
            self.episode.close()
        self.episode = self.key = None
        self.tick, self.images = -1, ()

    def close(self):
        with self.lock:
            self._clear()

    def png(self, snapshot, rid, step, camera):
        from PIL import Image

        dataset, index, _, _ = snapshot.bindings[rid]
        with self.lock:
            stat = snapshot.archives[rid].lstat()
            key = (dataset, index, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            if self.episode is None or key != self.key:
                self._clear()
                self.episode = dataset.open(index)
                self.key = key
            if step != self.tick:
                views = self.episode.observation(step)["cameras"]
                self.images = tuple(v["rgb"] for v in views.values())
                self.tick = step
            rgb = self.images[camera]
        # observation() returns detached arrays. Concurrent PNG encoders can
        # finish while the next request advances the archive's block reader.
        image = io.BytesIO()
        Image.fromarray(rgb).save(image, format="PNG", compress_level=1)
        return image.getvalue()


class Review:
    def __init__(self, root, port, reference=None, reference_dashboard=8793):
        self.root = Path(root).resolve(strict=True)
        self.port = port
        self.reference_port = reference_dashboard
        self.reference = (
            Snapshot(self.root, _sealed(self.root / "long-index.json"), reference=reference)
            if reference is not None
            else None
        )
        self.revision = None
        self.lock = Lock()
        self.current = self.load()

    def load(self):
        with self.lock:
            pointer = self.root / "current.json"
            archived = not pointer.exists() and (self.root / "manifest.json").is_file()
            files = [self.root / "manifest.json" if archived else pointer]
            for name in ("strict", "screened"):
                selection = self.root / name / "selection.json"
                if not selection.exists():
                    break
                files += [selection, selection.parent / "corpus/manifest.json"]
                if name == "screened":
                    files.append(self.root / "contacts-all.json")
            revision = tuple((stat.st_ino, stat.st_mtime_ns) for stat in (f.stat() for f in files))
            if revision != self.revision:
                self.current = Snapshot(self.root, None if archived else _sealed(pointer))
                self.revision = revision
            return self.current


@lru_cache(maxsize=6)
def _sample(snapshot, rid, kind):
    return snapshot.fetch(rid, kind)


class Handler(BaseHTTPRequestHandler):
    server: Server

    def log_message(self, *args):
        pass

    def _respond(self, code, content, kind="text/plain; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'",
        )
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        try:
            self._dispatch()
        except (BrokenPipeError, ConnectionResetError):
            return
        except (OSError, KeyError, IndexError, TypeError, ValueError, RuntimeError):
            self._respond(422, b"Unavailable or invalid record")

    def _dispatch(self):
        if self.headers.get("Host") != f"127.0.0.1:{self.server.server_port}":
            return self._respond(403, b"Loopback only")
        path = urlsplit(self.path).path
        if path in STATIC:
            file, mime = STATIC[path]
            return self._respond(200, (SITE / file).read_bytes(), mime)
        if self.headers.get("Sec-Fetch-Site") not in (None, "same-origin", "none"):
            return self._respond(403, b"Local review only")
        review = self.server.review
        if path.startswith("/long/"):
            if review.reference is None:
                return self._respond(404, b"Reference not configured")
            data, port = review.reference, review.reference_port
            path = path.removeprefix("/long")
        else:
            data, port = review.load(), review.port
        mime = "application/json; charset=utf-8"
        if path == "/v1/index":
            payload = dict(
                **data.index,
                dashboard=port,
                hasReference=review.reference is not None,
                cohort="reference" if data.index["reference"] else self.server.cohort,
            )
            return self._respond(200, _json(payload), mime)
        match = ROUTE.fullmatch(path)
        if not match:
            return self._respond(404, b"Not found")
        rid, kind, step, camera = match.groups()
        if step is not None:
            return self._respond(200, self.server.frames.png(data, rid, int(step), int(camera)), "image/png")
        if kind == "expert" and self.headers.get("X-RUA-View") != "expert":
            return self._respond(403, b"Expert inspection requires explicit selection")
        return self._respond(200, _sample(data, rid, kind), mime)


class Server(ThreadingHTTPServer):
    def __init__(
        self, root, port=8792, dashboard=8791, reference=None, reference_dashboard=8793, *, cohort="current"
    ):
        self.cohort = cohort
        self.review = Review(root, dashboard, reference, reference_dashboard)
        self.frames = _Frames()
        super().__init__(("127.0.0.1", port), Handler)

    def server_close(self):
        super().server_close()
        self.frames.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--port", type=int, default=8792)
    cli.add_argument("--dashboard", type=int, default=8791)
    cli.add_argument("--reference", type=Path, help="Separate verified long-horizon reference corpus")
    cli.add_argument("--reference-dashboard", type=int, default=8793)
    cli.add_argument(
        "--cohort",
        choices=("current", "fixed", "development"),
        default="current",
        help="Label the displayed sample population. Does not alter selection or eligibility.",
    )
    with Server(**vars(cli.parse_args())) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        server.serve_forever()
