"""Local Data Engine endpoints. Only server-issued IDs cross the HTTP boundary."""

from __future__ import annotations

import re
from http import HTTPStatus
from threading import Lock
from urllib.parse import parse_qs

_ID = r"([a-zA-Z0-9_-]{1,128})"
_INDEX = r"([0-9]{1,10})"
_EPISODE = re.compile(rf"episodes/{_ID}(?:/(schema|verify|steps|samples)(?:/{_INDEX})?)?")
_FRAME = re.compile(rf"episodes/{_ID}/frames/{_INDEX}/(rgb|depth|cloud|mask)")
_INVENTORY = re.compile(rf"(episodes|groups)/{_ID}/files")
_FILE = re.compile(rf"files/{_ID}(?:/(records)|/arrays/{_ID}(/preview)?)?")
_REPLAY = re.compile(rf"replays/{_ID}(?:/(command)|/frames/{_INDEX})?")


def _query(query, *allowed):
    # Python 3.10's strict parser treats an absent query as a malformed field.
    if query == "":
        return {}
    fields = parse_qs(query, strict_parsing=True, keep_blank_values=True, max_num_fields=8, errors="strict")
    if fields.keys() - set(allowed) or any(len(v) != 1 for v in fields.values()):
        raise ValueError("Unexpected query parameter.")
    return {k: v[0] for k, v in fields.items()}


def _flag(value):
    if value not in (None, "0", "1"):
        raise ValueError("Expected a boolean flag.")
    return value == "1"


def _camera(params):
    camera = params.get("camera", "")
    if not re.fullmatch(_ID, camera):
        raise ValueError("Invalid camera name.")
    return camera


class DataAPI:
    def __init__(self, root, runtime):
        self.root = root
        self.runtime = runtime
        self._lock = Lock()
        self.catalog = self.replays = self.files = None

    def close(self):
        if self.replays is not None:
            self.replays.close()

    def handle(self, handler, path, query):
        # The legacy recordings-only server runs under python -S.
        with self._lock:
            if self.catalog is None:
                from alpha_gym.dashboard.data_catalog import DataCatalog
                from alpha_gym.dashboard.data_files import DataFiles
                from alpha_gym.dashboard.data_replay import ReplayManager

                self.catalog = DataCatalog(self.root)
                self.files = DataFiles(self.catalog)
                self.replays = ReplayManager(self.runtime)

        try:
            return self._dispatch(handler, path, query)
        except (FileNotFoundError, KeyError, IndexError):
            handler.send_json(404, {"error": "Data unavailable. Refresh the catalog or choose another step."})
        except (ValueError, TypeError) as error:
            handler.send_json(400, {"error": str(error) or "Invalid data request."})
        except RuntimeError as error:
            handler.send_json(409, {"error": str(error)})
        except (BrokenPipeError, ConnectionResetError):
            raise
        except OSError:
            handler.send_json(422, {"error": "Could not read this artifact."})

    def _dispatch(self, handler, path, query):
        assert self.catalog is not None and self.replays is not None and self.files is not None
        method = handler.command
        read = method in ("GET", "HEAD")

        def respond(data, status=HTTPStatus.OK):
            handler.send_json(status, data)

        if read and path == "catalog":
            params = _query(query, "refresh")
            refresh = _flag(params.get("refresh"))
            if refresh:
                self.files.clear()
            return respond(self.catalog.catalog(refresh=refresh))

        if read and (match := _INVENTORY.fullmatch(path)):
            scope, owner = match.groups()
            private = _flag(_query(query, "private").get("private"))
            return respond(self.files.inventory(owner, group=scope == "groups", private=private))

        if read and (match := _FILE.fullmatch(path)):
            file_id, records, array_id, preview = match.groups()
            allowed = ["private"]
            if records or (array_id and not preview):
                allowed += ["offset", "limit"]
            if records:
                allowed += ["q", "sort", "order", "step", "row"]
            options = _query(query, *allowed)
            private = _flag(options.pop("private", None))
            file_options: dict = dict(options)
            for name in ("offset", "limit", "step", "row"):
                if name in options:
                    if not re.fullmatch(_INDEX, options[name]):
                        raise ValueError("Expected a non-negative integer.")
                    file_options[name] = int(options[name])
            if records:
                return respond(self.files.records(file_id, private=private, **file_options))
            if array_id:
                data = self.files.array(
                    file_id, array_id, private=private, preview=bool(preview), **file_options
                )
                return handler.send_bytes(200, "image/png", data) if preview else respond(data)
            return respond(self.files.info(file_id, private=private))

        if read and (match := _FRAME.fullmatch(path)):
            episode, step, kind = match.groups()
            params = _query(query, "private", "camera", "call", "mask")
            call = params.get("call", "")
            if call and not re.fullmatch(_ID, call):
                raise ValueError("Invalid call ID.")
            if not re.fullmatch(_INDEX, params.get("mask", "0")):
                raise ValueError("Invalid mask index.")
            content_type, data = self.catalog.frame(
                episode,
                int(step),
                _camera(params),
                kind,
                private=_flag(params.get("private")),
                call=call,
                mask=int(params.get("mask", 0)),
            )
            return handler.send_bytes(200, content_type, data)

        if match := _EPISODE.fullmatch(path):
            episode, target, index = match.groups()
            private = _flag(_query(query, "private").get("private"))
            if read:
                if not target:
                    return respond(self.catalog.episode(episode, private=private))
                if target == "schema" and index is None:
                    return respond(self.catalog.schema(episode, private=private))
                if target == "steps" and index is not None:
                    return respond(self.catalog.step(episode, int(index), private=private))
                if target == "samples" and index is not None:
                    return respond(self.catalog.sample(episode, int(index)))
            elif method == "POST" and target == "verify" and index is None:
                return respond(self.catalog.verify(episode))

        if method == "POST" and path == "replays" and not query:
            episode = handler.read_json("episode")["episode"]
            if not isinstance(episode, str) or not re.fullmatch(_ID, episode):
                raise ValueError("Select an indexed episode.")
            return respond(self.replays.start(self.catalog.source(episode)), HTTPStatus.ACCEPTED)

        if match := _REPLAY.fullmatch(path):
            job, target, step = match.groups()
            if step is not None and read:
                camera = _camera(_query(query, "camera"))
                return handler.send_bytes(200, "image/jpeg", self.replays.frame(job, int(step), camera))
            if method == "POST" and target == "command" and not query:
                command = handler.read_json("command")["command"]
                if command not in ("pause", "resume", "restart"):
                    raise ValueError("Invalid replay command.")
                return respond(self.replays.command(job, command))
            if not target and step is None and not query:
                if read:
                    return respond(self.replays.status(job))
                if method == "DELETE":
                    return respond(self.replays.stop(job))

        handler.send_json(404, {"error": "Unknown Data Engine request."})
