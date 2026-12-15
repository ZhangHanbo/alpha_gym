"""Worker-side progress, interruption and resumption at simulator tick boundaries."""

import logging

from alpha_gym.control.native import CommandError
from alpha_gym.control.trajectory import AgentTrajectory, SkillInterrupted, TrajectoryCursor

from .replay_take import append_take_event
from .viewer import CAMERA_ACTIONS

log = logging.getLogger(__name__)


def send_update(connection, session, frame=None, *, state=None, event=None):
    metadata = session.metadata()
    if frame is not None:
        camera, step = session.viewer.last_frame
        tag = {"frameCamera": camera, "frameStep": step}
        if event is None:
            metadata.update(tag)
        else:
            event = {**event, **tag}
            if "result" in event:
                event["result"] = {**event["result"], **tag}
    update: tuple = (state or session.state, frame, None, session.task(), metadata)
    if event is not None:
        update += (event,)
    connection.send(update)


def run_skill(connection, session, command, *, clock):
    """Yield progress without waiting for a render and drain high-priority cancellations."""
    start_step = session.step_index
    request_id = command["requestId"]
    run_id = command["runId"]
    skill = command.get("skill")
    phase = "trajectory"
    close_requested = False
    last_render = clock()
    last_frame_step = start_step
    camera_commands: dict[str, dict] = {}

    def check_cancelled():
        nonlocal close_requested
        cancelled = False
        while connection.poll():
            signal = connection.recv()
            if signal is None:
                close_requested = True
                break
            action = signal.get("action")
            if action == "cancel_agent" and signal.get("requestId") == request_id:
                cancelled = True
            if session.viewer.enabled and action in CAMERA_ACTIONS:
                # Preserve the order of different operations, but only show the latest view.
                camera_commands.pop(action, None)
                camera_commands[action] = signal
        if cancelled or close_requested:
            raise SkillInterrupted

    def update_camera():
        if not camera_commands:
            return False
        notice = session.notice
        for command in camera_commands.values():
            try:
                session.command(command)
            except CommandError as error:
                notice = notice or str(error)
        session.notice = notice
        camera_commands.clear()
        return True

    def progress(*, render):
        nonlocal last_render, last_frame_step
        event = {
            "kind": "progress",
            "requestId": request_id,
            "result": {
                "step": session.step_index,
                "skill": skill,
                "phase": phase,
                "observation": session.measured_state(),
            },
        }
        send_update(connection, session, state="busy", event=event)
        check_cancelled()
        if update_camera() or (
            render
            and session.viewer.camera is not None
            and clock() - last_render >= 0.7
            and session.step_index - last_frame_step >= 2
        ):
            frame = session.try_render_jpeg()
            last_render = clock()
            last_frame_step = session.step_index
            if frame is not None or session.viewer.error:
                send_update(connection, session, frame, state="busy", event=event)
            check_cancelled()

    def report_phase(next_phase):
        nonlocal phase
        phase = next_phase
        progress(render=False)

    def execute(values, *, hold=False):
        check_cancelled()
        if session.state != "ready":
            raise CommandError("The native episode ended during the move.")
        accepted = session.step(
            {"action": "native", "values": values.tolist(), "explicitHold": hold},
            source="agent",
            run_id=run_id,
        )
        if not accepted:
            raise CommandError(session.notice or "The controller blocked the move.")

    status = "completed"
    admitted = False
    frame = None
    tracking = None
    resuming = command.get("resume") is True
    cursor = TrajectoryCursor()
    try:
        check_cancelled()
        session.verify_motion(command)
        # A failed tick can finalize the journal before the result event is emitted.
        take = session.recorder.active
        if take is None or session.state != "ready":
            raise CommandError("Start a take on a ready episode before running an agent operation.")
        if skill != "run_trajectory" or skill not in session.agent_skills:
            raise CommandError("This environment does not expose parameterized trajectories.")
        trajectory = AgentTrajectory(session, execute, report_phase, after_tick=lambda: progress(render=True))
        if resuming:
            if session.suspended is None or session.suspended[0] != run_id:
                raise CommandError("There is no pending trajectory for this instruction.")
            _, prepared, cursor = session.suspended
        else:
            arguments = command.get("arguments", {})
            prepared = trajectory.prepare(arguments)
            check_cancelled()
            take.trajectory(arguments, run_id=run_id)
        session.suspended = None
        admitted = True
        # run reports the first waypoint before its first tick. Send this state only once.
        outcome = trajectory.run(prepared, cursor=cursor, resume=resuming)
        status, message, tracking = outcome["status"], outcome["message"], outcome["tracking"]
        check_cancelled()
        update_camera()
        frame = session.try_render_jpeg()
        check_cancelled()
        if update_camera():
            frame = session.try_render_jpeg()
    except SkillInterrupted:
        status, message = "paused", "Agent movement stopped at the simulator tick boundary."
        if admitted and not close_requested and session.state == "ready":
            remaining = cursor.executed < sum(waypoint.ticks for waypoint in prepared.waypoints)
            missed = any(row["required"] and not row["withinTolerance"] for row in cursor.history)
            if remaining and not missed:
                session.suspended = (run_id, prepared, cursor)
    except CommandError as error:
        status, message = ("blocked" if admitted else "invalid"), str(error)
    if not close_requested:
        camera_changed = update_camera()
        terminal_frame = session.state == "ended" and not session.reset_required and frame is None
        if camera_changed or terminal_frame:
            frame = session.try_render_jpeg()
    if admitted:
        try:
            append_take_event(
                take.root,
                take.id,
                {
                    "type": "trajectory_result",
                    "runId": run_id,
                    "step": session.step_index,
                    "status": status,
                    "message": message,
                    "steps": session.step_index - start_step,
                    "tracking": tracking,
                },
            )
        except (OSError, ValueError):
            log.exception("Could not append the trajectory result to the take")
    session.finish_episode_recording()
    result = {
        **session.agent_observation(),
        "status": status,
        "message": message,
        "resumable": session.suspended is not None and session.suspended[0] == run_id,
        "steps": session.step_index - start_step,
        "tracking": tracking,
    }
    event = {"kind": "complete", "requestId": request_id, "result": result}
    send_update(connection, session, frame, event=event)
    # Return control before rendering. A late image must not acknowledge a newer command.
    if (
        not close_requested
        and session.state == "ready"
        and session.viewer.camera is not None
        and session.viewer.camera not in session.viewer.frames
        and frame is None
        and status in {"paused", "blocked"}
    ):
        send_update(connection, session, session.try_render_jpeg(), event={"kind": "refresh"})
    return close_requested
