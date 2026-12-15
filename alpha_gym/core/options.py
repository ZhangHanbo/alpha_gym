"""Fields accepted across v1 and v2 portable requests."""

RUNTIME_OPTIONS = frozenset(
    {"endpoint", "timeout", "reset_timeout", "source_root", "config_root", "robosuite_root"}
)
RECORDING_OPTIONS = frozenset(
    {
        "control_mode",
        "direction",
        "task_id",
        "replica_index",
        "instance",
        "instance_id",
        "archive_sha256",
        "split",
        "init_mode",
        "horizon",
        "max_episode_steps",
        "cameras",
        "camera_depths",
        "image_size",
        "layout_id",
        "style_id",
        "camera_height",
        "camera_width",
        "seed",
    }
)
