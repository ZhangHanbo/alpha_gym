"""Structured failures shared by task experts and motion execution."""


class ExpertFailure(RuntimeError):
    """Closed-loop rollout failure with a stable machine-readable code."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail
