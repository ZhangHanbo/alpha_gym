"""Interpret manipulation requests using only the instruction presented to the robot."""

from __future__ import annotations

import re


def drawer(instruction: str) -> str:
    words = set(re.findall(r"[a-z]+", instruction.lower()))
    levels = words.intersection(("top", "middle", "bottom"))
    if "drawer" not in words or len(levels) != 1:
        raise ValueError("ambiguous_drawer")
    return levels.pop() + " drawer"


def into_top_drawer(instruction: str) -> bool:
    text = " ".join(instruction.lower().split())
    if not all(word in text for word in ("top", "drawer", "bowl")):
        return False
    return bool(re.search(r"\b(?:put|place|insert)\b.*\bbowl\b.*\b(?:inside|in|into)\b", text))
