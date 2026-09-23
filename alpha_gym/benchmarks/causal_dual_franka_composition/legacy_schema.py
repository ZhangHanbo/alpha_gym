"""Frozen task ontology and leakage-controlled composition splits.

This module is a semantics-preserving port of
``hive-umi-openpi/examples/umi/semantic_bottleneck/causal_pybullet/schema.py``
at commit ``4f4567e5ae2b758e63a06164728e67ceb2dbfe24``.  Robot embodiment
changes belong in the scene/rollout layers; this file deliberately retains
the legacy green/red/blue color-ID order and program ordering.

The ontology deliberately contains only concepts needed by the experiment:
three colors, three initial regions, global size order, and three target regions.
"""

# ruff: noqa: E501

from __future__ import annotations

import dataclasses
import hashlib
import itertools
from collections.abc import Iterable
from typing import Any

COLOR_NAMES_EN = ("green", "red", "blue")
COLOR_NAMES_ZH = ("绿色", "红色", "蓝色")
COLOR_RGBA = (
    (0.16, 0.72, 0.25, 1.0),
    (0.88, 0.18, 0.16, 1.0),
    (0.16, 0.35, 0.88, 1.0),
)
REGION_NAMES_EN = ("left", "center", "right")
REGION_NAMES_ZH = ("左侧", "中间", "右侧")
NUM_OBJECTS = 9
NUM_TARGETS = 3
ACTION_DIM = 32
VALID_ACTION_DIM = NUM_OBJECTS * 3
NUM_SUBGOALS = NUM_OBJECTS * NUM_TARGETS


@dataclasses.dataclass(frozen=True)
class Clause:
    """One set-selection instruction followed by one destination."""

    family: str
    target: int
    selector: int | str
    count: int | None = None

    def __post_init__(self) -> None:
        if self.family not in {"color", "source", "rank", "any_color"}:
            raise ValueError(f"Unknown clause family: {self.family}")
        if not 0 <= self.target < NUM_TARGETS:
            raise ValueError(f"Invalid target: {self.target}")
        if self.family in {"color", "source", "any_color"} and (
            not isinstance(self.selector, int) or not 0 <= self.selector < 3
        ):
            raise ValueError(f"Invalid {self.family} selector: {self.selector}")
        if self.family == "rank":
            if self.selector not in {"largest", "smallest"}:
                raise ValueError(f"Invalid rank selector: {self.selector}")
            if self.count not in {1, 2, 3}:
                raise ValueError(f"Invalid rank count: {self.count}")
        elif self.family == "any_color":
            if self.count not in {1, 2}:
                raise ValueError(f"Invalid any-color count: {self.count}")
        elif self.count is not None:
            raise ValueError("count is only valid for rank and any-color clauses")

    @property
    def key(self) -> str:
        suffix = f"_{self.count}" if self.count is not None else ""
        return f"{self.family}:{self.selector}{suffix}->t{self.target}"

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Clause:
        return cls(**value)

    def text_zh(self) -> str:
        target = REGION_NAMES_ZH[self.target]
        if self.family == "color":
            return f"把所有{COLOR_NAMES_ZH[int(self.selector)]}方块放到{target}目标区"
        if self.family == "source":
            return f"把初始位于{REGION_NAMES_ZH[int(self.selector)]}的三个方块放到{target}目标区"
        if self.family == "any_color":
            assert self.count is not None
            return f"任选{_zh_number(self.count)}个{COLOR_NAMES_ZH[int(self.selector)]}方块放到{target}目标区"
        extreme = "最大" if self.selector == "largest" else "最小"
        assert self.count is not None
        return f"把{extreme}的{_zh_number(self.count)}个方块放到{target}目标区"

    def text_en(self) -> str:
        target = REGION_NAMES_EN[self.target]
        if self.family == "color":
            return f"move every {COLOR_NAMES_EN[int(self.selector)]} block to the {target} target zone"
        if self.family == "source":
            return f"move the three blocks initially in the {REGION_NAMES_EN[int(self.selector)]} region to the {target} target zone"
        if self.family == "any_color":
            return f"move any {self.count} {COLOR_NAMES_EN[int(self.selector)]} blocks to the {target} target zone"
        return f"move the {self.selector} {self.count} blocks to the {target} target zone"


@dataclasses.dataclass(frozen=True)
class ProgramSpec:
    """A one- or two-clause task specification."""

    program_id: str
    clauses: tuple[Clause, ...]
    family: str

    def __post_init__(self) -> None:
        if len(self.clauses) not in {1, 2, 3}:
            raise ValueError("Programs contain one, two, or three clauses")
        if any(clause.family != self.family for clause in self.clauses):
            raise ValueError("Both clauses in a program must use one selector family")

    @property
    def text_zh(self) -> str:
        if len(self.clauses) == 1:
            return self.clauses[0].text_zh() + "。"
        return "，然后".join(clause.text_zh() for clause in self.clauses) + "。"  # noqa: RUF001

    @property
    def text_en(self) -> str:
        if len(self.clauses) == 1:
            return self.clauses[0].text_en() + "."
        return ", then ".join(clause.text_en() for clause in self.clauses) + "."

    def to_dict(self) -> dict[str, Any]:
        return {
            "program_id": self.program_id,
            "family": self.family,
            "clauses": [clause.to_dict() for clause in self.clauses],
            "text_zh": self.text_zh,
            "text_en": self.text_en,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> ProgramSpec:
        return cls(
            program_id=value["program_id"],
            family=value["family"],
            clauses=tuple(Clause.from_dict(clause) for clause in value["clauses"]),
        )


@dataclasses.dataclass(frozen=True)
class PairSplits:
    train: tuple[ProgramSpec, ...]
    validation: tuple[ProgramSpec, ...]
    composition: tuple[ProgramSpec, ...]

    def to_dict(self) -> dict[str, list[dict[str, Any]]]:
        return {
            "train": [program.to_dict() for program in self.train],
            "validation": [program.to_dict() for program in self.validation],
            "composition": [program.to_dict() for program in self.composition],
        }


def _zh_number(value: int) -> str:
    return {1: "一", 2: "两", 3: "三"}[value]


def stable_int(text: str, *, modulo: int = 2**31 - 1) -> int:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % modulo


def atomic_programs() -> tuple[ProgramSpec, ...]:
    programs: list[ProgramSpec] = []
    for family in ("color", "source"):
        for selector in range(3):
            for target in range(3):
                clause = Clause(family=family, selector=selector, target=target)
                programs.append(ProgramSpec(f"atomic_{clause.key}", (clause,), family))
    for rank_selector in ("largest", "smallest"):
        for count in (1, 2, 3):
            for target in range(3):
                clause = Clause(family="rank", selector=rank_selector, count=count, target=target)
                programs.append(ProgramSpec(f"atomic_{clause.key}", (clause,), "rank"))
    if len(programs) != 36:
        raise AssertionError(f"Expected 36 atomic programs, got {len(programs)}")
    return tuple(programs)


def pair_candidates(family: str) -> tuple[ProgramSpec, ...]:
    """Return the full 6 x 6 ordered-selector/ordered-target grid."""

    programs: list[ProgramSpec] = []
    target_pairs = tuple((first, second) for first in range(3) for second in range(3) if first != second)
    if family in {"color", "source"}:
        for first_selector in range(3):
            for second_selector in range(3):
                if first_selector == second_selector:
                    continue
                for first_target, second_target in target_pairs:
                    clauses = (
                        Clause(family, first_target, first_selector),
                        Clause(family, second_target, second_selector),
                    )
                    key = f"pair_{family}_{first_selector}{second_selector}_t{first_target}{second_target}"
                    programs.append(ProgramSpec(key, clauses, family))
    elif family == "rank":
        for first_rank, second_rank in (("largest", "smallest"), ("smallest", "largest")):
            for count in (1, 2, 3):
                for first_target, second_target in target_pairs:
                    clauses = (
                        Clause("rank", first_target, first_rank, count),
                        Clause("rank", second_target, second_rank, count),
                    )
                    key = (
                        f"pair_rank_{first_rank}_{second_rank}_k{count}"
                        f"_t{first_target}{second_target}"
                    )
                    programs.append(ProgramSpec(key, clauses, family))
    else:
        raise ValueError(f"Unknown family: {family}")
    if len(programs) != 36:
        raise AssertionError(f"Expected 36 {family} pairs, got {len(programs)}")
    return tuple(programs)


def any_color_programs() -> tuple[ProgramSpec, ...]:
    """Twelve deliberately multi-solution training tasks."""

    programs: list[ProgramSpec] = []
    for color in range(3):
        specifications = (
            (1, color),
            (1, (color + 1) % 3),
            (2, color),
            (2, (color + 2) % 3),
        )
        for count, target in specifications:
            clause = Clause("any_color", target, color, count)
            programs.append(ProgramSpec(f"any_color_c{color}_k{count}_t{target}", (clause,), "any_color"))
    if len(programs) != 12:
        raise AssertionError(f"Expected 12 any-color programs, got {len(programs)}")
    return tuple(programs)


def semantic_macro_programs() -> tuple[ProgramSpec, ...]:
    """Twenty-four unseen three-clause categories made only of seen clauses.

    The category and program length are OOD, while every expanded atomic
    instruction and every semantic object-target subgoal remains in training.
    """

    programs: list[ProgramSpec] = []
    for family in ("color", "source"):
        for target_order in itertools.permutations(range(3)):
            for execution_order_index, execution_order in enumerate(((0, 1, 2), (2, 1, 0))):
                clauses = tuple(
                    Clause(family, target_order[selector], selector) for selector in execution_order
                )
                target_key = "".join(str(item) for item in target_order)
                program_id = f"macro_{family}_partition_t{target_key}_o{execution_order_index}"
                programs.append(ProgramSpec(program_id, clauses, family))
    if len(programs) != 24:
        raise AssertionError(f"Expected 24 semantic macro programs, got {len(programs)}")
    return tuple(programs)


def _pair_grid_coordinates(programs: tuple[ProgramSpec, ...]) -> dict[tuple[int, int], ProgramSpec]:
    if len(programs) != 36:
        raise ValueError("Pair grid must contain 36 programs")
    return {(row, column): programs[row * 6 + column] for row in range(6) for column in range(6)}


def build_pair_splits() -> PairSplits:
    """Create 28 train and 8 composition programs per selector family.

    The held-out cells form a sparse pattern in the 6 x 6 grid, so every
    held-out ordered selector pair and every held-out ordered target pair still
    occurs repeatedly in training. Only their conjunction is unseen.
    """

    split_lists: dict[str, list[ProgramSpec]] = {"train": [], "validation": [], "composition": []}
    composition_coordinates = {(index, index) for index in range(6)} | {(2, 1), (5, 4)}
    validation_coordinates = ((0, 1), (3, 4))
    for family in ("color", "source", "rank"):
        grid = _pair_grid_coordinates(pair_candidates(family))
        family_composition = [grid[coordinate] for coordinate in sorted(composition_coordinates)]
        family_train = [
            program for coordinate, program in grid.items() if coordinate not in composition_coordinates
        ]
        family_validation = [grid[coordinate] for coordinate in validation_coordinates]
        split_lists["train"].extend(family_train)
        split_lists["validation"].extend(family_validation)
        split_lists["composition"].extend(family_composition)
    result = PairSplits(
        train=tuple(split_lists["train"]),
        validation=tuple(split_lists["validation"]),
        composition=tuple(split_lists["composition"]),
    )
    _audit_pair_splits(result)
    return result


def _audit_pair_splits(splits: PairSplits) -> None:
    if (len(splits.train), len(splits.validation), len(splits.composition)) != (84, 6, 24):
        raise AssertionError("Pair split counts must be 84/6/24")
    train_ids = {program.program_id for program in splits.train}
    validation_ids = {program.program_id for program in splits.validation}
    composition_ids = {program.program_id for program in splits.composition}
    if not validation_ids <= train_ids:
        raise AssertionError("Validation programs must be seen training programs")
    if train_ids & composition_ids:
        raise AssertionError("Composition programs leak into training")
    atomic_keys = {clause.key for program in atomic_programs() for clause in program.clauses}
    heldout_atomic = {clause.key for program in splits.composition for clause in program.clauses}
    if not heldout_atomic <= atomic_keys:
        raise AssertionError("Composition split includes unseen atomic clauses")
    for programs in (splits.train, splits.composition):
        family_counts = {
            family: sum(program.family == family for program in programs)
            for family in ("color", "source", "rank")
        }
        expected = len(programs) // 3
        if any(count != expected for count in family_counts.values()):
            raise AssertionError(f"Family imbalance: {family_counts}")
    for family in ("color", "source", "rank"):
        family_train = [program for program in splits.train if program.family == family]
        family_test = [program for program in splits.composition if program.family == family]
        train_selector_pairs = {
            tuple((clause.selector, clause.count) for clause in program.clauses) for program in family_train
        }
        train_target_pairs = {tuple(clause.target for clause in program.clauses) for program in family_train}
        for program in family_test:
            selector_pair = tuple((clause.selector, clause.count) for clause in program.clauses)
            target_pair = tuple(clause.target for clause in program.clauses)
            if selector_pair not in train_selector_pairs or target_pair not in train_target_pairs:
                raise AssertionError(f"Held-out program has an unseen marginal: {program.program_id}")


def programs_by_id(programs: Iterable[ProgramSpec]) -> dict[str, ProgramSpec]:
    return {program.program_id: program for program in programs}
