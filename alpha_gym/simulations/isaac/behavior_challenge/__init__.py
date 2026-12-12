"""Shared identity and stock R1Pro action contract for the 2026 challenge."""

from dataclasses import dataclass

import numpy as np

VERSION = "v3.9.3-post2"
REVISION = "a8247a8cc1633fe1ca0cc66aa07243d46c64f155"
SCENE = "benchmark.behavior_1k"
WRAPPER = "omnigibson.eval.wrappers.RGBDFullResWrapper"
ROBOT = "robot_r1"
ACTION_CONTRACT = "behavior_2026_r1pro_native_v1"
ACTION_FRAME = "joint"
ACTION_COMPONENTS = (
    "base_forward",
    "base_lateral",
    "base_yaw",
    *(f"torso_{index}" for index in range(1, 5)),
    *(f"left_arm_{index}" for index in range(1, 8)),
    "left_gripper",
    *(f"right_arm_{index}" for index in range(1, 8)),
    "right_gripper",
)
ACTION_UNITS = ("normalized",) * 3 + ("rad",) * 11 + ("normalized",) + ("rad",) * 7 + ("normalized",)
ACTION_DIM = len(ACTION_COMPONENTS)
CAMERAS = ("head", "left_wrist", "right_wrist")


@dataclass(frozen=True)
class Case:
    task: str
    split: str
    instance: int

    def __post_init__(self):
        if not isinstance(self.task, str) or self.task not in TASKS:
            raise ValueError(f"Unknown 2026 BEHAVIOR-1K task: {self.task!r}")
        if self.split not in {"train", "public_test"}:
            raise ValueError("BEHAVIOR-1K split must be 'train' or 'public_test'")
        if type(self.instance) is not int or self.instance < 0:
            raise ValueError("BEHAVIOR-1K requires a nonnegative native instance index")
        if self.split == "public_test" and self.instance >= 20:
            raise ValueError("BEHAVIOR-1K public_test instance indices are 0 through 19")

    def identity(self) -> dict:
        return {"task": self.task, "split": self.split, "instance": self.instance}


def validate_seed(seed: int | None) -> None:
    if seed is not None and (type(seed) is not int or seed != 0):
        raise ValueError("The BEHAVIOR-1K challenge evaluator uses seed 0")


def native_action(values: np.ndarray) -> np.ndarray:
    action = np.asarray(values)
    if action.shape != (ACTION_DIM,) or action.dtype.kind not in "fiu":
        raise ValueError(f"BEHAVIOR-1K requires a real action vector of shape ({ACTION_DIM},)")
    with np.errstate(over="ignore", invalid="ignore"):
        action = action.astype(np.float32, copy=True)
    if not np.isfinite(action).all():
        raise ValueError("BEHAVIOR-1K actions must be finite float32 values")
    return action


# Task identifiers from the pinned 2026 challenge catalog.
TASKS = tuple(
    """
    assembling_gift_baskets
    attach_a_camera_to_a_tripod
    boxing_books_up_for_storage
    boxing_food_after_dinner
    bringing_in_wood
    bringing_paper_to_recycling
    bringing_water
    can_meat
    canning_food
    carrying_in_groceries
    carrying_out_garden_furniture
    chop_an_onion
    chopping_wood
    clean_a_keyboard
    clean_a_patio
    clean_a_trumpet
    clean_boxing_gloves
    clean_up_broken_glass
    clean_up_your_desk
    clean_your_rusty_garden_tools
    cleaning_up_branches_and_twigs
    cleaning_up_plates_and_food
    clearing_food_from_table_into_fridge
    collecting_aluminum_cans
    collecting_childrens_toys
    composting_waste
    cook_a_brisket
    cook_a_frozen_pie
    cook_bacon
    cook_broccolini
    cook_brussels_sprouts
    cook_cabbage
    cook_hot_dogs
    dispose_of_batteries
    dispose_of_glass
    freeze_fruit
    freeze_pies
    getting_organized_for_work
    halve_an_egg
    hanging_pictures
    hiding_Easter_eggs
    installing_a_fax_machine
    installing_a_modem
    installing_a_scanner
    installing_smoke_detectors
    laying_tile_floors
    loading_the_car
    make_cabinet_doors
    make_gift_bags_for_baby_showers
    make_microwave_popcorn
    make_pizza
    make_rose_centerpieces
    moving_boxes_to_storage
    organizing_art_supplies
    organizing_school_stuff
    outfit_a_basic_toolbox
    packing_meal_for_delivery
    picking_up_toys
    picking_up_trash
    polishing_shoes
    preparing_lunch_box
    put_together_a_basic_pruning_kit
    putting_away_Halloween_decorations
    putting_away_toys
    putting_dirty_dishes_in_sink
    putting_dishes_away_after_cleaning
    putting_shoes_on_rack
    putting_up_Christmas_decorations_inside
    re_shelving_library_books
    rearrange_your_room
    rearranging_kitchen_furniture
    scrubbing_bathroom_floor
    set_up_a_coffee_station_in_your_kitchen
    setting_mousetraps
    setting_the_fire
    setting_the_table
    setup_a_bar_for_a_cocktail_party
    slicing_vegetables
    sorting_books_on_shelf
    sorting_bottles_cans_and_paper
    sorting_household_items
    sorting_vegetables
    spraying_for_bugs
    spraying_fruit_trees
    stacking_wood
    store_batteries
    store_honey
    store_produce
    storing_food
    sweeping_garage
    thawing_frozen_food
    tidying_bathroom
    tidying_bedroom
    tidying_living_room
    turning_on_radio
    turning_out_all_lights_before_sleep
    unloading_the_car
    vacuuming_floors
    wash_a_baseball_cap
    wash_dog_toys
    """.split()
)
