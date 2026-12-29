"""Read the offline inspector template from the installed package."""

from importlib.resources import files

HTML = files("alpha_gym.data_engine.observed").joinpath("inspector.html").read_text(encoding="utf-8")
