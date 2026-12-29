"""Detect silent loss of SFT supervision before optimization starts."""

from types import SimpleNamespace

import pytest

from tools.rua.check_training import _encode_target


def test_reject_eos_only_gradient():
    processor = SimpleNamespace(encode=lambda text, **kw: [])
    with pytest.raises(ValueError, match="before EOS"):
        _encode_target(processor, '{"tool":"locate"}', append_eos=True, budget=8)


def test_round_trip_numeric_arguments_and_budget_include_eos():
    processor = SimpleNamespace(encode=lambda text, **kw: [22, 57, 71], decode=lambda ids, **kw: "0.047")
    assert _encode_target(processor, "0.047", append_eos=True, budget=4) == ("0.047", 4)
    with pytest.raises(ValueError, match="changed"):
        _encode_target(processor, "0.045", append_eos=True, budget=4)
    with pytest.raises(ValueError, match="needs 4"):
        _encode_target(processor, "0.047", append_eos=True, budget=3)


def _pixel_fixture():
    import numpy as np

    # Two 4x8 cameras. Each 2x2 pixel patch is fed twice along the time axis.
    processor = SimpleNamespace(
        patch_size=2,
        temporal_patch_size=2,
        merge_size=2,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
        rescale_factor=1 / 255,
    )
    cameras = {}
    tokens = []
    views = []
    for offset, name in enumerate(("wrist", "wrist_depth_mm")):
        image = (np.arange(4 * 8 * 3, dtype=np.uint8) + offset).reshape(4, 8, 3)
        views.append((dict(camera=name), image))
        cameras[name] = dict(rgb=image)
        for tile in (0, 4):
            for r in (0, 2):
                for c in (0, 2):
                    patch = image[r : r + 2, tile + c : tile + c + 2, :]
                    channels = patch.transpose(2, 0, 1)
                    values = np.stack((channels, channels), axis=1)
                    tokens.append(values.flatten().astype(np.float32) / 127.5 - 1)
    tensors = dict(image_grid_thw=np.array([[1, 2, 4], [1, 2, 4]]), pixel_values=np.asarray(tokens))
    return processor, tensors, views, cameras


def test_rigo_native_pixels_match_camera_bytes_after_qwen_patch_encoding():
    from tools.rua.check_training import _check_pixels

    assert _check_pixels(*_pixel_fixture()) == 2 * 4 * 8 * 3


@pytest.mark.parametrize("mutation", ["resized", "swapped", "depth", "temporal", "nan", "extra", "missing"])
def test_rigo_native_pixels_catch_corruption_after_preprocessing(mutation):
    import numpy as np

    from tools.rua.check_training import _check_pixels

    proc, tensors, views, cameras = _pixel_fixture()
    tokens = tensors["pixel_values"]
    if mutation == "resized":
        tensors["image_grid_thw"][0, 2] = 2
    elif mutation == "swapped":
        tensors["pixel_values"] = np.roll(tokens, len(tokens) // 2, axis=0)
    elif mutation == "depth":
        tokens[8, 0] += 2 / 255
    elif mutation == "temporal":
        tokens[1, 4] += 2 / 255
    elif mutation == "nan":
        tokens[8, 7] = float("nan")
    elif mutation == "extra":
        tensors["pixel_values"] = np.vstack((tokens, tokens[-1:]))
    else:
        tensors["image_grid_thw"] = tensors["image_grid_thw"][:1]
    with pytest.raises(ValueError):
        _check_pixels(proc, tensors, views, cameras)
