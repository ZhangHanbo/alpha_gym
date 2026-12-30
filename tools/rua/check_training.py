#!/usr/bin/env python3
"""Offline end-to-end smoke test for a public dataset and both downstream learners.

Run from the alpha_gym development environment. Rigo and Hive need not share
dependency versions. The two learner processes receive only the public snapshot
or its Rigo projection. Training checks exercise compatibility, not task skill.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _record(path, body):
    with path.open("x", encoding="utf8") as stream:
        json.dump(body, stream, allow_nan=False, sort_keys=True, indent=2)


def _encode_target(tokenizer, target, *, append_eos, budget):
    encoded = tokenizer.encode(target, add_special_tokens=False)
    if not encoded:
        raise ValueError("Empty Rigo response before EOS")
    size = len(encoded) + int(append_eos)
    if size > budget:
        raise ValueError(f"Rigo response needs {size} tokens, budget is {budget}")
    decoded = tokenizer.decode(encoded, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if decoded != target:
        raise ValueError("Rigo tokenizer changed the demonstration")
    return decoded, size


def _native_area(demonstrations):
    """Select the per-view area. The audit rejects mismatches on later frames."""
    reader = import_module("alpha_agent.rigo.learn.dataset")
    episodes, _, store = reader.read_demonstrations(demonstrations)
    first = next(iter(episodes))[0]["observation"]
    cameras = reader.unpack_observation(first, store)["cameras"]
    areas = []
    for camera in cameras.values():
        height, width, _ = camera["rgb"].shape
        areas.append(height * width)
    if not areas:
        raise ValueError("Missing input cameras")
    return max(areas)


def _check_pixels(processor, tensors, views, cameras):
    """Undo Qwen2-VL patch packing and normalization for every actual model input.

    Packed depth uses two byte channels and a validity byte. Even resizing
    to a larger image can destroy the original measurement.
    """
    import numpy as np

    patch = processor.patch_size
    temporal = processor.temporal_patch_size
    merge = processor.merge_size
    pixels = np.asarray(tensors["pixel_values"])
    grids = tensors["image_grid_thw"].tolist()
    if len(grids) != len(views) or not np.isfinite(pixels).all():
        raise ValueError("Missing or nonfinite visual tokens")
    total = offset = 0
    for (view, image), (frames, h, w) in zip(views, grids, strict=True):
        expected = np.asarray(cameras[view["camera"]]["rgb"])
        if (
            frames != 1
            or h % merge
            or w % merge
            or expected.shape != (h * patch, w * patch, 3)
            or expected.dtype != np.uint8
            or not np.array_equal(image, expected)
        ):
            raise ValueError("Camera replaced or resized before visual encoding")
        count = frames * h * w
        batch = pixels[offset : offset + count]
        offset += count
        # Original ordering is tile row, tile column, within-tile row,
        # within-tile column, color, time, pixel row and pixel column.
        blocks = batch.reshape(h // merge, w // merge, merge, merge, 3, temporal, patch, patch)
        channels = blocks.transpose(5, 0, 2, 6, 1, 3, 7, 4).reshape(temporal, h * patch, w * patch, 3)
        raw = channels * np.asarray(processor.image_std, dtype=np.float32)
        raw += np.asarray(processor.image_mean, dtype=np.float32)
        if not np.all(np.rint(raw / processor.rescale_factor) == expected[None]):
            raise ValueError("Visual tokens differ from the recorded camera bytes")
        total += expected.size
    if offset != len(pixels):
        raise ValueError("Unaccounted visual tokens")
    return total


def _check_prompts(config, demonstrations, *, all_inputs, native_pixels):
    """Exercise the real prompt, template, tokenizer and runtime parser on every decision."""
    reader = import_module("alpha_agent.rigo.learn.dataset")
    parsing = import_module("alpha_agent.rigo.drivers.vlm.parsing")
    load = import_module("alpha_agent.rigo.drivers.vlm.checkpoint").load_policy
    eos = import_module("alpha_agent.rigo.drivers.vlm.model").primary_eos_token_id
    episodes, digest, store = reader.read_demonstrations(demonstrations)
    policy = load(config, seed=7)
    cfg, tokenizer = policy.config, policy.processor.tokenizer
    append_eos = eos(tokenizer, policy.model) is not None
    retained = max(cfg.receipt_history, cfg.image_history - 1)
    count = images = depth_images = contexts = intents = 0
    max_prompt = max_response = over_160 = camera_bytes = 0
    for turns in episodes:
        history: list[dict] = []
        for index, turn in enumerate(turns):
            obs = reader.unpack_observation(turn["observation"], store)
            rendered, tensors, views = policy.prompt(obs, turn["tools"], history)
            expected = [(obs["id"], name) for name in obs["cameras"]]
            if not expected or sorted(expected) != sorted(
                (v["observation_id"], v["camera"]) for v, _ in views
            ):
                raise ValueError("Rigo prompt omitted or substituted a camera")
            if native_pixels:
                camera_bytes += _check_pixels(
                    policy.processor.image_processor, tensors, views, obs["cameras"]
                )
            opened = parsing.prompt_opens_thinking(rendered)
            target = parsing.format_sft_target(
                turn, prompt_opened_thinking=opened, enable_thinking=cfg.enable_thinking
            )
            decoded, size = _encode_target(
                tokenizer, target, append_eos=append_eos, budget=cfg.max_response_tokens
            )
            actual = parsing.parse_response(
                decoded,
                index,
                allow_thinking=cfg.enable_thinking,
                prompt_opened_thinking=opened,
                rigo=bool(obs.get("rigo_context")),
            )
            call = turn["call"]
            if actual != (None if call is None else {**call, "id": f"turn-{index}"}):
                raise ValueError("Rigo target did not round trip through the runtime parser")
            count += 1
            images += len(views)
            depth_images += sum(k.endswith("_depth_mm") for _, k in expected)
            contexts += bool(obs.get("rigo_context"))
            intents += bool(call and "intent" in call)
            max_prompt = max(max_prompt, int(tensors["input_ids"].shape[1]))
            max_response = max(max_response, size)
            over_160 += size > 160
            if not all_inputs:
                break
            # Never insert the current receipt before rendering the current prompt.
            if retained:
                history = [*history, {**turn, "observation": obs}][-retained:]
        if not all_inputs:
            break
    if not count:
        raise ValueError("No Rigo training inputs")
    return dict(
        source=digest,
        response_budget=cfg.max_response_tokens,
        responses_over_160=over_160,
        vocabulary=len(tokenizer),
        decisions=count,
        images=images,
        depth_images=depth_images,
        rigo_contexts=contexts,
        intents=intents,
        max_pixels=cfg.max_pixels,
        verified_camera_bytes=camera_bytes,
        max_prompt_tokens=max_prompt,
        max_response_tokens=max_response,
    )


def _sft(folder, demonstrations, model, camera_limit, all_inputs, native_pixels):
    # These optional siblings are resolved by the selected child interpreter.
    train_sft = import_module("alpha_agent.rigo.learn.sft").train_sft

    config = dict(
        source=str(model),
        device="cpu",
        dtype="float32",
        local_files_only=True,
        max_pixels=_native_area(demonstrations) if native_pixels else 4096,
        max_prompt_tokens=16384,
        max_response_tokens=512,
        lora_target_modules="qwen3_5",
        attn_implementation="sdpa",
        camera_limit=camera_limit,
        image_history=1,
        receipt_history=3,
        enable_thinking=True,
    )
    inputs = _check_prompts(config, demonstrations, all_inputs=all_inputs, native_pixels=native_pixels)
    checkpoint = None
    history = []
    for step in (1, 2):
        output = folder / f"sft-{step}"
        result = train_sft(
            config, demonstrations, output, steps=step, seed=7, grad_accum=2, resume=checkpoint
        )
        metrics = json.loads((output / f"step-{step:06}.json").read_text())
        checkpoint = result["checkpoint"]
        if (
            result["status"] != "completed"
            or result["step"] != step
            or result["position"] != step * 2
            or not Path(checkpoint).exists()
            or not all(math.isfinite(metrics[k]) and metrics[k] > 0 for k in ("loss", "gradient_norm"))
        ):
            raise RuntimeError("SFT state, checkpoint or gradient invalid")
        history.append(
            dict(
                step=step,
                position=result["position"],
                loss=metrics["loss"],
                gradient_norm=metrics["gradient_norm"],
            )
        )
    report = dict(steps=history, resumed=True, inputs=inputs)
    _record(folder / "rigo.json", report)


def _check_windows(stream, originals):
    """Check ordering, right padding and native controls before loss masking."""
    import numpy as np

    controls = windows = slots = 0
    max_cast_error = 0.0
    dtypes: set[str] = set()
    for layout, batch in stream:
        actions = batch["actions"].numpy()
        mask = batch["action_is_pad"].numpy()
        if (
            mask.dtype != np.bool_
            or actions.dtype != np.float32
            or not np.isfinite(actions).all()
            or actions.shape != (*mask.shape, layout.actions)
            or mask[:, 0].any()
            or (mask[:, :-1] & ~mask[:, 1:]).any()
            or np.any(actions[mask] != 0)
            or not np.isfinite(batch["obs"]["state"].numpy()).all()
        ):
            raise ValueError("Invalid ACT mask, padding, shape or state")
        for action, pad, call in zip(actions, mask, batch["tool"], strict=True):
            ref = next(originals, None)
            if ref is None or call != ref["input"]["call"]:
                raise ValueError("ACT window differs from its recorded tool")
            # collate() stores float32 training targets. Some native action
            # contracts record float64. Require the exact cast, no tolerance.
            native = ref["target"]
            trained = action[~pad]
            if not np.array_equal(trained, native.astype(np.float32, copy=False)):
                raise ValueError("ACT window differs from its recorded actions")
            dtypes.add(str(native.dtype))
            max_cast_error = max(max_cast_error, float(np.max(np.abs(native - trained))))
        controls += int((~mask).sum())
        slots += mask.size
        windows += len(mask)
    if not windows or next(originals, None) is not None:
        raise ValueError("Incomplete ACT dataset")
    return dict(
        controls=controls,
        windows=windows,
        slots=slots,
        native_dtypes=sorted(dtypes),
        max_cast_error=max_cast_error,
    )


def _act(folder, source, all_inputs):
    import torch

    from alpha_gym.data_engine.rua.actions import batches
    from alpha_gym.data_engine.rua.dataset import Dataset

    build = import_module("hive.policies.act.policy").build
    torch.manual_seed(3)
    dataset = Dataset(source)
    data = batches(dataset, batch_size=3, horizon=16)
    config = dict(
        visual_backend="learned",
        text_conditioning=False,
        horizon=16,
        hidden_dim=32,
        heads=4,
        encoder_layers=1,
        decoder_layers=1,
        kl_weight=0.1,
        dropout=0.0,
    )
    metrics = []
    try:
        layout, batch = next(data)
        model = build(config, layout.hive_spec())
        optimizer = torch.optim.Adam(model.parameters(), lr=1.0e-4)
        for step in (1, 2):
            if step > 1:
                other, batch = next(data)
                if other != layout:
                    raise ValueError("Use a single action contract per smoke test")
            size = int((~batch["action_is_pad"]).sum())
            optimizer.zero_grad(set_to_none=True)
            loss, _ = model.compute_loss(batch)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            if not size or not torch.isfinite(loss) or float(norm) <= 0:
                raise ValueError("No valid controls or trainable gradients")
            optimizer.step()
            metrics.append(
                dict(step=step, controls=size, loss=float(loss.detach()), gradient_norm=float(norm))
            )
        model.eval()
        with torch.inference_mode():
            action = model.sample_actions(batch)
        if action.shape != batch["actions"].shape or not torch.isfinite(action).all():
            raise RuntimeError("ACT generated invalid controls")
        report = dict(steps=metrics, shape=list(action.shape), robot=layout.robot, source=dataset.digest)
    finally:
        data.close()
    if all_inputs:
        report["inputs"] = _check_windows(
            batches(dataset, batch_size=8, horizon=16), dataset.samples("actions", window=16)
        )
    _record(folder / "hive.json", report)


def _launch(python, paths, stage, folder, *args):
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(map(str, paths)),
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
    )
    log = folder / (stage + ".log")
    with log.open("xb") as stream:
        result = subprocess.run(
            [python, "-s", Path(__file__).resolve(), stage, folder, *map(str, args)],
            env=env,
            cwd=folder,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=1800,
        )
    if result.returncode:
        raise RuntimeError(f"{stage} failed. See {log}")


def check(args):
    source = args.snapshot.resolve(strict=True)
    folder = args.output.resolve()
    if folder.exists() or source in folder.parents:
        raise ValueError("Use a new test directory outside the snapshot")
    agent = args.agent.resolve(strict=True)
    policy = args.policy.resolve(strict=True)
    model = args.model.resolve(strict=True) if args.model else folder / "fixture"
    # Keep the venv entry point. Resolving its symlink would silently use the system packages.
    agent_python = (args.agent_python or agent / ".venv/bin/python").absolute()
    policy_python = args.policy_python.absolute()
    for needed in (agent_python, policy_python):
        if not needed.is_file():
            raise FileNotFoundError(needed)
    collector = args.installation.resolve(strict=True) / "site" if args.installation else REPO
    sys.path[:0] = [str(collector), str(agent), str(REPO)]
    wheel = None
    if args.installation:
        from tools.rua.check_replay import verified_installation

        _, config = verified_installation(args.installation)
        wheel = config["wheel"]
        gym = import_module("alpha_gym").__file__
        if not gym or Path(gym).resolve() != collector / "alpha_gym" / "__init__.py":
            raise ValueError("Wrong training reader for this installation")
    from alpha_gym.data_engine.rua.dataset import Dataset
    from alpha_gym.data_engine.rua.rigo import export_rigo

    folder.mkdir(parents=True, exist_ok=False)
    if not args.model:
        processor_root = (args.processor or agent / "outputs/rigo-qwen35-4b").resolve(strict=True)
        _launch(agent_python, [REPO], "fixture", folder, processor_root)
    dataset = Dataset(source)
    result = dataset.verify()
    bridge = export_rigo(source, folder / "demonstrations")
    if bridge["source"] != dataset.digest or bridge["decisions"] != result["decisions"]:
        raise RuntimeError("Demonstration count or source changed")
    if args.all_inputs:
        from tools.rua.check_projection import check_projection

        roundtrip = check_projection(dataset, folder / "demonstrations", bridge)
    mode = "full" if args.all_inputs else "smoke"
    _launch(
        agent_python,
        [agent],
        "sft",
        folder,
        folder / "demonstrations",
        model,
        bridge["camera_limit"],
        mode,
        "native" if args.native_pixels else "resized",
    )
    paths = [collector, policy, *[p.resolve(strict=True) for p in args.policy_extra]]
    _launch(policy_python, paths, "act", folder, source, mode)
    report = dict(
        schema="alpha_gym.rua.training_check/v1",
        reader_wheel=wheel,
        source=result,
        projection=bridge,
        rigo=json.loads((folder / "rigo.json").read_text()),
        hive=json.loads((folder / "hive.json").read_text()),
    )
    if report["hive"]["source"] != dataset.digest or report["rigo"]["inputs"]["source"] != bridge["sha256"]:
        raise RuntimeError("Learner used a different snapshot")
    if args.all_inputs and (
        report["rigo"]["inputs"]["decisions"] != result["decisions"]
        or report["hive"]["inputs"]["controls"] != result["steps"]
    ):
        raise RuntimeError("Learner inputs do not cover the complete snapshot")
    if args.all_inputs:
        inputs = report["rigo"]["inputs"]
        if (
            inputs["images"] != roundtrip["rgb_images"] + roundtrip["depth_images"]
            or inputs["depth_images"] != roundtrip["depth_images"]
            or (args.native_pixels and inputs["verified_camera_bytes"] != roundtrip["camera_bytes"])
        ):
            raise RuntimeError("Rigo inputs differ from the public projection")
        report["roundtrip"] = roundtrip
    _record(folder / "verified.json", report)
    print(json.dumps(report, sort_keys=True))


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "fixture":
        from tools.rua.build_training_fixture import build

        build(Path(sys.argv[3]), Path(sys.argv[2]) / "fixture")
        return
    if len(sys.argv) == 8 and sys.argv[1] == "sft":
        _sft(
            Path(sys.argv[2]),
            Path(sys.argv[3]),
            Path(sys.argv[4]),
            int(sys.argv[5]),
            sys.argv[6] == "full",
            sys.argv[7] == "native",
        )
        return
    if len(sys.argv) == 5 and sys.argv[1] == "act":
        _act(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4] == "full")
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--installation", type=Path, help="Read with a specific verified collector installation"
    )
    parser.add_argument("--all-inputs", action="store_true", help="Check every Rigo prompt and ACT window")
    parser.add_argument(
        "--native-pixels",
        action="store_true",
        help="Check Qwen image tensors against original camera bytes, including packed depth",
    )
    parser.add_argument("--agent", type=Path, default=REPO.parent / "alpha_agent")
    parser.add_argument("--agent-python", type=Path)
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--model", type=Path, help="Reuse a local tiny Qwen3.5 test checkpoint")
    model.add_argument("--processor", type=Path, help="Local Qwen3.5 processor directory for the CPU fixture")
    parser.add_argument("--policy", type=Path, default=REPO.parent / "alpha_policy")
    parser.add_argument("--policy-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--policy-extra", type=Path, action="append", default=[])
    check(parser.parse_args())


if __name__ == "__main__":
    main()
