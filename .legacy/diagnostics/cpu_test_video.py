"""Visualize recorded CPU test evidence, explicitly without Isaac physics/rendering.

Run from the checkout with the remote, dev and video extras. Reuses the explicit
EngineDouble from the tests; never imports or launches an Isaac SimulationApp.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from functools import lru_cache
from itertools import groupby
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpha_gym.remote import connect
from alpha_gym.simulations.runtime_v2 import ActionCommand
from integrations.isaac.contract import CAMERA, CONTRACT, HEIGHT, HOME, WIDTH, camera_arrays

W, H, FPS = 1600, 900, 20
DURATION = 48
BG, PANEL, EDGE = "#09111f", "#111e30", "#20334b"
WHITE, MUTED, GREEN, BLUE, AMBER = "#f1f5f9", "#91a4bf", "#6ce3ad", "#6fbdff", "#ffd184"
CHAPTERS = ["测试总览", "RPC 状态流", "Seed 与状态", "异常拦截", "相机数据校验", "验证边界"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def collect(source: Path):
    manifest = json.loads((source / "validation_manifest.json").read_text())
    for name, sha in manifest["source_sha256"].items():
        if digest(ROOT / name) != sha:
            raise RuntimeError(f"source differs from the validated version: {name}")
    xml = ET.parse(source / "pytest.xml")
    cases = xml.findall(".//testcase")
    if xml.findall(".//failure") or xml.findall(".//error") or xml.findall(".//skipped"):
        raise RuntimeError("this presentation requires an all-passing source report")
    new = [c.attrib for c in cases if "test_isaac_contract" in c.attrib["classname"]]
    assert len(cases) == 208 and len(new) == 13
    evidence = {
        "kind": "CPU_TEST_EVIDENCE_NOT_ISAAC_SIMULATION",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_report": str(source / "pytest.xml"),
        "source_sha256": digest(source / "pytest.xml"),
        "suite": xml.find(".//testsuite").attrib,
        "new_tests": new,
        "engine": "EngineDouble",
        "physics_validated": False,
        "rgbd_validated": False,
        "transport": "real loopback gRPC; service owner thread and client in same process",
        "pid": os.getpid(),
        "events": [],
        "errors": [],
        "camera_checks": [],
    }
    path = ROOT / "tests/remote/test_isaac_contract.py"
    spec = importlib.util.spec_from_file_location("cpu_evidence_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    with module.contract_server() as server, connect(server["endpoint"]) as runtime:
        evidence["endpoint"] = server["endpoint"]

        def event(name, operation):
            started = time.perf_counter()
            result = operation()
            evidence["events"].append(
                {
                    "operation": name,
                    "control_step": runtime.client.control_step,
                    "engine_double_step": runtime.client.physics_step,
                    "synthetic_time": runtime.client.sim_time,
                    "qpos": runtime.robot_state("franka").qpos.tolist(),
                    "cube_pose": runtime.entity_state("cube").pose_wxyz.tolist(),
                    "width": runtime.robot_state("franka").gripper_width_m,
                    "episode": runtime.client.episode_id,
                    "rpc_ms": (time.perf_counter() - started) * 1000,
                }
            )
            return result

        event("Reset(seed=12) A", lambda: runtime.reset(seed=12))
        event("Reset(seed=12) B", lambda: runtime.reset(seed=12))
        event("Reset(seed=13)", lambda: runtime.reset(seed=13))
        a, b, c = evidence["events"][:3]
        assert a["cube_pose"] == b["cube_pose"] and a["cube_pose"] != c["cube_pose"]
        try:
            runtime.contacts()
        except NotImplementedError as exc:
            evidence["errors"].append({"case": "contacts", "result": type(exc).__name__, "detail": str(exc)})
        else:
            raise AssertionError("unsupported contacts must not return an empty list")
        event("Reset(seed=0)", lambda: runtime.reset(seed=0))
        invalid = ActionCommand(np.r_[HOME, 0.09], CONTRACT, "joint")
        try:
            runtime.step(invalid)
        except module.RemoteError as exc:
            frame = runtime.render(CAMERA)
            assert frame.physics_step == 10 and frame.control_step == 0
            evidence["errors"].append(
                {
                    "case": "invalid_width",
                    "result": exc.code,
                    "before": 10,
                    "after": frame.physics_step,
                    "detail": str(exc),
                }
            )
        else:
            raise AssertionError("out-of-range action was accepted")
        event("Step #1", lambda: runtime.step(ActionCommand(np.r_[HOME + 0.01, 0.04], CONTRACT, "joint")))
        frame = event("Render", lambda: runtime.render(CAMERA))
        assert frame.physics_step == 22 and frame.control_step == 1
        result = event(
            "Step #2", lambda: runtime.step(ActionCommand(np.r_[HOME + 0.02, 0.04], CONTRACT, "joint"))
        )
        assert result.truncated
        try:
            runtime.step(ActionCommand(np.r_[HOME, 0.04], CONTRACT, "joint"))
        except module.RemoteError as exc:
            frame = runtime.render(CAMERA)
            assert frame.physics_step == 34
            evidence["errors"].append(
                {
                    "case": "finished",
                    "result": exc.code,
                    "before": 34,
                    "after": frame.physics_step,
                    "detail": str(exc),
                }
            )
        else:
            raise AssertionError("finished episode accepted another step")

    with module.contract_server(broken_step=True) as server, module.Client(server["endpoint"]) as client:
        client.reset()
        try:
            client.step(np.r_[HOME, 0.04], contract=CONTRACT, frame="joint")
        except module.RemoteError as exc:
            assert exc.code == "INTERNAL" and client.failed
            evidence["errors"].append(
                {
                    "case": "extra_steps",
                    "result": exc.code,
                    "client_failed": client.failed,
                    "detail": str(exc),
                }
            )
        else:
            raise AssertionError("extra substeps were accepted")
    for provider_guard in [True, False]:
        with module.contract_server(broken_idle=True, provider_idle_guard=provider_guard) as server:
            assert server["engine"].idled.wait(5)
        assert len(server["errors"]) == 1
        evidence["errors"].append(
            {
                "case": "idle_provider" if provider_guard else "idle_server",
                "result": "RuntimeError",
                "detail": str(server["errors"][0]),
            }
        )

    for defect in ["stale", "no_stamp", "wrong_size", "no_depth", "bad_rgb"]:
        data = {
            "rendering_time": 2.0,
            "rgb": np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8),
            "distance_to_image_plane": np.ones((HEIGHT, WIDTH), dtype=np.float32),
        }
        if defect == "stale":
            data["rendering_time"] = 1.5
        elif defect == "no_stamp":
            del data["rendering_time"]
        elif defect == "wrong_size":
            data["distance_to_image_plane"] = np.ones((1, 2), dtype=np.float32)
        elif defect == "no_depth":
            data["distance_to_image_plane"][:] = np.inf
        else:
            data["rgb"] = np.zeros((HEIGHT, WIDTH, 4), dtype=np.float32)
        try:
            camera_arrays(data, 2.0)
        except RuntimeError as exc:
            evidence["camera_checks"].append({"case": defect, "result": "REJECTED", "detail": str(exc)})
        else:
            raise AssertionError(f"camera accepted {defect}")
    depth = np.full((HEIGHT, WIDTH), 2.5)
    depth[0, :4] = [np.nan, np.inf, -1, 0]
    _, cleaned = camera_arrays(
        {
            "rendering_time": 2.0,
            "rgb": np.zeros((HEIGHT, WIDTH, 4), dtype=np.uint8),
            "distance_to_image_plane": depth,
        },
        2.0,
    )
    assert np.array_equal(cleaned[0, :4], np.zeros(4)) and cleaned[1, 1] == 2.5
    evidence["depth_cleaning"] = {
        "input": ["NaN", "+Inf", -1, 0, 2.5],
        "output": cleaned[0, :5].tolist(),
        "dtype": str(cleaned.dtype),
    }
    return plain(evidence)


@lru_cache(maxsize=64)
def font(size, mono=False, cjk=False):
    # Droid's CJK fallback has no Latin glyphs. Pillow does not fall back
    # automatically, so mixed Chinese/Latin labels must use explicit runs.
    if cjk:
        path = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
    elif mono:
        path = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
    else:
        path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    return ImageFont.truetype(path, size)


def text(draw, xy, value, size=24, color=WHITE, mono=False):
    x, y = xy
    for cjk, chars in groupby(str(value), key=lambda char: ord(char) >= 0x2E80):
        run = "".join(chars)
        face = font(size, mono, cjk)
        draw.text((x, y + size), run, font=face, fill=color, anchor="ls")
        x += draw.textlength(run, font=face)


def box(draw, rect, color=PANEL, outline=EDGE):
    draw.rounded_rectangle(rect, radius=18, fill=color, outline=outline, width=2)


def pill(draw, xy, value, color=GREEN, width=180):
    x, y = xy
    draw.rounded_rectangle((x, y, x + width, y + 36), radius=18, fill=color)
    text(draw, (x + 13, y + 5), value, 20, BG)


def base(chapter, t):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    text(d, (44, 25), "ALPHA GYM  /  CPU VALIDATION", 22, BLUE, True)
    text(d, (44, 64), CHAPTERS[chapter], 42)
    pill(d, (1170, 40), "208 / 208  PASS", width=380)
    text(d, (45, 798), "软件层测试可视化  ·  EngineDouble / 合成输入  ·  未运行 Isaac 物理或 RTX", 24, AMBER)
    for i, name in enumerate(CHAPTERS):
        x = 44 + i * 254
        d.rounded_rectangle((x, 854, x + 238, 859), radius=2, fill=BLUE if i <= chapter else EDGE)
        text(d, (x, 869), f"{i + 1:02d}  {name}", 16, WHITE if i == chapter else MUTED)
    d.rectangle((44, 840, 44 + 1512 * min(t / DURATION, 1), 842), fill=GREEN)
    return im, d


def overview(d, e, p):
    box(d, (44, 146, 960, 750))
    text(d, (76, 172), "208 个测试用例：全部通过", 33)
    text(d, (76, 222), "原有回归 195 项 + 新增 Isaac 接口测试 13 项", 23, MUTED)
    revealed = int(min(1, p * 2) * 208)
    for i in range(208):
        x, y = 76 + (i % 26) * 32, 292 + (i // 26) * 37
        color = GREEN if i < 195 else BLUE
        d.rounded_rectangle((x, y, x + 24, y + 27), radius=5, fill=color if i < revealed else EDGE)
    text(d, (76, 632), f"JUnit 实测耗时  {float(e['suite']['time']):.2f} s", 27, GREEN)
    text(d, (76, 680), "每个方格对应 1 个已通过用例；动画仅用于阅读", 22, MUTED)
    box(d, (988, 146, 1556, 750))
    text(d, (1020, 178), "证据来源", 31)
    for y, title, sub in [
        (248, "JUnit 原始报告", "2026-09-26 · 本地 WSL CPU 回归"),
        (359, "本次重新采集的 RPC 记录", "真实 TCP / 同进程不同线程 / EngineDouble"),
        (470, "源码指纹一致", "录制前核对全部已验证源文件 SHA-256"),
    ]:
        text(d, (1020, y), title, 26, BLUE)
        text(d, (1020, y + 43), sub, 20, MUTED)
    text(d, (1020, 603), "这段视频展示测试证据", 29)
    text(d, (1020, 651), "不展示真实机械臂物理运动", 25, AMBER)


def rpc(d, e, p):
    names = ["Python 客户端", "gRPC / TCP", "Isaac 适配器", "EngineDouble"]
    for i, name in enumerate(names):
        x = 44 + 392 * i
        box(d, (x, 147, x + 334, 236), outline=BLUE if i == int(p * 16) % 4 else EDGE)
        text(d, (x + 22, 171), name, 27)
        if i < 3:
            d.line((x + 340, 192, x + 381, 192), fill=BLUE, width=3)
            d.polygon([(x + 382, 192), (x + 373, 185), (x + 373, 199)], fill=BLUE)
    sequence = [e["events"][i] for i in [3, 4, 5, 6]]
    selected = min(3, int(p * 4))
    row = sequence[selected]
    box(d, (44, 265, 905, 750))
    text(d, (76, 287), "收到的状态（离散采样，不插值伪造运动）", 26)
    text(d, (76, 340), "操作", 21, MUTED)
    text(d, (386, 340), "控制步", 21, MUTED)
    text(d, (550, 340), "替身步计数", 21, MUTED)
    text(d, (752, 340), "+ 步数", 21, MUTED)
    for i, item in enumerate(sequence):
        y = 387 + 74 * i
        if i == selected:
            d.rounded_rectangle((66, y - 9, 881, y + 53), radius=10, fill="#203c51")
        text(d, (80, y), item["operation"], 24, WHITE, True)
        text(d, (410, y), item["control_step"], 29, GREEN, True)
        text(d, (604, y), item["engine_double_step"], 29, BLUE, True)
        delta = "--" if i == 0 else str(item["engine_double_step"] - sequence[i - 1]["engine_double_step"])
        text(d, (790, y), delta, 26, AMBER, True)
    text(d, (78, 701), "Render 保持计数不变；每个 Step 增加 12 个替身子步", 22, MUTED)
    box(d, (932, 265, 1556, 750))
    text(d, (966, 290), "当前响应", 28)
    text(d, (966, 345), row["operation"], 30, BLUE, True)
    for i in range(7):
        y = 411 + i * 37
        text(d, (966, y), f"q{i + 1}", 20, MUTED, True)
        d.rectangle((1036, y + 5, 1300, y + 19), fill=EDGE)
        offset = abs(row["qpos"][i] - HOME[i])
        if offset:
            d.rectangle((1036, y + 5, 1036 + offset / 0.02 * 264, y + 19), fill=GREEN)
        text(d, (1335, y - 3), f"{row['qpos'][i]:+.3f}", 22, WHITE, True)
    text(d, (966, 701), "条形：相对 HOME 的关节状态差 / rad", 22, MUTED)


def seeds(d, e, p):
    box(d, (44, 146, 885, 750))
    text(d, (76, 175), "初始方块位置：seed 决定二维采样点", 29)
    text(d, (76, 220), "仅画状态数据，不是仿真场景渲染", 23, AMBER)
    x0, y0, span = 172, 655, 350
    for i in range(5):
        q = 0.26 + i * 0.02
        x, y = x0 + i * span / 4, y0 - i * span / 4
        d.line((x, y0 - span, x, y0), fill=EDGE)
        d.line((x0, y, x0 + span, y), fill=EDGE)
        text(d, (x - 18, y0 + 14), f"{q:.2f}", 17, MUTED, True)
        text(d, (100, y - 8), f"{q:.2f}", 17, MUTED, True)
    text(d, (600, 670), "x / m", 18, MUTED, True)
    text(d, (108, 260), "y / m", 18, MUTED, True)
    for i in [0, 2]:
        item = e["events"][i]
        x, y = item["cube_pose"][:2]
        px, py = x0 + (x - 0.26) / 0.08 * span, y0 - (y - 0.26) / 0.08 * span
        color = BLUE if i == 0 else GREEN
        if p > 0.12 + i * 0.15:
            d.ellipse((px - 12, py - 12, px + 12, py + 12), fill=color)
            if i == 0:
                d.ellipse((px - 20, py - 20, px + 20, py + 20), outline=BLUE, width=3)
            text(d, (px + 28, py - 15), "seed 12 × 2" if i == 0 else "seed 13", 22, color)
    box(d, (913, 146, 1556, 750))
    text(d, (945, 178), "同 seed 重复 / 改 seed 变化", 29)
    for i, item in enumerate(e["events"][:3]):
        y = 255 + 107 * i
        text(d, (945, y), item["operation"], 24, BLUE, True)
        xyz = item["cube_pose"][:3]
        text(d, (945, y + 42), " / ".join(f"{v:.6f}" for v in xyz), 24, WHITE, True)
    pill(d, (945, 602), "PASS  同 seed 初始位姿完全一致", width=566)
    text(d, (945, 670), "这是初始状态可重复性，不是物理确定性证明", 23, MUTED)


def errors(d, e, p):
    items = [
        ("invalid_width", "夹爪目标越界", "输入 0.09 m，允许范围 0–0.08 m", "替身步计数 10 → 10"),
        ("finished", "结束后继续 Step", "horizon=2 后拒绝第三次动作", "替身步计数 34 → 34"),
        ("extra_steps", "故意执行多余子步", "预期 12，测试替身故意执行 24", "客户端立即失效，停止继续控制"),
        ("idle_server", "空闲回调偷跑一步", "服务循环检测实际计数变化", "抛出异常并释放服务资源"),
    ]
    for i, (key, title, detail, outcome) in enumerate(items):
        x, y = 44 + (i % 2) * 770, 148 + (i // 2) * 305
        box(d, (x, y, x + 740, y + 280), outline=AMBER if i == min(3, int(p * 4)) else EDGE)
        text(d, (x + 28, y + 24), title, 30)
        text(d, (x + 28, y + 85), detail, 23, MUTED)
        result = next(row for row in e["errors"] if row["case"] == key)
        text(d, (x + 28, y + 130), result["result"], 27, AMBER, True)
        text(d, (x + 28, y + 187), outcome, 25, GREEN)
        text(d, (x + 28, y + 233), "预期异常已捕获 = 测试通过", 20, MUTED)


def cameras(d, e, p):
    box(d, (44, 146, 985, 750))
    text(d, (76, 172), "合成数组 → 相机输入校验 → 明确拒绝", 31)
    text(d, (76, 223), "这里测试数据契约；没有调用 Isaac 相机", 24, AMBER)
    labels = [
        "过期时间戳：1.5 s ≠ 2.0 s",
        "缺少采集时间戳",
        "深度尺寸错误：1×2",
        "深度全部无效：+Inf",
        "RGB 类型错误：float32",
    ]
    for i, (label, row) in enumerate(zip(labels, e["camera_checks"], strict=True)):
        y = 292 + i * 77
        color = GREEN if p > i * 0.11 else MUTED
        text(d, (78, y), label, 27)
        text(d, (765, y + 2), row["result"], 23, color, True)
    box(d, (1013, 146, 1556, 750))
    text(d, (1045, 179), "有效深度仍保留米制", 28)
    for i, (before, after) in enumerate(
        zip(e["depth_cleaning"]["input"], e["depth_cleaning"]["output"], strict=True)
    ):
        y = 285 + i * 66
        text(d, (1053, y), str(before), 29, AMBER if i < 4 else GREEN, True)
        text(d, (1216, y), "→", 29, MUTED)
        text(d, (1310, y), str(after), 29, GREEN, True)
    text(d, (1045, 666), "输出 float32；无效值统一为 0", 22, MUTED)


def summary(d, e, p):
    box(d, (44, 146, 1027, 750))
    text(d, (76, 173), "新增 13 项接口测试全部通过", 31)
    labels = [
        "RPC 与 Runtime 类型",
        "越界动作不执行",
        "拒绝替身冒充实机",
        "多余子步导致失败",
        "适配器 idle 时钟保护",
        "服务循环 idle 时钟保护",
        "拒绝过期帧",
        "拒绝无时间戳帧",
        "拒绝错误深度尺寸",
        "拒绝全无效深度",
        "拒绝错误 RGB 类型",
        "深度清洗与副本隔离",
        "导入不启动模拟器",
    ]
    for i, (label, case) in enumerate(zip(labels, e["new_tests"], strict=True)):
        x, y = 76 + (i // 7) * 474, 260 + (i % 7) * 64
        text(d, (x, y), "PASS", 20, GREEN, True)
        text(d, (x + 76, y - 1), label, 23)
        text(d, (x + 76, y + 27), f"{float(case['time']) * 1000:.0f} ms", 16, MUTED, True)
    box(d, (1055, 146, 1556, 750))
    text(d, (1087, 179), "当前验证边界", 30)
    text(d, (1087, 269), "已通过", 27, GREEN)
    text(d, (1087, 319), "CPU 接口 / 状态 / 序列化", 24)
    text(d, (1087, 365), "错误处理 / 时间契约", 24)
    text(d, (1087, 458), "待 Windows 环境就绪", 27, AMBER)
    text(d, (1087, 511), "真实 Isaac 物理与 RTX", 24)
    text(d, (1087, 559), "接触读取与深度标定", 24)
    text(d, (1087, 607), "Windows ↔ WSL 端对端", 24)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("artifacts/isaac_franka_wsl_20260926"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/isaac_cpu_video_20260926"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    evidence = collect(args.source)
    (args.output / "evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
    video = args.output / "isaac_cpu_tests.mp4"
    renderers = [overview, rpc, seeds, errors, cameras, summary]
    thumbnails = []
    with imageio.get_writer(
        video,
        fps=FPS,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    ) as out:
        for frame in range(DURATION * FPS):
            t = frame / FPS
            chapter = min(5, int(t // 8))
            progress = (t % 8) / 8
            im, draw = base(chapter, t)
            renderers[chapter](draw, evidence, progress)
            out.append_data(np.asarray(im))
            if frame % (8 * FPS) == 5 * FPS:
                thumbnails.append(im.copy())
                if chapter == 0:
                    im.save(args.output / "cover.png")
            if frame % (8 * FPS) == 0:
                print(f"Rendering chapter {chapter + 1}/6: {CHAPTERS[chapter]}", flush=True)
    sheet = Image.new("RGB", (1600, 1350), BG)
    for i, im in enumerate(thumbnails):
        sheet.paste(im.resize((800, 450), Image.Resampling.LANCZOS), ((i % 2) * 800, (i // 2) * 450))
    sheet.save(args.output / "review.png")
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_name,width,height,nb_frames,r_frame_rate",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(video),
            ],
            text=True,
        )
    )
    assert float(probe["format"]["duration"]) == DURATION
    assert int(probe["streams"][0]["nb_frames"]) == FPS * DURATION
    result = {
        "video": str(video),
        "sha256": digest(video),
        "ffprobe": probe,
        "evidence_sha256": digest(args.output / "evidence.json"),
        "source_script_sha256": digest(__file__),
        "scope": evidence["kind"],
    }
    (args.output / "video_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
