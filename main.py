"""Stage 5 entry point: monocular video -> pseudo-color depth + point cloud,
presented in a single fullscreen-capable Polyscope window.

Usage (from repo root, venv python):
    python main.py --source video --path videos/test_synthetic.mp4
    python main.py --source camera --index 0

Automation hooks (environment variables, used by tests/test_app.py):
    DEMO_MAX_FRAMES    exit cleanly after this many processed frames
    DEMO_SCREENSHOT    OS-level window capture saved to this path before exit
    DEMO_SWITCH_AT     processed-frame index at which a data-source switch runs
    DEMO_SWITCH_TARGET "kind:value" for the demo switch (default: reopen the
                       video file -- deterministic and exercises the full
                       release+reopen path; use camera:N to force a camera
                       switch, with automatic fallback to the other kind)
    DEMO_PAUSE_AT      callback tick at which playback pauses (ticks advance
                       even while paused, unlike processed-frame counts)
    DEMO_SEEK_AT       callback tick at which a video seek runs
    DEMO_SEEK_TO       target frame index for DEMO_SEEK_AT (default 0)
    DEMO_RESUME_AT     callback tick at which playback resumes
    DEMO_MODEL_AT      callback tick at which the STL model point cloud is shown
    DEMO_MODEL_EXIT_AT callback tick at which the live point cloud is restored
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))


def log(msg: str) -> None:
    print(msg, flush=True)


def env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "")
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Monocular depth demo: pseudo-color depth + Polyscope point "
                    "cloud in one window.")
    p.add_argument("--source", choices=["video", "camera"], default="video",
                   help="initial data source (default: video)")
    p.add_argument("--path", default="videos/test_synthetic.mp4",
                   help="video file path for --source video")
    p.add_argument("--index", type=int, default=0,
                   help="UVC camera index for --source camera")
    p.add_argument("--fov", type=float, default=60.0,
                   help="horizontal field of view in degrees (default: 60)")
    p.add_argument("--stride", type=int, default=4,
                   help="point cloud grid sampling stride (default: 4)")
    p.add_argument("--z-max", type=float, default=10.0, dest="z_max",
                   help="max depth in meters for coloring and display (default: 10)")
    p.add_argument("--window-width", type=int, default=1600)
    p.add_argument("--window-height", type=int, default=900)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    log(f"[APP] config: source={args.source} path={args.path} index={args.index} "
        f"fov={args.fov} stride={args.stride} z_max={args.z_max} "
        f"window={args.window_width}x{args.window_height}")

    from source import Source
    from depth import DepthEstimator
    from ui import DemoApp

    value = args.path if args.source == "video" else args.index
    try:
        src = Source(args.source, value)
    except (IOError, ValueError) as exc:
        log(f"[ERROR] failed to open initial source {args.source}:{value}: {exc}")
        return 2
    log(f"[APP] source opened: kind={src.kind} value={value} "
        f"{src.width}x{src.height} @ {src.fps:.2f} fps")

    log("[APP] loading depth model (this can take a while)...")
    try:
        est = DepthEstimator()
    except Exception as exc:
        log(f"[ERROR] failed to load depth model: {type(exc).__name__}: {exc}")
        src.release()
        return 2
    log(f"[APP] depth model ready (imgsz={est.imgsz} device={est.device} "
        f"half={est.half})")

    max_frames = env_int("DEMO_MAX_FRAMES", 0)
    screenshot = os.environ.get("DEMO_SCREENSHOT", "")
    switch_at = env_int("DEMO_SWITCH_AT", -1)
    switch_target = os.environ.get("DEMO_SWITCH_TARGET", "")
    pause_at = env_int("DEMO_PAUSE_AT", -1)
    seek_at = env_int("DEMO_SEEK_AT", -1)
    seek_to = env_int("DEMO_SEEK_TO", 0)
    resume_at = env_int("DEMO_RESUME_AT", -1)
    model_at = env_int("DEMO_MODEL_AT", -1)
    model_exit_at = env_int("DEMO_MODEL_EXIT_AT", -1)
    if max_frames > 0:
        log(f"[APP] demo mode: max_frames={max_frames} "
            f"screenshot={screenshot or '-'} switch_at={switch_at} "
            f"switch_target={switch_target or 'auto'} "
            f"pause_at={pause_at} seek_at={seek_at} seek_to={seek_to} "
            f"resume_at={resume_at} model_at={model_at} "
            f"model_exit_at={model_exit_at}")

    app = DemoApp(src, est,
                  fov=args.fov, stride=args.stride, z_max=args.z_max,
                  window_width=args.window_width,
                  window_height=args.window_height,
                  video_path=args.path, camera_index=args.index,
                  max_frames=max_frames, screenshot_path=screenshot,
                  switch_at=switch_at, switch_target=switch_target,
                  pause_at=pause_at, seek_at=seek_at, seek_to=seek_to,
                  resume_at=resume_at, model_at=model_at,
                  model_exit_at=model_exit_at, log=log)
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
