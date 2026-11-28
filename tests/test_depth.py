"""Stage 3 acceptance test: depth inference + fixed-range colorization.

Run from repo root:
    .venv\\Scripts\\python tests/test_depth.py

Checks:
  1. Inference on tests/assets/bus.jpg; saves a default colorized PNG.
  2. 200-frame throughput on a synthetic 720p video; avg FPS must be >= 25.
  3. Three colorized PNGs with different fixed (vmin, vmax) ranges; verifies
     fixed-range colorization is deterministic and range-dependent.
All logs are English; prints a PASS/FAIL summary; exit code 0 on PASS.
"""

import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from depth import DepthEstimator  # noqa: E402

ASSETS_DIR = REPO_ROOT / "tests" / "assets"
OUTPUT_DIR = REPO_ROOT / "tests" / "output"
VIDEO_DIR = REPO_ROOT / "videos"
BUS_URL = "https://ultralytics.com/images/bus.jpg"
BUS_PATH = ASSETS_DIR / "bus.jpg"
SYNTH_VIDEO = VIDEO_DIR / "test_synthetic.mp4"
FPS_TARGET = 25.0
N_FRAMES = 200

results = []  # list[tuple[str, bool, str]]


def record(name: str, ok: bool, detail: str) -> None:
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def ensure_bus_image() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    if not BUS_PATH.exists():
        print(f"[INFO] Downloading {BUS_URL} -> {BUS_PATH}")
        urllib.request.urlretrieve(BUS_URL, BUS_PATH)


def ensure_synthetic_video() -> None:
    """Create a 5 s 720p synthetic clip (moving shapes) if it does not exist."""
    if SYNTH_VIDEO.exists():
        print(f"[INFO] Reusing existing video: {SYNTH_VIDEO}")
        return
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    fps, w, h = 30, 1280, 720
    writer = cv2.VideoWriter(str(SYNTH_VIDEO), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"cv2.VideoWriter failed to open {SYNTH_VIDEO}")
    rng = np.random.default_rng(42)
    base = rng.integers(0, 255, (h, w, 3), dtype=np.uint8).astype(np.float32)
    for i in range(fps * 5):
        t = i / fps
        frame = base.copy()
        # drifting bright circle and rectangle to give the model real structure
        cx = int(w * (0.1 + 0.8 * (t / 5.0)))
        cv2.circle(frame, (cx, h // 2), 90, (255, 255, 255), -1)
        rx = int(w * (0.9 - 0.7 * (t / 5.0)))
        cv2.rectangle(frame, (rx, h // 4), (rx + 160, h // 4 + 220), (0, 0, 255), -1)
        writer.write(np.clip(frame, 0, 255).astype(np.uint8))
    writer.release()
    print(f"[INFO] Generated synthetic video: {SYNTH_VIDEO} (1280x720 @ 30 fps, 5 s)")


def check_bus_inference(est: DepthEstimator) -> tuple[bool, str, np.ndarray]:
    img = cv2.imread(str(BUS_PATH))
    if img is None:
        raise RuntimeError(f"failed to read {BUS_PATH}")
    depth = est.infer(img)
    h, w = img.shape[:2]
    ok_shape = depth.shape == (h, w) and depth.dtype == np.float32
    finite = np.isfinite(depth)
    valid = depth > 0
    stats = (
        f"depth {depth.shape} {depth.dtype}, valid={valid.mean() * 100:.1f}%, "
        f"min={depth[valid].min() if valid.any() else float('nan'):.2f} m, "
        f"max={depth[valid].max() if valid.any() else float('nan'):.2f} m"
    )
    color = est.colorize(depth, vmin=0.0, vmax=10.0)
    if color.shape != (h, w, 3) or color.dtype != np.uint8:
        raise RuntimeError(f"colorized output has wrong shape/dtype: {color.shape} {color.dtype}")
    out = OUTPUT_DIR / "bus_depth_default.png"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), color)
    print(f"[INFO] Saved default colorized PNG: {out}")
    return ok_shape and bool(finite.all()), stats, depth


def check_fps(est: DepthEstimator) -> tuple[bool, str]:
    cap = cv2.VideoCapture(str(SYNTH_VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open {SYNTH_VIDEO}")
    # warmup: trigger CUDA kernels, cuDNN autotune etc.
    for _ in range(5):
        ok, frame = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        est.infer(frame)
    start = time.perf_counter()
    done = 0
    while done < N_FRAMES:
        ok, frame = cap.read()
        if not ok:  # loop the clip
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        est.infer(frame)
        done += 1
    elapsed = time.perf_counter() - start
    cap.release()
    fps = N_FRAMES / elapsed
    detail = f"{N_FRAMES} frames in {elapsed:.2f} s -> avg {fps:.1f} FPS (target >= {FPS_TARGET:.0f})"
    return fps >= FPS_TARGET, detail


def check_colorize_ranges(est: DepthEstimator, depth: np.ndarray) -> tuple[bool, str]:
    ranges = [(0.0, 5.0), (0.0, 20.0), (1.0, 10.0)]
    colors = []
    for vmin, vmax in ranges:
        color = est.colorize(depth, vmin=vmin, vmax=vmax)
        out = OUTPUT_DIR / f"bus_depth_v{int(vmin)}_{int(vmax)}.png"
        cv2.imwrite(str(out), color)
        print(f"[INFO] Saved colorized PNG (vmin={vmin}, vmax={vmax}): {out}")
        colors.append(color)
    deterministic = np.array_equal(colors[0], est.colorize(depth, vmin=ranges[0][0], vmax=ranges[0][1]))
    diffs = [float(np.abs(c1.astype(np.int32) - c2.astype(np.int32)).mean()) for c1, c2 in
             ((colors[0], colors[1]), (colors[1], colors[2]))]
    ranges_effective = all(d > 1.0 for d in diffs)  # clearly different palettes per range
    detail = (
        f"deterministic={deterministic}, mean-abs-diff between ranges={diffs[0]:.2f}/{diffs[1]:.2f}; "
        f"3 PNGs saved to {OUTPUT_DIR}"
    )
    return deterministic and ranges_effective, detail


def main() -> int:
    print("=== Stage 3 acceptance: depth inference ===")
    try:
        ensure_bus_image()
        ensure_synthetic_video()
        print("[INFO] Loading DepthEstimator (model init, may take a while)...")
        est = DepthEstimator()
        print("[INFO] Model loaded.")
        try:
            ok, detail, depth = check_bus_inference(est)
        except Exception as exc:
            ok, detail, depth = False, f"{type(exc).__name__}: {exc}", None
        record("bus.jpg inference + default colorize", ok, detail)
        try:
            ok, detail = check_fps(est)
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        record(f"200-frame throughput >= {FPS_TARGET:.0f} FPS", ok, detail)
        try:
            ok, detail = (
                check_colorize_ranges(est, depth)
                if depth is not None
                else (False, "skipped: no depth from bus.jpg check")
            )
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        record("fixed-range colorization (3 PNGs)", ok, detail)
    except Exception as exc:
        record("setup (assets/video/model)", False, f"{type(exc).__name__}: {exc}")

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print("=" * 40)
    print(f"SUMMARY: {passed}/{total} checks passed -> {'PASS' if passed == total else 'FAIL'}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
