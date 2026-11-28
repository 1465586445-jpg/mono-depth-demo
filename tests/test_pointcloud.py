"""Stage 4 acceptance test: point cloud back-projection + visualization.

Run from repo root:
    .venv\\Scripts\\python tests/test_pointcloud.py

Checks:
  1. Synthetic geometry sanity (no model): pinhole math, y-up convention,
     BGR->RGB conversion, invalid-depth filtering incl. z_min/z_max boundaries.
  2. DepthEstimator on tests/assets/bus.jpg -> backproject(stride=6, fov=60,
     z_max=20); numeric assertions on shapes, dtypes, z range, valid-mask count,
     stride monotonicity, and color range.
  3. save_ply exports tests/output/pointcloud_bus.ply; header vertex count checked.
  4. Visualization: a child process opens Polyscope (register_point_cloud +
     add_color_quantity), takes ps.screenshot after frames stabilize inside the
     user callback, then exits by itself so automation never blocks forever.
     Set env PC_KEEP_OPEN=1 to keep the window open for manual inspection.
All logs are English; prints a PASS/FAIL summary; exit code 0 on PASS.
"""

import os
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from depth import DepthEstimator  # noqa: E402
from pointcloud import backproject, save_ply  # noqa: E402

ASSETS_DIR = REPO_ROOT / "tests" / "assets"
OUTPUT_DIR = REPO_ROOT / "tests" / "output"
BUS_URL = "https://ultralytics.com/images/bus.jpg"
BUS_PATH = ASSETS_DIR / "bus.jpg"

FOV_DEG = 60.0
STRIDE = 6
Z_MIN = 0.1
Z_MAX = 20.0

results = []  # list[tuple[str, bool, str]]


def record(name: str, ok: bool, detail: str) -> None:
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def ensure_bus_image() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    if not BUS_PATH.exists():
        print(f"[INFO] Downloading {BUS_URL} -> {BUS_PATH}")
        urllib.request.urlretrieve(BUS_URL, BUS_PATH)


def check_synthetic_geometry() -> tuple[bool, str]:
    h, w = 12, 16
    depth = np.full((h, w), 2.0, dtype=np.float32)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[..., 0] = 255  # pure blue in BGR -> RGB must be (0, 0, 1)

    pts, cols = backproject(depth, img, fov_deg=60.0, stride=1, z_min=0.1, z_max=10.0)
    details = []
    ok = True

    # Constant depth plane: every z == 2.0, count == all pixels.
    ok &= pts.shape == (h * w, 3) and cols.shape == (h * w, 3)
    ok &= bool(np.allclose(pts[:, 2], 2.0))
    details.append(f"plane z==2 for all {h * w} pts")

    # Row-major order of the boolean mask => first point is (u=0, v=0) top-left,
    # last point is (u=w-1, v=h-1) bottom-right. x right, y up.
    tl, br = pts[0], pts[-1]
    ok &= bool(tl[0] < 0 < br[0] and tl[1] > 0 > br[1])
    details.append(f"top-left=({tl[0]:+.3f},{tl[1]:+.3f}) bottom-right=({br[0]:+.3f},{br[1]:+.3f})")

    # Center pixel projects to the optical axis: x ~= 0 at (u, v) = (w/2, h/2).
    ok &= bool(np.allclose(cols, np.tile([0.0, 0.0, 1.0], (h * w, 1)), atol=1e-6))
    details.append("BGR(255,0,0) -> RGB(0,0,1) for all pts")

    # Filtering incl. boundaries: NaN, 0, >z_max, <z_min, ==z_min dropped; ==z_max kept.
    depth2 = depth.copy()
    depth2[0, 0] = np.nan      # non-finite  -> drop
    depth2[0, 1] = 0.0         # <= z_min    -> drop
    depth2[0, 2] = 10.0 + 1e-3  # > z_max    -> drop
    depth2[0, 3] = 0.05        # < z_min     -> drop
    depth2[0, 4] = 0.1         # == z_min    -> drop (interval is (z_min, z_max])
    depth2[0, 5] = 10.0        # == z_max    -> keep
    pts2, _ = backproject(depth2, img, fov_deg=60.0, stride=1, z_min=0.1, z_max=10.0)
    ok &= pts2.shape[0] == h * w - 5
    details.append(f"boundary filter kept {pts2.shape[0]}/{h * w} pts (expect {h * w - 5})")

    return ok, "; ".join(details)


def check_bus_numeric(depth: np.ndarray, img: np.ndarray) -> tuple[bool, str, np.ndarray, np.ndarray]:
    pts, cols = backproject(depth, img, fov_deg=FOV_DEG, stride=STRIDE,
                            z_min=Z_MIN, z_max=Z_MAX)
    ok = True

    ok &= pts.shape == cols.shape and pts.ndim == 2 and pts.shape[1] == 3
    ok &= pts.dtype == np.float32 and cols.dtype == np.float32
    ok &= bool(np.isfinite(pts).all() and np.isfinite(cols).all())

    # Point count must equal the independently computed valid-mask count.
    sampled = depth[::STRIDE, ::STRIDE]
    expected = int((np.isfinite(sampled) & (sampled > Z_MIN) & (sampled <= Z_MAX)).sum())
    ok &= pts.shape[0] == expected and expected > 0

    z = pts[:, 2]
    ok &= bool(((z > Z_MIN) & (z <= Z_MAX)).all())
    ok &= bool(cols.min() >= 0.0 and cols.max() <= 1.0)

    # Larger stride must yield fewer points (stride 12 grid is a subset of stride 6).
    pts_coarse, _ = backproject(depth, img, fov_deg=FOV_DEG, stride=STRIDE * 2,
                                z_min=Z_MIN, z_max=Z_MAX)
    pts_fine, _ = backproject(depth, img, fov_deg=FOV_DEG, stride=max(STRIDE // 2, 1),
                              z_min=Z_MIN, z_max=Z_MAX)
    ok &= pts_coarse.shape[0] < pts.shape[0] < pts_fine.shape[0]

    detail = (
        f"N={pts.shape[0]} (mask={expected}), dtype={pts.dtype}, "
        f"z in ({z.min():.2f}, {z.max():.2f}] m, cols in [{cols.min():.3f}, {cols.max():.3f}], "
        f"stride {STRIDE * 2}/{STRIDE}/{max(STRIDE // 2, 1)} -> "
        f"{pts_coarse.shape[0]}/{pts.shape[0]}/{pts_fine.shape[0]} pts"
    )
    return ok, detail, pts, cols


def check_ply(pts: np.ndarray, cols: np.ndarray) -> tuple[bool, str]:
    ply_path = OUTPUT_DIR / "pointcloud_bus.ply"
    save_ply(ply_path, pts, cols)
    with open(ply_path, "rb") as f:
        header = b""
        while not header.endswith(b"end_header\n"):
            chunk = f.read(1)
            if not chunk:
                raise RuntimeError("unexpected EOF inside PLY header")
            header += chunk
    text = header.decode("ascii")
    vertex_line = next(line for line in text.splitlines() if line.startswith("element vertex"))
    n_header = int(vertex_line.split()[-1])
    ok = text.startswith("ply\n") and n_header == pts.shape[0]
    size = ply_path.stat().st_size
    ok &= size > len(header)  # binary payload present
    return ok, f"{ply_path} ({size / 1024:.0f} KiB, header vertices={n_header})"


VIS_CHILD_SCRIPT = r'''
import os
import sys

import numpy as np
import polyscope as ps

npz_path, png_path, warm_frames = sys.argv[1], sys.argv[2], int(sys.argv[3])
data = np.load(npz_path)
pts, cols = data["pts"], data["cols"]
keep_open = os.environ.get("PC_KEEP_OPEN", "0") == "1"

ps.init()
ps.set_program_name("stage4 pointcloud bus check")
ps.set_up_dir("y_up")
ps.set_front_dir("neg_z_front")  # view from the camera side, same orientation as the photo
ps.set_ground_plane_mode("none")
cloud = ps.register_point_cloud("cloud", pts)
cloud.add_color_quantity("colors", cols, enabled=True)
cloud.set_radius(0.004, relative=True)

state = {"frame": 0, "saved": False}


def callback():
    state["frame"] += 1
    # Let rendering stabilize for a few frames, then screenshot exactly once.
    if not state["saved"] and state["frame"] >= warm_frames:
        ps.screenshot(png_path)
        state["saved"] = True
        print(f"[child] screenshot saved after {state['frame']} frames: {png_path}", flush=True)
        if not keep_open:
            # Self-exit so automated runs never block on an open window.
            os._exit(0)
        print("[child] PC_KEEP_OPEN=1 -> close the window manually to finish", flush=True)


ps.set_user_callback(callback)
ps.show()
if not state["saved"]:
    print("[child] window closed before screenshot was taken", flush=True)
    sys.exit(2)
'''


def check_visualization(pts: np.ndarray, cols: np.ndarray) -> tuple[bool, str]:
    png_path = OUTPUT_DIR / "pointcloud_bus.png"
    npz_path = OUTPUT_DIR / "_pc_vis_cache.npz"
    np.savez(npz_path, pts=pts, cols=cols)
    if png_path.exists():
        png_path.unlink()  # prove this run produced a fresh screenshot
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(VIS_CHILD_SCRIPT)
        child_path = f.name
    try:
        print("[INFO] Launching Polyscope child process (screenshot then self-exit)...")
        proc = subprocess.run(
            [sys.executable, child_path, str(npz_path), str(png_path), "30"],
            capture_output=True, text=True, timeout=240,
            env={**os.environ},
        )
        for line in (proc.stdout or "").splitlines():
            print(f"       {line}")
        for line in (proc.stderr or "").splitlines()[-20:]:
            print(f"       [stderr] {line}")
        ok = proc.returncode == 0 and png_path.exists() and png_path.stat().st_size > 10_000
        detail = (
            f"child rc={proc.returncode}, screenshot={png_path} "
            f"({png_path.stat().st_size / 1024:.0f} KiB)" if png_path.exists()
            else f"child rc={proc.returncode}, screenshot missing"
        )
        return ok, detail
    except subprocess.TimeoutExpired:
        return False, "child process timed out after 240 s (window never closed / no screenshot)"
    finally:
        for p in (npz_path, Path(child_path)):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass


def main() -> int:
    print("=== Stage 4 acceptance: point cloud back-projection ===")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pts = cols = None

    try:
        ok, detail = check_synthetic_geometry()
    except Exception as exc:
        ok, detail = False, f"{type(exc).__name__}: {exc}"
    record("synthetic geometry (pinhole/y-up/BGR->RGB/filtering)", ok, detail)

    try:
        ensure_bus_image()
        img = cv2.imread(str(BUS_PATH))
        if img is None:
            raise RuntimeError(f"failed to read {BUS_PATH}")
        print(f"[INFO] bus.jpg: {img.shape[1]}x{img.shape[0]}")
        print("[INFO] Loading DepthEstimator (model init, may take a while)...")
        est = DepthEstimator()
        print("[INFO] Model loaded. Running inference...")
        depth = est.infer(img)
        print(f"[INFO] depth: {depth.shape} {depth.dtype}, "
              f"min={depth.min():.2f} m, max={depth.max():.2f} m")
        try:
            ok, detail, pts, cols = check_bus_numeric(depth, img)
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        record(f"bus.jpg backproject (stride={STRIDE}, fov={FOV_DEG}, z_max={Z_MAX})",
               ok, detail)
        if pts is not None:
            try:
                ok, detail = check_ply(pts, cols)
            except Exception as exc:
                ok, detail = False, f"{type(exc).__name__}: {exc}"
            record("save_ply export + header check", ok, detail)
            try:
                ok, detail = check_visualization(pts, cols)
            except Exception as exc:
                ok, detail = False, f"{type(exc).__name__}: {exc}"
            record("polyscope visualization + screenshot", ok, detail)
        else:
            record("save_ply export + header check", False, "skipped: no point cloud")
            record("polyscope visualization + screenshot", False, "skipped: no point cloud")
    except Exception as exc:
        record("setup (assets/model/inference)", False, f"{type(exc).__name__}: {exc}")

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print("=" * 40)
    print(f"SUMMARY: {passed}/{total} checks passed -> {'PASS' if passed == total else 'FAIL'}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())



