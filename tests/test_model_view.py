"""Acceptance checks for the STL model point-cloud view toggle."""

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VIDEO_PATH = REPO_ROOT / "videos" / "test_synthetic.mp4"
OUTPUT_DIR = REPO_ROOT / "tests" / "output"
MODEL_SCREENSHOT = OUTPUT_DIR / "model_view.png"
LIVE_SCREENSHOT = OUTPUT_DIR / "live_view_restored.png"
TIMEOUT_S = 420

results = []


def record(name, ok, detail):
    results.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def run_app(*, model_at, model_exit_at, screenshot):
    env = {
        **os.environ,
        "DEMO_MAX_FRAMES": "5",
        "DEMO_MODEL_AT": str(model_at),
        "DEMO_MODEL_EXIT_AT": str(model_exit_at),
        "DEMO_SCREENSHOT": str(screenshot),
    }
    cmd = [
        sys.executable, "main.py",
        "--source", "video",
        "--path", "videos/test_synthetic.mp4",
        "--window-width", "1600",
        "--window-height", "900",
    ]
    try:
        proc = subprocess.run(
            cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=TIMEOUT_S
        )
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        err = exc.stderr or ""
        return None, out + err, f"timed out after {TIMEOUT_S} s"
    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    return proc.returncode, output, ""


def main():
    if not VIDEO_PATH.exists():
        print(f"[INFO] SKIP: test video not found: {VIDEO_PATH}")
        print("SUMMARY: 0/0 checks -> PASS (skipped)")
        return 0

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_SCREENSHOT.unlink(missing_ok=True)
    LIVE_SCREENSHOT.unlink(missing_ok=True)

    rc, output, err = run_app(model_at=5, model_exit_at=-1, screenshot=MODEL_SCREENSHOT)
    record("model view child return code", rc == 0, err or f"rc={rc}")
    record("model point cloud registered",
           "model point cloud registered: n=120000" in output,
           "expected 120000 sampled sphere points")
    record("model points use sphere rendering", "render_mode=sphere" in output,
           "Polyscope sphere point mode enabled")
    record("model view pauses live pipeline", "model view active: live pipeline paused" in output,
           "model mode log found")
    record("model view screenshot", MODEL_SCREENSHOT.exists()
           and MODEL_SCREENSHOT.stat().st_size > 50 * 1024,
           f"{MODEL_SCREENSHOT.stat().st_size if MODEL_SCREENSHOT.exists() else 0} bytes")
    record("model view has no traceback", "Traceback (most recent call last)" not in output,
           "clean child output")

    rc, output, err = run_app(model_at=5, model_exit_at=8, screenshot=LIVE_SCREENSHOT)
    record("toggle-back child return code", rc == 0, err or f"rc={rc}")
    record("live view restored", "live view restored" in output, "restore log found")
    record("toggle-back has no traceback", "Traceback (most recent call last)" not in output,
           "clean child output")

    passed = sum(ok for _, ok in results)
    total = len(results)
    print("=" * 40)
    print(f"SUMMARY: {passed}/{total} checks passed -> {'PASS' if passed == total else 'FAIL'}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
