"""Stage 8 acceptance test: playback controls via DEMO_* automation hooks.

Run from repo root:
    .venv\\Scripts\\python tests/test_playback_app.py

Checks (single subprocess run of main.py, all assertions on captured output):
  1. Skip-with-PASS if videos/test_synthetic.mp4 is missing.
  2. Launch main.py with DEMO_MAX_FRAMES=300, DEMO_PAUSE_AT=100,
     DEMO_SEEK_AT=130, DEMO_SEEK_TO=75, DEMO_RESUME_AT=220 and
     DEMO_SCREENSHOT=tests/output/stage8_controls.png.
  3. Child return code == 0 and no Python traceback.
  4. The demo pause / seek / resume log lines exist; frames at resume equal
     frames at pause (no frames processed while paused).
  5. The seek log shows the position jump 100 -> 75 (ok=True); a periodic
     "[APP] frame=N ... pos=P" line after resume satisfies P == N - 25
     (deterministic: 100 frames read before the seek, then replay from 75).
  6. Screenshot exists and is larger than 50 KiB (Controls panel with the
     Browse button, Play/Pause, Loop and the progress slider visible).
  7. avg_fps >= 20 (pausing adds wall-clock time; the bar is lower than the
     Stage 5 test's 25 on purpose).
All logs are English; prints a PASS/FAIL summary; exit code 0 on PASS.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
VIDEO_PATH = REPO_ROOT / "videos" / "test_synthetic.mp4"
OUTPUT_DIR = REPO_ROOT / "tests" / "output"
SCREENSHOT_PATH = OUTPUT_DIR / "stage8_controls.png"

DEMO_MAX_FRAMES = 300
DEMO_PAUSE_AT = 100
DEMO_SEEK_AT = 130
DEMO_SEEK_TO = 75
DEMO_RESUME_AT = 220
MIN_AVG_FPS = 20.0
MIN_SCREENSHOT_BYTES = 50 * 1024
TIMEOUT_S = 420

results = []  # list[tuple[str, bool, str]]


def record(name: str, ok: bool, detail: str) -> None:
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def run_app() -> tuple[int | None, str, str]:
    env = {
        **os.environ,
        "DEMO_MAX_FRAMES": str(DEMO_MAX_FRAMES),
        "DEMO_SCREENSHOT": str(SCREENSHOT_PATH),
        "DEMO_PAUSE_AT": str(DEMO_PAUSE_AT),
        "DEMO_SEEK_AT": str(DEMO_SEEK_AT),
        "DEMO_SEEK_TO": str(DEMO_SEEK_TO),
        "DEMO_RESUME_AT": str(DEMO_RESUME_AT),
    }
    cmd = [
        sys.executable, "main.py",
        "--source", "video",
        "--path", "videos/test_synthetic.mp4",
        "--fov", "60",
        "--stride", "4",
        "--z-max", "10.0",
        "--window-width", "1600",
        "--window-height", "900",
    ]
    print(f"[INFO] Launching: {' '.join(cmd)}")
    print(f"[INFO] env: DEMO_MAX_FRAMES={DEMO_MAX_FRAMES} "
          f"DEMO_PAUSE_AT={DEMO_PAUSE_AT} DEMO_SEEK_AT={DEMO_SEEK_AT} "
          f"DEMO_SEEK_TO={DEMO_SEEK_TO} DEMO_RESUME_AT={DEMO_RESUME_AT}")
    try:
        proc = subprocess.run(
            cmd, cwd=REPO_ROOT, env=env,
            capture_output=True, text=True, timeout=TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        err = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        return None, out + err, f"timed out after {TIMEOUT_S} s"
    for line in (proc.stdout or "").splitlines():
        print(f"       {line}")
    for line in (proc.stderr or "").splitlines()[-30:]:
        print(f"       [stderr] {line}")
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    return proc.returncode, combined, ""


def check_pause_resume(output: str) -> tuple[bool, str]:
    pause = re.search(r"\[APP\] demo pause at tick=(\d+) frames=(\d+)", output)
    resume = re.search(r"\[APP\] demo resume at tick=(\d+) frames=(\d+)", output)
    if not pause or not resume:
        return False, "demo pause/resume lines missing"
    f_pause, f_resume = int(pause.group(2)), int(resume.group(2))
    ok = f_pause == f_resume
    return ok, (f"frames at pause={f_pause}, at resume={f_resume} "
                f"(expect equal: no frames processed while paused)")


def check_seek(output: str) -> tuple[bool, str]:
    seek = re.search(
        r"\[APP\] demo seek at tick=\d+: pos (\d+) -> (\d+) \(ok=(\w+)\)",
        output)
    if not seek:
        return False, "demo seek line missing"
    before, after, ok_flag = int(seek.group(1)), int(seek.group(2)), seek.group(3)
    ok = after == DEMO_SEEK_TO and ok_flag == "True" and before != after
    return ok, f"pos {before} -> {after} (ok={ok_flag}), expect -> {DEMO_SEEK_TO}"


def check_post_resume_positions(output: str) -> tuple[bool, str]:
    pause = re.search(r"\[APP\] demo pause at tick=\d+ frames=(\d+)", output)
    if not pause:
        return False, "demo pause line missing"
    f_pause = int(pause.group(1))
    hits = []
    for m in re.finditer(r"\[APP\] frame=(\d+) fps=[\d.]+ "
                         r"avg_fps=[\d.]+ points=\d+ pos=(\d+)", output):
        n, pos = int(m.group(1)), int(m.group(2))
        if n > f_pause and pos == n - (f_pause - DEMO_SEEK_TO):
            hits.append((n, pos))
    ok = bool(hits)
    return ok, (f"post-resume (frame,pos) pairs matching pos=frame-"
                f"{f_pause - DEMO_SEEK_TO}: {hits or 'none'}")


def check_avg_fps(output: str) -> tuple[bool, str]:
    matches = re.findall(r"\[APP\] exit: frames=(\d+) avg_fps=([\d.]+)", output)
    if not matches:
        return False, "no '[APP] exit: frames=... avg_fps=...' line found"
    frames, avg_fps = matches[-1]
    ok = int(frames) == DEMO_MAX_FRAMES and float(avg_fps) >= MIN_AVG_FPS
    return ok, f"frames={frames} avg_fps={avg_fps} (expect frames={DEMO_MAX_FRAMES}, avg_fps>={MIN_AVG_FPS})"


def check_screenshot() -> tuple[bool, str]:
    if not SCREENSHOT_PATH.exists():
        return False, f"screenshot missing: {SCREENSHOT_PATH}"
    size = SCREENSHOT_PATH.stat().st_size
    ok = size > MIN_SCREENSHOT_BYTES
    return ok, f"{SCREENSHOT_PATH} ({size / 1024:.0f} KiB, expect > {MIN_SCREENSHOT_BYTES // 1024} KiB)"


def check_no_traceback(output: str) -> tuple[bool, str]:
    bad = "Traceback (most recent call last)" in output
    return not bad, "no Python traceback in child output" if not bad else "Python traceback found in child output"


def main() -> int:
    print("=== Stage 8 acceptance: playback controls (pause/seek/resume) ===")

    if not VIDEO_PATH.exists():
        print(f"[INFO] SKIP: test video not found: {VIDEO_PATH}")
        print("SUMMARY: 0/0 checks -> PASS (skipped)")
        return 0

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if SCREENSHOT_PATH.exists():
        SCREENSHOT_PATH.unlink()  # prove this run produced a fresh screenshot

    rc, output, err = run_app()

    checks = [
        ("child process return code", lambda: (
            (rc == 0, f"child return code = {rc} (expect 0)") if rc is not None
            else (False, err))),
        ("pause freezes frame processing", lambda: check_pause_resume(output)),
        (f"demo seek jumps to frame {DEMO_SEEK_TO}", lambda: check_seek(output)),
        ("post-resume positions continue from seek target",
         lambda: check_post_resume_positions(output)),
        (f"final exit line avg_fps >= {MIN_AVG_FPS}", lambda: check_avg_fps(output)),
        ("controls screenshot saved (>50 KiB)", check_screenshot),
        ("no Python traceback in child output", lambda: check_no_traceback(output)),
    ]
    for name, fn in checks:
        try:
            ok, detail = fn()
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        record(name, ok, detail)

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print("=" * 40)
    print(f"SUMMARY: {passed}/{total} checks passed -> {'PASS' if passed == total else 'FAIL'}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
