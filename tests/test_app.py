"""Stage 5 acceptance test: Polyscope single-window demo app (main.py).

Run from repo root:
    .venv\\Scripts\\python tests/test_app.py

Checks (single subprocess run of main.py, all assertions on captured output):
  0. Static (always runs, even without the video): PANEL_FLAGS in src/ui.py
     must not contain the imgui NoMouseInputs bit -- Stage 7 regression
     guard for the dead Controls panel.
  1. Skip-with-PASS if videos/test_synthetic.mp4 is missing.
  2. Launch main.py with DEMO_MAX_FRAMES=300, DEMO_SCREENSHOT pointing at
     tests/output/stage5_window.png (stale copy deleted first) and
     DEMO_SWITCH_AT=150; generous 420 s timeout; child output echoed.
  3. Child return code == 0 (TimeoutExpired counts as FAIL).
  4. Screenshot exists and is larger than 50 KiB.
  5. Final "[APP] exit: frames=300 avg_fps=XX.X" line reports avg_fps >= 25.0.
  6. A "switch ok" line exists AND at least one "[APP] frame=N ..." line with
     N > 150 appears AFTER it (frames kept flowing post-switch); the child
     output contains no Python traceback.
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
SCREENSHOT_PATH = OUTPUT_DIR / "stage5_window.png"

DEMO_MAX_FRAMES = 300
DEMO_SWITCH_AT = 150
MIN_AVG_FPS = 25.0
MIN_SCREENSHOT_BYTES = 50 * 1024
TIMEOUT_S = 420

results = []  # list[tuple[str, bool, str]]


def record(name: str, ok: bool, detail: str) -> None:
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def run_app() -> tuple[int | None, str, str]:
    """Launch main.py once; return (returncode, combined_output, error_note)."""
    env = {
        **os.environ,
        "DEMO_MAX_FRAMES": str(DEMO_MAX_FRAMES),
        "DEMO_SCREENSHOT": str(SCREENSHOT_PATH),
        "DEMO_SWITCH_AT": str(DEMO_SWITCH_AT),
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
          f"DEMO_SWITCH_AT={DEMO_SWITCH_AT} DEMO_SCREENSHOT={SCREENSHOT_PATH}")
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


def check_returncode(rc: int | None, err: str) -> tuple[bool, str]:
    if rc is None:
        return False, err
    return rc == 0, f"child return code = {rc} (expect 0)"


def check_screenshot() -> tuple[bool, str]:
    if not SCREENSHOT_PATH.exists():
        return False, f"screenshot missing: {SCREENSHOT_PATH}"
    size = SCREENSHOT_PATH.stat().st_size
    ok = size > MIN_SCREENSHOT_BYTES
    return ok, f"{SCREENSHOT_PATH} ({size / 1024:.0f} KiB, expect > {MIN_SCREENSHOT_BYTES // 1024} KiB)"


def check_avg_fps(output: str) -> tuple[bool, str]:
    matches = re.findall(r"\[APP\] exit: frames=(\d+) avg_fps=([\d.]+)", output)
    if not matches:
        return False, "no '[APP] exit: frames=... avg_fps=...' line found"
    frames, avg_fps = matches[-1]  # final exit line wins
    ok = int(frames) == DEMO_MAX_FRAMES and float(avg_fps) >= MIN_AVG_FPS
    return ok, f"frames={frames} avg_fps={avg_fps} (expect frames={DEMO_MAX_FRAMES}, avg_fps>={MIN_AVG_FPS})"


def check_switch_flow(output: str) -> tuple[bool, str]:
    lines = output.splitlines()
    switch_idx = next(
        (i for i, line in enumerate(lines) if "switch ok" in line), None
    )
    if switch_idx is None:
        return False, "no 'switch ok' line in child output"
    switch_line = lines[switch_idx].strip()
    post_frames = []
    for line in lines[switch_idx + 1:]:
        m = re.search(r"\[APP\] frame=(\d+)", line)
        if m:
            post_frames.append(int(m.group(1)))
    later = [n for n in post_frames if n > DEMO_SWITCH_AT]
    ok = bool(later)
    return ok, (f"'{switch_line}'; frame lines after switch: {post_frames or 'none'} "
                f"(expect some N>{DEMO_SWITCH_AT})")


def check_panel_flags() -> tuple[bool, str]:
    """src/ui.py PANEL_FLAGS must not include ImGuiWindowFlags_NoMouseInputs (512).

    Stage 7 regression guard: that bit silently disabled every widget in the
    left panels. The assignment is located textually, comments stripped and
    continuation lines joined; a numeric expression is evaluated and its 512
    bit checked, a named-constant expression passes unless it literally
    mentions NoMouseInputs.
    """
    src = (REPO_ROOT / "src" / "ui.py").read_text(encoding="utf-8")
    m = re.search(r"^PANEL_FLAGS\s*=", src, flags=re.MULTILINE)
    if not m:
        return False, "PANEL_FLAGS assignment not found in src/ui.py"
    lines = src[m.start():].splitlines()
    stmt = lines[0].split("#")[0]
    i = 1
    while stmt.count("(") > stmt.count(")") and i < len(lines):
        stmt += lines[i].split("#")[0]
        i += 1
    if "NoMouseInputs" in stmt:
        return False, f"NoMouseInputs present in assignment: {stmt.strip()}"
    body = stmt.split("=", 1)[1].strip()
    if re.fullmatch(r"[0-9xXa-fA-F|()\s]+", body):
        value = int(eval(body, {"__builtins__": {}}, {}))
        ok = (value & 512) == 0
        return ok, f"PANEL_FLAGS = {value:#x}; NoMouseInputs bit (512) clear = {ok}"
    return True, f"named-constant flags, no NoMouseInputs: {body}"


def check_no_traceback(output: str) -> tuple[bool, str]:
    bad = "Traceback (most recent call last)" in output
    return not bad, "no Python traceback in child output" if not bad else "Python traceback found in child output"


def main() -> int:
    print("=== Stage 5 acceptance: Polyscope single-window demo app ===")

    try:
        ok, detail = check_panel_flags()
    except Exception as exc:
        ok, detail = False, f"{type(exc).__name__}: {exc}"
    record("PANEL_FLAGS has no NoMouseInputs bit (static)", ok, detail)

    if not VIDEO_PATH.exists():
        print(f"[INFO] SKIP: test video not found: {VIDEO_PATH}")
        print("[INFO] runtime checks skipped (test video not present)")
        passed = sum(1 for _, ok, _ in results if ok)
        total = len(results)
        print("=" * 40)
        print(f"SUMMARY: {passed}/{total} checks passed -> "
              f"{'PASS' if passed == total else 'FAIL'}")
        return 0 if passed == total else 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if SCREENSHOT_PATH.exists():
        SCREENSHOT_PATH.unlink()  # prove this run produced a fresh screenshot

    rc, output, err = run_app()

    try:
        ok, detail = check_returncode(rc, err)
    except Exception as exc:
        ok, detail = False, f"{type(exc).__name__}: {exc}"
    record("child process return code", ok, detail)

    try:
        ok, detail = check_screenshot()
    except Exception as exc:
        ok, detail = False, f"{type(exc).__name__}: {exc}"
    record("window screenshot saved (>50 KiB)", ok, detail)

    try:
        ok, detail = check_avg_fps(output)
    except Exception as exc:
        ok, detail = False, f"{type(exc).__name__}: {exc}"
    record(f"final exit line avg_fps >= {MIN_AVG_FPS}", ok, detail)

    try:
        ok, detail = check_switch_flow(output)
    except Exception as exc:
        ok, detail = False, f"{type(exc).__name__}: {exc}"
    record(f"demo switch at frame {DEMO_SWITCH_AT} + frames keep flowing", ok, detail)

    try:
        ok, detail = check_no_traceback(output)
    except Exception as exc:
        ok, detail = False, f"{type(exc).__name__}: {exc}"
    record("no Python traceback in child output", ok, detail)

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print("=" * 40)
    print(f"SUMMARY: {passed}/{total} checks passed -> {'PASS' if passed == total else 'FAIL'}")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
