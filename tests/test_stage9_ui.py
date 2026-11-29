"""Stage 9 acceptance test: modern Chinese UI (fonts, style, layout).

Run from repo root:
    .venv\\Scripts\\python tests/test_stage9_ui.py

Checks (single subprocess run of main.py, all assertions on captured output):
  0. Static: src/ui.py registers set_prepare_imgui_fonts_callback and uses
     Chinese panel titles (伪彩深度图 / 参数调整) with stable English IDs.
  1. Skip-with-PASS if videos/test_synthetic.mp4 is missing.
  2. Launch main.py with DEMO_MAX_FRAMES=200 and DEMO_SCREENSHOT pointing at
     tests/output/stage9_ui.png (stale copy deleted first); generous timeout.
  3. Child return code == 0; no Python traceback.
  4. The "[APP] UI font: ... @ 21px" line exists (Chinese font was loaded).
  5. Final "[APP] exit: frames=200 avg_fps=XX.X" line reports avg_fps >= 25.0.
  6. Screenshot exists and is larger than 50 KiB; visual check (Chinese
     glyphs, large font, rounded modern style) is done by eyeballing
     tests/output/stage9_ui.png.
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
SCREENSHOT_PATH = OUTPUT_DIR / "stage9_ui.png"

DEMO_MAX_FRAMES = 200
MIN_AVG_FPS = 25.0
MIN_SCREENSHOT_BYTES = 50 * 1024
TIMEOUT_S = 420

results = []  # list[tuple[str, bool, str]]


def record(name: str, ok: bool, detail: str) -> None:
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def check_static_ui() -> tuple[bool, str]:
    src = (REPO_ROOT / "src" / "ui.py").read_text(encoding="utf-8")
    need = ["set_prepare_imgui_fonts_callback", "伪彩深度图##PseudoDepth",
            "参数调整##Controls", "msyh.ttc"]
    missing = [n for n in need if n not in src]
    ok = not missing
    return ok, ("all Stage 9 markers present" if ok
                else f"missing markers: {missing}")


def run_app() -> tuple[int | None, str, str]:
    env = {
        **os.environ,
        "DEMO_MAX_FRAMES": str(DEMO_MAX_FRAMES),
        "DEMO_SCREENSHOT": str(SCREENSHOT_PATH),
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
          f"DEMO_SCREENSHOT={SCREENSHOT_PATH}")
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


def check_font_loaded(output: str) -> tuple[bool, str]:
    m = re.search(r"\[APP\] UI font: (.+) @ (\d+)px", output)
    if not m:
        return False, "no '[APP] UI font: ...' line in child output"
    path, size = m.group(1), int(m.group(2))
    ok = size >= 20 and ("msyh" in path or "simhei" in path)
    return ok, f"font={path} size={size}px (expect msyh/simhei, >=20px)"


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
    print("=== Stage 9 acceptance: modern Chinese UI ===")

    try:
        ok, detail = check_static_ui()
    except Exception as exc:
        ok, detail = False, f"{type(exc).__name__}: {exc}"
    record("static: fonts callback + Chinese panel titles in src/ui.py", ok, detail)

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

    checks = [
        ("child process return code", lambda: check_returncode(rc, err)),
        ("Chinese UI font loaded (msyh/simhei >= 20px)",
         lambda: check_font_loaded(output)),
        (f"final exit line avg_fps >= {MIN_AVG_FPS}",
         lambda: check_avg_fps(output)),
        ("window screenshot saved (>50 KiB)", check_screenshot),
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
