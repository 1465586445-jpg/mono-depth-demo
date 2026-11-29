"""Stage 8 source-level tests: seek / loop / is_finished / on_finished.

Run directly:  python tests/test_playback.py
Exit code 0 when everything passes (camera SKIP counts as pass), 1 otherwise.
All log output is ASCII-only to avoid GBK console encoding issues.
"""

import os
import sys
import traceback

import numpy as np

# Make src/ importable regardless of the current working directory.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from source import Source  # noqa: E402
from test_source import (  # noqa: E402  (reuse the synthetic video helpers)
    TOTAL_FRAMES,
    VIDEO_PATH,
    ensure_test_video,
    make_frame,
)

results = []  # list of (name, "PASS" | "FAIL" | "SKIP")


def record(name, status, note=""):
    results.append((name, status))
    line = "[%s] %s" % (status, name)
    if note:
        line += " - " + note
    print(line)


def closest_frame_index(frame, candidates):
    """Index in candidates whose synthetic frame best matches the capture."""
    mads = [(i, float(np.mean(np.abs(frame.astype(np.int16)
                                     - make_frame(i).astype(np.int16)))))
            for i in candidates]
    return min(mads, key=lambda t: t[1])[0]


def test_seek_and_position():
    name = "seek() + position (video)"
    try:
        src = Source("video", VIDEO_PATH)
        try:
            assert src.frame_count == TOTAL_FRAMES, \
                "frame_count=%r" % src.frame_count
            assert src.position == 0, "initial position=%r" % src.position

            ok, _ = src.read()
            assert ok and src.position == 1, "position after 1 read: %r" % src.position

            assert src.seek(75) is True, "seek(75) rejected"
            assert src.position == 75, "position after seek(75): %r" % src.position
            assert src.is_finished is False

            ok, frame = src.read()
            assert ok, "read after seek(75) failed"
            assert src.position == 76, "position=%r" % src.position
            best = closest_frame_index(frame, range(70, 81))
            assert best == 75, "sought frame content matches frame %d" % best
            print("seek(75) -> read: content closest to frame 75 (MAD argmin)")

            ok, _ = src.read()
            assert ok and src.position == 77, "position=%r" % src.position

            # clamping above the last frame
            assert src.seek(9999) is True
            assert src.position == TOTAL_FRAMES - 1, \
                "clamped position=%r" % src.position
            ok, _ = src.read()
            assert ok and src.position == TOTAL_FRAMES

            # loop (default True) is untouched by seeks: EOF wraps around
            ok, _ = src.read()
            assert ok, "wraparound read failed"
            assert src.position == 1, "position after wrap=%r" % src.position
            assert src.is_finished is False

            # seek back to start
            assert src.seek(0) is True and src.position == 0
            ok, frame = src.read()
            assert ok
            best = closest_frame_index(frame, range(0, 4))
            assert best == 0, "frame after seek(0) matches frame %d" % best
            print("seek clamp + wrap + seek(0) all OK")
        finally:
            src.release()
        record(name, "PASS")
    except Exception:
        traceback.print_exc()
        record(name, "FAIL")


def test_loop_false_finish():
    name = "loop=False EOF: is_finished + on_finished once"
    try:
        src = Source("video", VIDEO_PATH)
        calls = []
        try:
            src.loop = False
            src.set_on_finished(lambda s: calls.append(s))

            for i in range(TOTAL_FRAMES):
                ok, frame = src.read()
                assert ok and frame is not None, "read failed at frame %d" % i
                assert not src.is_finished, "finished too early at %d" % i
            assert src.position == TOTAL_FRAMES

            # first read past EOF: finished, callback fires exactly once
            ok, frame = src.read()
            assert ok is False and frame is None
            assert src.is_finished is True
            assert len(calls) == 1, "callback count=%d" % len(calls)
            assert calls[0] is src, "callback arg is not the source"
            print("EOF reached: is_finished=True, on_finished fired once")

            # further reads at EOF stay finished and never refire
            for _ in range(5):
                ok, frame = src.read()
                assert ok is False and frame is None
            assert len(calls) == 1, "callback refired: %d" % len(calls)

            # seek(0) rearms: finished clears, playback works, EOF refires once
            assert src.seek(0) is True
            assert src.is_finished is False
            ok, _ = src.read()
            assert ok, "read after seek(0) failed"
            for _ in range(TOTAL_FRAMES - 1):
                ok, _ = src.read()
                assert ok
            ok, _ = src.read()
            assert ok is False and src.is_finished is True
            assert len(calls) == 2, "callback count after replay=%d" % len(calls)
            print("seek(0) reset OK; replay to EOF fired once more (total 2)")

            # re-enabling the loop resumes seamless playback and clears state
            src.loop = True
            assert src.is_finished is False
            ok, frame = src.read()
            assert ok and frame is not None, "loop re-enable did not resume"
            assert src.position == 1, "position after loop resume=%r" % src.position
            print("loop=True re-enabled: playback resumed from frame 0")
        finally:
            src.release()
        record(name, "PASS")
    except Exception:
        traceback.print_exc()
        record(name, "FAIL")


def test_loop_true_unchanged():
    name = "loop=True unchanged: wraps, never finishes"
    try:
        src = Source("video", VIDEO_PATH)
        calls = []
        try:
            assert src.loop is True, "loop must default to True"
            src.set_on_finished(lambda s: calls.append(s))
            for i in range(TOTAL_FRAMES + 20):
                ok, frame = src.read()
                assert ok and frame is not None, "read failed at %d" % i
                assert not src.is_finished, "finished with loop on at %d" % i
            # TOTAL+20 reads = 150 + wrap + 20 -> next position is 20
            assert src.position == 20, "position=%r" % src.position
            assert len(calls) == 0, "on_finished fired with loop on"
            print("read %d frames across the loop seam; no finish, no callback"
                  % (TOTAL_FRAMES + 20))
        finally:
            src.release()
        record(name, "PASS")
    except Exception:
        traceback.print_exc()
        record(name, "FAIL")


def test_camera_branch():
    name = "camera: no count/position, seek safe no-op"
    try:
        try:
            src = Source("camera", 0)
        except Exception:
            print("[SKIP] no camera at index 0")
            record(name, "SKIP")
            return
        try:
            assert src.frame_count == 0, "camera frame_count=%r" % src.frame_count
            assert src.position == 0, "camera position=%r" % src.position
            assert src.seek(10) is False, "camera seek should be a no-op False"
            for _ in range(5):
                ok, frame = src.read()
                assert ok and frame is not None
            assert src.is_finished is False
            src.set_on_finished(lambda s: None)  # must not raise
            print("camera: frame_count=0 position=0 seek=False (safe no-op)")
        finally:
            src.release()
        record(name, "PASS")
    except Exception:
        traceback.print_exc()
        record(name, "FAIL")


def main():
    ensure_test_video()
    test_seek_and_position()
    test_loop_false_finish()
    test_loop_true_unchanged()
    test_camera_branch()

    print("-" * 60)
    for name, status in results:
        print("%-4s  %s" % (status, name))
    passed = sum(1 for _, s in results if s == "PASS")
    failed = sum(1 for _, s in results if s == "FAIL")
    skipped = sum(1 for _, s in results if s == "SKIP")
    print("Total: %d passed, %d failed, %d skipped" % (passed, failed, skipped))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
