"""Standalone test script for the data source layer (src/source.py).

Run directly:  python tests/test_source.py
Exit code 0 when everything passes (camera SKIP counts as pass), 1 otherwise.
All log output is ASCII-only to avoid GBK console encoding issues.
"""

import os
import sys
import traceback

import cv2
import numpy as np

# Make src/ importable regardless of the current working directory.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from source import Source  # noqa: E402

VIDEO_PATH = os.path.join(REPO_ROOT, "videos", "test_synthetic.mp4")
VIDEO_WIDTH, VIDEO_HEIGHT = 640, 480
VIDEO_FPS, VIDEO_SECONDS = 30, 5
TOTAL_FRAMES = VIDEO_FPS * VIDEO_SECONDS  # 150

results = []  # list of (name, "PASS" | "FAIL" | "SKIP")


def record(name, status, note=""):
    results.append((name, status))
    line = "[%s] %s" % (status, name)
    if note:
        line += " - " + note
    print(line)


def make_frame(idx):
    """Build one synthetic frame: moving circle + rotating rectangle + frame text."""
    frame = np.zeros((VIDEO_HEIGHT, VIDEO_WIDTH, 3), dtype=np.uint8)
    # Moving circle (bounces horizontally).
    cx = int(80 + (idx * 4) % (VIDEO_WIDTH - 160))
    cy = VIDEO_HEIGHT // 2
    cv2.circle(frame, (cx, cy), 40, (0, 0, 255), -1)
    # Rotating rectangle around the frame center.
    angle = idx * 3.0  # degrees per frame
    box = cv2.boxPoints(((VIDEO_WIDTH / 2, VIDEO_HEIGHT / 2), (200, 120), angle))
    cv2.polylines(frame, [np.intp(box)], True, (0, 255, 0), 3)
    # Frame number text guarantees per-frame difference.
    cv2.putText(frame, "frame %04d" % idx, (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    return frame


def ensure_test_video():
    """Create videos/test_synthetic.mp4 if missing or unreadable."""
    if os.path.exists(VIDEO_PATH):
        cap = cv2.VideoCapture(VIDEO_PATH)
        ok, _ = cap.read()
        cap.release()
        if ok:
            print("Reusing existing test video: %s" % VIDEO_PATH)
            return
        print("Existing test video unreadable, regenerating: %s" % VIDEO_PATH)
    os.makedirs(os.path.dirname(VIDEO_PATH), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(VIDEO_PATH, fourcc, VIDEO_FPS,
                             (VIDEO_WIDTH, VIDEO_HEIGHT))
    if not writer.isOpened():
        raise IOError("Failed to open VideoWriter for %s" % VIDEO_PATH)
    for i in range(TOTAL_FRAMES):
        writer.write(make_frame(i))
    writer.release()
    print("Created test video: %s (%d frames)" % (VIDEO_PATH, TOTAL_FRAMES))


def test_video_source():
    name = "video branch (synthetic file)"
    try:
        src = Source("video", VIDEO_PATH)
        try:
            assert src.is_file is True, "is_file should be True for video"
            assert src.width == VIDEO_WIDTH, "width=%r" % src.width
            assert src.height == VIDEO_HEIGHT, "height=%r" % src.height
            assert abs(src.fps - VIDEO_FPS) < 1.0, "fps=%r" % src.fps
            # Read past the end of the file (150 frames) to verify looping.
            read_count = TOTAL_FRAMES + 10  # 160 reads: 151+ must still work
            prev = None
            for i in range(read_count):
                ok, frame = src.read()
                assert ok, "read failed at frame %d" % i
                assert frame is not None, "frame is None at %d" % i
                assert frame.shape == (VIDEO_HEIGHT, VIDEO_WIDTH, 3), \
                    "bad shape %r at %d" % (frame.shape, i)
                if prev is not None:
                    assert not np.array_equal(prev, frame), \
                        "identical consecutive frames at %d" % i
                prev = frame
            print("Read %d frames OK (video has %d frames, loop verified)"
                  % (read_count, TOTAL_FRAMES))
        finally:
            src.release()
            src.release()  # release must be idempotent
        record(name, "PASS")
    except Exception:
        traceback.print_exc()
        record(name, "FAIL")


def test_camera_source():
    name = "camera branch (index 0)"
    try:
        try:
            src = Source("camera", 0)
        except Exception:
            print("[SKIP] no camera at index 0")
            record(name, "SKIP")
            return
        try:
            print("Camera opened: %dx%d @ %.2f fps"
                  % (src.width, src.height, src.fps))
            for i in range(100):
                ok, frame = src.read()
                assert ok, "camera read failed at frame %d" % i
                assert frame is not None and frame.size > 0, \
                    "empty frame at %d" % i
                assert frame.shape[0] > 0 and frame.shape[1] > 0, \
                    "zero-size frame at %d" % i
            assert src.is_file is False, "is_file should be False for camera"
        finally:
            src.release()
        record(name, "PASS")
    except Exception:
        traceback.print_exc()
        record(name, "FAIL")


def main():
    ensure_test_video()
    test_video_source()
    test_camera_source()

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
