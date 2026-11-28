"""Data source layer: unified frame reading from video files or UVC cameras.

Public interface (Source):
    Source(kind, value)      kind="video" -> value is a video file path (str)
                             kind="camera" -> value is a UVC camera index
                                              (int or int-convertible str)
    read() -> (ok, frame)    BGR frame; (True, frame) on success,
                             (False, None) on failure
    release() -> None        Release the capture; idempotent
    is_file -> bool          True for video files, False for cameras
    width / height -> int    Frame size in pixels (0 when unavailable)
    fps -> float             Frames per second (0.0 when unavailable/NaN)

Video files loop seamlessly: reaching EOF rewinds to frame 0 and retries.
"""

import math

import cv2

SUPPORTED_KINDS = ("video", "camera")


class Source:
    """Unified frame source for video files and UVC cameras."""

    def __init__(self, kind, value):
        if kind not in SUPPORTED_KINDS:
            raise ValueError(
                "Unsupported kind %r; supported kinds: %s"
                % (kind, ", ".join(SUPPORTED_KINDS))
            )
        self.kind = kind
        self.value = value
        self._released = False

        if kind == "video":
            # Open the video file; loop on EOF inside read().
            self._cap = cv2.VideoCapture(str(value))
            if not self._cap.isOpened():
                raise IOError("Failed to open video file: %s" % (value,))
        else:
            # Windows UVC cameras go through DirectShow (CAP_DSHOW).
            try:
                index = int(value)
            except (TypeError, ValueError):
                raise ValueError(
                    "Camera index must be an int or int-convertible string, "
                    "got %r" % (value,)
                )
            self._cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if not self._cap.isOpened():
                raise IOError("Failed to open camera at index %d" % index)

    def read(self):
        """Read one BGR frame. Returns (True, frame) or (False, None)."""
        if self._released:
            return False, None
        ok, frame = self._cap.read()
        if not ok and self.kind == "video":
            # Seamless loop: rewind to the first frame and retry once.
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
        if not ok:
            return False, None
        return True, frame

    def release(self):
        """Release the underlying VideoCapture. Safe to call repeatedly."""
        if not self._released:
            self._cap.release()
            self._released = True

    @property
    def is_file(self):
        """True when reading from a video file, False for a camera."""
        return self.kind == "video"

    @property
    def width(self):
        """Frame width in pixels, 0 when unavailable."""
        value = self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        return int(value) if value and value > 0 else 0

    @property
    def height(self):
        """Frame height in pixels, 0 when unavailable."""
        value = self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        return int(value) if value and value > 0 else 0

    @property
    def fps(self):
        """Frames per second, 0.0 when unavailable, zero or NaN."""
        value = self._cap.get(cv2.CAP_PROP_FPS)
        if value is None or value <= 0 or math.isnan(value):
            return 0.0
        return float(value)


if __name__ == "__main__":
    # Simple smoke check against a camera or a given video path.
    import sys

    src = Source("camera", 0) if len(sys.argv) < 2 else Source("video", sys.argv[1])
    print("kind=%s is_file=%s %dx%d @ %.2f fps"
          % (src.kind, src.is_file, src.width, src.height, src.fps))
    ok, frame = src.read()
    print("read:", ok, None if frame is None else frame.shape)
    src.release()
