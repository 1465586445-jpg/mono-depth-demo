"""Data source layer: unified frame reading from video files or UVC cameras.

Public interface (Source):
    Source(kind, value)      kind="video" -> value is a video file path (str)
                             kind="camera" -> value is a UVC camera index
                                              (int or int-convertible str)
    read() -> (ok, frame)    BGR frame; (True, frame) on success,
                             (False, None) on failure / finished
    release() -> None        Release the capture; idempotent
    is_file -> bool          True for video files, False for cameras
    width / height -> int    Frame size in pixels (0 when unavailable)
    fps -> float             Frames per second (0.0 when unavailable/NaN)
    frame_count -> int       Total frame count (video only; 0 for cameras or
                             when the backend cannot determine it)
    position -> int          Index of the NEXT frame read() will return
                             (video only; 0 for cameras)
    seek(frame_index)        Jump so the next read() returns that frame
                             (video only; no-op returning False for cameras);
                             returns True when the backend accepted the seek
    loop                     Public attribute, default True. Video files loop
                             seamlessly (EOF rewinds to frame 0 and retries).
    is_finished -> bool      True once a non-looping video reached EOF
    set_on_finished(cb)      Register a playback-finished callback (or None)

Playback-finished hook (reserved integration point, see README):

    * ``is_finished`` becomes True when read() hits the end of a video file
      while ``loop`` is False. It stays True (and read() keeps returning
      ``(False, None)``) until seek() succeeds, the source is reopened, or
      ``loop`` is set back to True. Reaching EOF with ``loop`` True never
      sets ``is_finished`` -- the seamless rewind is not "finished".
    * The callback registered via ``set_on_finished(cb)`` fires EXACTLY ONCE
      per finished episode: the first read() that observes EOF with
      ``loop`` False invokes ``cb(source)``; later reads at EOF do not fire
      again. A successful seek() (or reopen) rearms the hook, so playing to
      the end again fires it once more.
    * Threading: ``cb`` runs SYNCHRONOUSLY inside read(), i.e. on whatever
      thread calls read() -- in this application always the main thread that
      also owns the GL context, so ``cb`` may safely touch UI / GL state.
      Keep ``cb`` short; it blocks frame reading. Exceptions raised by
      ``cb`` propagate to the caller of read().
    * Cameras are live streams: they have no frame_count/position, seek() is
      a safe no-op returning False, and they never finish.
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

        # playback state (video files only; see the module docstring)
        self._is_finished = False
        self._finish_fired = False
        self._on_finished = None
        self._loop = False  # set through the property below
        self.loop = True

        if kind == "video":
            # Open the video file; EOF handling lives in read().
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
        """Read one BGR frame. Returns (True, frame) or (False, None).

        Video EOF: with loop=True (default) the capture rewinds to frame 0
        and retries once (seamless loop). With loop=False the source becomes
        finished: is_finished is set, the on_finished callback fires once,
        and (False, None) is returned until seek()/reopen rearms playback.
        """
        if self._released:
            return False, None
        ok, frame = self._cap.read()
        if not ok and self.kind == "video":
            if self.loop:
                # Seamless loop: rewind to the first frame and retry once.
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
            else:
                # Normal end of playback, not a failure (see module docstring).
                self._is_finished = True
                if not self._finish_fired:
                    self._finish_fired = True
                    cb = self._on_finished
                    if cb is not None:
                        cb(self)  # runs on the read() caller's thread
                return False, None
        if not ok:
            return False, None
        return True, frame

    def release(self):
        """Release the underlying VideoCapture. Safe to call repeatedly."""
        if not self._released:
            self._cap.release()
            self._released = True

    def seek(self, frame_index):
        """Jump so the next read() returns frame ``frame_index`` (video only).

        The index is clamped to [0, frame_count - 1] when the total count is
        known. A successful seek clears is_finished and rearms the
        on_finished callback. Cameras are live streams: seeking is a safe
        no-op returning False. Returns True when the backend accepted it.
        """
        if self.kind != "video" or self._released:
            return False
        idx = max(0, int(frame_index))
        total = self.frame_count
        if total > 0:
            idx = min(idx, total - 1)
        ok = bool(self._cap.set(cv2.CAP_PROP_POS_FRAMES, idx))
        if ok:
            self._is_finished = False
            self._finish_fired = False
        return ok

    def set_on_finished(self, cb):
        """Register the playback-finished callback; None clears it.

        ``cb`` is invoked as ``cb(source)`` exactly once per finished
        episode, synchronously on the thread calling read(); see the module
        docstring for the full contract.
        """
        if cb is not None and not callable(cb):
            raise TypeError("on_finished callback must be callable or None")
        self._on_finished = cb

    @property
    def loop(self):
        """Seamless-loop preference for video files (default True)."""
        return self._loop

    @loop.setter
    def loop(self, value):
        value = bool(value)
        if value and not self._loop:
            # Re-enabling the loop resumes playback: the finished state (and
            # the fired callback latch) resets, so the next read() at EOF
            # rewinds instead of reporting finished.
            self._is_finished = False
            self._finish_fired = False
        self._loop = value

    @property
    def is_finished(self):
        """True after a non-looping video reached EOF (see module docstring)."""
        return self._is_finished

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

    @property
    def frame_count(self):
        """Total number of frames; 0 for cameras or when unknown."""
        if self.kind != "video":
            return 0
        value = self._cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if value is None or value <= 0 or math.isnan(value):
            return 0
        return int(value)

    @property
    def position(self):
        """Index of the next frame read() returns; 0 for cameras/unknown."""
        if self.kind != "video":
            return 0
        value = self._cap.get(cv2.CAP_PROP_POS_FRAMES)
        if value is None or value < 0 or math.isnan(value):
            return 0
        return int(value)


if __name__ == "__main__":
    # Simple smoke check against a camera or a given video path.
    import sys

    src = Source("camera", 0) if len(sys.argv) < 2 else Source("video", sys.argv[1])
    print("kind=%s is_file=%s %dx%d @ %.2f fps frames=%d pos=%d"
          % (src.kind, src.is_file, src.width, src.height, src.fps,
             src.frame_count, src.position))
    ok, frame = src.read()
    print("read:", ok, None if frame is None else frame.shape)
    src.release()
