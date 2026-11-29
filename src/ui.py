"""Stage 5: unified single-window UI (Polyscope 3D canvas + imgui panels).

Layout inside one fullscreen-capable window:
    left-top     "Pseudo Depth" panel  -> colorized depth map as a live GL texture
    left-bottom  "Controls" panel      -> source combo + apply, FOV/stride/z_max
                                          sliders, FPS/status text
    right area   Polyscope 3D point cloud canvas (orbit camera)

Key design facts (verified empirically on polyscope 2.6.1, see PLAN.md):
  * polyscope.imgui exposes the C-style capitalized ImGui API.
  * ps.set_build_default_gui_panels(False) hides the built-in panels and
    ps.set_open_imgui_window_for_user_callback(False) lets us build our own
    Begin/End windows inside the user callback.
  * PointCloud.update_point_positions() requires a CONSTANT point count, so the
    depth map is preprocessed to a fixed-size grid: invalid pixels
    (non-finite, <= z_min, > z_max) are parked at the origin (z = 0 -> the
    pinhole model maps them to (0, 0, 0)) and painted black. Deliberately NOT
    z = 1e9 as initially considered: such outliers poison the scene bounding
    box / length scale and break near/far clip planes. The origin blob is a
    single sub-pixel dot sitting at the camera position.
  * Re-registration (remove_point_cloud + register_point_cloud) is only done
    when the grid size M changes (stride or source resolution change); the
    camera pose survives re-registration, verified empirically.
  * ps.screenshot(include_UI=True) is unsupported inside show() (blocks), so
    the demo screenshot is an OS-level capture of the window client area
    (ctypes EnumWindows + PIL.ImageGrab).
  * The depth texture is displayed with uv0=(0,0), uv1=(1,1): glTexImage2D
    uploads OpenCV row 0 (top) to texture v=0, which imgui maps to the top of
    the image quad. A flipped V (as sometimes suggested) was verified to
    render the frame upside down.

Stage 7 revisions (interaction fix + RViz visual alignment):
  * PANEL_FLAGS accidentally included ImGuiWindowFlags_NoMouseInputs (512)
    where NoScrollWithMouse (16) was intended, silently disabling EVERY
    widget in the left panels. It is now built from named imgui constants
    so a numeric slip cannot regress (guarded by tests/test_app.py).
  * Points render as small unlit quads (set_point_render_mode("quad"),
    set_material("flat"), radius 0.0015 m absolute) on a dark gray
    background -- the sparse RViz look instead of lit spheres forming a
    solid wall; parked black origin points vanish against the dark bg.
  * The depth panel uses a dark imgui theme (via the configure-style
    callback registered before init), a near-warm JET color map and an auto
    color range (2nd/98th per-frame percentiles of valid depths, vmax
    clamped to [0.5, Depth max]); "Auto range" checkbox in Controls.

Stage 8 revisions (file picker + playback controls + finish hook):
  * "Browse..." next to Apply opens a native comdlg32.GetOpenFileNameW picker
    (src/filepicker.py, ctypes; modal on this thread -- the dialog runs a
    nested message loop so the window keeps repainting and the GL context is
    untouched). A picked path is written into the Path field and applied via
    the normal switch_source() path; cancel changes nothing.
  * Play/Pause button freezes the pipeline (source.read() skipped, last
    depth/cloud frame retained, panels keep refreshing; the FPS line shows
    "Paused"). t_prev is reset on resume so the FPS EMA does not dip once.
  * Video sources get a seek slider (0 .. frame_count-1). While the slider
    is the active imgui item the user's drag owns the value (scrubbing via
    source.seek on every change); otherwise it tracks source.position.
    A "cur / total (mm:ss / mm:ss)" caption follows the slider.
  * "Loop" checkbox mirrors source.loop. With loop off, EOF raises
    source.is_finished; the UI then stops reading (finished is a normal end
    state, deliberately NOT counted into read_fail_streak), shows
    "Finished", and the Play button replays via seek(0).
  * Camera sources only get Play/Pause (live streams cannot seek/loop).
  * Demo hooks (tests): DEMO_PAUSE_AT / DEMO_SEEK_AT / DEMO_SEEK_TO /
    DEMO_RESUME_AT are callback-tick thresholds (ticks advance even while
    paused, unlike n_frames) that pause, seek and resume deterministically.

Public interface:
    DemoApp(source, estimator, **config)  ->  run() -> int (exit code)
"""

from __future__ import annotations

import os
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import polyscope as ps
import polyscope.imgui as im
from OpenGL import GL

from pointcloud import backproject

CLOUD_NAME = "cloud"
POINT_RADIUS = 0.0015  # meters, absolute (small RViz-like points)
Z_MIN = 0.1            # nearer points are treated as invalid
SOURCE_ITEMS = ["Video file", "UVC camera"]
LOG_EVERY = 30         # frames between [APP] frame=... log lines
BACKGROUND_COLOR = (0.11, 0.11, 0.12)  # dark gray, RViz-like
INITIAL_CAM_POS = (1.2, 0.65, -0.9)    # oblique initial view ...
INITIAL_CAM_TARGET = (0.0, 0.0, 1.5)   # ... looking into the +z cloud volume
# imgui window flags: NoResize | NoScrollbar | NoScrollWithMouse | NoCollapse.
# Stage 7 fix: this used to be the numeric 2|8|512|32 where 512 is
# ImGuiWindowFlags_NoMouseInputs -- it disabled ALL panel widgets.
PANEL_FLAGS = (im.ImGuiWindowFlags_NoResize
               | im.ImGuiWindowFlags_NoScrollbar
               | im.ImGuiWindowFlags_NoScrollWithMouse
               | im.ImGuiWindowFlags_NoCollapse)


def _default_log(msg: str) -> None:
    print(msg, flush=True)


class _DepthTexture:
    """GL texture mirroring the latest colorized depth frame (RGB uint8)."""

    def __init__(self, log):
        self.tex_id = None
        self.width = 0
        self.height = 0
        self._log = log

    def update(self, rgb: np.ndarray) -> None:
        """Upload rgb (H, W, 3) uint8 contiguous; (re)allocate on size change."""
        h, w = rgb.shape[:2]
        if self.tex_id is None:
            self.tex_id = int(GL.glGenTextures(1))
            GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex_id)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGB8, w, h, 0,
                            GL.GL_RGB, GL.GL_UNSIGNED_BYTE, None)
            self.width, self.height = w, h
            self._log(f"[APP] texture allocated: {w}x{h}")
        elif w != self.width or h != self.height:
            GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex_id)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGB8, w, h, 0,
                            GL.GL_RGB, GL.GL_UNSIGNED_BYTE, None)
            self.width, self.height = w, h
            self._log(f"[APP] texture allocated: {w}x{h}")
        else:
            GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex_id)
        GL.glTexSubImage2D(GL.GL_TEXTURE_2D, 0, 0, 0, w, h,
                           GL.GL_RGB, GL.GL_UNSIGNED_BYTE, rgb.tobytes())

    @property
    def ref(self):
        return im.ImTextureRef(self.tex_id) if self.tex_id is not None else None


class DemoApp:
    """Single-window demo application: video -> depth -> panels + point cloud."""

    def __init__(self, source, estimator, *, fov=60.0, stride=4, z_max=10.0,
                 window_width=1600, window_height=900,
                 video_path="", camera_index=0,
                 max_frames=0, screenshot_path="", switch_at=-1, switch_target="",
                 pause_at=-1, seek_at=-1, seek_to=0, resume_at=-1,
                 log=_default_log):
        self.source = source              # src.source.Source, already open
        self.est = estimator              # src.depth.DepthEstimator, model loaded
        self.fov = float(fov)
        self.stride = int(stride)
        self.z_max = float(z_max)
        self.window_width = int(window_width)
        self.window_height = int(window_height)
        self.video_path = video_path
        self.camera_index = int(camera_index)
        self.max_frames = int(max_frames)
        self.screenshot_path = screenshot_path
        self.switch_at = int(switch_at)
        self.switch_target = switch_target
        self.pause_at = int(pause_at)
        self.seek_at = int(seek_at)
        self.seek_to = int(seek_to)
        self.resume_at = int(resume_at)
        self.log = log

        # runtime state
        self.cloud = None
        self.cloud_n = 0
        self.n_frames = 0
        self.t_start = None
        self.t_prev = None
        self.fps_ema = 0.0
        self.switch_error = ""
        self.read_fail_streak = 0
        self.paused = False       # Play/Pause toggle (video and camera)
        self.loop = True          # Loop checkbox state, applied to sources
        self.ui_seek = 0          # progress slider value (owned by drags)
        self._seek_active = False  # slider drag in progress (last callback)
        self.ticks = 0            # callback invocations; grows while paused
        self._demo_switched = False
        self._demo_pause_done = False
        self._demo_seek_done = False
        self._demo_resume_done = False
        self._cb_error_count = 0
        self.tex = _DepthTexture(self.log)
        self.auto_range = True       # color range from per-frame percentiles
        self.vmin_eff = 0.0          # color range actually used (status text)
        self.vmax_eff = self.z_max

        # imgui widget state (initialized from the CLI config)
        self.ui_combo = 0 if source.kind == "video" else 1
        self.ui_path = str(video_path)
        self.ui_camidx = int(camera_index)

    # ------------------------------------------------------------------ run

    def run(self) -> int:
        self._set_dpi_aware()
        # dark imgui theme (panels incl. title bars): registered before init
        # so it overrides polyscope's own style configuration during init
        ps.set_configure_imgui_style_callback(im.StyleColorsDark)
        ps.init()
        ps.set_program_name("Mono Depth Demo")
        ps.set_window_size(self.window_width, self.window_height)
        ps.set_up_dir("y_up")
        ps.set_front_dir("neg_z_front")  # initial view looks at the cloud from the camera side
        ps.set_ground_plane_mode("none")
        ps.set_build_default_gui_panels(False)
        ps.set_open_imgui_window_for_user_callback(False)
        ps.set_background_color(BACKGROUND_COLOR)
        im.StyleColorsDark()  # belt and braces: the callback above is the real one
        ps.set_user_callback(self._callback_guarded)
        # oblique initial view: off to the side and above, looking into the
        # +z cloud volume instead of head-on from the camera position
        ps.look_at(INITIAL_CAM_POS, INITIAL_CAM_TARGET)
        self.log(f"[APP] window shown: {self.window_width}x{self.window_height}")
        ps.show()
        self.source.release()
        self.log(f"[APP] exit: frames={self.n_frames} avg_fps={self._avg_fps():.1f}")
        return 0

    @staticmethod
    def _set_dpi_aware() -> None:
        try:
            import ctypes
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

    # -------------------------------------------------------------- callback

    def _callback_guarded(self):
        try:
            self._callback()
        except Exception:
            self._cb_error_count += 1
            if self._cb_error_count <= 3:
                self.log(f"[ERROR] callback exception #{self._cb_error_count}:\n"
                         + traceback.format_exc())

    def _callback(self):
        self.ticks += 1
        # A finished (non-looping) video is a NORMAL end state: stop reading
        # and never count it into read_fail_streak -- it is not a failure.
        finished = self.source.is_file and self.source.is_finished
        if not self.paused and not finished:
            ok, frame = self.source.read()
            if ok and frame is not None:
                self.read_fail_streak = 0
                self._process_frame(frame)
            else:
                self.read_fail_streak += 1
                if self.read_fail_streak == 30:
                    self.log("[WARN] 30 consecutive frame read failures")
        self._draw_panels()
        self._demo_hooks()

    def _process_frame(self, frame):
        now = time.perf_counter()
        if self.t_prev is not None:
            dt = max(now - self.t_prev, 1e-6)
            self.fps_ema = dt and (0.9 * self.fps_ema + 0.1 * (1.0 / dt))
        self.t_prev = now

        depth = self.est.infer(frame)
        vmin, vmax = self._effective_range(depth)
        color = self.est.colorize(depth, vmin, vmax, cmap="jet", near_warm=True)
        rgb = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
        self.tex.update(rgb)

        pts, cols = self._fixed_cloud(depth, frame)
        self._update_cloud(pts, cols, frame.shape[1], frame.shape[0])

        if self.t_start is None:
            # clock starts after the first frame: one-time model warm-up is
            # reported separately instead of polluting the average FPS
            self.t_start = time.perf_counter()
            self.log(f"[APP] warmup: first frame pipeline took "
                     f"{self.t_start - now:.2f}s")
        self.n_frames += 1
        if self.n_frames % LOG_EVERY == 0:
            pos_info = (f" pos={self.source.position}"
                        if self.source.is_file else "")
            self.log(f"[APP] frame={self.n_frames} fps={self.fps_ema:.1f} "
                     f"avg_fps={self._avg_fps():.1f} points={self.cloud_n}"
                     f"{pos_info}")
        if self.switch_at >= 0 and not self._demo_switched \
                and self.n_frames == self.switch_at:
            self._demo_switched = True
            self._demo_switch()

    def _effective_range(self, depth) -> tuple[float, float]:
        """(vmin, vmax) of the depth color range.

        Auto range (default): the 2nd/98th percentiles of the current
        frame's valid depths (estimated from a ~64k subsample), vmax clamped
        to [0.5, z_max] and vmin to [0, vmax - 0.05]. Stretching both ends
        over the measured data (same 2/98 convention as ultralytics'
        disparity mode) is what makes near content visibly warm instead of a
        flat dark blue: with vmin pinned at 0, a scene occupying only the
        upper part of the range compresses into the bottom of the inverted
        JET ramp.

        Deliberately NOT EMA-smoothed, contrary to the initial spec: measured
        on the synthetic test scene (per-frame pct2 sweeps 0.51-1.03 m and
        pct98 0.58-1.25 m over one 120-frame loop), any EMA alpha >= 0.25
        lags enough to saturate >= 11% of all pixels on average (0.9 -> 64%,
        often the entire frame) at one ramp end. The percentile pair from a
        ~64k sample is statistically stable on its own, so per-frame
        tracking is both flicker-free and lag-free. Fixed mode ("Auto
        range" off): 0 .. z_max slider value. The point-cloud cutoff stays
        self.z_max in both modes -- auto range only affects coloring.
        """
        if not self.auto_range:
            self.vmin_eff, self.vmax_eff = 0.0, self.z_max
            return self.vmin_eff, self.vmax_eff
        valid = depth[(depth > Z_MIN) & np.isfinite(depth)]
        if valid.size == 0:
            self.vmin_eff, self.vmax_eff = 0.0, self.z_max
            return self.vmin_eff, self.vmax_eff
        pool = valid[:: max(1, valid.size // 65536)]  # subsample, like ultralytics
        lo = float(np.percentile(pool, 2))
        hi = min(max(float(np.percentile(pool, 98)), 0.5), self.z_max)
        self.vmax_eff = hi
        self.vmin_eff = min(max(lo, 0.0), hi - 0.05)
        return self.vmin_eff, self.vmax_eff

    def _fixed_cloud(self, depth, frame):
        """Fixed-size point grid: invalid depths are parked at the origin."""
        d = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        invalid = (d <= Z_MIN) | (d > self.z_max)
        d = np.where(invalid, np.float32(0.0), d).astype(np.float32, copy=False)
        # z_min=-1 / z_max=inf keep every grid point so N stays constant;
        # invalid pixels become (0, 0, 0) and are painted black below.
        pts, cols = backproject(d, frame, fov_deg=self.fov, stride=self.stride,
                                z_min=-1.0, z_max=float("inf"))
        cols[invalid[::self.stride, ::self.stride].ravel()] = 0.0
        return pts, cols

    def _update_cloud(self, pts, cols, w, h):
        if self.cloud is None or pts.shape[0] != self.cloud_n:
            if ps.has_point_cloud(CLOUD_NAME):
                ps.remove_point_cloud(CLOUD_NAME)
            self.cloud = ps.register_point_cloud(CLOUD_NAME, pts)
            self.cloud.add_color_quantity("colors", cols, enabled=True)
            prev_mode = self.cloud.get_point_render_mode()
            self.cloud.set_point_render_mode("quad")  # flat quads, not spheres
            self.cloud.set_material("flat")  # unlit: colors from the quantity
            self.cloud.set_radius(POINT_RADIUS, relative=False)
            self.cloud_n = pts.shape[0]
            self.log(f"[APP] cloud registered: n={self.cloud_n} "
                     f"stride={self.stride} frame={w}x{h} "
                     f"render_mode={prev_mode}->quad material=flat "
                     f"radius={POINT_RADIUS}")
        else:
            self.cloud.update_point_positions(pts)
            self.cloud.add_color_quantity("colors", cols, enabled=True)

    # -------------------------------------------------------------- panels

    def _draw_panels(self):
        io = im.GetIO()
        dw, dh = io.DisplaySize
        margin = 8.0
        # left column: exactly 1/3 of the window width; Pseudo Depth and
        # Controls each occupy half of the full window height (user layout)
        outer_w = dw / 3.0
        panel_h = (dh - 3.0 * margin) / 2.0

        # --- top-left: pseudo depth image ---
        if self.tex.tex_id is not None and self.tex.width > 0:
            aspect = self.tex.height / self.tex.width
        else:
            aspect = 9.0 / 16.0
        im.SetNextWindowPos((margin, margin), 1)
        im.SetNextWindowSize((outer_w, panel_h), 1)
        im.Begin("Pseudo Depth", PANEL_FLAGS)
        if self.tex.tex_id is not None:
            # fit the image inside the half-height panel: contain + centered
            content_w, content_h = im.GetContentRegionAvail()
            content_w = max(16.0, float(content_w))
            content_h = max(16.0, float(content_h))
            img_w = content_w
            img_h = img_w * aspect
            if img_h > content_h:
                img_h = content_h
                img_w = img_h / aspect
            pad_x = (content_w - img_w) / 2.0
            pad_y = (content_h - img_h) / 2.0
            cur_x, cur_y = im.GetCursorPos()
            im.SetCursorPos((cur_x + pad_x, cur_y + pad_y))
            im.Image(self.tex.ref, (img_w, img_h), (0, 0), (1, 1))
        else:
            im.Text("waiting for frames...")
        im.End()

        # --- bottom-left: controls ---
        p2_y = margin + panel_h + margin
        p2_h = panel_h
        im.SetNextWindowPos((margin, p2_y), 1)
        im.SetNextWindowSize((outer_w, p2_h), 1)
        im.Begin("Controls", PANEL_FLAGS)
        im.PushItemWidth(-190)

        changed, self.ui_combo = im.Combo("Source", self.ui_combo, SOURCE_ITEMS)
        if self.ui_combo == 0:
            _, self.ui_path = im.InputText("Path", self.ui_path)
        else:
            _, self.ui_camidx = im.InputInt("Camera index", self.ui_camidx)
        if im.Button("Apply"):
            kind = "video" if self.ui_combo == 0 else "camera"
            value = self.ui_path if kind == "video" else self.ui_camidx
            self.switch_source(kind, value)
        if self.ui_combo == 0:
            im.SameLine()
            if im.Button("Browse..."):
                self._browse_video()

        _, self.fov = im.SliderFloat("FOV (deg)", self.fov, 30.0, 120.0, "%.0f")
        _, self.stride = im.SliderInt("Stride", self.stride, 2, 8)
        _, self.z_max = im.SliderFloat("Depth max (m)", self.z_max, 1.0, 30.0, "%.1f")
        _, self.auto_range = im.Checkbox("Auto range", self.auto_range)

        # --- playback controls ---
        # Play/Pause works for both kinds; seek slider + Loop are video-only
        # (live camera streams cannot seek and never finish).
        finished = self.source.is_file and self.source.is_finished
        if im.Button("Play" if (self.paused or finished) else "Pause"):
            self._toggle_play(finished)
        if self.source.is_file:
            im.SameLine()
            loop_changed, self.loop = im.Checkbox("Loop", self.loop)
            if loop_changed:
                self.source.loop = self.loop
                self.log(f"[APP] loop={'on' if self.loop else 'off'}")
            total = self.source.frame_count
            if total > 0:
                if not self._seek_active:
                    # no drag in progress: the slider follows playback
                    # (done BEFORE the widget so the drawn value is current)
                    self.ui_seek = self.source.position
                changed, value = im.SliderInt("##progress", self.ui_seek,
                                              0, total - 1)
                self._seek_active = im.IsItemActive()
                if changed:
                    # the user is dragging: scrub immediately
                    self.ui_seek = value
                    self.source.seek(value)
                im.SameLine()
                im.Text(self._position_text(total))
            else:
                im.Text("frame count unavailable")
        im.PopItemWidth()

        im.Separator()
        if self.paused:
            im.TextColored((1.0, 0.8, 0.25, 1.0), "Paused")
        elif self.source.is_file and self.source.is_finished:
            im.TextColored((0.45, 0.9, 0.45, 1.0), "Finished")
        else:
            im.Text(f"FPS {self.fps_ema:5.1f}  (avg {self._avg_fps():.1f})")
        im.Text(f"Frames {self.n_frames}   Points {self.cloud_n}")
        im.Text(f"Input: {self.source.kind}:{self.source.value} "
                f"{self.source.width}x{self.source.height}")
        range_mode = "auto 2/98%" if self.auto_range else "fixed"
        im.Text(f"Color range: {self.vmin_eff:.2f}-{self.vmax_eff:.2f} m ({range_mode})")
        if self.read_fail_streak > 0:
            im.TextColored((1.0, 0.6, 0.2, 1.0),
                           f"frame read failing ({self.read_fail_streak})")
        if self.switch_error:
            im.TextColored((1.0, 0.35, 0.35, 1.0), self.switch_error)
        im.End()

    # -------------------------------------------------------------- playback

    def _toggle_play(self, finished: bool) -> None:
        if finished:
            # normal end-of-playback: Play replays from the first frame
            self.source.seek(0)
            self.paused = False
            self.t_prev = None  # no one-off FPS dip from the idle interval
            self.log("[APP] finished -> replay from frame 0")
            return
        self.paused = not self.paused
        if not self.paused:
            self.t_prev = None
        self.log(f"[APP] {'paused' if self.paused else 'resumed'}")

    def _position_text(self, total: int) -> str:
        # compact form: the slider leaves only a ~190 px lane for this text
        cur = self.source.position
        fps = self.source.fps
        if fps > 0:
            return (f"{cur}/{total} "
                    f"({self._mmss(cur / fps)}/{self._mmss(total / fps)})")
        return f"{cur}/{total}"

    @staticmethod
    def _mmss(seconds: float) -> str:
        s = max(0, int(seconds))
        return f"{s // 60:02d}:{s % 60:02d}"

    def _browse_video(self) -> None:
        # Open the native file picker; apply the picked video via switch.
        try:
            from filepicker import browse_video_file
        except Exception as exc:
            self.log(f"[WARN] file picker unavailable: {exc}")
            self.switch_error = f"File picker unavailable: {exc}"
            return
        # Modal on this thread: the nested message loop of the dialog keeps
        # the window repainting; we touch no GL state while it is open.
        picked = browse_video_file(initial_dir=self._browse_initial_dir(),
                                   owner_hwnd=self._polyscope_hwnd(),
                                   title="Select video file", log=self.log)
        if not picked:
            self.log("[APP] browse canceled; source unchanged")
            return
        self.ui_path = picked
        self.switch_source("video", picked)

    def _browse_initial_dir(self):
        for cand in (self.ui_path, self.video_path):
            if cand:
                parent = Path(cand).resolve().parent
                if parent.is_dir():
                    return str(parent)
        default = Path(__file__).resolve().parent.parent / "videos"
        return str(default) if default.is_dir() else None

    def _polyscope_hwnd(self) -> int:
        # HWND of the Polyscope window owned by this process (0 when none).
        try:
            hwnds = self._enum_polyscope_windows()
        except Exception:
            return 0
        return hwnds[0] if hwnds else 0

    # -------------------------------------------------------------- switching

    def switch_source(self, kind, value) -> bool:
        """Release the old source and open a new one; roll back on failure."""
        old = self.source
        self.log(f"[APP] switch requested: {old.kind}:{old.value} -> {kind}:{value}")
        try:
            new_source = type(old)(kind, value)
        except (IOError, ValueError) as exc:
            self.log(f"[WARN] switch failed ({kind}:{value}): {exc}")
            self.switch_error = f"Switch failed: {exc}"
            return False
        try:
            old.release()
        except Exception:
            pass
        self.source = new_source
        new_source.loop = self.loop  # carry the Loop checkbox over switches
        self.paused = False
        self.ui_seek = 0
        self.t_prev = None
        self.switch_error = ""
        # texture realloc + cloud re-registration happen automatically on the
        # next processed frame via size / point-count checks
        self.log(f"[APP] switch ok: kind={new_source.kind} value={new_source.value} "
                 f"{new_source.width}x{new_source.height} @ {new_source.fps:.2f} fps")
        return True

    def _demo_switch(self):
        # Default target: reopen the video file. This exercises the exact same
        # release + reconstruct + realloc path as a kind change, but stays
        # deterministic in CI: a camera may exist yet deliver only ~10 fps
        # (verified on this machine), which would make the avg-fps acceptance
        # unsatisfiable. Use DEMO_SWITCH_TARGET=camera:N to force a camera.
        target = self.switch_target or f"video:{self.video_path}"
        self.log(f"[APP] demo switch at frame={self.n_frames}: target={target}")
        kind, _, raw = target.partition(":")
        if kind not in ("video", "camera") or not raw:
            self.log(f"[ERROR] bad DEMO_SWITCH_TARGET {target!r}; expected kind:value")
            return
        value = raw if kind == "video" else int(raw)
        if self.switch_source(kind, value):
            return
        # primary target unavailable: fall back to the other kind so the
        # switch path is still exercised end to end
        fb_kind, fb_value = ("camera", self.camera_index) if kind == "video" \
                            else ("video", self.video_path)
        self.log(f"[WARN] fallback switch target: {fb_kind}:{fb_value}")
        if not self.switch_source(fb_kind, fb_value):
            self.log("[ERROR] fallback switch failed as well; "
                     "continuing with the original source")

    # -------------------------------------------------------------- demo hooks

    def _demo_hooks(self):
        # Pause/seek/resume hooks key off self.ticks (callback invocations),
        # which keeps advancing while paused -- n_frames could never reach a
        # "resume at frame N" threshold once frozen.
        if self.pause_at >= 0 and not self._demo_pause_done \
                and self.ticks >= self.pause_at:
            self._demo_pause_done = True
            self.paused = True
            self.log(f"[APP] demo pause at tick={self.ticks} "
                     f"frames={self.n_frames}")
        if self.seek_at >= 0 and not self._demo_seek_done \
                and self.ticks >= self.seek_at:
            self._demo_seek_done = True
            if self.source.is_file:
                before = self.source.position
                ok = self.source.seek(self.seek_to)
                self.log(f"[APP] demo seek at tick={self.ticks}: "
                         f"pos {before} -> {self.source.position} (ok={ok})")
            else:
                self.log(f"[APP] demo seek skipped at tick={self.ticks}: "
                         f"source is camera")
        if self.resume_at >= 0 and not self._demo_resume_done \
                and self.ticks >= self.resume_at:
            self._demo_resume_done = True
            self.paused = False
            self.t_prev = None
            self.log(f"[APP] demo resume at tick={self.ticks} "
                     f"frames={self.n_frames}")
        if self.max_frames > 0 and self.n_frames >= self.max_frames:
            if self.screenshot_path:
                self._grab_window(self.screenshot_path)
            ps.unshow()

    def _grab_window(self, path: str) -> bool:
        """OS-level capture of this process' Polyscope window client area."""
        try:
            import ctypes
            from PIL import ImageGrab
        except Exception as exc:
            self.log(f"[WARN] window grab unavailable ({exc}); "
                     "falling back to ps.screenshot (cloud only)")
            ps.screenshot(path, transparent_bg=False, include_UI=False)
            return True
        import ctypes as ct
        user32 = ct.windll.user32
        rects = []

        class RECT(ct.Structure):
            _fields_ = [("left", ct.c_long), ("top", ct.c_long),
                        ("right", ct.c_long), ("bottom", ct.c_long)]

        class POINT(ct.Structure):
            _fields_ = [("x", ct.c_long), ("y", ct.c_long)]

        for hwnd in self._enum_polyscope_windows():
            rc = RECT()
            user32.GetClientRect(hwnd, ct.byref(rc))
            pt = POINT(rc.left, rc.top)
            user32.ClientToScreen(hwnd, ct.byref(pt))
            w, h = rc.right - rc.left, rc.bottom - rc.top
            if w > 0 and h > 0:
                rects.append((w * h, (pt.x, pt.y, pt.x + w, pt.y + h)))
        if not rects:
            self.log("[WARN] no Polyscope window found for grab; "
                     "falling back to ps.screenshot (cloud only)")
            ps.screenshot(path, transparent_bg=False, include_UI=False)
            return True
        bbox = max(rects)[1]
        img = ImageGrab.grab(bbox=bbox)
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(out)
        self.log(f"[APP] screenshot saved: {out} ({out.stat().st_size} bytes)")
        return True

    @staticmethod
    def _enum_polyscope_windows() -> list:
        """HWNDs of visible top-level Polyscope windows of this process."""
        import ctypes as ct
        user32 = ct.windll.user32
        pid = os.getpid()
        hwnds = []
        WNDENUMPROC = ct.WINFUNCTYPE(ct.c_bool, ct.c_void_p, ct.c_void_p)

        def _enum(hwnd, _lparam):
            if not user32.IsWindowVisible(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ct.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            if "olyscope" not in buf.value:
                return True
            proc_id = ct.c_ulong()
            user32.GetWindowThreadProcessId(hwnd, ct.byref(proc_id))
            if proc_id.value != pid:
                return True
            hwnds.append(hwnd)
            return True

        user32.EnumWindows(WNDENUMPROC(_enum), 0)
        return hwnds

    # -------------------------------------------------------------- helpers

    def _avg_fps(self) -> float:
        if self.t_start is None or self.n_frames == 0:
            return 0.0
        dt = max(time.perf_counter() - self.t_start, 1e-6)
        return self.n_frames / dt


