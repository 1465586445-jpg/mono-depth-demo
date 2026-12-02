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

Stage 9 revisions (modern Chinese UI + larger fonts):
  * Fonts: a prepare-fonts callback registered BEFORE ps.init() loads
    Microsoft YaHei (msyh.ttc, fallback simhei.ttf) at 21 px and returns it
    as both the regular and the mono font. polyscope 2.6.1's callback
    contract is f(ImFontAtlas) -> (regular, mono) -- verified empirically
    (web docs describing a 3-tuple with the atlas first target a different
    version and raise "bad cast" from the nanobind trampoline). ImGui
    1.92.6 rasterizes CJK glyphs on demand, so no glyph ranges are needed
    (this binding exposes none anyway).
  * Style: the configure-style callback (also pre-init) starts from
    StyleColorsDark and applies a modern dark blue-gray palette with a blue
    accent (#3b82f6), 8/6/6/8 px rounding and roomier padding/spacing.
    Polyscope invokes it once per imgui context (several times during
    init), so it is written to be idempotent.
  * UI text is Chinese with stable English widget IDs ("label##Name"); all
    [APP] log lines stay English because the tests parse them.
  * The Controls panel allows vertical scrolling (NoScrollbar /
    NoScrollWithMouse dropped): at 21 px the content exceeds the
    half-height panel, and clipped widgets are not acceptable. The depth
    panel keeps PANEL_FLAGS unchanged (the image is contain-fitted and can
    never overflow).

Capture-complete capsule:
  * The Controls panel ends with a full-width capsule labelled 数据采集完成.
    It is drawn as a superellipse polygon (exponent 4) instead of ImGui's
    AddRectFilled, so its corners have continuous curvature rather than
    circular arcs; the click target is a regular InvisibleButton.
  * The default action pauses the live pipeline and switches the right-hand
    Polyscope canvas to a sampled point cloud of the STL horse-head model.
    Pressing the capsule again restores the live point cloud and the previous
    playback state. DemoApp.set_on_capture_complete(cb) can override this action.

Public interface:
    DemoApp(source, estimator, **config)  ->  run() -> int (exit code)
    set_on_capture_complete(cb)  -> override the capsule action
"""

from __future__ import annotations

import math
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
from stl_model import DEFAULT_STL_PATH, sample_stl_points

CLOUD_NAME = "cloud"
MODEL_CLOUD_NAME = "stl_model"
POINT_RADIUS = 0.0015  # meters, absolute (small RViz-like points)
MODEL_POINT_RADIUS = 0.0035
MODEL_POINT_COUNT = 120_000
MODEL_TARGET_SIZE = 3.0
Z_MIN = 0.1            # nearer points are treated as invalid
SOURCE_ITEMS = ["视频文件", "摄像头"]  # combo labels (UI only; logs stay EN)
LOG_EVERY = 30         # frames between [APP] frame=... log lines
BACKGROUND_COLOR = (0.028, 0.032, 0.042)  # near-black blue-gray viewport
                      # (linear; polyscope gamma-lifts it to ~0.19 on screen)

# --- Stage 9: Chinese UI font + modern dark theme ---
UI_FONT_CANDIDATES = (r"C:\Windows\Fonts\msyh.ttc",   # Microsoft YaHei
                      r"C:\Windows\Fonts\simhei.ttf")  # SimHei fallback
UI_FONT_SIZE = 21.0    # px, body text (comfortably readable at 1080p)
ACCENT = (0.231, 0.510, 0.965, 1.00)         # #3b82f6
ACCENT_HOVER = (0.380, 0.608, 1.000, 1.00)   # lighter blue for hover
ACCENT_ACTIVE = (0.173, 0.420, 0.850, 1.00)  # darker blue for press
# Capture-complete capsule: superellipse exponent > 2 keeps the curvature
# continuous where the corners meet the straight edges (a circular arc would
# jump from 0 to 1/r), giving the "squircle" capsule look.
CAPSULE_EXPONENT = 4.0
CAPSULE_SEGMENTS = 12      # polygon samples per corner arc
CAPSULE_HEIGHT = 46.0      # px, matches the enlarged Play button
INITIAL_CAM_POS = (1.2, 0.65, -0.9)    # oblique initial view ...
INITIAL_CAM_TARGET = (0.0, 0.0, 1.5)   # ... looking into the +z cloud volume
# imgui window flags: NoResize | NoScrollbar | NoScrollWithMouse | NoCollapse.
# Stage 7 fix: this used to be the numeric 2|8|512|32 where 512 is
# ImGuiWindowFlags_NoMouseInputs -- it disabled ALL panel widgets.
PANEL_FLAGS = (im.ImGuiWindowFlags_NoResize
               | im.ImGuiWindowFlags_NoScrollbar
               | im.ImGuiWindowFlags_NoScrollWithMouse
               | im.ImGuiWindowFlags_NoCollapse)
# Controls panel: same chrome but scrollable -- at 21 px the controls are
# taller than the half-height panel, and clipped widgets are not acceptable.
CONTROLS_PANEL_FLAGS = (im.ImGuiWindowFlags_NoResize
                        | im.ImGuiWindowFlags_NoCollapse)


def _default_log(msg: str) -> None:
    print(msg, flush=True)


def _prepare_imgui_fonts(atlas, log=_default_log):
    """Polyscope prepare-fonts callback: f(ImFontAtlas) -> (regular, mono).

    Loads the first available Chinese-capable font at UI_FONT_SIZE and uses
    it for both the regular and mono roles. ImGui 1.92 rasterizes CJK
    glyphs on demand, so no glyph ranges are needed (this binding exposes
    none anyway). Verified on polyscope 2.6.1: the callback receives the
    shared atlas and must return exactly TWO fonts; a 3-tuple (as shown in
    older web docs) raises "bad cast" from the nanobind trampoline.
    """
    for path in UI_FONT_CANDIDATES:
        if not Path(path).is_file():
            continue
        font = atlas.AddFontFromFileTTF(path, UI_FONT_SIZE)
        if font is not None:
            log(f"[APP] UI font: {path} @ {UI_FONT_SIZE:.0f}px")
            return (font, font)
    log("[WARN] no Chinese font found; falling back to the imgui default font")
    font = atlas.AddFontDefault()
    return (font, font)


def _configure_imgui_style() -> None:
    """Modern dark blue-gray theme with a blue accent (#3b82f6).

    Registered BEFORE ps.init(); polyscope invokes it once per imgui
    context (several times during init), so it must be idempotent -- it
    always starts from StyleColorsDark and re-applies the same overrides.
    """
    im.StyleColorsDark()
    st = im.GetStyle()
    st.WindowRounding = 8.0
    st.FrameRounding = 6.0
    st.GrabRounding = 6.0
    st.ScrollbarRounding = 8.0
    st.PopupRounding = 6.0
    st.WindowPadding = (12.0, 12.0)
    st.FramePadding = (10.0, 6.0)
    st.ItemSpacing = (10.0, 10.0)
    st.ItemInnerSpacing = (8.0, 6.0)
    st.ScrollbarSize = 16.0
    st.GrabMinSize = 14.0
    c = st.Colors
    c[im.ImGuiCol_Text] = (0.902, 0.914, 0.941, 1.00)      # #e6e9f0
    c[im.ImGuiCol_TextDisabled] = (0.478, 0.506, 0.580, 1.00)
    c[im.ImGuiCol_WindowBg] = (0.110, 0.122, 0.149, 0.98)  # #1c1f26
    c[im.ImGuiCol_ChildBg] = (0.110, 0.122, 0.149, 0.00)
    c[im.ImGuiCol_PopupBg] = (0.110, 0.122, 0.149, 0.98)
    c[im.ImGuiCol_Border] = (0.231, 0.259, 0.322, 0.60)
    c[im.ImGuiCol_FrameBg] = (0.149, 0.169, 0.212, 1.00)   # #262b36
    c[im.ImGuiCol_FrameBgHovered] = (0.180, 0.204, 0.259, 1.00)
    c[im.ImGuiCol_FrameBgActive] = (0.208, 0.235, 0.302, 1.00)
    c[im.ImGuiCol_TitleBg] = (0.086, 0.094, 0.122, 1.00)
    c[im.ImGuiCol_TitleBgActive] = (0.137, 0.157, 0.220, 1.00)
    c[im.ImGuiCol_TitleBgCollapsed] = (0.086, 0.094, 0.122, 1.00)
    c[im.ImGuiCol_MenuBarBg] = (0.110, 0.122, 0.149, 1.00)
    c[im.ImGuiCol_ScrollbarBg] = (0.086, 0.094, 0.122, 0.60)
    c[im.ImGuiCol_ScrollbarGrab] = (0.271, 0.302, 0.380, 1.00)
    c[im.ImGuiCol_ScrollbarGrabHovered] = (0.337, 0.373, 0.467, 1.00)
    c[im.ImGuiCol_ScrollbarGrabActive] = (0.408, 0.451, 0.557, 1.00)
    c[im.ImGuiCol_CheckMark] = (0.376, 0.647, 0.980, 1.00)  # #60a5fa
    c[im.ImGuiCol_SliderGrab] = ACCENT
    c[im.ImGuiCol_SliderGrabActive] = ACCENT_HOVER
    c[im.ImGuiCol_Button] = (0.188, 0.216, 0.278, 1.00)
    c[im.ImGuiCol_ButtonHovered] = (0.231, 0.271, 0.353, 1.00)
    c[im.ImGuiCol_ButtonActive] = (0.271, 0.322, 0.427, 1.00)
    c[im.ImGuiCol_Header] = (0.180, 0.204, 0.259, 1.00)
    c[im.ImGuiCol_HeaderHovered] = (0.231, 0.271, 0.353, 1.00)
    c[im.ImGuiCol_HeaderActive] = (0.271, 0.322, 0.427, 1.00)
    c[im.ImGuiCol_Separator] = (0.271, 0.302, 0.380, 0.80)
    c[im.ImGuiCol_SeparatorHovered] = ACCENT
    c[im.ImGuiCol_SeparatorActive] = ACCENT
    c[im.ImGuiCol_ResizeGrip] = (0.231, 0.510, 0.965, 0.20)
    c[im.ImGuiCol_ResizeGripHovered] = (0.231, 0.510, 0.965, 0.55)
    c[im.ImGuiCol_ResizeGripActive] = (0.231, 0.510, 0.965, 0.80)
    c[im.ImGuiCol_TextSelectedBg] = (0.231, 0.510, 0.965, 0.35)
    c[im.ImGuiCol_NavCursor] = ACCENT


def _capsule_outline(x0, y0, x1, y1, radius, exponent=CAPSULE_EXPONENT,
                     segments=CAPSULE_SEGMENTS):
    """Closed superellipse-rounded rectangle outline (screen coords, clockwise).

    ImGui's built-in rounding uses circular arcs, so curvature jumps from 0
    on the straight edges to 1/r on the arc. Sampling |dx|^n + |dy|^n = r^n
    with n > 2 keeps curvature at 0 where the corner meets the edge
    (continuous curvature, the "squircle" look). With radius = height / 2 the
    four corners meet mid-height and the outline becomes a capsule.
    """
    r = min(float(radius), (x1 - x0) / 2.0, (y1 - y0) / 2.0)
    if r <= 0.0:
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    inv = 2.0 / float(exponent)
    pts = [(x0 + r, y0)]
    # (corner-box centre, direction signs, reverse sampling), clockwise.
    corners = (
        (x1 - r, y0 + r, 1.0, -1.0, True),    # top-right
        (x1 - r, y1 - r, 1.0, 1.0, False),    # bottom-right
        (x0 + r, y1 - r, -1.0, 1.0, True),    # bottom-left
        (x0 + r, y0 + r, -1.0, -1.0, False),  # top-left
    )
    for cx, cy, sx, sy, reverse in corners:
        for i in range(1, segments + 1):
            f = i / segments
            ang = (math.pi / 2.0) * ((1.0 - f) if reverse else f)
            dx = r * math.cos(ang) ** inv
            dy = r * math.sin(ang) ** inv
            pts.append((cx + sx * dx, cy + sy * dy))
    return pts


def _capsule_button(label, width, height):
    """Full-width capsule button with continuous-curvature corners.

    Interaction goes through an InvisibleButton; the visible shape is a
    filled superellipse polygon, not ImGui's circular AddRectFilled. Returns
    True on the frame the button is clicked.
    """
    x, y = im.GetCursorScreenPos()
    clicked = im.InvisibleButton(f"##capsule-{label}", (width, height))
    hovered = im.IsItemHovered()
    active = im.IsItemActive()
    fill = ACCENT_ACTIVE if active else (ACCENT_HOVER if hovered else ACCENT)
    dl = im.GetWindowDrawList()
    pts = _capsule_outline(x, y, x + width, y + height, height / 2.0)
    # Per-point path calls: passing the (N, 2) array straight to
    # AddConvexPolyFilled drew a spurious giant triangle through the panel.
    dl.PathClear()
    for px, py in pts:
        dl.PathLineTo((px, py))
    dl.PathFillConvex(im.GetColorU32(fill))
    tw, th = im.CalcTextSize(label)
    dl.AddText((x + (width - tw) / 2.0, y + (height - th) / 2.0),
               im.GetColorU32((1.0, 1.0, 1.0, 1.0)), label)
    return clicked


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
                 video_path="", camera_index=0, model_path="",
                 max_frames=0, screenshot_path="", switch_at=-1, switch_target="",
                 pause_at=-1, seek_at=-1, seek_to=0, resume_at=-1,
                 model_at=-1, model_exit_at=-1,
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
        self.model_path = model_path or str(DEFAULT_STL_PATH)
        self.max_frames = int(max_frames)
        self.screenshot_path = screenshot_path
        self.switch_at = int(switch_at)
        self.switch_target = switch_target
        self.pause_at = int(pause_at)
        self.seek_at = int(seek_at)
        self.seek_to = int(seek_to)
        self.resume_at = int(resume_at)
        self.model_at = int(model_at)
        self.model_exit_at = int(model_exit_at)
        self.log = log

        # runtime state
        self.cloud = None
        self.cloud_n = 0
        self.view_mode = "live"
        self.model_cloud = None
        self.model_n = 0
        self._model_center = None
        self._model_radius = 0.0
        self._model_error = ""
        self._paused_before_model = False
        self._model_enter_tick = None
        self._model_exit_tick = None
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
        self._demo_model_done = False
        self._demo_model_exit_done = False
        self._cb_error_count = 0
        self.tex = _DepthTexture(self.log)
        self.auto_range = True       # color range from per-frame percentiles
        self.vmin_eff = 0.0          # color range actually used (status text)
        self.vmax_eff = self.z_max

        # imgui widget state (initialized from the CLI config)
        self.ui_combo = 0 if source.kind == "video" else 1
        self.ui_path = str(video_path)
        self.ui_camidx = int(camera_index)
        self._capture_complete_cb = None

    # ------------------------------------------------------------------ run

    def run(self) -> int:
        self._set_dpi_aware()
        # Stage 9: Chinese font + modern theme. Both callbacks must be
        # registered BEFORE ps.init(): the fonts callback replaces
        # polyscope's default Lato/Cousine pair (contract: f(atlas) ->
        # (regular, mono)); the style callback overrides polyscope's style.
        ps.set_prepare_imgui_fonts_callback(
            lambda atlas: _prepare_imgui_fonts(atlas, self.log))
        ps.set_configure_imgui_style_callback(_configure_imgui_style)
        ps.init()
        ps.set_program_name("Mono Depth Demo")
        ps.set_window_size(self.window_width, self.window_height)
        ps.set_up_dir("y_up")
        ps.set_front_dir("neg_z_front")  # initial view looks at the cloud from the camera side
        ps.set_ground_plane_mode("none")
        ps.set_build_default_gui_panels(False)
        ps.set_open_imgui_window_for_user_callback(False)
        ps.set_background_color(BACKGROUND_COLOR)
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
        if self.view_mode == "live" and not self.paused and not finished:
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
        # left column: exactly 1/3 of the window width; the two panels each
        # occupy half of the full window height (user layout)
        outer_w = dw / 3.0
        panel_h = (dh - 3.0 * margin) / 2.0

        # --- top-left: pseudo depth image ---
        if self.tex.tex_id is not None and self.tex.width > 0:
            aspect = self.tex.height / self.tex.width
        else:
            aspect = 9.0 / 16.0
        im.SetNextWindowPos((margin, margin), 1)
        im.SetNextWindowSize((outer_w, panel_h), 1)
        im.Begin("伪彩深度图##PseudoDepth", PANEL_FLAGS)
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
            im.Text("等待视频帧…")
        im.End()

        # --- bottom-left: controls (scrollable at this font size) ---
        p2_y = margin + panel_h + margin
        p2_h = panel_h
        im.SetNextWindowPos((margin, p2_y), 1)
        im.SetNextWindowSize((outer_w, p2_h), 1)
        im.Begin("参数调整##Controls", CONTROLS_PANEL_FLAGS)
        # Scroll only the controls; the capsule stays pinned as a footer so it
        # is visible without scrolling (21 px font overflows the panel).
        im.BeginChild("##controls_body", (0.0, -(CAPSULE_HEIGHT + 8.0)))
        im.PushItemWidth(-190)

        # ==== 数据源 ====
        im.SeparatorText("数据源")
        changed, self.ui_combo = im.Combo("类型##Source", self.ui_combo,
                                          SOURCE_ITEMS)
        if self.ui_combo == 0:
            _, self.ui_path = im.InputText("路径##Path", self.ui_path)
        else:
            _, self.ui_camidx = im.InputInt("摄像头索引##CamIdx", self.ui_camidx)
        # primary action highlighted with the accent color
        im.PushStyleColor(im.ImGuiCol_Button, ACCENT)
        im.PushStyleColor(im.ImGuiCol_ButtonHovered, ACCENT_HOVER)
        im.PushStyleColor(im.ImGuiCol_ButtonActive, ACCENT_ACTIVE)
        apply_clicked = im.Button("应用##Apply")
        im.PopStyleColor(3)
        if apply_clicked:
            kind = "video" if self.ui_combo == 0 else "camera"
            value = self.ui_path if kind == "video" else self.ui_camidx
            self.switch_source(kind, value)
        if self.ui_combo == 0:
            im.SameLine()
            if im.Button("浏览…##Browse"):
                self._browse_video()

        # ==== 播放控制 ====
        # 播放/暂停 works for both kinds; the seek slider + 循环 are
        # video-only (live camera streams cannot seek and never finish).
        im.SeparatorText("播放控制")
        finished = self.source.is_file and self.source.is_finished
        play_label = "播放" if (self.paused or finished) else "暂停"
        if im.Button(f"{play_label}##PlayPause", (150.0, 44.0)):
            self._toggle_play(finished)
        if self.source.is_file:
            im.SameLine()
            loop_changed, self.loop = im.Checkbox("循环##Loop", self.loop)
            if loop_changed:
                self.source.loop = self.loop
                self.log(f"[APP] loop={'on' if self.loop else 'off'}")
            total = self.source.frame_count
            if total > 0:
                if not self._seek_active:
                    # no drag in progress: the slider follows playback
                    # (done BEFORE the widget so the drawn value is current)
                    self.ui_seek = self.source.position
                im.SetNextItemWidth(-235)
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
                im.Text("总帧数不可用")

        # ==== 显示参数 ====
        im.SeparatorText("显示参数")
        _, self.fov = im.SliderFloat("视场角 FOV(°)##FOV", self.fov,
                                     30.0, 120.0, "%.0f")
        _, self.stride = im.SliderInt("采样间隔##Stride", self.stride, 2, 8)
        _, self.z_max = im.SliderFloat("最大深度 (m)##DepthMax", self.z_max,
                                       1.0, 30.0, "%.1f")
        _, self.auto_range = im.Checkbox("自动量程##AutoRange", self.auto_range)
        im.PopItemWidth()

        # ==== 状态 ====
        im.SeparatorText("状态")
        if self.view_mode == "model":
            im.TextColored((0.38, 0.65, 1.0, 1.0), "模型点云模式")
        elif self.paused:
            im.TextColored((1.0, 0.8, 0.25, 1.0), "已暂停")
        elif self.source.is_file and self.source.is_finished:
            im.TextColored((0.45, 0.9, 0.45, 1.0), "播放完毕")
        else:
            im.Text(f"帧率 {self.fps_ema:5.1f}（平均 {self._avg_fps():.1f}）")
        display_points = self.model_n if self.view_mode == "model" else self.cloud_n
        im.Text(f"帧数 {self.n_frames}   点数 {display_points}")
        im.Text(f"输入：{self.source.kind}:{self.source.value} "
                f"{self.source.width}x{self.source.height}")
        range_mode = "自动 2/98%" if self.auto_range else "固定"
        im.Text(f"色域范围 {self.vmin_eff:.2f}-{self.vmax_eff:.2f} m（{range_mode}）")
        if self._model_error:
            im.TextColored((1.0, 0.35, 0.35, 1.0), self._model_error)
        if self.read_fail_streak > 0:
            im.TextColored((1.0, 0.6, 0.2, 1.0),
                           f"帧读取失败（连续 {self.read_fail_streak} 次）")
        if self.switch_error:
            im.TextColored((1.0, 0.35, 0.35, 1.0), self.switch_error)
        im.EndChild()

        # ==== 采集完成 / 模型点云切换 ====
        btn_w = float(im.GetContentRegionAvail()[0])
        capsule_label = "返回实时点云" if self.view_mode == "model" else "数据采集完成"
        if _capsule_button(capsule_label, btn_w, CAPSULE_HEIGHT):
            self._emit_capture_complete()
        im.End()

    # -------------------------------------------------------------- playback

    def _toggle_play(self, finished: bool) -> None:
        if self.view_mode == "model":
            self._show_live_view()
            return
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

    # ------------------------------------------------ capture-complete action

    def set_on_capture_complete(self, cb) -> None:
        """Override the capsule action with ``cb(app)``; ``None`` restores it."""
        if cb is not None and not callable(cb):
            raise TypeError("capture-complete handler must be callable or None")
        self._capture_complete_cb = cb

    def _emit_capture_complete(self) -> None:
        cb = self._capture_complete_cb
        if cb is None:
            self.toggle_model_view()
            return
        cb(self)

    def toggle_model_view(self) -> bool:
        """Switch between the live depth cloud and the sampled STL cloud."""
        if self.view_mode == "model":
            return self._show_live_view()
        return self._show_model_view()

    def _show_model_view(self) -> bool:
        if self.model_cloud is None:
            self.log("[APP] loading STL model point cloud...")
            try:
                points, colors = sample_stl_points(
                    self.model_path,
                    point_count=MODEL_POINT_COUNT,
                    target_size=MODEL_TARGET_SIZE,
                )
                self.model_cloud = ps.register_point_cloud(MODEL_CLOUD_NAME, points)
                self.model_cloud.add_color_quantity("colors", colors, enabled=True)
                self.model_cloud.set_point_render_mode("sphere")
                self.model_cloud.set_material("flat")
                self.model_cloud.set_radius(MODEL_POINT_RADIUS, relative=False)
            except Exception as exc:
                self._model_error = f"模型加载失败：{exc}"
                self.log(f"[ERROR] failed to load STL model: {type(exc).__name__}: {exc}")
                return False

            self.model_n = int(points.shape[0])
            self._model_center = points.mean(axis=0)
            self._model_radius = float(
                np.linalg.norm(points - self._model_center, axis=1).max()
            )
            self._model_error = ""
            self.log(f"[APP] model point cloud registered: n={self.model_n} "
                     f"path={self.model_path} render_mode=sphere "
                     f"radius={MODEL_POINT_RADIUS}")

        if self.cloud is not None:
            self.cloud.set_enabled(False)
        self.model_cloud.set_enabled(True)
        self._paused_before_model = self.paused
        self.paused = True
        self.view_mode = "model"
        self._model_enter_tick = self.ticks
        self._model_exit_tick = None
        self.t_prev = None

        direction = np.array([1.2, 0.65, -0.9], dtype=np.float64)
        direction /= np.linalg.norm(direction)
        distance = max(self._model_radius * 2.4, 1.0)
        camera_pos = self._model_center + direction * distance
        ps.look_at(camera_pos, self._model_center)
        self.log("[APP] model view active: live pipeline paused")
        return True

    def _show_live_view(self) -> bool:
        if self.view_mode != "model":
            return False
        if self.model_cloud is not None:
            self.model_cloud.set_enabled(False)
        if self.cloud is not None:
            self.cloud.set_enabled(True)
        self.view_mode = "live"
        self.paused = self._paused_before_model
        self._model_enter_tick = None
        self._model_exit_tick = self.ticks
        self.t_prev = None
        ps.look_at(INITIAL_CAM_POS, INITIAL_CAM_TARGET)
        self.log("[APP] live view restored")
        return True

    def _browse_video(self) -> None:
        # Open the native file picker; apply the picked video via switch.
        try:
            from filepicker import browse_video_file
        except Exception as exc:
            self.log(f"[WARN] file picker unavailable: {exc}")
            self.switch_error = f"文件选择器不可用：{exc}"
            return
        # Modal on this thread: the nested message loop of the dialog keeps
        # the window repainting; we touch no GL state while it is open.
        picked = browse_video_file(initial_dir=self._browse_initial_dir(),
                                   owner_hwnd=self._polyscope_hwnd(),
                                   title="选择视频文件", log=self.log)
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
        if self.view_mode == "model":
            self._show_live_view()
        old = self.source
        self.log(f"[APP] switch requested: {old.kind}:{old.value} -> {kind}:{value}")
        try:
            new_source = type(old)(kind, value)
        except (IOError, ValueError) as exc:
            self.log(f"[WARN] switch failed ({kind}:{value}): {exc}")
            self.switch_error = f"切换失败：{exc}"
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
        if self.model_at >= 0 and not self._demo_model_done \
                and self.ticks >= self.model_at:
            self._demo_model_done = True
            self.toggle_model_view()
        if self.model_exit_at >= 0 and not self._demo_model_exit_done \
                and self.ticks >= self.model_exit_at:
            self._demo_model_exit_done = True
            self._show_live_view()
        if self.max_frames > 0 and self.n_frames >= self.max_frames:
            if self.view_mode == "model" and self._model_enter_tick is not None \
                    and self.ticks - self._model_enter_tick < 5:
                return
            if self.view_mode == "live" and self._model_exit_tick is not None \
                    and self.ticks - self._model_exit_tick < 5:
                return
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
                rects.append((w * h, hwnd, (pt.x, pt.y, pt.x + w, pt.y + h)))
        if not rects:
            self.log("[WARN] no Polyscope window found for grab; "
                     "falling back to ps.screenshot (cloud only)")
            ps.screenshot(path, transparent_bg=False, include_UI=False)
            return True
        _, hwnd, bbox = max(rects)
        user32.ShowWindow(hwnd, 9)
        user32.SetForegroundWindow(hwnd)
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


