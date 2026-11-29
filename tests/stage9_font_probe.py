"""Stage 9 step-0 probe: Chinese font rendering + style/color API surface.

Registers a fonts callback (msyh.ttc @ 21px) BEFORE ps.init(), draws Chinese
text in the user callback, grabs the window to tests/output/stage9_font_probe.png.
Manual probe only -- not part of the acceptance suite.

Verified during probing: polyscope invokes the fonts callback with ONE
argument (the ImFontAtlas); the style callback takes no argument.
"""
import ctypes as ct
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import polyscope as ps
import polyscope.imgui as im

OUT = REPO_ROOT / "tests" / "output" / "stage9_font_probe.png"
FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"
FONT_SIZE = 21.0


def fonts_cb(atlas):
    print(f"[PROBE] fonts callback arg: {type(atlas)} {atlas}")
    io = im.GetIO()
    print(f"[PROBE] ImGuiIO font attrs: {[n for n in dir(io) if 'ont' in n]}")
    try:
        print(f"[PROBE] io.Fonts is atlas: {io.Fonts is atlas}")
    except Exception as e:
        print(f"[PROBE] io.Fonts fail: {e}")
    try:
        f = atlas.AddFontFromFileTTF(FONT_PATH, FONT_SIZE)
        print(f"[PROBE] AddFontFromFileTTF ok: {f}")
        try:
            print(f"[PROBE] font IsLoaded={f.IsLoaded()} name={f.GetDebugName()}")
        except Exception as e:
            print(f"[PROBE] font introspect fail: {e}")
    except Exception as e:
        print(f"[PROBE] AddFontFromFileTTF FAIL: {type(e).__name__}: {e}")
        f = None
    # polyscope contract: return (atlas, regular_font, mono_font)
    try:
        atlas.Build()
        print("[PROBE] atlas.Build() ok")
    except Exception as e:
        print(f"[PROBE] atlas.Build FAIL: {e}")
    # polyscope 2.6.1 contract: return (regular_font, mono_font) -- 2-tuple
    print("[PROBE] returning (font, font)")
    return (f, f)


def style_cb():
    print("[PROBE] style callback running")
    try:
        print(f"[PROBE] GetVersion: {im.GetVersion()}")
    except Exception as e:
        print(f"[PROBE] GetVersion fail: {e}")
    im.StyleColorsDark()
    st = im.GetStyle()
    print(f"[PROBE] type(st.Colors) = {type(st.Colors)}")
    print(f"[PROBE] Colors attrs: {[n for n in dir(st.Colors) if not n.startswith('_')]}")
    try:
        v = st.Colors[im.ImGuiCol_WindowBg]
        print(f"[PROBE] Colors[WindowBg] get ok: {v}")
    except Exception as e:
        print(f"[PROBE] Colors get FAIL: {type(e).__name__}: {e}")
    try:
        st.Colors[im.ImGuiCol_WindowBg] = (0.05, 0.06, 0.10, 1.0)
        print(f"[PROBE] Colors[WindowBg] set ok -> {st.Colors[im.ImGuiCol_WindowBg]}")
    except Exception as e:
        print(f"[PROBE] Colors set FAIL: {type(e).__name__}: {e}")
    try:
        st.WindowRounding = 8.0
        st.FrameRounding = 6.0
        st.GrabRounding = 6.0
        st.ScrollbarRounding = 8.0
        st.WindowPadding = (12.0, 12.0)
        st.FramePadding = (10.0, 6.0)
        st.ItemSpacing = (10.0, 10.0)
        print("[PROBE] rounding/padding set ok: "
              f"WindowRounding={st.WindowRounding} ItemSpacing={st.ItemSpacing}")
    except Exception as e:
        print(f"[PROBE] style vars FAIL: {type(e).__name__}: {e}")


def grab(path: Path):
    from PIL import ImageGrab
    user32 = ct.windll.user32
    pid = os.getpid()
    hwnds = []
    WNDENUMPROC = ct.WINFUNCTYPE(ct.c_bool, ct.c_void_p, ct.c_void_p)

    def _enum(hwnd, _lp):
        if not user32.IsWindowVisible(hwnd):
            return True
        n = user32.GetWindowTextLengthW(hwnd)
        if n <= 0:
            return True
        buf = ct.create_unicode_buffer(n + 1)
        user32.GetWindowTextW(hwnd, buf, n + 1)
        if "olyscope" not in buf.value:
            return True
        proc = ct.c_ulong()
        user32.GetWindowThreadProcessId(hwnd, ct.byref(proc))
        if proc.value != pid:
            return True
        hwnds.append(hwnd)
        return True

    user32.EnumWindows(WNDENUMPROC(_enum), 0)

    class RECT(ct.Structure):
        _fields_ = [("left", ct.c_long), ("top", ct.c_long),
                    ("right", ct.c_long), ("bottom", ct.c_long)]

    class POINT(ct.Structure):
        _fields_ = [("x", ct.c_long), ("y", ct.c_long)]

    rects = []
    for hwnd in hwnds:
        rc = RECT()
        user32.GetClientRect(hwnd, ct.byref(rc))
        pt = POINT(rc.left, rc.top)
        user32.ClientToScreen(hwnd, ct.byref(pt))
        w, h = rc.right - rc.left, rc.bottom - rc.top
        if w > 0 and h > 0:
            rects.append((w * h, (pt.x, pt.y, pt.x + w, pt.y + h)))
    if not rects:
        print("[PROBE] no window found to grab")
        return
    bbox = max(rects)[1]
    img = ImageGrab.grab(bbox=bbox)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    print(f"[PROBE] grabbed {path} ({path.stat().st_size} bytes)")


ticks = [0]


def ui_cb():
    ticks[0] += 1
    im.SetNextWindowPos((20, 20), 1)
    im.SetNextWindowSize((760, 520), 1)
    im.Begin("中文字体实测##Probe", 0)
    im.Text("伪彩深度图 参数调整 播放 暂停")
    im.Text("数据源 视频文件 摄像头 应用 浏览")
    im.Text("视场角 FOV(°) 采样间隔 最大深度 自动量程 循环 帧率")
    im.Text("播放完毕 帧数 点数 输入 色域范围")
    im.Text("0123456789 ABCabc xyz ##ID")
    im.SeparatorText("数据源")
    if im.Button("播放##pb"):
        pass
    im.SameLine()
    im.Button("应用##apply")
    _s, _v = im.SliderFloat("视场角 FOV(deg)##probe_slider", 60.0, 30.0, 120.0)
    _c, _b = im.Checkbox("自动量程##probe_cb", True)
    im.TextColored((1.0, 0.8, 0.25, 1.0), "已暂停 Paused")
    im.TextColored((0.45, 0.9, 0.45, 1.0), "播放完毕 Finished")
    im.End()
    if ticks[0] == 45:
        grab(OUT)
        ps.unshow()


ps.set_configure_imgui_style_callback(style_cb)
ps.set_prepare_imgui_fonts_callback(fonts_cb)
ps.init()
ps.set_program_name("Polyscope")  # keep 'olyscope' in the title for the grabber
ps.set_window_size(900, 620)
ps.set_build_default_gui_panels(False)
ps.set_open_imgui_window_for_user_callback(False)
ps.set_user_callback(ui_cb)
ps.show()
print("[PROBE] done")
