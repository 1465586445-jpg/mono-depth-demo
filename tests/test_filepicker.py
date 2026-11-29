"""Standalone static tests for the native file picker (src/filepicker.py).

Run directly:  python tests/test_filepicker.py
Exit code 0 when everything passes, 1 otherwise.
All checks are static (no real dialog is ever shown).
All log output is ASCII-only to avoid GBK console encoding issues.
"""

import ctypes
import inspect
import os
import sys
import traceback

# Make src/ importable regardless of the current working directory.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

import filepicker  # noqa: E402
from filepicker import (  # noqa: E402
    OPENFILENAMEW,
    OFN_FILEMUSTEXIST,
    OFN_HIDEREADONLY,
    OFN_NOCHANGEDIR,
    OFN_PATHMUSTEXIST,
    VIDEO_FILTER,
    _build_openfilename,
    browse_video_file,
)

results = []  # list of (name, "PASS" | "FAIL" | "SKIP")


def record(name, status, note=""):
    results.append((name, status))
    line = "[%s] %s" % (status, name)
    if note:
        line += " - " + note
    print(line)


def test_module_importable():
    name = "module importable"
    try:
        assert hasattr(filepicker, "browse_video_file")
        assert hasattr(filepicker, "_build_openfilename")
        record(name, "PASS")
    except Exception:
        traceback.print_exc()
        record(name, "FAIL")


def test_video_filter_string():
    name = "VIDEO_FILTER content and terminator"
    try:
        assert "*.mp4" in VIDEO_FILTER, "missing video pattern segment"
        assert "*.*" in VIDEO_FILTER, "missing all-files pattern segment"
        # Windows filter convention: pairs of "description\0pattern\0"
        # segments; the final pattern segment must end with a "\0".
        assert VIDEO_FILTER.endswith("\0"), "must end with NUL"
        parts = VIDEO_FILTER.split("\0")
        # Trailing split element is empty because of the final "\0".
        assert parts[-1] == "", "expected trailing empty segment"
        segments = parts[:-1]
        assert len(segments) % 2 == 0, \
            "segments must come in description/pattern pairs, got %d" % len(segments)
        # Each pattern segment should contain a glob.
        for i in range(1, len(segments), 2):
            assert "*" in segments[i], "pattern segment %r lacks a glob" % segments[i]
        record(name, "PASS", "%d segments" % len(segments))
    except Exception:
        traceback.print_exc()
        record(name, "FAIL")


def test_build_openfilename():
    name = "_build_openfilename structure fields"
    try:
        ofn, buf = _build_openfilename(title="Pick a video",
                                       initial_dir=None, owner_hwnd=0x1234)
        assert ofn.lStructSize == ctypes.sizeof(OPENFILENAMEW), \
            "lStructSize=%d expected %d" % (ofn.lStructSize,
                                            ctypes.sizeof(OPENFILENAMEW))
        for flag in (OFN_FILEMUSTEXIST, OFN_PATHMUSTEXIST,
                     OFN_HIDEREADONLY, OFN_NOCHANGEDIR):
            assert ofn.Flags & flag == flag, "missing flag 0x%x" % flag
        # lpstrFilter contains embedded NULs, so reading the LPCWSTR field
        # back truncates at the first NUL; verify the raw memory instead.
        filter_addr = ctypes.c_void_p.from_address(
            ctypes.addressof(ofn) + OPENFILENAMEW.lpstrFilter.offset).value
        expected = VIDEO_FILTER.encode("utf-16-le") + b"\x00\x00"
        actual = ctypes.string_at(filter_addr, len(expected))
        assert actual == expected, "lpstrFilter raw bytes mismatch"
        assert ofn.lpstrTitle == "Pick a video", \
            "lpstrTitle mismatch"
        assert not ofn.lpstrInitialDir, \
            "lpstrInitialDir should be unset for initial_dir=None"
        assert ofn.hwndOwner == 0x1234, \
            "owner_hwnd not passed through: %r" % (ofn.hwndOwner,)
        # Buffer must be zero-initialized (first char NUL).
        raw = ctypes.string_at(ctypes.addressof(buf), 8)
        assert raw == b"\x00" * 8, "buffer not zero-initialized: %r" % raw
        assert buf.value == "", "buffer.value should be empty"
        assert ofn.nMaxFile == len(buf), \
            "nMaxFile=%d expected %d" % (ofn.nMaxFile, len(buf))
        record(name, "PASS")
    except Exception:
        traceback.print_exc()
        record(name, "FAIL")


def test_browse_signature():
    name = "browse_video_file signature"
    try:
        params = list(inspect.signature(browse_video_file).parameters)
        assert params == ["initial_dir", "owner_hwnd", "title", "log"], \
            "unexpected parameters: %r" % params
        record(name, "PASS")
    except Exception:
        traceback.print_exc()
        record(name, "FAIL")


def main():
    test_module_importable()
    test_video_filter_string()
    test_build_openfilename()
    test_browse_signature()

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


