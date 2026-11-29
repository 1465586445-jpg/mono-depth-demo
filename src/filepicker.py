"""Native Windows file-picker dialog via comdlg32.GetOpenFileNameW.

Purpose:
    Show the OS-native "Open File" dialog to pick a video file, without
    pulling in tkinter on the main code path (tkinter is used only as a
    fallback when the ctypes call fails).

Threading contract:
    Must be called on the same thread that owns the application window /
    GL context. The dialog is modal to its owner window and briefly blocks
    the calling thread, but this does not starve the message pump: the
    common dialog runs its own nested message loop while it is up.

Return convention:
    browse_video_file() returns the selected absolute path as a str,
    or None when the user cancels or any error occurs.
"""

import ctypes
import os
from ctypes import wintypes

# OFN_* flag constants (winuser.h / commdlg.h).
OFN_FILEMUSTEXIST = 0x1000
OFN_PATHMUSTEXIST = 0x800
OFN_HIDEREADONLY = 0x4
OFN_NOCHANGEDIR = 0x8

# Filter string for video files. Windows convention: each entry is
# "description\0pattern\0" and the whole list ends with a final "\0".
# The trailing double-null terminator is completed at construction time
# (each "\0" literal here already ends a segment; the API requires one
# extra terminating null, which the W variant of the structure buffer
# provides since Python wide strings are null-terminated).
VIDEO_FILTER = (
    "Video files (*.mp4;*.avi;*.mkv;*.mov;*.m4v)\0"
    "*.mp4;*.avi;*.mkv;*.mov;*.m4v\0"
    "All files (*.*)\0"
    "*.*\0"
)


class OPENFILENAMEW(ctypes.Structure):
    """64-bit safe OPENFILENAMEW structure (Windows SDK field order).

    Pointer and handle fields use pointer-sized ctypes types so the
    layout is correct on 64-bit Windows.
    """

    _fields_ = [
        ("lStructSize", wintypes.DWORD),
        ("hwndOwner", wintypes.HWND),
        ("hInstance", wintypes.HINSTANCE),
        ("lpstrFilter", wintypes.LPCWSTR),
        ("lpstrCustomFilter", wintypes.LPWSTR),
        ("nMaxCustFilter", wintypes.DWORD),
        ("nFilterIndex", wintypes.DWORD),
        ("lpstrFile", wintypes.LPWSTR),
        ("nMaxFile", wintypes.DWORD),
        ("lpstrFileTitle", wintypes.LPWSTR),
        ("nMaxFileTitle", wintypes.DWORD),
        ("lpstrInitialDir", wintypes.LPCWSTR),
        ("lpstrTitle", wintypes.LPCWSTR),
        ("Flags", wintypes.DWORD),
        ("nFileOffset", wintypes.WORD),
        ("nFileExtension", wintypes.WORD),
        ("lpstrDefExt", wintypes.LPCWSTR),
        ("lCustData", wintypes.LPARAM),
        ("lpfnHook", wintypes.LPVOID),
        ("lpTemplateName", wintypes.LPCWSTR),
        ("pvReserved", wintypes.LPVOID),
        ("dwReserved", wintypes.DWORD),
        ("FlagsEx", wintypes.DWORD),
    ]


def _build_openfilename(*, owner_hwnd=0, initial_dir=None,
                        title="Select video file", filter_spec=VIDEO_FILTER,
                        buf_size=4096):
    """Build an OPENFILENAMEW structure and its file buffer (no dialog).

    Pure structure construction; safe to call in a headless environment.
    Returns (ofn, buffer) where buffer is a writable Unicode buffer whose
    first character is set to NUL. Pass `buffer` to keep it alive while
    the dialog runs (the structure only holds a raw pointer to it).
    """
    buffer = ctypes.create_unicode_buffer(buf_size)
    buffer[0] = "\0"  # Required: first char NUL means "no initial filename".

    ofn = OPENFILENAMEW()
    ofn.lStructSize = ctypes.sizeof(OPENFILENAMEW)
    ofn.hwndOwner = owner_hwnd
    ofn.lpstrFilter = filter_spec
    ofn.nFilterIndex = 1
    ofn.lpstrFile = ctypes.cast(buffer, wintypes.LPWSTR)
    ofn.nMaxFile = buf_size
    ofn.lpstrTitle = title
    ofn.Flags = (OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST |
                 OFN_HIDEREADONLY | OFN_NOCHANGEDIR)
    # Only set lpstrInitialDir when the directory actually exists;
    # otherwise leave it None so the system picks its default.
    if initial_dir and os.path.isdir(initial_dir):
        ofn.lpstrInitialDir = initial_dir
    return ofn, buffer


def _browse_tkinter(initial_dir, title, log):
    """Fallback file picker using tkinter. Returns path str or None."""
    try:
        import tkinter
        from tkinter import filedialog

        root = tkinter.Tk()
        root.withdraw()
        try:
            path = filedialog.askopenfilename(
                parent=root,
                title=title,
                initialdir=initial_dir or "",
                filetypes=[("Video files",
                            "*.mp4 *.avi *.mkv *.mov *.m4v"),
                           ("All files", "*.*")],
            )
        finally:
            root.destroy()
        if path:
            return path
        return None
    except Exception as exc:
        log("tkinter fallback unavailable: %r" % (exc,))
        return None


def browse_video_file(initial_dir=None, owner_hwnd=0,
                      title="Select video file", log=None):
    """Show the native Open File dialog and return the chosen path.

    Returns the selected absolute path as a str, or None when the user
    cancels or an error occurs. `log` is an optional callable taking a
    single message string; defaults to print.
    """
    if log is None:
        log = print

    try:
        ofn, buffer = _build_openfilename(
            owner_hwnd=owner_hwnd, initial_dir=initial_dir, title=title)
        comdlg32 = ctypes.windll.comdlg32
        if comdlg32.GetOpenFileNameW(ctypes.byref(ofn)):
            return buffer.value
        # Dialog did not return a selection; find out why.
        error = comdlg32.CommDlgExtendedError()
        if error == 0:
            log("browse canceled")
            return None
        log("GetOpenFileNameW failed, CommDlgExtendedError=%d; "
            "falling back to tkinter" % error)
    except Exception as exc:
        log("ctypes file dialog raised %r; falling back to tkinter" % (exc,))

    return _browse_tkinter(initial_dir, title, log)


if __name__ == "__main__":
    # Manual smoke test: pop the dialog once and print the result.
    print("Selected:", browse_video_file())
