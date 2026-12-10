"""DPI-aware Windows dual-resolution capturer (fast BGR + on-demand 720p HQ BGR)."""

from __future__ import annotations

import ctypes
from ctypes import wintypes

import cv2
import mss
import numpy as np

user32 = ctypes.WinDLL("user32", use_last_error=True)
ENUM_WINDOWS_PROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

user32.EnumWindows.argtypes = [ENUM_WINDOWS_PROC, wintypes.LPARAM]
user32.EnumWindows.restype = wintypes.BOOL
user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.IsWindowVisible.restype = wintypes.BOOL
user32.IsIconic.argtypes = [wintypes.HWND]
user32.IsIconic.restype = wintypes.BOOL
user32.GetForegroundWindow.argtypes = []
user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
user32.GetWindowTextLengthW.restype = ctypes.c_int
user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.GetWindowTextW.restype = ctypes.c_int
user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.GetClientRect.restype = wintypes.BOOL
user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
user32.ClientToScreen.restype = wintypes.BOOL

_EXCLUDED_TITLES = ("powershell", "windows terminal", "command prompt", "visual studio code")


def enable_dpi_awareness() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass


def _get_window_title(hwnd: int) -> str:
    if not hwnd:
        return ""
    length = user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value


def is_target_window_focused(title_substr: str) -> bool:
    if not title_substr:
        return True
    title = _get_window_title(int(user32.GetForegroundWindow() or 0)).lower()
    if any(ex in title for ex in _EXCLUDED_TITLES):
        return False
    return title_substr.lower() in title


def find_client_region(title_substr: str) -> tuple[dict[str, int], str] | None:
    if not title_substr:
        return None
    target_lower = title_substr.lower()
    matches: list[tuple[int, str]] = []

    def _callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        title = _get_window_title(hwnd)
        low = title.lower()
        if target_lower in low and not any(ex in low for ex in _EXCLUDED_TITLES):
            matches.append((hwnd, title))
            return False
        return True

    user32.EnumWindows(ENUM_WINDOWS_PROC(_callback), 0)
    if not matches:
        return None

    hwnd, title = matches[0]
    rect = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    width, height = rect.right - rect.left, rect.bottom - rect.top
    if width < 64 or height < 64:
        return None

    top_left = wintypes.POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(top_left)):
        return None
    return (
        {"left": int(top_left.x), "top": int(top_left.y), "width": int(width), "height": int(height)},
        title,
    )


class ScreenCapturer:
    """Single-grab dual-resolution BGR capturer (256x144 fast + optional 1280x720 HQ)."""

    def __init__(
        self,
        fast_width: int = 256,
        fast_height: int = 144,
        hq_width: int = 1280,
        hq_height: int = 720,
        window_title: str = "Minecraft",
        monitor_index: int = 1,
    ) -> None:
        enable_dpi_awareness()
        self.fast_size = (fast_width, fast_height)
        self.hq_size = (hq_width, hq_height)
        self.window_title = window_title
        self.monitor_index = monitor_index
        self._sct = mss.mss()
        self.source_label = "uninitialized"
        self.matched_window = False
        self._region: dict[str, int] = {}
        self.refresh_region()

    @property
    def region(self) -> dict[str, int]:
        return self._region

    def refresh_region(self) -> str:
        found = find_client_region(self.window_title)
        if found is not None:
            self._region, title = found
            self.matched_window = True
            self.source_label = f"window:{title} ({self._region['width']}x{self._region['height']})"
        else:
            mon_idx = min(self.monitor_index, len(self._sct.monitors) - 1)
            mon = self._sct.monitors[mon_idx]
            self.matched_window = False
            self._region = {
                "left": int(mon["left"]), "top": int(mon["top"]),
                "width": int(mon["width"]), "height": int(mon["height"]),
            }
            self.source_label = f"monitor:{mon_idx} ({self._region['width']}x{self._region['height']})"
        return self.source_label

    def is_focused(self) -> bool:
        return is_target_window_focused(self.window_title)

    def grab_bgr(self, include_hq: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
        """Grab once and return (fast_bgr, hq_bgr_or_None) ready for OpenCV JPEG encoding."""
        bgr_full = np.asarray(self._sct.grab(self._region), dtype=np.uint8)[:, :, :3]
        h, w = bgr_full.shape[:2]

        fw, fh = self.fast_size
        fast_bgr = bgr_full.copy() if (w == fw and h == fh) else cv2.resize(bgr_full, (fw, fh), interpolation=cv2.INTER_AREA)

        hq_bgr: np.ndarray | None = None
        if include_hq:
            hw, hh = self.hq_size
            hq_bgr = bgr_full.copy() if (w == hw and h == hh) else cv2.resize(bgr_full, (hw, hh), interpolation=cv2.INTER_AREA)

        return fast_bgr, hq_bgr

    def close(self) -> None:
        self._sct.close()