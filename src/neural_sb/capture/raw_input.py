"""Win32 Raw Input (WM_INPUT) listener for mouse deltas, 5 buttons, 74 keys, and cursor state."""

from __future__ import annotations

import ctypes
import threading
from ctypes import wintypes
from dataclasses import dataclass
from typing import Callable

import numpy as np

from neural_sb.capture.action_space import (
    HOTBAR_VK_TO_SLOT,
    NUM_KEYS,
    NUM_MOUSE_BUTTONS,
    VK_F8,
    VK_F9,
    VK_F10,
    VK_TO_KEY_IDX,
)

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

LRESULT = ctypes.c_ssize_t
WPARAM = ctypes.c_size_t
LPARAM = ctypes.c_ssize_t
HCURSOR = wintypes.HANDLE
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, WPARAM, LPARAM)

HWND_MESSAGE = ctypes.c_void_p(-3)
WM_CLOSE, WM_DESTROY, WM_INPUT = 0x0010, 0x0002, 0x00FF
RID_INPUT, RIDEV_INPUTSINK = 0x10000003, 0x00000100
RIM_TYPEMOUSE, RIM_TYPEKEYBOARD = 0, 1

MOUSE_MOVE_ABSOLUTE = 0x0001
RI_MOUSE_WHEEL = 0x0400
_MOUSE_BTN_MASKS = (
    (0, 0x0001, 0x0002),  # LMB
    (1, 0x0004, 0x0008),  # RMB
    (2, 0x0010, 0x0020),  # MMB
    (3, 0x0040, 0x0080),  # X1 (Mouse4)
    (4, 0x0100, 0x0200),  # X2 (Mouse5)
)

RI_KEY_BREAK, RI_KEY_E0 = 0x0001, 0x0002
MAPVK_VSC_TO_VK_EX = 3
VK_SHIFT, VK_CONTROL, VK_MENU = 0x10, 0x11, 0x12
VK_LSHIFT, VK_RSHIFT = 0xA0, 0xA1
VK_LCONTROL, VK_RCONTROL = 0xA2, 0xA3
VK_LMENU, VK_RMENU = 0xA4, 0xA5
CURSOR_SHOWING = 0x00000001


class WNDCLASSEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT), ("style", wintypes.UINT), ("lpfnWndProc", WNDPROC),
        ("cbClsExtra", ctypes.c_int), ("cbWndExtra", ctypes.c_int),
        ("hInstance", wintypes.HINSTANCE), ("hIcon", wintypes.HICON), ("hCursor", HCURSOR),
        ("hbrBackground", wintypes.HBRUSH), ("lpszMenuName", wintypes.LPCWSTR),
        ("lpszClassName", wintypes.LPCWSTR), ("hIconSm", wintypes.HICON),
    ]


class CURSORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD), ("flags", wintypes.DWORD),
        ("hCursor", HCURSOR), ("ptScreenPos", wintypes.POINT),
    ]


class RAWINPUTDEVICE(ctypes.Structure):
    _fields_ = [
        ("usUsagePage", wintypes.USHORT), ("usUsage", wintypes.USHORT),
        ("dwFlags", wintypes.DWORD), ("hwndTarget", wintypes.HWND),
    ]


class RAWINPUTHEADER(ctypes.Structure):
    _fields_ = [
        ("dwType", wintypes.DWORD), ("dwSize", wintypes.DWORD),
        ("hDevice", wintypes.HANDLE), ("wParam", WPARAM),
    ]


class _RAWMOUSE_BUTTONS(ctypes.Structure):
    _fields_ = [("usButtonFlags", wintypes.USHORT), ("usButtonData", wintypes.USHORT)]


class _RAWMOUSE_UNION(ctypes.Union):
    _fields_ = [("ulButtons", wintypes.ULONG), ("buttons", _RAWMOUSE_BUTTONS)]


class RAWMOUSE(ctypes.Structure):
    _fields_ = [
        ("usFlags", wintypes.USHORT), ("_pad", wintypes.USHORT), ("u", _RAWMOUSE_UNION),
        ("ulRawButtons", wintypes.ULONG), ("lLastX", wintypes.LONG),
        ("lLastY", wintypes.LONG), ("ulExtraInformation", wintypes.ULONG),
    ]


class RAWKEYBOARD(ctypes.Structure):
    _fields_ = [
        ("MakeCode", wintypes.USHORT), ("Flags", wintypes.USHORT),
        ("Reserved", wintypes.USHORT), ("VKey", wintypes.USHORT),
        ("Message", wintypes.UINT), ("ExtraInformation", wintypes.ULONG),
    ]


class _RAWINPUT_DATA(ctypes.Union):
    _fields_ = [("mouse", RAWMOUSE), ("keyboard", RAWKEYBOARD)]


class RAWINPUT(ctypes.Structure):
    _fields_ = [("header", RAWINPUTHEADER), ("data", _RAWINPUT_DATA)]


kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
kernel32.GetModuleHandleW.restype = wintypes.HMODULE
user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
user32.RegisterClassExW.restype = wintypes.ATOM
user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
user32.UnregisterClassW.restype = wintypes.BOOL
user32.CreateWindowExW.argtypes = [
    wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
]
user32.CreateWindowExW.restype = wintypes.HWND
user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, WPARAM, LPARAM]
user32.DefWindowProcW.restype = LRESULT
user32.RegisterRawInputDevices.argtypes = [ctypes.POINTER(RAWINPUTDEVICE), wintypes.UINT, wintypes.UINT]
user32.RegisterRawInputDevices.restype = wintypes.BOOL
user32.GetRawInputData.argtypes = [
    ctypes.c_void_p, wintypes.UINT, ctypes.c_void_p, ctypes.POINTER(wintypes.UINT), wintypes.UINT,
]
user32.GetRawInputData.restype = wintypes.UINT
user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
user32.GetMessageW.restype = wintypes.BOOL
user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
user32.TranslateMessage.restype = wintypes.BOOL
user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
user32.DispatchMessageW.restype = LRESULT
user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, WPARAM, LPARAM]
user32.PostMessageW.restype = wintypes.BOOL
user32.PostQuitMessage.argtypes = [ctypes.c_int]
user32.PostQuitMessage.restype = None
user32.DestroyWindow.argtypes = [wintypes.HWND]
user32.DestroyWindow.restype = wintypes.BOOL
user32.GetCursorInfo.argtypes = [ctypes.POINTER(CURSORINFO)]
user32.GetCursorInfo.restype = wintypes.BOOL
user32.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
user32.MapVirtualKeyW.restype = wintypes.UINT


def resolve_extended_vkey(vkey: int, make_code: int, flags: int) -> int:
    is_e0 = bool(flags & RI_KEY_E0)
    if vkey == VK_SHIFT:
        mapped = int(user32.MapVirtualKeyW(make_code, MAPVK_VSC_TO_VK_EX))
        if mapped in (VK_LSHIFT, VK_RSHIFT):
            return mapped
        return VK_RSHIFT if make_code == 0x36 else VK_LSHIFT
    if vkey == VK_CONTROL:
        return VK_RCONTROL if is_e0 else VK_LCONTROL
    if vkey == VK_MENU:
        return VK_RMENU if is_e0 else VK_LMENU
    return vkey


def query_cursor_state(region: dict[str, int] | None = None) -> tuple[bool, float, float]:
    ci = CURSORINFO()
    ci.cbSize = ctypes.sizeof(CURSORINFO)
    if not user32.GetCursorInfo(ctypes.byref(ci)):
        return False, 0.5, 0.5
    visible = bool(ci.flags & CURSOR_SHOWING)
    if not region or region["width"] <= 0 or region["height"] <= 0:
        return visible, 0.5, 0.5
    nx = (ci.ptScreenPos.x - region["left"]) / float(region["width"])
    ny = (ci.ptScreenPos.y - region["top"]) / float(region["height"])
    return visible, float(np.clip(nx, 0.0, 1.0)), float(np.clip(ny, 0.0, 1.0))


@dataclass
class InputSnapshot:
    dx: int
    dy: int
    wheel: int
    keys_held: np.ndarray      # uint8 (NUM_KEYS,)
    keys_latched: np.ndarray   # uint8 (NUM_KEYS,)
    mouse_held: np.ndarray     # uint8 (NUM_MOUSE_BUTTONS,)
    mouse_latched: np.ndarray  # uint8 (NUM_MOUSE_BUTTONS,)
    hotbar_slot: int           # 0..8
    cursor_visible: bool
    cursor_x: float
    cursor_y: float


class RawInputListener:
    """Background Win32 Raw Input pump with atomic per-tick state draining."""

    def __init__(
        self,
        on_kill_switch: Callable[[], None] | None = None,
        on_toggle_record: Callable[[], None] | None = None,
        on_toggle_recovery: Callable[[], None] | None = None,
    ) -> None:
        self._on_kill_switch = on_kill_switch
        self._on_toggle_record = on_toggle_record
        self._on_toggle_recovery = on_toggle_recovery

        self._lock = threading.Lock()
        self._dx = 0
        self._dy = 0
        self._wheel = 0
        self._keys_held = np.zeros(NUM_KEYS, dtype=np.uint8)
        self._keys_latched = np.zeros(NUM_KEYS, dtype=np.uint8)
        self._mouse_held = np.zeros(NUM_MOUSE_BUTTONS, dtype=np.uint8)
        self._mouse_latched = np.zeros(NUM_MOUSE_BUTTONS, dtype=np.uint8)
        self._hotbar_slot = 0
        self._control_down: set[int] = set()

        self._hwnd: int | None = None
        self._class_name = f"NeuralSBRawInput_{id(self)}"
        self._hinstance = kernel32.GetModuleHandleW(None)
        self._wndproc_ref = WNDPROC(self._wnd_proc)
        self._ready = threading.Event()
        self._error: Exception | None = None
        self._thread: threading.Thread | None = None
        self._raw_buf = ctypes.create_string_buffer(128)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._ready.clear()
        self._error = None
        self._thread = threading.Thread(target=self._run_loop, name="RawInputPump", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=3.0):
            raise TimeoutError("Timed out starting Win32 Raw Input thread.")
        if self._error is not None:
            raise self._error

    def stop(self) -> None:
        hwnd = self._hwnd
        if hwnd:
            user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def reset_accumulators(self) -> None:
        with self._lock:
            self._dx = self._dy = self._wheel = 0
            self._keys_latched[:] = self._keys_held
            self._mouse_latched[:] = self._mouse_held

    def drain_snapshot(self, region: dict[str, int] | None = None) -> InputSnapshot:
        cursor_vis, cx, cy = query_cursor_state(region)
        with self._lock:
            snap = InputSnapshot(
                dx=self._dx,
                dy=self._dy,
                wheel=self._wheel,
                keys_held=self._keys_held.copy(),
                keys_latched=np.maximum(self._keys_held, self._keys_latched),
                mouse_held=self._mouse_held.copy(),
                mouse_latched=np.maximum(self._mouse_held, self._mouse_latched),
                hotbar_slot=self._hotbar_slot,
                cursor_visible=cursor_vis,
                cursor_x=cx,
                cursor_y=cy,
            )
            self._dx = self._dy = self._wheel = 0
            self._keys_latched[:] = 0
            self._mouse_latched[:] = 0
            return snap

    def _run_loop(self) -> None:
        try:
            wc = WNDCLASSEXW()
            wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
            wc.lpfnWndProc = self._wndproc_ref
            wc.hInstance = self._hinstance
            wc.lpszClassName = self._class_name
            if not user32.RegisterClassExW(ctypes.byref(wc)):
                raise ctypes.WinError(ctypes.get_last_error())

            hwnd = user32.CreateWindowExW(
                0, self._class_name, "neural_sb_raw_input", 0,
                0, 0, 0, 0, HWND_MESSAGE, None, self._hinstance, None,
            )
            if not hwnd:
                raise ctypes.WinError(ctypes.get_last_error())
            self._hwnd = hwnd

            devices = (RAWINPUTDEVICE * 2)(
                RAWINPUTDEVICE(0x01, 0x02, RIDEV_INPUTSINK, hwnd),
                RAWINPUTDEVICE(0x01, 0x06, RIDEV_INPUTSINK, hwnd),
            )
            if not user32.RegisterRawInputDevices(devices, 2, ctypes.sizeof(RAWINPUTDEVICE)):
                raise ctypes.WinError(ctypes.get_last_error())
        except Exception as exc:
            self._error = exc
            self._ready.set()
            return

        self._ready.set()
        msg = wintypes.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

        self._hwnd = None
        user32.UnregisterClassW(self._class_name, self._hinstance)

    def _wnd_proc(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        if msg == WM_INPUT:
            self._handle_raw_input(lparam)
            return 0
        if msg == WM_CLOSE:
            user32.DestroyWindow(hwnd)
            return 0
        if msg == WM_DESTROY:
            user32.PostQuitMessage(0)
            return 0
        return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

    def _handle_raw_input(self, lparam: int) -> None:
        h_raw = ctypes.c_void_p(lparam)
        size = wintypes.UINT(0)
        header_size = ctypes.sizeof(RAWINPUTHEADER)
        if user32.GetRawInputData(h_raw, RID_INPUT, None, ctypes.byref(size), header_size) != 0:
            return
        if size.value == 0:
            return
        if size.value > len(self._raw_buf):
            self._raw_buf = ctypes.create_string_buffer(size.value)
        if user32.GetRawInputData(h_raw, RID_INPUT, self._raw_buf, ctypes.byref(size), header_size) != size.value:
            return

        raw = RAWINPUT.from_buffer(self._raw_buf)
        if raw.header.dwType == RIM_TYPEMOUSE:
            self._handle_mouse(raw.data.mouse)
        elif raw.header.dwType == RIM_TYPEKEYBOARD:
            self._handle_keyboard(raw.data.keyboard)

    def _handle_mouse(self, mouse: RAWMOUSE) -> None:
        btn_flags = mouse.u.buttons.usButtonFlags
        wheel_delta = 0
        if btn_flags & RI_MOUSE_WHEEL:
            wheel_delta = int(round(ctypes.c_short(mouse.u.buttons.usButtonData).value / 120.0))

        with self._lock:
            if (mouse.usFlags & MOUSE_MOVE_ABSOLUTE) == 0:
                self._dx += int(mouse.lLastX)
                self._dy += int(mouse.lLastY)
            for idx, down_mask, up_mask in _MOUSE_BTN_MASKS:
                if btn_flags & down_mask:
                    self._mouse_held[idx] = 1
                    self._mouse_latched[idx] = 1
                if btn_flags & up_mask:
                    self._mouse_held[idx] = 0
            if wheel_delta != 0:
                self._wheel += wheel_delta
                self._hotbar_slot = (self._hotbar_slot - wheel_delta) % 9

    def _handle_keyboard(self, kb: RAWKEYBOARD) -> None:
        raw_vkey = int(kb.VKey)
        if raw_vkey == 0xFF:
            return
        vkey = resolve_extended_vkey(raw_vkey, int(kb.MakeCode), int(kb.Flags))
        is_up = bool(kb.Flags & RI_KEY_BREAK)

        if vkey in (VK_F8, VK_F9, VK_F10):
            if is_up:
                self._control_down.discard(vkey)
                return
            if vkey in self._control_down:
                return
            self._control_down.add(vkey)
            if vkey == VK_F8 and self._on_kill_switch:
                self._on_kill_switch()
            elif vkey == VK_F9 and self._on_toggle_record:
                self._on_toggle_record()
            elif vkey == VK_F10 and self._on_toggle_recovery:
                self._on_toggle_recovery()
            return

        key_idx = VK_TO_KEY_IDX.get(vkey)
        if key_idx is None:
            return
        with self._lock:
            if is_up:
                self._keys_held[key_idx] = 0
            else:
                self._keys_held[key_idx] = 1
                self._keys_latched[key_idx] = 1
                slot = HOTBAR_VK_TO_SLOT.get(vkey)
                if slot is not None:
                    self._hotbar_slot = slot