"""Canonical full-keyboard (74 keys) and 5-button mouse action space definitions."""

from __future__ import annotations

from dataclasses import dataclass

# Ordered (name, Windows Virtual-Key code) pairs recorded into the action vector.
# Movement keys W/A/S/D stay at indices 0..3; Left/Right modifiers resolve via scan codes.
TRACKED_KEYS: tuple[tuple[str, int], ...] = (
    # Core movement & modifiers (16)
    ("W", 0x57), ("A", 0x41), ("S", 0x53), ("D", 0x44),
    ("SPACE", 0x20),
    ("LSHIFT", 0xA0), ("RSHIFT", 0xA1),
    ("LCTRL", 0xA2), ("RCTRL", 0xA3),
    ("LALT", 0xA4), ("RALT", 0xA5),
    ("TAB", 0x09), ("CAPS", 0x14), ("ESC", 0x1B), ("ENTER", 0x0D), ("BACKSPACE", 0x08),
    # Number row (10)
    ("1", 0x31), ("2", 0x32), ("3", 0x33), ("4", 0x34), ("5", 0x35),
    ("6", 0x36), ("7", 0x37), ("8", 0x38), ("9", 0x39), ("0", 0x30),
    # Remaining alphabet — all 26 letters covered (22)
    ("B", 0x42), ("C", 0x43), ("E", 0x45), ("F", 0x46), ("G", 0x47),
    ("H", 0x48), ("I", 0x49), ("J", 0x4A), ("K", 0x4B), ("L", 0x4C),
    ("M", 0x4D), ("N", 0x4E), ("O", 0x4F), ("P", 0x50), ("Q", 0x51),
    ("R", 0x52), ("T", 0x54), ("U", 0x55), ("V", 0x56), ("X", 0x58),
    ("Y", 0x59), ("Z", 0x5A),
    # Punctuation & US/UK ISO OEM keys (13)
    ("GRAVE", 0xC0), ("OEM_8", 0xDF), ("ISO_BACKSLASH", 0xE2),
    ("MINUS", 0xBD), ("EQUAL", 0xBB),
    ("LBRACKET", 0xDB), ("RBRACKET", 0xDD), ("BACKSLASH", 0xDC),
    ("SEMICOLON", 0xBA), ("APOSTROPHE", 0xDE),
    ("COMMA", 0xBC), ("PERIOD", 0xBE), ("SLASH", 0xBF),
    # Arrows (4)
    ("UP", 0x26), ("DOWN", 0x28), ("LEFT", 0x25), ("RIGHT", 0x27),
    # Function keys — F8/F9/F10 reserved for recorder & kill-switch (9)
    ("F1", 0x70), ("F2", 0x71), ("F3", 0x72), ("F4", 0x73),
    ("F5", 0x74), ("F6", 0x75), ("F7", 0x76), ("F11", 0x7A), ("F12", 0x7B),
)

KEY_NAMES: tuple[str, ...] = tuple(name for name, _ in TRACKED_KEYS)
VK_TO_KEY_IDX: dict[int, int] = {vk: idx for idx, (_, vk) in enumerate(TRACKED_KEYS)}
KEY_NAME_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(KEY_NAMES)}
HOTBAR_VK_TO_SLOT: dict[int, int] = {0x31 + slot: slot for slot in range(9)}

MOUSE_BUTTON_NAMES: tuple[str, ...] = ("LMB", "RMB", "MMB", "X1", "X2")
NUM_KEYS: int = len(TRACKED_KEYS)
NUM_MOUSE_BUTTONS: int = len(MOUSE_BUTTON_NAMES)

VK_F8: int = 0x77   # Hard kill-switch / stop immediately
VK_F9: int = 0x78   # Start / stop long recording session
VK_F10: int = 0x79  # Toggle intentional mistake/recovery clip tag


@dataclass(frozen=True)
class ActionSpec:
    num_keys: int = NUM_KEYS
    num_mouse_buttons: int = NUM_MOUSE_BUTTONS
    num_hotbar_slots: int = 9
    key_names: tuple[str, ...] = KEY_NAMES
    mouse_button_names: tuple[str, ...] = MOUSE_BUTTON_NAMES