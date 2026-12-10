"""Sanity tests for the 74-key + 5-mouse-button canonical action space."""

from neural_sb.capture.action_space import (
    HOTBAR_VK_TO_SLOT,
    KEY_NAMES,
    MOUSE_BUTTON_NAMES,
    NUM_KEYS,
    NUM_MOUSE_BUTTONS,
    VK_TO_KEY_IDX,
)


def test_action_space_integrity() -> None:
    assert NUM_KEYS == 74
    assert NUM_MOUSE_BUTTONS == 5
    assert MOUSE_BUTTON_NAMES == ("LMB", "RMB", "MMB", "X1", "X2")
    assert len(set(KEY_NAMES)) == NUM_KEYS
    assert len(VK_TO_KEY_IDX) == NUM_KEYS
    assert len(HOTBAR_VK_TO_SLOT) == 9
    assert sorted(HOTBAR_VK_TO_SLOT.values()) == list(range(9))