"""Unit tests verifying Dual-JPEG auto-indexing across all activity classes and log events."""

import json
from pathlib import Path

import h5py
import numpy as np

from neural_sb.capture.action_space import KEY_NAMES, NUM_KEYS, NUM_MOUSE_BUTTONS
from neural_sb.capture.recorder import VLEN_U8, encode_jpeg_bgr
from neural_sb.data.indexer import build_manifest


def _write_synthetic_dual_jpeg(session_dir: Path) -> None:
    # 100 frames @ 20 FPS = 5s:
    # [0..20) unfocused | [20..40) idle | [40..60) menu_gui | [60..80) boss_combat | [80..100) recovery
    n = 100
    frames_bgr = np.full((n, 144, 256, 3), 25, dtype=np.uint8)
    # Draw magenta boss bar (BGR: B=220, G=20, R=220) + motion in [60..80)
    for t in range(60, 80):
        frames_bgr[t, :, :, :] = (t * 9) % 180
        frames_bgr[t, 6:16, 72:184, 0] = 220
        frames_bgr[t, 6:16, 72:184, 1] = 20
        frames_bgr[t, 6:16, 72:184, 2] = 220

    ts = np.arange(n, dtype=np.float64) / 20.0
    mouse_delta = np.zeros((n, 3), dtype=np.int32)
    mouse_delta[60:80, 0] = 35
    mouse_delta[80:100, 0] = -40

    keys_latched = np.zeros((n, NUM_KEYS), dtype=np.uint8)
    keys_latched[60:100, 0] = 1  # W

    mouse_latched = np.zeros((n, NUM_MOUSE_BUTTONS), dtype=np.uint8)
    mouse_latched[60:80, 0] = 1  # LMB

    hotbar = np.zeros((n,), dtype=np.uint8)
    cursor_vis = np.zeros((n,), dtype=np.uint8)
    cursor_vis[40:60] = 1
    recovery = np.zeros((n,), dtype=np.uint8)
    recovery[80:100] = 1
    focused = np.ones((n,), dtype=np.uint8)
    focused[0:20] = 0

    with h5py.File(session_dir / "seg_0000.h5", "w") as f:
        f.attrs["fps"] = 20
        f.attrs["key_names"] = list(KEY_NAMES)
        ds_jpg = f.create_dataset("frames_fast_jpeg", shape=(n,), dtype=VLEN_U8)
        for i in range(n):
            ds_jpg[i] = encode_jpeg_bgr(frames_bgr[i], quality=80)
        f.create_dataset("timestamps", data=ts)
        f.create_dataset("mouse_delta", data=mouse_delta)
        f.create_dataset("keys_latched", data=keys_latched)
        f.create_dataset("mouse_latched", data=mouse_latched)
        f.create_dataset("hotbar_slot", data=hotbar)
        f.create_dataset("cursor_visible", data=cursor_vis)
        f.create_dataset("recovery_flag", data=recovery)
        f.create_dataset("window_focused", data=focused)

    # Also write an events.jsonl sidecar marking boss_spawn at t=3.0s and boss_slain at t=3.9s
    events = [
        {"session_ts": 3.0, "tags": ["boss_spawn"], "line": "Voidgloom Seraph spawned"},
        {"session_ts": 3.9, "tags": ["boss_slain"], "line": "SLAYER QUEST COMPLETE"},
    ]
    (session_dir / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")


def test_auto_indexer_dual_jpeg_and_logs(tmp_path: Path) -> None:
    session_dir = tmp_path / "data" / "raw" / "session_test"
    session_dir.mkdir(parents=True)
    _write_synthetic_dual_jpeg(session_dir)

    manifest_path = tmp_path / "data" / "index" / "manifest.json"
    manifest = build_manifest(tmp_path / "data" / "raw", manifest_path, repo_root=tmp_path)

    labels = [c["label"] for c in manifest["clips"]]
    assert labels == ["unfocused", "idle", "menu_gui", "boss_combat", "recovery"]
    assert manifest["clips"][0]["voidgloom_score"] == 0.0
    assert manifest["clips"][2]["menu_score"] >= 0.50
    assert manifest["clips"][3]["voidgloom_score"] >= 0.90
    assert manifest["clips"][3]["log_boss_active"] is True
    assert manifest["clips"][4]["voidgloom_score"] >= 0.90