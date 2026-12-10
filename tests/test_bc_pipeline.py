"""End-to-end tests for MouseBinSpec, SpecialistPolicy (~15.5M), and Dual-JPEG BCTrainer."""

from pathlib import Path

import h5py
import numpy as np
import torch

from neural_sb.capture.action_space import KEY_NAMES, MOUSE_BUTTON_NAMES, NUM_KEYS, NUM_MOUSE_BUTTONS
from neural_sb.capture.recorder import VLEN_U8, encode_jpeg_bgr
from neural_sb.data.encoding import MouseBinSpec
from neural_sb.data.indexer import build_manifest
from neural_sb.models.specialist import SpecialistConfig, SpecialistPolicy
from neural_sb.training.bc_trainer import BCTrainConfig, BCTrainer


def test_mouse_bin_symmetry_and_zero() -> None:
    spec = MouseBinSpec(num_bins=21, max_delta=250.0, mu=20.0)
    assert int(spec.encode(0.0)) == spec.zero_bin
    assert float(spec.decode(spec.zero_bin)) == 0.0
    pos = int(spec.encode(40.0))
    neg = int(spec.encode(-40.0))
    assert pos + neg == spec.num_bins - 1
    assert np.isclose(float(spec.decode(pos)), -float(spec.decode(neg)))


def test_specialist_policy_shapes_and_stateful_step() -> None:
    model = SpecialistPolicy(SpecialistConfig())
    params_m = model.count_parameters() / 1e6
    assert 10.0 <= params_m <= 25.0

    b, t = 2, 4
    frames = torch.rand(b, t, 3, 144, 256)
    hud = torch.rand(b, t, 3, 96, 128)
    age = torch.zeros(b, t)
    dx = torch.full((b, t), 10, dtype=torch.long)
    dy = torch.full((b, t), 10, dtype=torch.long)
    hotbar = torch.zeros((b, t), dtype=torch.long)
    btns = torch.zeros((b, t, NUM_KEYS + NUM_MOUSE_BUTTONS))

    out, hidden = model(frames, hud, age, dx, dy, hotbar, btns)
    assert out["mouse_dx"].shape == (b, t, 21)
    assert out["keys"].shape == (b, t, NUM_KEYS)
    assert out["mouse_btn"].shape == (b, t, NUM_MOUSE_BUTTONS)
    assert out["value"].shape == (b, t)
    assert hidden.shape == (2, b, 512)

    out1, hidden1 = model(
        frames[:, :1], hud[:, :1], age[:, :1], dx[:, :1], dy[:, :1], hotbar[:, :1], btns[:, :1], hidden
    )
    assert out1["mouse_dx"].shape == (b, 1, 21)
    assert hidden1.shape == hidden.shape


def test_end_to_end_dual_jpeg_bc_training_smoke(tmp_path: Path) -> None:
    session_dir = tmp_path / "data" / "raw" / "session_smoke"
    session_dir.mkdir(parents=True)
    n = 64

    fast_bgr = np.random.randint(0, 255, size=(n, 144, 256, 3), dtype=np.uint8)
    hq_bgr = np.random.randint(0, 255, size=(8, 720, 1280, 3), dtype=np.uint8)
    hq_indices = np.arange(0, n, 8, dtype=np.int32)

    mouse_delta = np.zeros((n, 3), dtype=np.int32)
    mouse_delta[:, 0] = 30
    keys = np.zeros((n, NUM_KEYS), dtype=np.uint8)
    keys[:, 0] = 1
    mbtn = np.zeros((n, NUM_MOUSE_BUTTONS), dtype=np.uint8)
    mbtn[:, 0] = 1

    with h5py.File(session_dir / "seg_0000.h5", "w") as f:
        f.attrs["fps"] = 20
        f.attrs["key_names"] = list(KEY_NAMES)
        f.attrs["mouse_button_names"] = list(MOUSE_BUTTON_NAMES)
        ds_f = f.create_dataset("frames_fast_jpeg", shape=(n,), dtype=VLEN_U8)
        for i in range(n):
            ds_f[i] = encode_jpeg_bgr(fast_bgr[i], 75)
        ds_h = f.create_dataset("frames_hq_jpeg", shape=(len(hq_indices),), dtype=VLEN_U8)
        for i in range(len(hq_indices)):
            ds_h[i] = encode_jpeg_bgr(hq_bgr[i], 85)
        f.create_dataset("hq_frame_indices", data=hq_indices)
        f.create_dataset("timestamps", data=np.arange(n, dtype=np.float64) / 20.0)
        f.create_dataset("mouse_delta", data=mouse_delta)
        f.create_dataset("keys_latched", data=keys)
        f.create_dataset("mouse_latched", data=mbtn)
        f.create_dataset("hotbar_slot", data=np.zeros((n,), dtype=np.uint8))
        f.create_dataset("cursor_visible", data=np.zeros((n,), dtype=np.uint8))
        f.create_dataset("recovery_flag", data=np.zeros((n,), dtype=np.uint8))
        f.create_dataset("window_focused", data=np.ones((n,), dtype=np.uint8))

    manifest_path = tmp_path / "data" / "index" / "manifest.json"
    build_manifest(tmp_path / "data" / "raw", manifest_path, repo_root=tmp_path)

    cfg = BCTrainConfig(
        manifest_path=str(manifest_path),
        checkpoint_dir=str(tmp_path / "checkpoints" / "test_bc"),
        min_score=0.40,
        seq_len=16,
        stride=16,
        epochs=1,
        batch_size=2,
        embed_dim=64,
        hud_embed_dim=32,
        gru_hidden_dim=64,
        gru_layers=1,
        use_bf16=False,
    )
    trainer = BCTrainer(cfg, device=torch.device("cpu"), repo_root=tmp_path)
    best_ckpt = trainer.fit()
    assert best_ckpt.exists()