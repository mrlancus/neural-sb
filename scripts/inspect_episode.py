"""Inspect a Dual-JPEG (or legacy raw) HDF5 segment, timing, inputs, and projected GB/hr."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import h5py
import numpy as np


def resolve_episode_path(path_arg: Path | None, data_dir: Path) -> Path:
    if path_arg is not None:
        return path_arg
    files = sorted(data_dir.rglob("*.h5"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"No .h5 episodes found under {data_dir}")
    return files[-1]


def decode_jpeg(raw_bytes: np.ndarray) -> np.ndarray:
    img = cv2.imdecode(np.asarray(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("Failed to decode JPEG frame from HDF5.")
    return img


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect a neural-sb HDF5 segment.")
    parser.add_argument("episode", nargs="?", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--preview", action="store_true", help="Save fast strip + 720p HQ sample PNGs.")
    args = parser.parse_args()

    ep_path = resolve_episode_path(args.episode, args.data_dir)
    size_mb = ep_path.stat().st_size / (1024**2)

    with h5py.File(ep_path, "r") as f:
        is_dual = "frames_fast_jpeg" in f
        ts = f["timestamps"][:]
        mouse = f["mouse_delta"][:]
        keys_latched = f["keys_latched"][:]
        mouse_latched = f["mouse_latched"][:]
        hotbar = f["hotbar_slot"][:]
        recovery = f["recovery_flag"][:]
        cursor_vis = f["cursor_visible"][:] if "cursor_visible" in f else None
        focused = f["window_focused"][:] if "window_focused" in f else None

        key_names = [k.decode() if isinstance(k, bytes) else str(k) for k in f.attrs["key_names"]]
        btn_names = [b.decode() if isinstance(b, bytes) else str(b) for b in f.attrs["mouse_button_names"]]

        n_frames = len(ts)
        duration = float(ts[-1] - ts[0]) if n_frames > 1 else 0.0
        dt_ms = np.diff(ts) * 1000.0 if n_frames > 1 else np.array([0.0])
        actual_fps = (n_frames - 1) / duration if duration > 0 else 0.0
        gb_per_hr = (size_mb / max(duration, 1e-3)) * 3600.0 / 1024.0 if duration > 0 else 0.0

        print("=== neural-sb Episode Inspection ===")
        print(f"File          : {ep_path} ({size_mb:.2f} MB | est. {gb_per_hr:.2f} GB/hr)")
        print(f"Source        : {f.attrs.get('source', 'unknown')}")
        if is_dual:
            n_hq = len(f["frames_hq_jpeg"])
            fw, fh = int(f.attrs["fast_width"]), int(f.attrs["fast_height"])
            hw, hh = int(f.attrs["hq_width"]), int(f.attrs["hq_height"])
            fast_kb = np.mean([len(f["frames_fast_jpeg"][i]) for i in range(n_frames)]) / 1024.0 if n_frames else 0.0
            hq_kb = np.mean([len(f["frames_hq_jpeg"][i]) for i in range(n_hq)]) / 1024.0 if n_hq else 0.0
            print(f"Fast stream   : {n_frames} frames @ {fw}x{fh} JPEG (avg {fast_kb:.1f} KB/frame)")
            print(f"HQ keyframes  : {n_hq} frames @ {hw}x{hh} JPEG (avg {hq_kb:.1f} KB/frame)")
        else:
            print(f"Frames shape  : {f['frames'].shape} ({f['frames'].dtype})")

        print(f"Duration      : {duration:.2f}s | Achieved FPS: {actual_fps:.2f} (target {f.attrs['fps']})")
        print(f"Frame dt (ms) : mean={dt_ms.mean():.2f} | p95={np.percentile(dt_ms, 95):.2f} | max={dt_ms.max():.2f}")

        nonzero_mouse = int(np.count_nonzero((mouse[:, 0] != 0) | (mouse[:, 1] != 0)))
        print(
            f"Mouse deltas  : {nonzero_mouse}/{n_frames} active | "
            f"dx=[{mouse[:, 0].min()}, {mouse[:, 0].max()}] | dy=[{mouse[:, 1].min()}, {mouse[:, 1].max()}]"
        )
        active_keys = {key_names[i]: int(keys_latched[:, i].sum()) for i in range(len(key_names)) if keys_latched[:, i].sum() > 0}
        active_btns = {btn_names[i]: int(mouse_latched[:, i].sum()) for i in range(len(btn_names)) if mouse_latched[:, i].sum() > 0}
        print(f"Keys latched  : {active_keys or 'None'}")
        print(f"Mouse buttons : {active_btns or 'None'}")
        print(f"Hotbar slots  : {sorted(set(int(x) + 1 for x in hotbar))}")
        print(f"Recovery tags : {int(recovery.sum())}/{n_frames} frames")
        if cursor_vis is not None:
            print(f"Cursor/GUI    : {int(cursor_vis.sum())}/{n_frames} frames ({cursor_vis.mean()*100:.1f}%)")
        if focused is not None:
            print(f"MC focused    : {int(focused.sum())}/{n_frames} frames ({focused.mean()*100:.1f}%)")

        if args.preview and n_frames > 0:
            idxs = np.linspace(0, n_frames - 1, num=min(4, n_frames), dtype=int)
            if is_dual:
                tiles = [decode_jpeg(f["frames_fast_jpeg"][int(i)]) for i in idxs]
                fast_png = ep_path.with_suffix(".fast_preview.png")
                cv2.imwrite(str(fast_png), np.hstack(tiles))
                print(f"Fast preview  : {fast_png}")
                if len(f["frames_hq_jpeg"]) > 0:
                    hq_img = decode_jpeg(f["frames_hq_jpeg"][0])
                    hq_png = ep_path.with_suffix(".hq720_preview.png")
                    cv2.imwrite(str(hq_png), hq_img)
                    print(f"HQ 720p sample: {hq_png}")
            else:
                tiles = [cv2.cvtColor(f["frames"][int(i)], cv2.COLOR_RGB2BGR) for i in idxs]
                out_png = ep_path.with_suffix(".preview.png")
                cv2.imwrite(str(out_png), np.hstack(tiles))
                print(f"Preview saved : {out_png}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())