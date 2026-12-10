"""Scan all Dual-JPEG HDF5 sessions on NVMe and build data/index/manifest.json."""

from __future__ import annotations

import argparse
from pathlib import Path

from neural_sb.data.indexer import build_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Auto-index raw gameplay sessions by relevance.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--manifest", type=Path, default=Path("data/index/manifest.json"))
    parser.add_argument("--window-seconds", type=float, default=1.0)
    args = parser.parse_args()

    manifest = build_manifest(
        data_dir=args.data_dir,
        manifest_path=args.manifest,
        repo_root=Path.cwd(),
        window_seconds=args.window_seconds,
    )

    clips = manifest["clips"]
    total_sec = sum(manifest["label_seconds"].values())
    vg_sec = sum((c["end_frame"] - c["start_frame"]) / max(c["fps"], 1) for c in clips if c["voidgloom_score"] >= 0.50)
    mv_sec = sum((c["end_frame"] - c["start_frame"]) / max(c["fps"], 1) for c in clips if c["movement_score"] >= 0.45)
    mn_sec = sum((c["end_frame"] - c["start_frame"]) / max(c["fps"], 1) for c in clips if c["menu_score"] >= 0.50)

    print("=== neural-sb Auto-Relevance Index ===")
    print(f"Files scanned : {manifest['total_files']} (skipped: {len(manifest['skipped_files'])})")
    if manifest["skipped_files"]:
        print(f"Skipped info  : {manifest['skipped_files']}")
    print(f"Total indexed : {manifest['total_frames']} frames ({total_sec:.1f}s) across {len(clips)} clip(s)")
    print(f"Manifest path : {args.manifest}")

    print("\nActivity Breakdown:")
    for label, sec in sorted(manifest["label_seconds"].items(), key=lambda kv: -kv[1]):
        pct = (sec / total_sec * 100.0) if total_sec > 0 else 0.0
        print(f"  {label:<16} : {sec:7.1f}s ({pct:5.1f}%)")

    print("\nUsable Specialist Clips (auto-filtered):")
    print(f"  Voidgloom (>=0.50) : {vg_sec:7.1f}s")
    print(f"  Movement  (>=0.45) : {mv_sec:7.1f}s")
    print(f"  Menu/GUI  (>=0.50) : {mn_sec:7.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())