"""CLI entry point for Phase 1 Dual-JPEG long-session 20 FPS capture."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from neural_sb.capture.recorder import CaptureConfig, SessionRecorder


def load_config(path: Path) -> CaptureConfig:
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return CaptureConfig(**raw)


def main() -> int:
    parser = argparse.ArgumentParser(description="Record Dual-JPEG synchronized 20 FPS gameplay.")
    parser.add_argument("--config", type=Path, default=Path("configs/capture.yaml"))
    parser.add_argument("--tag", type=str, default="voidgloom")
    parser.add_argument("--duration", type=float, default=None, help="Record N seconds and exit.")
    parser.add_argument("--segment-seconds", type=int, default=None)
    parser.add_argument("--record-unfocused", action="store_true")
    parser.add_argument("--log-path", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.segment_seconds is not None:
        cfg.segment_seconds = args.segment_seconds
    if args.record_unfocused:
        cfg.pause_when_unfocused = False
    if args.log_path is not None:
        cfg.minecraft_log_path = args.log_path

    recorder = SessionRecorder(cfg, tag=args.tag)
    if args.duration is not None:
        recorder.record_fixed_duration(args.duration)
    else:
        recorder.run_interactive()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())