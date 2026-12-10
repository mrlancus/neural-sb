"""CLI entry point for Phase 2 Behavioral Cloning on RX 9070 XT (ROCm bf16)."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from dotenv import load_dotenv

# Load .env BEFORE importing torch so HIP_VISIBLE_DEVICES=0 takes effect.
REPO_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(REPO_ROOT / ".env", override=False)

import torch

from neural_sb.training.bc_trainer import BCTrainConfig, BCTrainer


def load_config(path: Path) -> BCTrainConfig:
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return BCTrainConfig(**raw)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a Phase 2 BC Specialist from manifest.json.")
    parser.add_argument("--config", type=Path, default=Path("configs/bc_specialist.yaml"))
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--score-field", type=str, default=None)
    parser.add_argument("--min-score", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.manifest is not None:
        cfg.manifest_path = str(args.manifest)
    if args.score_field is not None:
        cfg.score_field = args.score_field
    if args.min_score is not None:
        cfg.min_score = args.min_score
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size

    device = torch.device("cpu" if (args.cpu or not torch.cuda.is_available()) else "cuda:0")
    trainer = BCTrainer(cfg, device=device, repo_root=REPO_ROOT)
    trainer.fit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())