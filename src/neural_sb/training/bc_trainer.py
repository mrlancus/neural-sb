"""Behavioral Cloning trainer with bf16 mixed precision, positive-key weighting, and recovery boost."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from neural_sb.capture.action_space import KEY_NAMES, MOUSE_BUTTON_NAMES
from neural_sb.data.dataset import ManifestSequenceDataset, build_windows_from_manifest
from neural_sb.data.encoding import MouseBinSpec
from neural_sb.models.specialist import SpecialistConfig, SpecialistPolicy


@dataclass
class BCTrainConfig:
    manifest_path: str = "data/index/manifest.json"
    checkpoint_dir: str = "checkpoints/voidgloom_bc"
    score_field: str = "voidgloom_score"
    min_score: float = 0.50
    fast_width: int = 256
    fast_height: int = 144
    seq_len: int = 32
    stride: int = 16
    val_fraction: float = 0.15
    mouse_num_bins: int = 21
    mouse_max_delta: float = 250.0
    mouse_mu: float = 20.0
    embed_dim: int = 512
    hud_embed_dim: int = 128
    gru_hidden_dim: int = 512
    gru_layers: int = 2
    dropout: float = 0.1
    epochs: int = 20
    batch_size: int = 8
    num_workers: int = 0
    lr: float = 3.0e-4
    weight_decay: float = 1.0e-2
    grad_clip: float = 1.0
    use_bf16: bool = True
    mouse_loss_weight: float = 1.0
    mouse_label_smoothing: float = 0.05
    keys_loss_weight: float = 3.0
    keys_pos_weight: float = 3.0
    mouse_btn_loss_weight: float = 2.0
    mouse_btn_pos_weight: float = 2.0
    recovery_frame_weight: float = 2.5


class BCTrainer:
    """Trains SpecialistPolicy via supervised Behavioral Cloning on manifest-filtered clips."""

    def __init__(self, cfg: BCTrainConfig, device: torch.device, repo_root: Path | None = None) -> None:
        self.cfg = cfg
        self.device = device
        self.repo_root = repo_root or Path.cwd()
        self.mouse_spec = MouseBinSpec(cfg.mouse_num_bins, cfg.mouse_max_delta, cfg.mouse_mu)
        self.model_cfg = SpecialistConfig(
            mouse_num_bins=cfg.mouse_num_bins,
            embed_dim=cfg.embed_dim,
            hud_embed_dim=cfg.hud_embed_dim,
            gru_hidden_dim=cfg.gru_hidden_dim,
            gru_layers=cfg.gru_layers,
            dropout=cfg.dropout,
        )
        self.model = SpecialistPolicy(self.model_cfg).to(device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        self._keys_pos_w = torch.tensor(cfg.keys_pos_weight, device=device)
        self._mbtn_pos_w = torch.tensor(cfg.mouse_btn_pos_weight, device=device)

    def _compute_loss(
        self, out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        bsz, seq_len = batch["target_dx"].shape
        weights = 1.0 + (self.cfg.recovery_frame_weight - 1.0) * batch["recovery"]
        w_sum = weights.sum().clamp_min(1.0)

        dx_loss_t = F.cross_entropy(
            out["mouse_dx"].reshape(bsz * seq_len, -1),
            batch["target_dx"].reshape(-1),
            reduction="none",
            label_smoothing=self.cfg.mouse_label_smoothing,
        ).reshape(bsz, seq_len)
        dy_loss_t = F.cross_entropy(
            out["mouse_dy"].reshape(bsz * seq_len, -1),
            batch["target_dy"].reshape(-1),
            reduction="none",
            label_smoothing=self.cfg.mouse_label_smoothing,
        ).reshape(bsz, seq_len)
        mouse_loss = ((dx_loss_t + dy_loss_t) * 0.5 * weights).sum() / w_sum

        keys_loss_t = F.binary_cross_entropy_with_logits(
            out["keys"], batch["target_keys"], pos_weight=self._keys_pos_w, reduction="none"
        ).mean(dim=-1)
        keys_loss = (keys_loss_t * weights).sum() / w_sum

        mbtn_loss_t = F.binary_cross_entropy_with_logits(
            out["mouse_btn"], batch["target_mbtn"], pos_weight=self._mbtn_pos_w, reduction="none"
        ).mean(dim=-1)
        mbtn_loss = (mbtn_loss_t * weights).sum() / w_sum

        total = (
            self.cfg.mouse_loss_weight * mouse_loss
            + self.cfg.keys_loss_weight * keys_loss
            + self.cfg.mouse_btn_loss_weight * mbtn_loss
        )

        with torch.no_grad():
            dx_acc = (out["mouse_dx"].argmax(dim=-1) == batch["target_dx"]).float().mean().item()
            dy_acc = (out["mouse_dy"].argmax(dim=-1) == batch["target_dy"]).float().mean().item()

        metrics = {
            "loss": float(total.item()),
            "mouse": float(mouse_loss.item()),
            "keys": float(keys_loss.item()),
            "mbtn": float(mbtn_loss.item()),
            "mouse_acc": 0.5 * (dx_acc + dy_acc),
        }
        return total, metrics

    def _run_epoch(self, loader: DataLoader, train: bool) -> dict[str, float]:
        self.model.train(train)
        use_amp = self.cfg.use_bf16 and self.device.type == "cuda"
        totals = {"loss": 0.0, "mouse": 0.0, "keys": 0.0, "mbtn": 0.0, "mouse_acc": 0.0}
        steps = 0

        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for batch in loader:
                batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
                if train:
                    self.optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                    out, _ = self.model(
                        frames=batch["frames"],
                        hud_frames=batch["hud_frames"],
                        hq_age=batch["hq_age"],
                        prev_dx=batch["prev_dx"],
                        prev_dy=batch["prev_dy"],
                        prev_hotbar=batch["prev_hotbar"],
                        prev_buttons=batch["prev_buttons"],
                    )
                    loss, m = self._compute_loss(out, batch)
                if train:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                    self.optimizer.step()
                for k, v in m.items():
                    totals[k] += v
                steps += 1

        return {k: v / max(steps, 1) for k, v in totals.items()}

    def save_checkpoint(self, path: Path, epoch: int, val_loss: float) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "epoch": epoch,
                "val_loss": val_loss,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "model_config": asdict(self.model_cfg),
                "mouse_spec": asdict(self.mouse_spec),
                "train_config": asdict(self.cfg),
                "key_names": list(KEY_NAMES),
                "mouse_button_names": list(MOUSE_BUTTON_NAMES),
            },
            path,
        )

    def fit(self) -> Path:
        manifest_path = Path(self.cfg.manifest_path)
        if not manifest_path.is_absolute():
            manifest_path = self.repo_root / manifest_path

        train_w, val_w, stats = build_windows_from_manifest(
            manifest_path=manifest_path,
            repo_root=self.repo_root,
            seq_len=self.cfg.seq_len,
            stride=self.cfg.stride,
            score_field=self.cfg.score_field,
            min_score=self.cfg.min_score,
            val_fraction=self.cfg.val_fraction,
        )

        fast_size = (self.cfg.fast_width, self.cfg.fast_height)
        train_ds = ManifestSequenceDataset(train_w, self.cfg.seq_len, fast_size, self.mouse_spec, augment=True)
        val_ds = ManifestSequenceDataset(val_w, self.cfg.seq_len, fast_size, self.mouse_spec, augment=False)

        train_loader = DataLoader(
            train_ds,
            batch_size=min(self.cfg.batch_size, len(train_ds)),
            shuffle=True,
            num_workers=self.cfg.num_workers,
            pin_memory=(self.device.type == "cuda"),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=min(self.cfg.batch_size, len(val_ds)),
            shuffle=False,
            num_workers=self.cfg.num_workers,
            pin_memory=(self.device.type == "cuda"),
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(self.cfg.epochs, 1), eta_min=self.cfg.lr * 0.05
        )
        ckpt_dir = Path(self.cfg.checkpoint_dir)
        if not ckpt_dir.is_absolute():
            ckpt_dir = self.repo_root / ckpt_dir
        best_path = ckpt_dir / "best.pt"
        last_path = ckpt_dir / "last.pt"

        params_m = self.model.count_parameters() / 1e6
        print("=== neural-sb Phase 2 BC Training ===")
        print(f"Device        : {self.device} | bf16={self.cfg.use_bf16 and self.device.type == 'cuda'}")
        print(f"Model params  : {params_m:.2f}M (Spatial CNN + 720p HUD + 2xGRU)")
        print(
            f"Manifest data : {stats['matched_clips']} clip(s), {stats['matched_frames']} frames | "
            f"train_win={stats['train_windows']}, val_win={stats['val_windows']}"
        )

        best_val = float("inf")
        try:
            for epoch in range(1, self.cfg.epochs + 1):
                t0 = time.perf_counter()
                tr = self._run_epoch(train_loader, train=True)
                va = self._run_epoch(val_loader, train=False)
                scheduler.step()
                dt = time.perf_counter() - t0
                lr_now = self.optimizer.param_groups[0]["lr"]

                marker = ""
                if va["loss"] < best_val:
                    best_val = va["loss"]
                    self.save_checkpoint(best_path, epoch, best_val)
                    marker = " *best*"
                self.save_checkpoint(last_path, epoch, va["loss"])

                print(
                    f"Epoch {epoch:02d}/{self.cfg.epochs:02d} ({dt:4.1f}s, lr={lr_now:.1e}) | "
                    f"train={tr['loss']:.4f} (m={tr['mouse']:.3f} k={tr['keys']:.3f} acc={tr['mouse_acc']*100:4.1f}%) | "
                    f"val={va['loss']:.4f} (acc={va['mouse_acc']*100:4.1f}%){marker}"
                )
        finally:
            train_ds.close()
            val_ds.close()

        print(f"Saved best checkpoint -> {best_path} (val_loss={best_val:.4f})")
        return best_path