"""Verify AMD ROCm (gfx1201) PyTorch setup, bf16 throughput, and Conv+GRU autograd."""

from __future__ import annotations

import os
import platform
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

# Load optional local .env BEFORE importing torch so HIP_VISIBLE_DEVICES takes effect.
REPO_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(REPO_ROOT / ".env", override=False)

import torch
import torch.nn as nn


def bench_gemm(
    device: torch.device,
    dtype: torch.dtype,
    size: int = 4096,
    warmup: int = 10,
    iters: int = 50,
) -> float:
    """Measure square matrix multiply throughput in TFLOPS."""
    a = torch.randn((size, size), device=device, dtype=dtype)
    b = torch.randn((size, size), device=device, dtype=dtype)

    for _ in range(warmup):
        _ = a @ b
    torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = a @ b
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    flops = 2.0 * (size**3) * iters
    return (flops / elapsed) / 1e12


def specialist_smoke_test(device: torch.device) -> float:
    """Run a tiny Conv2D + GRU forward/backward pass in bf16 (Specialist prototype)."""
    batch_size, seq_len, channels, height, width = 4, 16, 3, 128, 128

    encoder = nn.Sequential(
        nn.Conv2d(channels, 32, kernel_size=5, stride=2, padding=2),
        nn.SiLU(),
        nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
        nn.SiLU(),
        nn.AdaptiveAvgPool2d((4, 4)),
        nn.Flatten(),
        nn.Linear(64 * 4 * 4, 128),
    ).to(device=device, dtype=torch.bfloat16)

    gru = nn.GRU(input_size=128, hidden_size=128, num_layers=2, batch_first=True).to(
        device=device, dtype=torch.bfloat16
    )
    head = nn.Linear(128, 10).to(device=device, dtype=torch.bfloat16)

    frames = torch.randn(
        (batch_size * seq_len, channels, height, width),
        device=device,
        dtype=torch.bfloat16,
    )
    targets = torch.randn((batch_size, seq_len, 10), device=device, dtype=torch.bfloat16)

    feats = encoder(frames).view(batch_size, seq_len, 128)
    seq_out, _ = gru(feats)
    preds = head(seq_out)
    loss = nn.functional.mse_loss(preds, targets)
    loss.backward()
    torch.cuda.synchronize(device)

    if not torch.isfinite(loss):
        raise RuntimeError(f"Non-finite loss detected in bf16 smoke test: {loss.item()}")
    return float(loss.item())


def main() -> int:
    print("=== neural-sb GPU Environment Check ===")
    print(f"OS           : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python       : {sys.version.split()[0]}")
    print(f"PyTorch      : {torch.__version__}")
    print(f"ROCm / HIP   : {torch.version.hip or 'None (NOT a ROCm build!)'}")

    override = os.environ.get("HSA_OVERRIDE_GFX_VERSION")
    if override:
        print(
            f"[WARN] HSA_OVERRIDE_GFX_VERSION={override} is set. "
            "Remove this for RX 9070 XT (gfx1201 is natively supported)."
        )

    if not torch.cuda.is_available():
        print("[FAIL] torch.cuda.is_available() returned False.")
        print("Check AMD driver installation and confirm ROCm PyTorch wheels are installed.")
        return 1

    count = torch.cuda.device_count()
    print(f"GPU Count    : {count}")

    target_idx = 0
    found_9070 = False
    for idx in range(count):
        props = torch.cuda.get_device_properties(idx)
        arch = getattr(props, "gcnArchName", "unknown")
        vram_gb = props.total_memory / (1024**3)
        print(f"  [Device {idx}] {props.name} | Arch: {arch} | VRAM: {vram_gb:.2f} GB")
        if "9070" in props.name or "gfx1201" in arch:
            target_idx = idx
            found_9070 = True

    if count > 1:
        print(
            f"\n[NOTE] Multiple GPUs detected (likely your Ryzen 7 9800X3D iGPU). "
            f"Create a local `.env` in neural-sb/ with:\n"
            f"       HIP_VISIBLE_DEVICES={target_idx}"
        )

    if not found_9070:
        print("[WARN] Did not explicitly match RX 9070 XT / gfx1201; benchmarking Device 0.")

    device = torch.device(f"cuda:{target_idx}")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)

    print(f"\nRunning benchmarks on Device {target_idx} ({torch.cuda.get_device_name(target_idx)})...")
    bf16_tflops = bench_gemm(device, torch.bfloat16)
    fp32_tflops = bench_gemm(device, torch.float32)
    smoke_loss = specialist_smoke_test(device)
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024**2)

    print(f"  GEMM 4096x4096 (bf16) : {bf16_tflops:.2f} TFLOPS")
    print(f"  GEMM 4096x4096 (fp32) : {fp32_tflops:.2f} TFLOPS")
    print(f"  Conv2D+GRU bf16 test  : PASS (loss={smoke_loss:.4f})")
    print(f"  Peak VRAM allocated   : {peak_vram_mb:.1f} MB")
    print("\n[OK] RX 9070 XT ROCm stack is ready for neural-sb.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())