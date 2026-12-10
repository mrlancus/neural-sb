# neural-sb

Modular, game-native hierarchical reinforcement learning (HRL) agent for Hypixel Skyblock-style gameplay mechanics. All data collection, training, and evaluation are conducted strictly on a local single-player Minecraft world or private local server.

## Architecture Roadmap
1. **Phase 1 — Data Pipeline:** 20 FPS synchronized downscaled RGB capture + raw mouse deltas (`dx`, `dy`) + keyboard/hotbar states streamed to local NVMe.
2. **Phase 2 — Behavioral Cloning (BC):** Vision encoder + temporal sequence policy (GRU/Transformer) trained on overlapping clips, paired with a live inference runner and hard `F8` kill-switch.
3. **Phase 3 — Local RL Fine-Tuning:** PPO / World Model fine-tuning inside an accelerated local Paper/Spigot arena clone (starting with Specialist #1: Voidgloom Seraph).
4. **Phase 4 — Hierarchical Manager:** High-level Manager policy coordinating multiple specialist policies with smooth action handoffs.

## Target Local Hardware
- **CPU:** AMD Ryzen 7 9800X3D
- **GPU:** AMD Radeon RX 9070 XT (16GB VRAM, RDNA 4 / `gfx1201`, ROCm on Windows)
- **RAM:** 32GB DDR5

## Quickstart
1. Create a Python 3.12 virtual environment (`.venv`) and install ROCm PyTorch for `gfx1201`.
2. Install base dependencies: `pip install -r requirements.txt`
3. Verify GPU detection and `bf16` throughput: `python scripts/check_gpu.py`