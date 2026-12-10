"""Passive Minecraft latest.log tailer for timestamped session event sidecars."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path

EVENT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("slayer_start", re.compile(r"SLAYER QUEST STARTED|Nice! Slay", re.IGNORECASE)),
    ("boss_spawn", re.compile(r"Voidgloom|BOSS SPAWNED|SLAYER BOSS", re.IGNORECASE)),
    ("boss_slain", re.compile(r"SLAYER QUEST COMPLETE|BOSS SLAIN", re.IGNORECASE)),
    ("player_death", re.compile(r"You died|SLAYER QUEST FAILED", re.IGNORECASE)),
)


def resolve_log_path(configured: str) -> Path | None:
    if not configured:
        return None
    if configured.lower() == "auto":
        appdata = os.environ.get("APPDATA", "")
        if not appdata:
            return None
        candidate = Path(appdata) / ".minecraft" / "logs" / "latest.log"
        return candidate if candidate.exists() else None
    path = Path(configured).expanduser()
    return path if path.exists() else None


class MinecraftLogTailer:
    """Tails Minecraft latest.log in the background and writes timestamped JSONL events."""

    def __init__(self, log_path: Path, out_jsonl: Path, session_t0: float) -> None:
        self.log_path = log_path
        self.out_jsonl = out_jsonl
        self.session_t0 = session_t0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.events_captured = 0

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="MCLogTailer", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def _loop(self) -> None:
        try:
            with (
                self.log_path.open("r", encoding="utf-8", errors="ignore") as src,
                self.out_jsonl.open("a", encoding="utf-8") as dst,
            ):
                src.seek(0, os.SEEK_END)
                while not self._stop.is_set():
                    line = src.readline()
                    if not line:
                        time.sleep(0.1)
                        continue
                    clean = line.strip()
                    if not clean:
                        continue
                    tags = [name for name, pat in EVENT_PATTERNS if pat.search(clean)]
                    dst.write(json.dumps({
                        "session_ts": round(time.perf_counter() - self.session_t0, 3),
                        "tags": tags,
                        "line": clean,
                    }) + "\n")
                    dst.flush()
                    self.events_captured += 1
        except Exception:
            pass