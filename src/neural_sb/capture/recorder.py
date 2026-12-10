"""Async Dual-JPEG-in-HDF5 rolling recorder (256x144 @ 20 FPS + 1280x720 @ 2 FPS/events)."""

from __future__ import annotations

import queue
import shutil
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import h5py
import numpy as np

from neural_sb.capture.action_space import (
    KEY_NAMES,
    MOUSE_BUTTON_NAMES,
    NUM_KEYS,
    NUM_MOUSE_BUTTONS,
)
from neural_sb.capture.log_tailer import MinecraftLogTailer, resolve_log_path
from neural_sb.capture.raw_input import InputSnapshot, RawInputListener
from neural_sb.capture.screen import ScreenCapturer

VLEN_U8 = h5py.vlen_dtype(np.dtype("uint8"))

# HQ keyframe trigger bitmask
HQ_TRIG_HEARTBEAT = 1
HQ_TRIG_HOTBAR = 2
HQ_TRIG_GUI_CLICK = 4
HQ_TRIG_RECOVERY = 8


@dataclass
class CaptureConfig:
    fps: int = 20
    fast_width: int = 256
    fast_height: int = 144
    fast_jpeg_quality: int = 80
    hq_width: int = 1280
    hq_height: int = 720
    hq_jpeg_quality: int = 90
    hq_fps: float = 2.0
    hq_max_fps: float = 5.0
    window_title: str = "Minecraft"
    monitor_index: int = 1
    output_dir: str = "data/raw"
    segment_seconds: int = 300
    pause_when_unfocused: bool = True
    min_free_gb: float = 20.0
    minecraft_log_path: str = "auto"
    chunk_frames: int = 32


def check_free_space_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / (1024**3)


def encode_jpeg_bgr(bgr: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("cv2.imencode('.jpg') failed.")
    return buf.reshape(-1)


class AsyncEpisodeWriter:
    """Background worker encoding Dual-JPEG frames and flushing chunked HDF5 segments."""

    def __init__(
        self,
        path: Path,
        cfg: CaptureConfig,
        source_label: str,
        tag: str,
        segment_index: int = 0,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.cfg = cfg
        self.total_frames = 0
        self.total_hq_frames = 0
        self.enqueued_frames = 0
        self._buf_idx = 0
        c = cfg.chunk_frames

        self._h5 = h5py.File(path, "w")
        self._h5.attrs["schema_version"] = 4
        self._h5.attrs["encoding"] = "dual_jpeg"
        self._h5.attrs["fps"] = cfg.fps
        self._h5.attrs["fast_width"] = cfg.fast_width
        self._h5.attrs["fast_height"] = cfg.fast_height
        self._h5.attrs["fast_jpeg_quality"] = cfg.fast_jpeg_quality
        self._h5.attrs["hq_width"] = cfg.hq_width
        self._h5.attrs["hq_height"] = cfg.hq_height
        self._h5.attrs["hq_jpeg_quality"] = cfg.hq_jpeg_quality
        self._h5.attrs["hq_fps"] = cfg.hq_fps
        self._h5.attrs["source"] = source_label
        self._h5.attrs["tag"] = tag
        self._h5.attrs["segment_index"] = segment_index
        self._h5.attrs["created_utc"] = datetime.now(timezone.utc).isoformat()
        self._h5.attrs["key_names"] = list(KEY_NAMES)
        self._h5.attrs["mouse_button_names"] = list(MOUSE_BUTTON_NAMES)

        # Dual-JPEG streams
        self._ds_fast_jpg = self._h5.create_dataset(
            "frames_fast_jpeg", shape=(0,), maxshape=(None,), chunks=(c,), dtype=VLEN_U8
        )
        self._ds_hq_jpg = self._h5.create_dataset(
            "frames_hq_jpeg", shape=(0,), maxshape=(None,), chunks=(8,), dtype=VLEN_U8
        )
        self._ds_hq_idx = self._h5.create_dataset(
            "hq_frame_indices", shape=(0,), maxshape=(None,), chunks=(32,), dtype=np.int32
        )
        self._ds_hq_trig = self._h5.create_dataset(
            "hq_trigger_flags", shape=(0,), maxshape=(None,), chunks=(32,), dtype=np.uint8
        )

        # Telemetry streams
        self._ds_ts = self._h5.create_dataset("timestamps", shape=(0,), maxshape=(None,), chunks=(c,), dtype=np.float64)
        self._ds_mouse = self._h5.create_dataset("mouse_delta", shape=(0, 3), maxshape=(None, 3), chunks=(c, 3), dtype=np.int32)
        self._ds_keys_held = self._h5.create_dataset("keys_held", shape=(0, NUM_KEYS), maxshape=(None, NUM_KEYS), chunks=(c, NUM_KEYS), dtype=np.uint8)
        self._ds_keys_latched = self._h5.create_dataset("keys_latched", shape=(0, NUM_KEYS), maxshape=(None, NUM_KEYS), chunks=(c, NUM_KEYS), dtype=np.uint8)
        self._ds_mouse_held = self._h5.create_dataset("mouse_held", shape=(0, NUM_MOUSE_BUTTONS), maxshape=(None, NUM_MOUSE_BUTTONS), chunks=(c, NUM_MOUSE_BUTTONS), dtype=np.uint8)
        self._ds_mouse_latched = self._h5.create_dataset("mouse_latched", shape=(0, NUM_MOUSE_BUTTONS), maxshape=(None, NUM_MOUSE_BUTTONS), chunks=(c, NUM_MOUSE_BUTTONS), dtype=np.uint8)
        self._ds_hotbar = self._h5.create_dataset("hotbar_slot", shape=(0,), maxshape=(None,), chunks=(c,), dtype=np.uint8)
        self._ds_recovery = self._h5.create_dataset("recovery_flag", shape=(0,), maxshape=(None,), chunks=(c,), dtype=np.uint8)
        self._ds_cursor_vis = self._h5.create_dataset("cursor_visible", shape=(0,), maxshape=(None,), chunks=(c,), dtype=np.uint8)
        self._ds_cursor_pos = self._h5.create_dataset("cursor_pos", shape=(0, 2), maxshape=(None, 2), chunks=(c, 2), dtype=np.float32)
        self._ds_focused = self._h5.create_dataset("window_focused", shape=(0,), maxshape=(None,), chunks=(c,), dtype=np.uint8)

        # RAM staging buffers
        self._b_fast_jpg: list[np.ndarray] = []
        self._b_hq_jpg: list[np.ndarray] = []
        self._b_hq_idx: list[int] = []
        self._b_hq_trig: list[int] = []
        self._b_ts = np.empty((c,), dtype=np.float64)
        self._b_mouse = np.empty((c, 3), dtype=np.int32)
        self._b_keys_held = np.empty((c, NUM_KEYS), dtype=np.uint8)
        self._b_keys_latched = np.empty((c, NUM_KEYS), dtype=np.uint8)
        self._b_mouse_held = np.empty((c, NUM_MOUSE_BUTTONS), dtype=np.uint8)
        self._b_mouse_latched = np.empty((c, NUM_MOUSE_BUTTONS), dtype=np.uint8)
        self._b_hotbar = np.empty((c,), dtype=np.uint8)
        self._b_recovery = np.empty((c,), dtype=np.uint8)
        self._b_cursor_vis = np.empty((c,), dtype=np.uint8)
        self._b_cursor_pos = np.empty((c, 2), dtype=np.float32)
        self._b_focused = np.empty((c,), dtype=np.uint8)

        self._queue: queue.Queue = queue.Queue(maxsize=128)
        self._error: Exception | None = None
        self._worker = threading.Thread(target=self._worker_loop, name="H5AsyncWriter", daemon=True)
        self._worker.start()

    def submit(
        self,
        fast_bgr: np.ndarray,
        hq_bgr: np.ndarray | None,
        hq_trig: int,
        ts: float,
        snap: InputSnapshot,
        recovery: bool,
        focused: bool,
    ) -> None:
        if self._error is not None:
            raise self._error
        frame_idx = self.enqueued_frames
        self.enqueued_frames += 1
        self._queue.put((frame_idx, fast_bgr, hq_bgr, hq_trig, ts, snap, recovery, focused))

    def _worker_loop(self) -> None:
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    break
                frame_idx, fast_bgr, hq_bgr, hq_trig, ts, snap, recovery, focused = item
                fast_jpg = encode_jpeg_bgr(fast_bgr, self.cfg.fast_jpeg_quality)
                hq_jpg = encode_jpeg_bgr(hq_bgr, self.cfg.hq_jpeg_quality) if hq_bgr is not None else None
                self._stage(frame_idx, fast_jpg, hq_jpg, hq_trig, ts, snap, recovery, focused)
        except Exception as exc:
            self._error = exc

    def _stage(
        self,
        frame_idx: int,
        fast_jpg: np.ndarray,
        hq_jpg: np.ndarray | None,
        hq_trig: int,
        ts: float,
        snap: InputSnapshot,
        recovery: bool,
        focused: bool,
    ) -> None:
        i = self._buf_idx
        self._b_fast_jpg.append(fast_jpg)
        if hq_jpg is not None:
            self._b_hq_jpg.append(hq_jpg)
            self._b_hq_idx.append(frame_idx)
            self._b_hq_trig.append(hq_trig)
        self._b_ts[i] = ts
        self._b_mouse[i] = (snap.dx, snap.dy, snap.wheel)
        self._b_keys_held[i] = snap.keys_held
        self._b_keys_latched[i] = snap.keys_latched
        self._b_mouse_held[i] = snap.mouse_held
        self._b_mouse_latched[i] = snap.mouse_latched
        self._b_hotbar[i] = snap.hotbar_slot
        self._b_recovery[i] = 1 if recovery else 0
        self._b_cursor_vis[i] = 1 if snap.cursor_visible else 0
        self._b_cursor_pos[i] = (snap.cursor_x, snap.cursor_y)
        self._b_focused[i] = 1 if focused else 0
        self._buf_idx += 1
        if self._buf_idx >= self.cfg.chunk_frames:
            self._flush()

    def _flush(self) -> None:
        n = self._buf_idx
        if n > 0:
            start = self.total_frames
            end = start + n
            self._ds_fast_jpg.resize(end, axis=0)
            for k, jpg in enumerate(self._b_fast_jpg):
                self._ds_fast_jpg[start + k] = jpg
            self._b_fast_jpg.clear()

            for ds, buf in (
                (self._ds_ts, self._b_ts),
                (self._ds_mouse, self._b_mouse),
                (self._ds_keys_held, self._b_keys_held),
                (self._ds_keys_latched, self._b_keys_latched),
                (self._ds_mouse_held, self._b_mouse_held),
                (self._ds_mouse_latched, self._b_mouse_latched),
                (self._ds_hotbar, self._b_hotbar),
                (self._ds_recovery, self._b_recovery),
                (self._ds_cursor_vis, self._b_cursor_vis),
                (self._ds_cursor_pos, self._b_cursor_pos),
                (self._ds_focused, self._b_focused),
            ):
                ds.resize(end, axis=0)
                ds[start:end] = buf[:n]
            self.total_frames = end
            self._buf_idx = 0

        m = len(self._b_hq_jpg)
        if m > 0:
            h_start = self.total_hq_frames
            h_end = h_start + m
            self._ds_hq_jpg.resize(h_end, axis=0)
            for k, jpg in enumerate(self._b_hq_jpg):
                self._ds_hq_jpg[h_start + k] = jpg
            self._ds_hq_idx.resize(h_end, axis=0)
            self._ds_hq_idx[h_start:h_end] = np.asarray(self._b_hq_idx, dtype=np.int32)
            self._ds_hq_trig.resize(h_end, axis=0)
            self._ds_hq_trig[h_start:h_end] = np.asarray(self._b_hq_trig, dtype=np.uint8)
            self._b_hq_jpg.clear()
            self._b_hq_idx.clear()
            self._b_hq_trig.clear()
            self.total_hq_frames = h_end

    def close(self) -> None:
        self._queue.put(None)
        self._worker.join(timeout=15.0)
        self._flush()
        self._h5.attrs["total_frames"] = self.total_frames
        self._h5.attrs["total_hq_frames"] = self.total_hq_frames
        self._h5.close()
        if self._error is not None:
            raise self._error


class SessionRecorder:
    """Drift-compensated, auto-segmenting Dual-JPEG 20 FPS capture controller."""

    def __init__(self, cfg: CaptureConfig, tag: str = "session") -> None:
        self.cfg = cfg
        self.tag = tag
        self._stop_event = threading.Event()
        self._recording = False
        self._recovery_active = False
        self._state_lock = threading.Lock()

        self._hq_interval = max(1, int(round(cfg.fps / max(cfg.hq_fps, 0.1))))
        self._hq_min_gap = max(1, int(round(cfg.fps / max(cfg.hq_max_fps, 0.1))))

        self._listener = RawInputListener(
            on_kill_switch=self._handle_kill,
            on_toggle_record=self._handle_toggle_record,
            on_toggle_recovery=self._handle_toggle_recovery,
        )
        self._capturer = ScreenCapturer(
            fast_width=cfg.fast_width,
            fast_height=cfg.fast_height,
            hq_width=cfg.hq_width,
            hq_height=cfg.hq_height,
            window_title=cfg.window_title,
            monitor_index=cfg.monitor_index,
        )

    def _handle_kill(self) -> None:
        print("\n[F8] Hard stop triggered.", flush=True)
        self._stop_event.set()

    def _handle_toggle_record(self) -> None:
        with self._state_lock:
            self._recording = not self._recording
            state = "STARTED" if self._recording else "STOPPED"
        print(f"\n[F9] Long-session recording {state}.", flush=True)

    def _handle_toggle_recovery(self) -> None:
        with self._state_lock:
            self._recovery_active = not self._recovery_active
            state = "ON (marking mistake/recovery frames)" if self._recovery_active else "OFF"
        print(f"\n[F10] Recovery clip tag: {state}", flush=True)

    def _decide_hq_trigger(
        self,
        frame_idx: int,
        last_hq_idx: int,
        snap: InputSnapshot,
        prev_hotbar: int | None,
        rec_flag: bool,
        prev_rec: bool,
    ) -> int:
        trig = 0
        if frame_idx == 0 or (frame_idx - last_hq_idx) >= self._hq_interval:
            trig |= HQ_TRIG_HEARTBEAT
        if prev_hotbar is not None and snap.hotbar_slot != prev_hotbar:
            trig |= HQ_TRIG_HOTBAR
        if snap.cursor_visible and bool(snap.mouse_latched[:2].any()):
            trig |= HQ_TRIG_GUI_CLICK
        if rec_flag != prev_rec:
            trig |= HQ_TRIG_RECOVERY

        if trig == 0:
            return 0
        if (trig & HQ_TRIG_HEARTBEAT) or (frame_idx - last_hq_idx) >= self._hq_min_gap:
            return trig
        return 0

    def _make_session_dir(self) -> Path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir = Path(self.cfg.output_dir) / f"session_{ts}_{self.tag}"
        session_dir.mkdir(parents=True, exist_ok=True)
        return session_dir

    def _start_log_tailer(self, session_dir: Path, session_t0: float) -> MinecraftLogTailer | None:
        log_path = resolve_log_path(self.cfg.minecraft_log_path)
        if log_path is None:
            return None
        tailer = MinecraftLogTailer(log_path, session_dir / "events.jsonl", session_t0)
        tailer.start()
        print(f"Log tailer     : {log_path} -> {session_dir / 'events.jsonl'}", flush=True)
        return tailer

    def _open_segment(self, session_dir: Path, seg_idx: int, source: str) -> AsyncEpisodeWriter | None:
        free_gb = check_free_space_gb(session_dir)
        if free_gb < self.cfg.min_free_gb:
            print(f"\n[GUARD] Free NVMe ({free_gb:.1f} GB) < {self.cfg.min_free_gb:.1f} GB. Stopping.", flush=True)
            self._stop_event.set()
            return None
        return AsyncEpisodeWriter(session_dir / f"seg_{seg_idx:04d}.h5", self.cfg, source, self.tag, seg_idx)

    def record_fixed_duration(self, seconds: float) -> list[Path]:
        saved_paths: list[Path] = []
        self._listener.start()
        tailer: MinecraftLogTailer | None = None
        try:
            source = self._capturer.refresh_region()
            session_dir = self._make_session_dir()
            t_start = time.perf_counter()
            tailer = self._start_log_tailer(session_dir, t_start)

            print(f"Capture source : {source}")
            print(f"Session folder : {session_dir}")
            print(
                f"Recording {seconds:.1f}s @ {self.cfg.fps} FPS | "
                f"Fast {self.cfg.fast_width}x{self.cfg.fast_height} (q={self.cfg.fast_jpeg_quality}) + "
                f"HQ {self.cfg.hq_width}x{self.cfg.hq_height} (q={self.cfg.hq_jpeg_quality}, {self.cfg.hq_fps} FPS+events)"
            )

            self._listener.reset_accumulators()
            period = 1.0 / float(self.cfg.fps)
            seg_max_frames = max(1, int(round(self.cfg.segment_seconds * self.cfg.fps)))
            target_frames = int(round(seconds * self.cfg.fps))
            seg_idx = 0
            writer = self._open_segment(session_dir, seg_idx, source)
            if writer is None:
                return saved_paths

            next_tick = t_start
            total_written = 0
            last_hq_idx = -self._hq_interval
            prev_hotbar: int | None = None
            prev_rec = False

            try:
                for _ in range(target_frames):
                    if self._stop_event.is_set():
                        break
                    sleep_s = next_tick - time.perf_counter()
                    if sleep_s > 0.002:
                        time.sleep(sleep_s - 0.0015)
                    while time.perf_counter() < next_tick:
                        pass

                    tick_ts = time.perf_counter() - t_start
                    snap = self._listener.drain_snapshot(self._capturer.region)
                    focused = self._capturer.is_focused()
                    with self._state_lock:
                        rec_flag = self._recovery_active

                    seg_fidx = writer.enqueued_frames
                    hq_trig = self._decide_hq_trigger(seg_fidx, last_hq_idx, snap, prev_hotbar, rec_flag, prev_rec)
                    fast_bgr, hq_bgr = self._capturer.grab_bgr(include_hq=bool(hq_trig))
                    if hq_trig:
                        last_hq_idx = seg_fidx

                    writer.submit(fast_bgr, hq_bgr, hq_trig, tick_ts, snap, rec_flag, focused)
                    prev_hotbar, prev_rec = snap.hotbar_slot, rec_flag
                    total_written += 1

                    if writer.enqueued_frames >= seg_max_frames and total_written < target_frames:
                        writer.close()
                        saved_paths.append(writer.path)
                        print(f"  -> Rolled {writer.path.name} ({writer.total_frames} fast, {writer.total_hq_frames} HQ)")
                        seg_idx += 1
                        writer = self._open_segment(session_dir, seg_idx, source)
                        if writer is None:
                            break
                        last_hq_idx = -self._hq_interval

                    next_tick += period
            finally:
                if writer is not None:
                    writer.close()
                    saved_paths.append(writer.path)

            elapsed = time.perf_counter() - t_start
            print(f"Saved {total_written} frames across {len(saved_paths)} segment(s) in {elapsed:.2f}s ({total_written / max(elapsed, 1e-6):.2f} FPS).")
            return saved_paths
        finally:
            if tailer is not None:
                tailer.stop()
            self._listener.stop()
            self._capturer.close()

    def run_interactive(self) -> list[Path]:
        saved_paths: list[Path] = []
        self._listener.start()
        print("=== neural-sb Long-Session Dual-JPEG Recorder ===")
        print(
            f"Streams : Fast {self.cfg.fast_width}x{self.cfg.fast_height} @ {self.cfg.fps} FPS (q={self.cfg.fast_jpeg_quality}) | "
            f"HQ {self.cfg.hq_width}x{self.cfg.hq_height} @ {self.cfg.hq_fps} FPS+events (q={self.cfg.hq_jpeg_quality})"
        )
        print(
            f"Inputs  : {NUM_KEYS} keys, {NUM_MOUSE_BUTTONS} mouse btns | "
            f"Segments: {self.cfg.segment_seconds}s | Alt-Tab pause: {self.cfg.pause_when_unfocused}"
        )
        print("Hotkeys : [F9] Start/Stop Session | [F10] Toggle Recovery Tag | [F8] Quit")

        period = 1.0 / float(self.cfg.fps)
        seg_max_frames = max(1, int(round(self.cfg.segment_seconds * self.cfg.fps)))
        session_dir: Path | None = None
        writer: AsyncEpisodeWriter | None = None
        tailer: MinecraftLogTailer | None = None
        seg_idx = 0
        t_session = 0.0
        next_tick = 0.0
        last_hq_idx = -self._hq_interval
        prev_hotbar: int | None = None
        prev_rec = False
        paused_notice_shown = False

        try:
            while not self._stop_event.is_set():
                with self._state_lock:
                    want_rec = self._recording
                    rec_flag = self._recovery_active

                if not want_rec:
                    if writer is not None:
                        writer.close()
                        saved_paths.append(writer.path)
                        print(f"  -> Closed {writer.path} ({writer.total_frames} fast, {writer.total_hq_frames} HQ)", flush=True)
                        writer = None
                    if tailer is not None:
                        tailer.stop()
                        tailer = None
                    session_dir = None
                    paused_notice_shown = False
                    time.sleep(0.03)
                    continue

                focused = self._capturer.is_focused()
                if self.cfg.pause_when_unfocused and self.cfg.window_title and not focused:
                    if writer is not None:
                        writer.close()
                        saved_paths.append(writer.path)
                        print(f"  -> Alt-Tab pause: closed {writer.path.name} ({writer.total_frames} fast)", flush=True)
                        writer = None
                        seg_idx += 1
                    if not paused_notice_shown:
                        print(f"  [WAIT] Waiting for '{self.cfg.window_title}' focus...", flush=True)
                        paused_notice_shown = True
                    time.sleep(0.1)
                    continue

                paused_notice_shown = False

                if session_dir is None:
                    session_dir = self._make_session_dir()
                    t_session = time.perf_counter()
                    seg_idx = 0
                    tailer = self._start_log_tailer(session_dir, t_session)

                if writer is None:
                    source = self._capturer.refresh_region()
                    self._listener.reset_accumulators()
                    writer = self._open_segment(session_dir, seg_idx, source)
                    if writer is None:
                        break
                    next_tick = time.perf_counter()
                    last_hq_idx = -self._hq_interval
                    prev_hotbar = None
                    print(f"  -> Recording {writer.path} ({source})", flush=True)

                sleep_s = next_tick - time.perf_counter()
                if sleep_s > 0.002:
                    time.sleep(sleep_s - 0.0015)
                while time.perf_counter() < next_tick:
                    pass

                tick_ts = time.perf_counter() - t_session
                snap = self._listener.drain_snapshot(self._capturer.region)
                seg_fidx = writer.enqueued_frames
                hq_trig = self._decide_hq_trigger(seg_fidx, last_hq_idx, snap, prev_hotbar, rec_flag, prev_rec)
                fast_bgr, hq_bgr = self._capturer.grab_bgr(include_hq=bool(hq_trig))
                if hq_trig:
                    last_hq_idx = seg_fidx

                writer.submit(fast_bgr, hq_bgr, hq_trig, tick_ts, snap, rec_flag, focused)
                prev_hotbar, prev_rec = snap.hotbar_slot, rec_flag

                if writer.enqueued_frames >= seg_max_frames:
                    writer.close()
                    saved_paths.append(writer.path)
                    print(f"  -> Rolled {writer.path.name} ({writer.total_frames} fast, {writer.total_hq_frames} HQ)", flush=True)
                    seg_idx += 1
                    writer = self._open_segment(session_dir, seg_idx, self._capturer.source_label)
                    if writer is None:
                        break
                    last_hq_idx = -self._hq_interval

                next_tick += period
        except KeyboardInterrupt:
            print("\nInterrupted via Ctrl+C.")
        finally:
            if writer is not None:
                writer.close()
                saved_paths.append(writer.path)
                print(f"  -> Closed {writer.path} ({writer.total_frames} fast, {writer.total_hq_frames} HQ)")
            if tailer is not None:
                tailer.stop()
            self._listener.stop()
            self._capturer.close()

        return saved_paths