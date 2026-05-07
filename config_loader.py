"""
config_loader.py
Reads config.yaml, validates all zones and camera definitions,
exposes clean objects. Supports hot reload on file change.
"""

import yaml
import logging
import os
import time
import threading
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any
import numpy as np

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Data Classes
# ─────────────────────────────────────────────

@dataclass
class Zone:
    id: str
    name: str
    polygon: List[Tuple[int, int]]   # list of (x, y) points
    required_ppe: List[str]          # e.g. ["helmet", "vest", "shoes"]
    polygon_np: np.ndarray = field(default=None, repr=False)

    def __post_init__(self):
        self.polygon_np = np.array(self.polygon, dtype=np.float32)


@dataclass
class Camera:
    id: str
    name: str
    source: str          # file path or RTSP URL
    active: bool
    zones: List[Zone]


@dataclass
class ModelConfig:
    path: str
    confidence_threshold: float
    iou_threshold: float
    device: str
    fps_limit: int
    imgsz: int = 640
    half: str = "auto"
    worker_queue_size: int = 2


@dataclass
class ByteTrackConfig:
    track_buffer: int
    reid_window_seconds: int


@dataclass
class ViolationConfig:
    timer_threshold_seconds: int
    cooldown_seconds: int


@dataclass
class MinioConfig:
    endpoint: str
    access_key: str
    secret_key: str
    bucket: str
    secure: bool
    retention_days: int


@dataclass
class BackendConfig:
    url: str
    timeout_seconds: int


@dataclass
class AppConfig:
    model: ModelConfig
    bytetrack: ByteTrackConfig
    violation: ViolationConfig
    minio: MinioConfig
    backend: BackendConfig
    cameras: List[Camera]


# ─────────────────────────────────────────────
# Loader
# ─────────────────────────────────────────────

class ConfigLoader:
    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = os.path.abspath(config_path)
        self._config: Optional[AppConfig] = None
        self._last_mtime: float = 0
        self._lock = threading.RLock()
        self._reload_thread: Optional[threading.Thread] = None
        self._running = False

    def load(self) -> AppConfig:
        """Load and parse config.yaml. Returns AppConfig object."""
        with open(self.config_path, "r") as f:
            raw = yaml.safe_load(f)

        model_cfg = ModelConfig(
            path=raw["model"]["path"],
            confidence_threshold=raw["model"]["confidence_threshold"],
            iou_threshold=raw["model"]["iou_threshold"],
            device=str(raw["model"]["device"]),
            fps_limit=raw["model"]["fps_limit"],
            imgsz=int(raw["model"].get("imgsz", 640)),
            half=str(raw["model"].get("half", "auto")),
            worker_queue_size=max(1, int(raw["model"].get("worker_queue_size", 2))),
        )

        bt_cfg = ByteTrackConfig(
            track_buffer=raw["bytetrack"]["track_buffer"],
            reid_window_seconds=raw["bytetrack"]["reid_window_seconds"],
        )

        vio_cfg = ViolationConfig(
            timer_threshold_seconds=raw["violation"]["timer_threshold_seconds"],
            cooldown_seconds=raw["violation"]["cooldown_seconds"],
        )

        minio_cfg = MinioConfig(
            endpoint=raw["minio"]["endpoint"],
            access_key=raw["minio"]["access_key"],
            secret_key=raw["minio"]["secret_key"],
            bucket=raw["minio"]["bucket"],
            secure=raw["minio"]["secure"],
            retention_days=raw["minio"]["retention_days"],
        )

        backend_cfg = BackendConfig(
            url=raw["backend"]["url"],
            timeout_seconds=raw["backend"]["timeout_seconds"],
        )

        cameras = []
        for cam_raw in raw.get("cameras", []):
            zones = []
            for z in cam_raw.get("zones", []):
                poly = [tuple(pt) for pt in z["polygon"]]
                if len(poly) < 3:
                    logger.warning(f"Zone {z['id']} polygon has < 3 points — skipping")
                    continue
                zones.append(Zone(
                    id=z["id"],
                    name=z["name"],
                    polygon=poly,
                    required_ppe=[p.lower() for p in z.get("required_ppe", [])],
                ))
            cameras.append(Camera(
                id=cam_raw["id"],
                name=cam_raw["name"],
                source=cam_raw["source"],
                active=cam_raw.get("active", True),
                zones=zones,
            ))

        cfg = AppConfig(
            model=model_cfg,
            bytetrack=bt_cfg,
            violation=vio_cfg,
            minio=minio_cfg,
            backend=backend_cfg,
            cameras=cameras,
        )

        self._last_mtime = os.path.getmtime(self.config_path)
        logger.info(f"Config loaded: {len(self.active_cameras(cfg))} active cameras")
        return cfg

    def get(self) -> AppConfig:
        """Return current config, loading if not yet loaded."""
        with self._lock:
            if self._config is None:
                self._config = self.load()
            return self._config

    def reload(self) -> AppConfig:
        """Force reload config from disk."""
        with self._lock:
            logger.info("Hot-reloading config.yaml ...")
            self._config = self.load()
            return self._config

    def start_watch(self, interval: float = 5.0):
        """Background thread — reloads config if file changes on disk."""
        self._running = True
        self._reload_thread = threading.Thread(
            target=self._watch_loop, args=(interval,), daemon=True, name="config-watcher"
        )
        self._reload_thread.start()
        logger.info("Config file watcher started")

    def stop_watch(self):
        self._running = False

    def _watch_loop(self, interval: float):
        while self._running:
            try:
                mtime = os.path.getmtime(self.config_path)
                if mtime != self._last_mtime:
                    self.reload()
            except Exception as e:
                logger.error(f"Config watcher error: {e}")
            time.sleep(interval)

    # ── Helpers ──────────────────────────────

    @staticmethod
    def active_cameras(cfg: AppConfig) -> List[Camera]:
        return [c for c in cfg.cameras if c.active]

    def set_camera_active(self, cam_id: str, active: bool):
        """Toggle camera active flag and persist to config.yaml."""
        with open(self.config_path, "r") as f:
            raw = yaml.safe_load(f)

        for cam in raw["cameras"]:
            if cam["id"] == cam_id:
                cam["active"] = active
                break

        with open(self.config_path, "w") as f:
            yaml.dump(raw, f, default_flow_style=False, sort_keys=False)

        self.reload()
        logger.info(f"Camera {cam_id} active={active} saved to config.yaml")

    def set_camera_ppe(self, cam_id: str, zone_id: str, required_ppe: List[str]):
        """Update required PPE for a zone and persist to config.yaml."""
        with open(self.config_path, "r") as f:
            raw = yaml.safe_load(f)

        for cam in raw["cameras"]:
            if cam["id"] == cam_id:
                for zone in cam["zones"]:
                    if zone["id"] == zone_id:
                        zone["required_ppe"] = required_ppe
                        break

        with open(self.config_path, "w") as f:
            yaml.dump(raw, f, default_flow_style=False, sort_keys=False)

        self.reload()
        logger.info(f"Camera {cam_id} zone {zone_id} PPE={required_ppe} saved")


# ─────────────────────────────────────────────
# Singleton
# ─────────────────────────────────────────────
_loader_instance: Optional[ConfigLoader] = None


def get_config_loader(config_path: str = "config.yaml") -> ConfigLoader:
    global _loader_instance
    if _loader_instance is None:
        _loader_instance = ConfigLoader(config_path)
        _loader_instance.get()           # initial load
        _loader_instance.start_watch()   # start hot-reload
    return _loader_instance


# ─────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    loader = ConfigLoader("config.yaml")
    cfg = loader.load()

    print(f"\n{'='*50}")
    print(f"Model     : {cfg.model.path}")
    print(f"Device    : {cfg.model.device}  |  FPS limit: {cfg.model.fps_limit}")
    print(f"Violation : fire after {cfg.violation.timer_threshold_seconds}s")
    print(f"ByteTrack : re-ID window = {cfg.bytetrack.reid_window_seconds}s")
    print(f"\nActive cameras ({len(ConfigLoader.active_cameras(cfg))}):")
    for cam in ConfigLoader.active_cameras(cfg):
        print(f"  [{cam.id}] {cam.name}")
        for z in cam.zones:
            print(f"    Zone: {z.id}  PPE required: {z.required_ppe}")
    print('='*50)
