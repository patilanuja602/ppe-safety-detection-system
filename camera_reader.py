"""
camera_reader.py
One thread per active camera.
Reads from video file (or RTSP URL) and pushes frames at the configured FPS.
Auto-reconnects / loops on disconnect or end-of-file.
"""

import cv2
import time
import logging
import threading
from typing import List, Optional

from config_loader import Camera, AppConfig
from frame_queue import FrameQueue

logger = logging.getLogger(__name__)


class CameraReader(threading.Thread):
    """
    Reads frames from a single camera source (file or RTSP).
    Throttles to fps_limit.
    Loops the video file (simulating live CCTV feed).
    Reconnects on RTSP drop.
    """

    def __init__(
        self,
        camera: Camera,
        frame_queue: FrameQueue,
        fps_limit: int = 6,
        loop_video: bool = True,       # loop video file like a live feed
        reconnect_delay: float = 3.0,
    ):
        super().__init__(name=f"reader-{camera.id}", daemon=True)
        self.camera = camera
        self.frame_queue = frame_queue
        self.fps_limit = fps_limit
        self.loop_video = loop_video
        self.reconnect_delay = reconnect_delay

        self._running = False
        self._frame_interval = 1.0 / fps_limit
        self._fps_counter = 0
        self._fps_window_start = time.time()
        self._actual_fps = 0.0
        self._lock = threading.Lock()

    @property
    def cam_id(self) -> str:
        return self.camera.id

    @property
    def actual_fps(self) -> float:
        return self._actual_fps

    def stop(self):
        self._running = False

    def run(self):
        self._running = True
        logger.info(f"[{self.cam_id}] Camera reader started → {self.camera.source}")

        while self._running:
            cap = self._open_source()
            if cap is None:
                logger.warning(f"[{self.cam_id}] Could not open source, retrying in {self.reconnect_delay}s")
                time.sleep(self.reconnect_delay)
                continue

            try:
                self._read_loop(cap)
            except Exception as e:
                logger.error(f"[{self.cam_id}] Read error: {e}")
            finally:
                cap.release()

            if not self._running:
                break

            logger.info(f"[{self.cam_id}] Reconnecting in {self.reconnect_delay}s ...")
            time.sleep(self.reconnect_delay)

        logger.info(f"[{self.cam_id}] Camera reader stopped")

    def _open_source(self) -> Optional[cv2.VideoCapture]:
        source = self.camera.source
        cap = cv2.VideoCapture(source)

        if not cap.isOpened():
            logger.error(f"[{self.cam_id}] Failed to open: {source}")
            return None

        # For RTSP: set buffer size small to get fresh frames
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        logger.info(
            f"[{self.cam_id}] Opened source "
            f"({cap.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x"
            f"{cap.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f} "
            f"@ {cap.get(cv2.CAP_PROP_FPS):.1f}fps native)"
        )
        return cap

    def _read_loop(self, cap: cv2.VideoCapture):
        last_push = time.time()

        while self._running:
            ret, frame = cap.read()

            if not ret:
                # End of file — loop back to start if configured
                if self.loop_video:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    logger.debug(f"[{self.cam_id}] Video looped")
                    continue
                else:
                    logger.info(f"[{self.cam_id}] End of video")
                    break

            now = time.time()
            elapsed = now - last_push

            # Throttle to fps_limit
            if elapsed < self._frame_interval:
                # Sleep remaining time but yield CPU
                time.sleep(self._frame_interval - elapsed)
                now = time.time()

            # Resize to 1280×720 for consistency
            frame = cv2.resize(frame, (1280, 720))

            self.frame_queue.push_frame(self.cam_id, frame, now)
            last_push = now

            # FPS tracking
            self._fps_counter += 1
            if now - self._fps_window_start >= 5.0:
                with self._lock:
                    self._actual_fps = self._fps_counter / (now - self._fps_window_start)
                self._fps_counter = 0
                self._fps_window_start = now
                logger.debug(f"[{self.cam_id}] Actual FPS: {self._actual_fps:.2f}")


# ─────────────────────────────────────────────
# Manager — launches all camera threads
# ─────────────────────────────────────────────

class CameraManager:
    def __init__(self, cfg: AppConfig, frame_queue: FrameQueue):
        self.cfg = cfg
        self.frame_queue = frame_queue
        self.readers: List[CameraReader] = []

    def start(self):
        from config_loader import ConfigLoader
        active_cams = ConfigLoader.active_cameras(self.cfg)
        logger.info(f"Starting {len(active_cams)} camera reader threads ...")

        for cam in active_cams:
            self.frame_queue.register_camera(cam.id)
            reader = CameraReader(
                camera=cam,
                frame_queue=self.frame_queue,
                fps_limit=self.cfg.model.fps_limit,
                loop_video=True,
            )
            reader.start()
            self.readers.append(reader)
            logger.info(f"  ✓ Started reader for [{cam.id}] {cam.name}")

    def stop(self):
        for r in self.readers:
            r.stop()
        for r in self.readers:
            r.join(timeout=3.0)
        logger.info("All camera readers stopped")

    def status(self) -> dict:
        return {
            r.cam_id: {
                "alive": r.is_alive(),
                "fps": round(r.actual_fps, 2),
            }
            for r in self.readers
        }


# ─────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from config_loader import ConfigLoader

    loader = ConfigLoader("config.yaml")
    cfg = loader.load()

    from config_loader import ConfigLoader as CL
    active = CL.active_cameras(cfg)
    fq = FrameQueue(num_cameras=len(active))

    mgr = CameraManager(cfg, fq)
    mgr.start()

    print("Pushing frames ... press Ctrl+C to stop\n")
    last_counts: dict = {}

    try:
        while True:
            time.sleep(3)
            for cam in active:
                latest = fq.get_latest_frame(cam.id)
                if latest:
                    ts = latest["timestamp"]
                    print(f"  [{cam.id}] latest frame ts={ts:.2f}  q_size={fq.input_qsize()}")
            print(f"  Camera status: {mgr.status()}\n")
    except KeyboardInterrupt:
        mgr.stop()
        print("Done")
