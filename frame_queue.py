"""
frame_queue.py
Shared queues between camera reader threads and model worker threads.
- One shared input queue: all cameras push raw frames here
- One result queue per camera: model worker pushes detections here
- latest_frames dict: always holds the most recent frame per camera
"""

import queue
import threading
import logging
from typing import Dict, Optional, Any

logger = logging.getLogger(__name__)


class FrameQueue:
    """
    Central frame bus.

    Camera readers  →  shared_queue  →  model worker
    Model worker    →  result_queues[cam_id]  →  violation worker
    """

    def __init__(self, num_cameras: int, max_per_cam: int = 3):
        total_size = num_cameras * max_per_cam
        self.shared_queue: queue.Queue = queue.Queue(maxsize=total_size)
        self.result_queues: Dict[str, queue.Queue] = {}
        self.latest_frames: Dict[str, Any] = {}      # cam_id → latest raw frame
        self.latest_results: Dict[str, Any] = {}     # cam_id → latest result packet
        self._lock = threading.Lock()

    def register_camera(self, cam_id: str):
        """Register a camera — creates its dedicated result queue."""
        with self._lock:
            if cam_id not in self.result_queues:
                self.result_queues[cam_id] = queue.Queue(maxsize=30)
                logger.debug(f"Registered result queue for {cam_id}")

    # ── Input side (camera readers push here) ──────────────────────────────

    def push_frame(self, cam_id: str, frame, timestamp: float) -> bool:
        """
        Push raw frame from camera reader.
        If queue is full, drop the OLDEST frame to make room.
        Returns True if pushed successfully.
        """
        packet = {"cam_id": cam_id, "frame": frame, "timestamp": timestamp}

        # Always update latest_frames (used by UI)
        with self._lock:
            self.latest_frames[cam_id] = packet

        try:
            self.shared_queue.put_nowait(packet)
            return True
        except queue.Full:
            # Drop oldest, push new
            try:
                self.shared_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.shared_queue.put_nowait(packet)
                return True
            except queue.Full:
                logger.warning(f"[{cam_id}] Frame dropped — queue still full")
                return False

    def get_frame(self, timeout: float = 1.0) -> Optional[dict]:
        """Model worker calls this to pull the next frame."""
        try:
            return self.shared_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    # ── Output side (model worker pushes results here) ──────────────────────

    def push_result(self, cam_id: str, result: dict) -> bool:
        """Push model detection result to camera-specific queue."""
        with self._lock:
            self.latest_results[cam_id] = result

        q = self.result_queues.get(cam_id)
        if q is None:
            logger.error(f"No result queue for {cam_id} — was it registered?")
            return False
        try:
            q.put_nowait(result)
            return True
        except queue.Full:
            try:
                q.get_nowait()   # drop oldest result
            except queue.Empty:
                pass
            q.put_nowait(result)
            return True

    def get_result(self, cam_id: str, timeout: float = 1.0) -> Optional[dict]:
        """Violation worker calls this to pull the next result for a camera."""
        q = self.result_queues.get(cam_id)
        if q is None:
            return None
        try:
            return q.get(timeout=timeout)
        except queue.Empty:
            return None

    # ── Utility ──────────────────────────────────────────────────────────────

    def get_latest_frame(self, cam_id: str) -> Optional[dict]:
        with self._lock:
            return self.latest_frames.get(cam_id)

    def get_latest_result(self, cam_id: str) -> Optional[dict]:
        with self._lock:
            return self.latest_results.get(cam_id)

    def input_qsize(self) -> int:
        return self.shared_queue.qsize()

    def result_qsize(self, cam_id: str) -> int:
        q = self.result_queues.get(cam_id)
        return q.qsize() if q else 0

    def stats(self) -> dict:
        return {
            "input_queue": self.input_qsize(),
            "result_queues": {cid: self.result_qsize(cid) for cid in self.result_queues},
        }
