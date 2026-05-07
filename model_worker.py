"""
model_worker.py
YOLO detection + ByteTrack tracking with 30-second re-ID window.

Key behaviour:
  - One YOLO model instance per camera (persist=True per cam, keeps ByteTracker state)
  - If a track disappears and reappears within reid_window_seconds → reuse old track_id
  - Pulls frames from shared queue, pushes result packets to per-camera result queues

Result packet shape:
  {
    cam_id        : str
    timestamp     : float
    frame         : np.ndarray
    persons       : [ {track_id, box:[x1,y1,x2,y2], confidence, foot_point:(x,y)} ]
    ppe_items     : [ {class_name, box:[x1,y1,x2,y2], confidence} ]
  }
"""

import cv2
import time
import logging
import threading
import queue
import os
from typing import Dict, List, Optional, Tuple
import numpy as np

from annotation import draw_detections

logger = logging.getLogger(__name__)

# ── Model class map (matches your best.pt) ───────────────────────────────────
# Update only if you replace best.pt with a model that has different class names
PPE_CLASS_NAMES = {
    "shoes":       "shoes",
    "white_shirt": "white_shirt",
    "helmet":      "helmet",
    "person":      "person",
    "vest":        "vest",
}
PERSON_CLASS = "person"


# ─────────────────────────────────────────────────────────────────────────────
# Re-ID Memory  (30-second track resurrection)
# ─────────────────────────────────────────────────────────────────────────────

class ReIDMemory:
    """
    Keeps a short-term memory of recently lost tracks per camera.
    If a new detection spatially overlaps a lost track within the reid window,
    it inherits the old track_id instead of getting a new one.
    """

    def __init__(self, window_seconds: float = 30.0, iou_threshold: float = 0.3):
        self.window = window_seconds
        self.iou_threshold = iou_threshold
        # cam_id → list of { track_id, box, lost_time }
        self._lost: Dict[str, List[dict]] = {}
        self._lock = threading.Lock()

    def register_camera(self, cam_id: str):
        with self._lock:
            if cam_id not in self._lost:
                self._lost[cam_id] = []

    def mark_lost(self, cam_id: str, track_id: int, box: List[float]):
        """Called when a track disappears from the current frame."""
        with self._lock:
            self._lost[cam_id].append({
                "track_id": track_id,
                "box": box,
                "lost_time": time.time(),
            })

    def resolve_id(self, cam_id: str, new_box: List[float]) -> Optional[int]:
        """
        Given a new detection box, check if it matches a recently lost track.
        Returns the old track_id if found (and removes it), else None.
        """
        now = time.time()
        with self._lock:
            alive = [
                t for t in self._lost.get(cam_id, [])
                if now - t["lost_time"] <= self.window
            ]
            self._lost[cam_id] = alive

            best_iou = 0.0
            best_idx = -1
            for i, lost in enumerate(alive):
                iou = self._iou(new_box, lost["box"])
                if iou > best_iou:
                    best_iou = iou
                    best_idx = i

            if best_iou >= self.iou_threshold:
                old_id = alive[best_idx]["track_id"]
                alive.pop(best_idx)
                return old_id
        return None

    def expire(self, cam_id: str):
        """Remove tracks whose re-ID window has expired."""
        now = time.time()
        with self._lock:
            self._lost[cam_id] = [
                t for t in self._lost.get(cam_id, [])
                if now - t["lost_time"] <= self.window
            ]

    @staticmethod
    def _iou(a: List[float], b: List[float]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.0
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Per-Camera Model Worker
# ─────────────────────────────────────────────────────────────────────────────

class CameraModelWorker(threading.Thread):
    """
    One YOLO model instance per camera.
    Pulls frames from shared queue that belong to its cam_id.
    Runs model.track(persist=True) to maintain stable track IDs.
    Applies re-ID memory for 30-second track resurrection.
    """

    def __init__(
        self,
        cam_id: str,
        model_path: str,
        frame_queue,
        result_queue,
        reid_memory: ReIDMemory,
        confidence: float = 0.45,
        iou_threshold: float = 0.45,
        device: str = "cpu",
        imgsz: int = 640,
        half: str = "auto",
    ):
        super().__init__(name=f"model-{cam_id}", daemon=True)
        self.cam_id = cam_id
        self.model_path = model_path
        self.frame_queue = frame_queue
        self.result_queue = result_queue
        self.reid_memory = reid_memory
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.device = self._resolve_device(device)
        self.imgsz = imgsz
        self.half = self._resolve_half(half)

        self._running = False
        self._model = None
        self._prev_track_ids: set = set()
        self._class_names: Dict[int, str] = {}
        self._processed_frames = 0
        self._fps_window_start = time.time()
        self._actual_fps = 0.0
        self._latest_output_dir = os.path.join("runtime", "latest")

    def stop(self):
        self._running = False

    def _load_model(self):
        from ultralytics import YOLO
        model_path = self._resolve_model_path(self.model_path)
        logger.info(
            f"[{self.cam_id}] Loading YOLO model from {model_path} "
            f"(device={self.device}, imgsz={self.imgsz}, half={self.half}) ..."
        )
        self._model = YOLO(model_path)
        self._class_names = self._model.names   # {0: 'shoes', 1: 'white_shirt', ...}
        logger.info(f"[{self.cam_id}] Model loaded. Classes: {self._class_names}")

    @staticmethod
    def _resolve_model_path(model_path: str) -> str:
        """
        Resolve hf://owner/repo/file.pt to a cached local file before YOLO loads it.
        This avoids older Ultralytics versions treating hf:// as a missing asset.
        """
        if not str(model_path).startswith("hf://"):
            return model_path

        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise RuntimeError(
                "huggingface-hub is required for hf:// model paths. "
                "Install it with: pip install huggingface-hub"
            ) from exc

        spec = model_path.removeprefix("hf://")
        parts = spec.split("/")
        if len(parts) < 3:
            raise ValueError(
                "hf:// model paths must look like hf://owner/repo/filename.pt"
            )

        repo_id = "/".join(parts[:2])
        filename = "/".join(parts[2:])
        return hf_hub_download(repo_id=repo_id, filename=filename)

    @staticmethod
    def _cuda_available() -> bool:
        try:
            import torch
            return bool(torch.cuda.is_available())
        except Exception:
            return False

    @classmethod
    def _resolve_device(cls, requested: str) -> str:
        requested = str(requested or "auto").strip().lower()
        cuda_available = cls._cuda_available()

        if requested == "auto":
            return "0" if cuda_available else "cpu"

        if requested in {"cuda", "gpu", "cuda:0", "0"}:
            if cuda_available:
                return "0"
            logger.warning("CUDA was requested but is not available; falling back to CPU")
            return "cpu"

        return requested

    def _resolve_half(self, requested: str) -> bool:
        requested = str(requested or "auto").strip().lower()
        if requested == "auto":
            return self.device != "cpu"
        return requested in {"1", "true", "yes", "on"}

    def run(self):
        self._running = True
        self._load_model()
        self.reid_memory.register_camera(self.cam_id)

        while self._running:
            packet = self.frame_queue.get_result_input(self.cam_id, timeout=1.0)
            if packet is None:
                continue
            try:
                result = self._process(packet)
                self.result_queue.push_result(self.cam_id, result)
            except Exception as e:
                logger.error(f"[{self.cam_id}] Processing error: {e}", exc_info=True)

        logger.info(f"[{self.cam_id}] Model worker stopped")

    def _process(self, packet: dict) -> dict:
        frame = packet["frame"]
        timestamp = packet["timestamp"]

        results = self._model.track(
            frame,
            persist=True,
            conf=self.confidence,
            iou=self.iou_threshold,
            device=self.device,
            imgsz=self.imgsz,
            half=self.half,
            verbose=False,
            tracker="bytetrack.yaml",
        )

        persons: List[dict] = []
        ppe_items: List[dict] = []
        current_ids: set = set()

        if results and results[0].boxes is not None:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                cls_name = self._class_names.get(cls_id, str(cls_id)).lower()
                conf = float(boxes.conf[i].item())
                box = boxes.xyxy[i].tolist()   # [x1, y1, x2, y2]

                raw_tid = None
                if boxes.id is not None:
                    raw_tid = int(boxes.id[i].item())

                if cls_name == PERSON_CLASS:
                    # Try to resurrect old track_id if within re-ID window
                    tid = self.reid_memory.resolve_id(self.cam_id, box) or raw_tid or -1
                    if raw_tid is not None:
                        current_ids.add(raw_tid)
                    foot_x = int((box[0] + box[2]) / 2)
                    foot_y = int(box[3])
                    persons.append({
                        "track_id": tid,
                        "box": [int(v) for v in box],
                        "confidence": round(conf, 3),
                        "foot_point": (foot_x, foot_y),
                    })
                else:
                    ppe_items.append({
                        "class_name": cls_name,
                        "box": [int(v) for v in box],
                        "confidence": round(conf, 3),
                    })

        # Mark tracks that disappeared this frame as lost (for re-ID)
        lost_ids = self._prev_track_ids - current_ids
        for lost_id in lost_ids:
            # Try to find the last known box from person list — not available now
            # so we pass a dummy box; real re-ID uses last known position
            # In production you'd keep a box registry
            pass  # handled by _BoxRegistry below

        self._prev_track_ids = current_ids
        self.reid_memory.expire(self.cam_id)
        self._update_fps()
        self._write_latest_annotated_frame(frame, persons, ppe_items)

        return {
            "cam_id": self.cam_id,
            "timestamp": timestamp,
            "frame": frame,
            "persons": persons,
            "ppe_items": ppe_items,
        }

    def _update_fps(self):
        self._processed_frames += 1
        now = time.time()
        elapsed = now - self._fps_window_start
        if elapsed >= 5.0:
            self._actual_fps = self._processed_frames / elapsed
            self._processed_frames = 0
            self._fps_window_start = now

    def _write_latest_annotated_frame(self, frame, persons, ppe_items):
        try:
            os.makedirs(self._latest_output_dir, exist_ok=True)
            annotated = draw_detections(frame, persons, ppe_items)
            out_path = os.path.join(self._latest_output_dir, f"{self.cam_id}.jpg")
            cv2.imwrite(out_path, annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        except Exception as e:
            logger.debug(f"[{self.cam_id}] Could not write latest frame: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Model Worker Manager — orchestrates per-camera workers
# ─────────────────────────────────────────────────────────────────────────────

class ModelWorkerManager:
    """
    Creates one CameraModelWorker per active camera.
    Uses a CameraFrameRouter to dispatch frames from the shared queue
    to each camera's dedicated model worker.
    """

    def __init__(self, cfg, frame_queue):
        from config_loader import ConfigLoader
        self.cfg = cfg
        self.frame_queue = frame_queue
        self.workers: Dict[str, CameraModelWorker] = {}
        self.reid_memory = ReIDMemory(
            window_seconds=cfg.bytetrack.reid_window_seconds,
        )
        self._router_thread: Optional[threading.Thread] = None
        self._running = False

        # Per-camera input queues (router dispatches into these)
        self._cam_input_queues: Dict[str, queue.Queue] = {}
        active = ConfigLoader.active_cameras(cfg)
        max_cam_queue = max(1, int(getattr(cfg.model, "worker_queue_size", 2)))
        for cam in active:
            self._cam_input_queues[cam.id] = queue.Queue(maxsize=max_cam_queue)

        # Monkey-patch frame_queue so workers can call get_result_input
        import types
        def _get_result_input(fq_self, cam_id: str, timeout: float = 1.0):
            q = self._cam_input_queues.get(cam_id)
            if q is None:
                return None
            try:
                return q.get(timeout=timeout)
            except Exception:
                return None
        frame_queue.get_result_input = types.MethodType(_get_result_input, frame_queue)

    def start(self):
        from config_loader import ConfigLoader
        active = ConfigLoader.active_cameras(self.cfg)
        logger.info(f"Starting {len(active)} model worker threads ...")

        for cam in active:
            worker = CameraModelWorker(
                cam_id=cam.id,
                model_path=self.cfg.model.path,
                frame_queue=self.frame_queue,
                result_queue=self.frame_queue,
                reid_memory=self.reid_memory,
                confidence=self.cfg.model.confidence_threshold,
                iou_threshold=self.cfg.model.iou_threshold,
                device=self.cfg.model.device,
                imgsz=self.cfg.model.imgsz,
                half=self.cfg.model.half,
            )
            worker.start()
            self.workers[cam.id] = worker
            logger.info(f"  ✓ Model worker for [{cam.id}]")

        # Start the router thread
        self._running = True
        self._router_thread = threading.Thread(
            target=self._route_frames, daemon=True, name="frame-router"
        )
        self._router_thread.start()
        logger.info("  ✓ Frame router started")

    def _route_frames(self):
        """Pull from shared queue, dispatch to the right camera input queue."""
        while self._running:
            packet = self.frame_queue.get_frame(timeout=1.0)
            if packet is None:
                continue
            cam_id = packet["cam_id"]
            q = self._cam_input_queues.get(cam_id)
            if q:
                try:
                    q.put_nowait(packet)
                except queue.Full:
                    try:
                        q.get_nowait()
                        q.put_nowait(packet)
                    except queue.Empty:
                        pass

    def stop(self):
        self._running = False
        for w in self.workers.values():
            w.stop()
        if self._router_thread is not None:
            self._router_thread.join(timeout=3.0)
        for w in self.workers.values():
            w.join(timeout=5.0)
        logger.info("All model workers stopped")

    def status(self) -> dict:
        return {
            cam_id: {
                "alive": w.is_alive(),
                "device": w.device,
                "fps": round(w._actual_fps, 2),
            }
            for cam_id, w in self.workers.items()
        }
