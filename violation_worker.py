"""
violation_worker.py
One thread per active camera.
Pulls result packets from the model worker, runs zone check + PPE association,
updates violation timers, and fires violation events with snapshot.
"""

import cv2
import time
import logging
import threading
from typing import List, Optional

from config_loader import Camera, AppConfig
from frame_queue import FrameQueue
from zone_checker import build_person_zone_map
from ppe_associator import full_association
from violation_tracker import ViolationTracker
from annotation import draw_detections

logger = logging.getLogger(__name__)


class ViolationWorker(threading.Thread):
    def __init__(
        self,
        camera: Camera,
        frame_queue: FrameQueue,
        violation_tracker: ViolationTracker,
        alarm_callback,          # callable(payload, frame)
        confidence_threshold: float = 0.45,
    ):
        super().__init__(name=f"vio-{camera.id}", daemon=True)
        self.camera = camera
        self.frame_queue = frame_queue
        self.vio_tracker = violation_tracker
        self.alarm_callback = alarm_callback
        self.confidence_threshold = confidence_threshold
        self._running = False

    @property
    def cam_id(self) -> str:
        return self.camera.id

    def stop(self):
        self._running = False

    def run(self):
        self._running = True
        logger.info(f"[{self.cam_id}] Violation worker started")

        while self._running:
            result = self.frame_queue.get_result(self.cam_id, timeout=1.0)
            if result is None:
                continue
            try:
                self._process(result)
            except Exception as e:
                logger.error(f"[{self.cam_id}] Violation worker error: {e}", exc_info=True)

        logger.info(f"[{self.cam_id}] Violation worker stopped")

    def _process(self, result: dict):
        persons   = result["persons"]
        ppe_items = result["ppe_items"]
        frame     = result["frame"]
        timestamp = result["timestamp"]

        # Count total persons in frame for summary
        total_persons = len(persons)

        for zone in self.camera.zones:
            # Step 1: who is in this zone?
            person_zone_map = build_person_zone_map(
                persons, [zone], self.confidence_threshold
            )
            # Filter to persons actually in this zone
            persons_in_zone = [
                p for p in persons
                if p["track_id"] in person_zone_map
                and any(z.id == zone.id for z in person_zone_map[p["track_id"]])
            ]

            if not persons_in_zone:
                continue

            # Step 2: PPE association for persons in zone
            compliance = full_association(
                persons_in_zone,
                ppe_items,
                required_ppe=zone.required_ppe,
                iou_threshold=0.10,
            )

            # Step 3: update violation timers
            non_compliant_count = 0
            for tid, info in compliance.items():
                payload = self.vio_tracker.update(
                    cam_id=self.cam_id,
                    zone_id=zone.id,
                    track_id=tid,
                    compliant=info["compliant"],
                    missing_ppe=info["absent"],
                    timestamp=timestamp,
                )
                if not info["compliant"]:
                    non_compliant_count += 1

                if payload is not None:
                    # Add correct summary totals
                    payload["summary"]["total_people"] = total_persons
                    payload["summary"]["non_compliant"] = non_compliant_count
                    # Fire alarm with an annotated evidence frame
                    evidence_frame = draw_detections(frame, persons, ppe_items, compliance)
                    self.alarm_callback(payload, evidence_frame)

    def get_timer_status(self) -> dict:
        """Return current timer elapsed times for this camera (for UI overlay)."""
        status = {}
        for zone in self.camera.zones:
            status[zone.id] = {}
        return status


# ─────────────────────────────────────────────
# Manager
# ─────────────────────────────────────────────

class ViolationWorkerManager:
    def __init__(
        self,
        cfg: AppConfig,
        frame_queue: FrameQueue,
        violation_tracker: ViolationTracker,
        alarm_callback,
    ):
        self.cfg = cfg
        self.frame_queue = frame_queue
        self.violation_tracker = violation_tracker
        self.alarm_callback = alarm_callback
        self.workers: List[ViolationWorker] = []

    def start(self):
        from config_loader import ConfigLoader
        active = ConfigLoader.active_cameras(self.cfg)
        logger.info(f"Starting {len(active)} violation worker threads ...")

        for cam in active:
            worker = ViolationWorker(
                camera=cam,
                frame_queue=self.frame_queue,
                violation_tracker=self.violation_tracker,
                alarm_callback=self.alarm_callback,
                confidence_threshold=self.cfg.model.confidence_threshold,
            )
            worker.start()
            self.workers.append(worker)
            logger.info(f"  ✓ Violation worker for [{cam.id}]")

    def stop(self):
        for w in self.workers:
            w.stop()
        for w in self.workers:
            w.join(timeout=3.0)
        logger.info("All violation workers stopped")
