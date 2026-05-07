"""
alarm_engine.py
Central alarm receiver.
  1. Receives violation payload + frame from violation workers
  2. Saves snapshot to MinIO (or local), gets URL
  3. Sends JSON to FastAPI backend
  4. Deduplication: same event_id won't be sent twice
  5. Thread-safe — called from multiple violation worker threads
"""

import json
import logging
import threading
import time
from typing import Optional

import numpy as np
import requests

logger = logging.getLogger(__name__)


class AlarmEngine:
    def __init__(self, cfg, minio_output):
        self.cfg = cfg
        self.minio = minio_output
        self._sent: set = set()           # dedup: event_ids already sent
        self._lock = threading.Lock()
        self._queue: "threading.Queue" = __import__("queue").Queue()
        self._worker_thread = threading.Thread(
            target=self._dispatch_loop, daemon=True, name="alarm-engine"
        )
        self._running = False

    def start(self):
        self._running = True
        self._worker_thread.start()
        logger.info("Alarm engine started")

    def stop(self):
        self._running = False
        self._worker_thread.join(timeout=5.0)

    def receive(self, payload: dict, frame: np.ndarray):
        """
        Called by violation workers (in their threads).
        Non-blocking — puts work on internal queue.
        """
        self._queue.put((payload, frame))

    def _dispatch_loop(self):
        while self._running or not self._queue.empty():
            try:
                item = self._queue.get(timeout=1.0)
            except Exception:
                continue
            payload, frame = item
            try:
                self._handle(payload, frame)
            except Exception as e:
                logger.error(f"Alarm dispatch error: {e}", exc_info=True)

    def _handle(self, payload: dict, frame: np.ndarray):
        event_id = payload.get("event_id", "")

        with self._lock:
            if event_id in self._sent:
                logger.debug(f"Duplicate event suppressed: {event_id}")
                return
            self._sent.add(event_id)

        # Step 1: save snapshot, get URL
        snapshot_url = self.minio.save_violation(payload, frame)
        payload["evidence"]["snapshot_url"] = snapshot_url

        # Step 2: send to backend
        self._send_to_backend(payload)

        # Step 3: log locally
        self._log_locally(payload)

    def _send_to_backend(self, payload: dict) -> bool:
        backend_url = self.cfg.backend.url
        timeout     = self.cfg.backend.timeout_seconds

        try:
            resp = requests.post(
                backend_url,
                json=payload,
                timeout=timeout,
                headers={"Content-Type": "application/json"},
            )
            if resp.status_code in (200, 201):
                logger.info(
                    f"✓ Violation sent to backend: {payload['event_id']} "
                    f"[{payload['camera_id']} / {payload['zone_id']}]"
                )
                return True
            else:
                logger.warning(f"Backend returned {resp.status_code}: {resp.text}")
                return False
        except requests.exceptions.ConnectionError:
            logger.warning(
                f"Backend not reachable ({backend_url}) — violation saved locally only"
            )
            return False
        except Exception as e:
            logger.error(f"Backend send error: {e}")
            return False

    def _log_locally(self, payload: dict):
        import os, json
        os.makedirs("violations", exist_ok=True)
        fname = f"violations/{payload['event_id']}.json"
        with open(fname, "w") as f:
            json.dump(payload, f, indent=2)
        logger.debug(f"Violation logged locally: {fname}")
