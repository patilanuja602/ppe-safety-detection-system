"""
violation_tracker.py
Tracks how long each (zone_id, track_id) has been non-compliant.
Fires a violation JSON event once the timer exceeds the configured threshold.
Applies cooldown to avoid re-alarming the same person repeatedly.
"""

import time
import uuid
import logging
import threading
from datetime import datetime, timezone
from typing import Dict, Optional, Tuple

logger = logging.getLogger(__name__)

# Key for timer dict
TimerKey = Tuple[str, str, int]  # (cam_id, zone_id, track_id)


class ViolationTracker:
    """
    State machine per (cam_id, zone_id, track_id).

    States:
      - not seen → first non-compliant frame → start timer
      - timer running → still non-compliant → check if ≥ threshold
      - threshold reached → fire event (once per cooldown window)
      - compliant → reset timer
    """

    def __init__(
        self,
        threshold_seconds: float = 30.0,
        cooldown_seconds: float = 300.0,
    ):
        self.threshold = threshold_seconds
        self.cooldown = cooldown_seconds

        # Active timers: key → start_time
        self._timers: Dict[TimerKey, float] = {}
        # Fired violations: key → last_fired_time  (for cooldown)
        self._fired: Dict[TimerKey, float] = {}
        # Last known missing PPE per key (to build JSON)
        self._missing_ppe: Dict[TimerKey, list] = {}
        self._lock = threading.Lock()

    def update(
        self,
        cam_id: str,
        zone_id: str,
        track_id: int,
        compliant: bool,
        missing_ppe: list,
        timestamp: float,
    ) -> Optional[dict]:
        """
        Call once per frame per person per zone.
        Returns a violation payload dict if a violation fires, else None.
        """
        key: TimerKey = (cam_id, zone_id, track_id)

        with self._lock:
            if compliant:
                # Reset timer on compliance
                self._timers.pop(key, None)
                return None

            # Non-compliant — update missing PPE record
            self._missing_ppe[key] = missing_ppe

            now = time.time()

            # Start timer if not already running
            if key not in self._timers:
                self._timers[key] = now
                return None

            elapsed = now - self._timers[key]

            if elapsed < self.threshold:
                return None

            # Threshold reached — check cooldown
            last_fired = self._fired.get(key, 0.0)
            if now - last_fired < self.cooldown:
                return None

            # FIRE violation
            self._fired[key] = now
            payload = self._build_payload(cam_id, zone_id, track_id, missing_ppe, timestamp)
            logger.warning(
                f"VIOLATION FIRED [{cam_id}] zone={zone_id} "
                f"track={track_id} missing={missing_ppe} elapsed={elapsed:.1f}s"
            )
            return payload

    def reset(self, cam_id: str, zone_id: str, track_id: int):
        """Manually reset a timer (e.g. when track disappears)."""
        key: TimerKey = (cam_id, zone_id, track_id)
        with self._lock:
            self._timers.pop(key, None)

    def timer_elapsed(self, cam_id: str, zone_id: str, track_id: int) -> float:
        """How long has this person been non-compliant? (seconds, 0 if not tracked)"""
        key: TimerKey = (cam_id, zone_id, track_id)
        with self._lock:
            start = self._timers.get(key)
            return time.time() - start if start else 0.0

    # ── Payload builder ───────────────────────────────────────────────────────

    @staticmethod
    def _build_payload(
        cam_id: str,
        zone_id: str,
        track_id: int,
        missing_ppe: list,
        timestamp: float,
    ) -> dict:
        iso_ts = datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%S.000Z"
        )
        event_id = f"evt_{cam_id}_{int(timestamp)}"

        violations = {
            "no_helmet": int("helmet" in missing_ppe),
            "no_vest":   int("vest"   in missing_ppe),
            "no_gloves": int("gloves" in missing_ppe),
            "no_shoes":  int("shoes"  in missing_ppe),
        }

        return {
            "event_id":   event_id,
            "timestamp":  iso_ts,
            "camera_id":  cam_id,
            "zone_id":    zone_id,
            "track_id":   track_id,
            "summary": {
                "total_people":   1,   # refined by caller if needed
                "non_compliant":  1,
            },
            "violations":  violations,
            "missing_ppe": missing_ppe,
            "evidence": {
                "snapshot_url": "",   # filled by minio_output after upload
            },
        }

    # ── Housekeeping ─────────────────────────────────────────────────────────

    def prune_stale(self, max_age_seconds: float = 120.0):
        """Remove timer entries for tracks not seen recently."""
        now = time.time()
        with self._lock:
            stale = [
                k for k, t in self._timers.items()
                if now - t > max_age_seconds
            ]
            for k in stale:
                del self._timers[k]
