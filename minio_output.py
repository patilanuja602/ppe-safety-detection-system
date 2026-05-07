"""
minio_output.py
Saves violation snapshots (JPEG) and metadata (JSON) to MinIO.
Folder structure: ppe-violations / cam_id / YYYY-MM-DD / HH-MM-SS_trackid.jpg
Returns the public URL so it can be added to the violation payload.
"""

import cv2
import json
import logging
import threading
import time
from datetime import datetime, timezone
from io import BytesIO
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class MinioOutput:
    def __init__(self, cfg):
        self.cfg = cfg.minio
        self._client = None
        self._lock = threading.Lock()
        self._connected = False
        self._connect()

    def _connect(self):
        try:
            from minio import Minio
            self._client = Minio(
                self.cfg.endpoint,
                access_key=self.cfg.access_key,
                secret_key=self.cfg.secret_key,
                secure=self.cfg.secure,
            )
            # Create bucket if it doesn't exist
            if not self._client.bucket_exists(self.cfg.bucket):
                self._client.make_bucket(self.cfg.bucket)
                logger.info(f"Created MinIO bucket: {self.cfg.bucket}")
            else:
                logger.info(f"MinIO bucket exists: {self.cfg.bucket}")
            self._connected = True
        except Exception as e:
            logger.warning(f"MinIO not available: {e} — snapshots will be saved locally")
            self._connected = False

    def save_violation(
        self,
        payload: dict,
        frame: np.ndarray,
    ) -> str:
        """
        Save JPEG snapshot + JSON metadata.
        Returns snapshot URL (MinIO or local path).
        """
        ts = datetime.fromisoformat(payload["timestamp"].replace("Z", "+00:00"))
        cam_id  = payload["camera_id"]
        zone_id = payload["zone_id"]
        track_id = payload.get("track_id", "unknown")

        date_str = ts.strftime("%Y-%m-%d")
        time_str = ts.strftime("%H-%M-%S")
        base_name = f"{time_str}_{zone_id}_track{track_id}"
        img_key  = f"{cam_id}/{date_str}/{base_name}.jpg"
        json_key = f"{cam_id}/{date_str}/{base_name}.json"

        if self._connected:
            url = self._save_to_minio(frame, payload, img_key, json_key)
        else:
            url = self._save_to_local(frame, payload, cam_id, date_str, base_name)

        return url

    def _save_to_minio(
        self, frame: np.ndarray, payload: dict, img_key: str, json_key: str
    ) -> str:
        try:
            # Encode frame to JPEG bytes
            _, img_bytes = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            img_data = BytesIO(img_bytes.tobytes())

            self._client.put_object(
                self.cfg.bucket, img_key,
                img_data, len(img_bytes),
                content_type="image/jpeg",
            )

            # JSON metadata
            json_bytes = json.dumps(payload, indent=2).encode("utf-8")
            self._client.put_object(
                self.cfg.bucket, json_key,
                BytesIO(json_bytes), len(json_bytes),
                content_type="application/json",
            )

            url = f"http://{self.cfg.endpoint}/{self.cfg.bucket}/{img_key}"
            logger.info(f"Saved violation to MinIO: {url}")
            return url

        except Exception as e:
            logger.error(f"MinIO upload failed: {e}")
            return ""

    def _save_to_local(
        self, frame: np.ndarray, payload: dict, cam_id: str, date_str: str, base_name: str
    ) -> str:
        import os
        out_dir = f"violations/{cam_id}/{date_str}"
        os.makedirs(out_dir, exist_ok=True)

        img_path  = f"{out_dir}/{base_name}.jpg"
        json_path = f"{out_dir}/{base_name}.json"

        cv2.imwrite(img_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        with open(json_path, "w") as f:
            json.dump(payload, f, indent=2)

        logger.info(f"Saved violation locally: {img_path}")
        return img_path

    def is_connected(self) -> bool:
        return self._connected
