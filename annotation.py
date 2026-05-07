"""
Drawing helpers for evidence snapshots.
"""

import cv2
import numpy as np


PERSON_COLOR = (0, 180, 255)
PPE_COLOR = (60, 220, 60)
MISSING_COLOR = (0, 0, 255)
TEXT_BG = (20, 20, 20)
TEXT_FG = (255, 255, 255)


def _draw_label(frame: np.ndarray, text: str, x: int, y: int, color) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.48
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    y = max(y, th + baseline + 4)
    cv2.rectangle(frame, (x, y - th - baseline - 5), (x + tw + 6, y + 3), TEXT_BG, -1)
    cv2.putText(frame, text, (x + 3, y - baseline - 1), font, scale, TEXT_FG, thickness, cv2.LINE_AA)
    cv2.rectangle(frame, (x, y - th - baseline - 5), (x + tw + 6, y + 3), color, 1)


def draw_detections(
    frame: np.ndarray,
    persons: list,
    ppe_items: list,
    compliance: dict | None = None,
) -> np.ndarray:
    """
    Return a copy of frame with person/PPE boxes and ByteTrack IDs.
    """
    out = frame.copy()
    compliance = compliance or {}

    for person in persons:
        x1, y1, x2, y2 = person["box"]
        tid = person.get("track_id", -1)
        conf = person.get("confidence", 0.0)
        info = compliance.get(tid, {})
        missing = info.get("absent", [])
        compliant = info.get("compliant")
        color = PPE_COLOR if compliant is True else MISSING_COLOR if compliant is False else PERSON_COLOR
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        label = f"person ID:{tid} {conf:.2f}"
        if missing:
            label += " missing:" + ",".join(missing)
        _draw_label(out, label, x1, y1 - 8, color)

    for item in ppe_items:
        x1, y1, x2, y2 = item["box"]
        cls = item.get("class_name", "ppe")
        conf = item.get("confidence", 0.0)
        cv2.rectangle(out, (x1, y1), (x2, y2), PPE_COLOR, 2)
        _draw_label(out, f"{cls} {conf:.2f}", x1, y1 - 8, PPE_COLOR)

    return out
