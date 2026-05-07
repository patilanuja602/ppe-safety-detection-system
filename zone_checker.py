"""
zone_checker.py
For each detected person, determines which zone(s) they are standing in.
Uses foot-point (bottom-center of bounding box) + polygon test.
Edge buffer of 20px to avoid false positives at zone boundaries.
"""

import cv2
import logging
import numpy as np
from typing import Dict, List, Optional, Tuple

from config_loader import Zone

logger = logging.getLogger(__name__)

EDGE_BUFFER_PX = 20   # ignore detections within 20px of zone boundary


def point_in_zone(
    foot_point: Tuple[int, int],
    zone: Zone,
    edge_buffer: int = EDGE_BUFFER_PX,
) -> bool:
    """
    Returns True if foot_point is strictly inside zone polygon
    (with edge buffer — points too close to boundary are excluded).
    """
    x, y = float(foot_point[0]), float(foot_point[1])
    poly = zone.polygon_np

    dist = cv2.pointPolygonTest(poly, (x, y), measureDist=True)
    # dist > edge_buffer means the point is at least 'edge_buffer' pixels inside
    return dist > edge_buffer


def check_person_zones(
    foot_point: Tuple[int, int],
    zones: List[Zone],
    edge_buffer: int = EDGE_BUFFER_PX,
) -> List[Zone]:
    """Return all zones the person is standing in."""
    return [z for z in zones if point_in_zone(foot_point, z, edge_buffer)]


def build_person_zone_map(
    persons: List[dict],
    zones: List[Zone],
    confidence_threshold: float = 0.45,
) -> Dict[int, List[Zone]]:
    """
    Returns {track_id: [Zone, ...]} for all persons.
    Skips persons below confidence_threshold.
    """
    result: Dict[int, List[Zone]] = {}
    for person in persons:
        if person["confidence"] < confidence_threshold:
            continue
        tid = person["track_id"]
        foot = person["foot_point"]
        zones_hit = check_person_zones(foot, zones)
        result[tid] = zones_hit
    return result


# ─────────────────────────────────────────────
# Visual debugging helper
# ─────────────────────────────────────────────

def draw_zones(frame: np.ndarray, zones: List[Zone], alpha: float = 0.25) -> np.ndarray:
    """Draw zone polygons on frame (semi-transparent overlay)."""
    overlay = frame.copy()
    colors = [
        (0, 255, 0), (255, 165, 0), (0, 128, 255),
        (255, 0, 255), (0, 255, 255), (255, 255, 0),
    ]
    for i, zone in enumerate(zones):
        color = colors[i % len(colors)]
        pts = zone.polygon_np.astype(np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)
        # Label
        cx = int(zone.polygon_np[:, 0].mean())
        cy = int(zone.polygon_np[:, 1].mean())
        cv2.putText(frame, zone.id, (cx, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    return frame
