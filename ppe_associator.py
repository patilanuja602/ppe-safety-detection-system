"""
ppe_associator.py
Associates PPE items (helmet, vest, shoes) to tracked persons
using bounding box overlap (IoU / containment).
Returns per-person: which PPE is present and which is missing.
"""

import logging
from typing import Dict, List, Set, Tuple

logger = logging.getLogger(__name__)

# Map model class names → canonical PPE names used in config.yaml
# Update this dict if you replace best.pt with a different model
MODEL_CLASS_TO_PPE = {
    "helmet":      "helmet",
    "hardhat":     "helmet",
    "vest":        "vest",
    "safety vest": "vest",
    "safety_vest": "vest",
    "safety-vest": "vest",
    "shoes":       "shoes",
    "shoe":        "shoes",
    "gloves":      "gloves",
    "glove":       "gloves",
    "goggles":     "goggles",
    "mask":        "mask",
    "white_shirt": "white_shirt",
    # Add new mappings here when you swap the model
}

# PPE items that count as protective equipment (exclude 'person', etc.)
PPE_CLASSES: Set[str] = {
    "helmet", "vest", "shoes", "gloves", "goggles", "mask", "white_shirt"
}


def _iou(box_a: List[int], box_b: List[int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / max(area_a + area_b - inter, 1)


def _vertical_overlap_ratio(person_box: List[int], ppe_box: List[int]) -> float:
    """
    What fraction of the PPE item's height overlaps with the person box vertically?
    Useful for shoes (bottom region) and helmets (top region).
    """
    _, py1, _, py2 = person_box
    _, qy1, _, qy2 = ppe_box
    iy1 = max(py1, qy1)
    iy2 = min(py2, qy2)
    overlap = max(0, iy2 - iy1)
    ppe_height = max(qy2 - qy1, 1)
    return overlap / ppe_height


def associate_ppe_to_persons(
    persons: List[dict],
    ppe_items: List[dict],
    iou_threshold: float = 0.1,
) -> Dict[int, dict]:
    """
    For each tracked person, find which PPE items overlap with their bounding box.

    Returns:
        {
          track_id: {
            "present":  ["helmet", "vest"],
            "absent":   []               # filled later by check_compliance
          }
        }
    """
    associations: Dict[int, dict] = {}

    for person in persons:
        tid = person["track_id"]
        p_box = person["box"]
        found_ppe: Set[str] = set()

        for ppe in ppe_items:
            cls = MODEL_CLASS_TO_PPE.get(ppe["class_name"])
            if cls is None or cls not in PPE_CLASSES:
                continue

            iou = _iou(p_box, ppe["box"])
            if iou >= iou_threshold:
                found_ppe.add(cls)
            else:
                # Looser check: if the PPE center is inside the person box
                ppe_cx = (ppe["box"][0] + ppe["box"][2]) // 2
                ppe_cy = (ppe["box"][1] + ppe["box"][3]) // 2
                if (p_box[0] <= ppe_cx <= p_box[2]) and (p_box[1] <= ppe_cy <= p_box[3]):
                    found_ppe.add(cls)

        associations[tid] = {
            "present": list(found_ppe),
            "absent":  [],   # will be filled by check_compliance
        }

    return associations


def check_compliance(
    associations: Dict[int, dict],
    required_ppe: List[str],
) -> Dict[int, dict]:
    """
    Compare what each person is wearing vs what's required.
    Fills in the 'absent' list and adds 'compliant' bool.

    Returns updated associations dict.
    """
    for tid, info in associations.items():
        present = set(info["present"])
        required = set(required_ppe)
        missing = required - present
        info["absent"] = list(missing)
        info["compliant"] = len(missing) == 0
        info["required"] = required_ppe
    return associations


def full_association(
    persons: List[dict],
    ppe_items: List[dict],
    required_ppe: List[str],
    iou_threshold: float = 0.1,
) -> Dict[int, dict]:
    """
    Convenience: associate + check compliance in one call.
    Returns {track_id: {present, absent, compliant, required}}
    """
    assoc = associate_ppe_to_persons(persons, ppe_items, iou_threshold)
    return check_compliance(assoc, required_ppe)
