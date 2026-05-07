"""
backend/main.py
FastAPI backend for the PPE violation pipeline.

Endpoints:
  POST /violations       — receive violation JSON from alarm engine
  GET  /violations       — list all stored violations (with filters)
  GET  /violations/{id}  — get a specific violation
  GET  /stats            — summary statistics
  GET  /health           — health check
"""

import json
import os
import uuid
from datetime import datetime
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(
    title="PPE Violation API",
    description="Receives and serves PPE safety violation events",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory store (replace with DB in production) ──────────────────────────
_violations: List[dict] = []
_STORE_PATH = "violations/backend_log.jsonl"
os.makedirs("violations", exist_ok=True)


# ── Models ────────────────────────────────────────────────────────────────────

class ViolationEvent(BaseModel):
    event_id: str
    timestamp: str
    camera_id: str
    zone_id: str
    track_id: Optional[int] = None
    summary: dict
    violations: dict
    missing_ppe: Optional[List[str]] = []
    evidence: dict


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "violations_received": len(_violations)}


@app.post("/violations", status_code=201)
def receive_violation(event: ViolationEvent):
    payload = event.dict()
    payload["received_at"] = datetime.utcnow().isoformat() + "Z"

    _violations.append(payload)

    # Persist to JSONL file
    with open(_STORE_PATH, "a") as f:
        f.write(json.dumps(payload) + "\n")

    print(
        f"[VIOLATION] {payload['event_id']} | "
        f"cam={payload['camera_id']} zone={payload['zone_id']} | "
        f"missing={payload.get('missing_ppe', [])}"
    )
    return {"status": "received", "event_id": payload["event_id"]}


@app.get("/violations")
def list_violations(
    camera_id: Optional[str] = Query(None),
    zone_id:   Optional[str] = Query(None),
    date:      Optional[str] = Query(None, description="YYYY-MM-DD"),
    limit:     int = Query(100, le=1000),
    offset:    int = Query(0),
):
    results = _violations

    if camera_id:
        results = [v for v in results if v["camera_id"] == camera_id]
    if zone_id:
        results = [v for v in results if v["zone_id"] == zone_id]
    if date:
        results = [v for v in results if v["timestamp"].startswith(date)]

    total = len(results)
    paged = results[offset: offset + limit]

    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "violations": list(reversed(paged)),   # newest first
    }


@app.get("/violations/{event_id}")
def get_violation(event_id: str):
    for v in _violations:
        if v["event_id"] == event_id:
            return v
    raise HTTPException(status_code=404, detail="Violation not found")


@app.get("/stats")
def stats():
    if not _violations:
        return {"total": 0}

    from collections import Counter
    cam_counts  = Counter(v["camera_id"] for v in _violations)
    zone_counts = Counter(v["zone_id"]   for v in _violations)
    ppe_missing = Counter()
    for v in _violations:
        for item in v.get("missing_ppe", []):
            ppe_missing[item] += 1

    return {
        "total": len(_violations),
        "by_camera": dict(cam_counts),
        "by_zone":   dict(zone_counts),
        "by_missing_ppe": dict(ppe_missing),
        "latest": _violations[-1]["timestamp"] if _violations else None,
    }


# ── Load persisted violations on startup ──────────────────────────────────────
@app.on_event("startup")
def load_persisted():
    global _violations
    if os.path.exists(_STORE_PATH):
        with open(_STORE_PATH) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        _violations.append(json.loads(line))
                    except Exception:
                        pass
        print(f"[Backend] Loaded {len(_violations)} persisted violations")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=False)
