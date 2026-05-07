# PPE Safety Monitoring Pipeline

Complete pipeline for real-time PPE detection from CCTV feeds.  
**Stack:** YOLO v8 + ByteTrack | FastAPI | Streamlit | MinIO | Ubuntu 22.04

---

## Folder Structure

```
ppe_project/
├── config.yaml              ← Phase 1: All camera & PPE settings
├── config_loader.py         ← Phase 1: Config loader with hot reload
├── frame_queue.py           ← Phase 2: Shared thread-safe queues
├── camera_reader.py         ← Phase 2: One thread per camera
├── model_worker.py          ← Phase 3: YOLO + ByteTrack (30s re-ID)
├── zone_checker.py          ← Phase 4: Foot-point polygon test
├── ppe_associator.py        ← Phase 4: PPE ↔ person overlap
├── violation_tracker.py     ← Phase 4: 30-second violation timer
├── violation_worker.py      ← Phase 4: Per-camera worker thread
├── alarm_engine.py          ← Phase 5: Dedup + send to backend
├── minio_output.py          ← Phase 5: Snapshot storage
├── run_pipeline.py          ← Main entry point (all phases)
├── backend/
│   └── main.py              ← FastAPI: receive & serve violation JSONs
├── dashboard/
│   └── app.py               ← Streamlit CCTV monitor UI
├── requirements.txt
├── setup.sh
└── README.md
```

---

## Quick Start

### Step 1 — Copy project files

```bash
cp -r ppe_project/ ~/Downloads/ppe_project_c/ppe/
cd ~/Downloads/ppe_project_c/ppe/
```

### Step 2 — Run setup (creates venv, installs packages, downloads MinIO)

```bash
bash setup.sh
```

### Step 3 — Activate virtual environment

```bash
source ~/Downloads/ppe_project_c/ppe/venv/bin/activate
```

### Step 4 — Start MinIO (optional but recommended)

```bash
bash ~/minio/start_minio.sh
# Console: http://localhost:9001   Login: minioadmin / minioadmin
```

### Step 5 — Start FastAPI backend

```bash
cd ~/Downloads/ppe_project_c/ppe/
uvicorn backend.main:app --host 0.0.0.0 --port 8000
# API docs: http://localhost:8000/docs
```

### Step 6 — Start pipeline

```bash
cd ~/Downloads/ppe_project_c/ppe/
python run_pipeline.py
```

### Step 7 — Start dashboard

```bash
cd ~/Downloads/ppe_project_c/ppe/
streamlit run dashboard/app.py
# Opens: http://localhost:8501
```

---

## Video Files Required

Place these in `~/Downloads/ppe_project_c/ppe/videos/`:

```
video1.mp4
video2.mp4
video3.mp4
video4.mp4
video5.mp4
video6.mp4
```

Each is treated as a separate live CCTV camera feed (looped continuously).

---

## Your Model Classes

`best.pt` classes detected and used:

| Class ID | Name        | Role          |
|----------|-------------|---------------|
| 0        | shoes       | PPE item      |
| 1        | white_shirt | PPE item      |
| 2        | helmet      | PPE item      |
| 3        | person      | Person anchor |
| 4        | vest        | PPE item      |

**To swap the model:** Replace `best.pt` with your new model. Update `MODEL_CLASS_TO_PPE` in `ppe_associator.py` to map new class names → canonical PPE names. The rest of the pipeline needs no changes.

---

## Violation JSON Format

Generated when a person is non-compliant for **> 30 seconds**:

```json
{
  "event_id": "evt_cam_01_1714123456",
  "timestamp": "2026-04-23T10:30:00.000Z",
  "camera_id": "cam_01",
  "zone_id": "zone_a",
  "track_id": 7,
  "summary": {
    "total_people": 5,
    "non_compliant": 1
  },
  "violations": {
    "no_helmet": 1,
    "no_vest": 0,
    "no_gloves": 0,
    "no_shoes": 0
  },
  "missing_ppe": ["helmet"],
  "evidence": {
    "snapshot_url": "http://localhost:9000/ppe-violations/cam_01/2026-04-23/..."
  }
}
```

---

## ByteTrack Re-ID Window

- Person disappears from frame → track goes into 30-second memory
- If person reappears within 30s with overlapping bounding box → **old track_id reused**
- If person reappears after 30s → new track_id assigned (violation timer resets)
- Configured in `config.yaml` under `bytetrack.reid_window_seconds`

---

## Dashboard Features

- **CCTV Grid:** All 6 cameras displayed simultaneously (3×2 grid)
- **Single Camera View:** Click any camera → full-size feed + config panel
- **PPE Selector:** Choose required PPE per zone → auto-saved to `config.yaml`
- **Toggle Cameras:** Enable/disable any camera instantly
- **Violation Log:** View recent violations with JSON details

---

## Backend API

```
GET  /health          → pipeline status
POST /violations      → receive violation (used by alarm_engine)
GET  /violations      → list violations (filter by cam/zone/date)
GET  /violations/{id} → get specific event
GET  /stats           → summary counts
```

Swagger UI: `http://localhost:8000/docs`

---

## Troubleshooting

**Model not loading:**
```bash
# Test model directly
python3 -c "from ultralytics import YOLO; m=YOLO('best.pt'); print(m.names)"
```

**No frames from camera:**
```bash
# Test video reading
python3 -c "import cv2; cap=cv2.VideoCapture('videos/video1.mp4'); print(cap.isOpened())"
```

**Backend not receiving violations:**
- Check backend is running on port 8000
- Check `config.yaml` backend URL matches
- Violations are also saved locally to `violations/` folder

**MinIO not available:**
- Pipeline falls back to saving snapshots in `violations/cam_id/date/` folder
- MinIO is optional — pipeline runs fine without it
