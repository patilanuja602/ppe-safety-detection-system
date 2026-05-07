"""
dashboard/app.py
Streamlit CCTV Monitor UI

Features:
  - 6-grid CCTV feed (all cameras simultaneously, like a real monitor)
  - Click a camera → opens fullscreen view
  - Select PPE requirements per camera zone → saved to config.yaml
  - Live violation log panel
  - Toggle cameras on/off
  - Manual switch between "CCTV Grid" mode and "Single Camera" mode
"""

import sys
import os
import time
import json
import threading
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
import streamlit as st
import requests

from config_loader import get_config_loader, ConfigLoader

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PPE Safety Monitor",
    page_icon="🦺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ─────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_PATH  = os.environ.get("PPE_CONFIG", str(PROJECT_ROOT / "config.yaml"))
BACKEND_URL  = os.environ.get("PPE_BACKEND_URL", "http://localhost:8000")
LATEST_DIR   = PROJECT_ROOT / "runtime" / "latest"
REFRESH_MS   = 200    # UI refresh rate
PPE_OPTIONS  = ["helmet", "vest", "shoes", "white_shirt"]

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .cctv-label {
    background: rgba(0,0,0,0.7);
    color: white;
    font-size: 12px;
    padding: 2px 6px;
    border-radius: 3px;
    font-family: monospace;
  }
  .violation-card {
    background: #1a1a2e;
    border-left: 4px solid #e94560;
    padding: 10px;
    margin: 5px 0;
    border-radius: 4px;
    color: white;
    font-size: 13px;
  }
  .status-ok  { color: #00ff88; }
  .status-bad { color: #ff4444; }
  .stButton button {
    width: 100%;
  }
</style>
""", unsafe_allow_html=True)


# ── Session state ─────────────────────────────────────────────────────────────
if "selected_cam" not in st.session_state:
    st.session_state.selected_cam = None
if "view_mode" not in st.session_state:
    st.session_state.view_mode = "grid"   # "grid" | "single"
if "pipeline_started" not in st.session_state:
    st.session_state.pipeline_started = False


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_config():
    loader = get_config_loader(CONFIG_PATH)
    return loader.get()

def get_loader():
    return get_config_loader(CONFIG_PATH)

def read_frame_from_video(source: str) -> np.ndarray:
    """Read a single fresh frame from a video file / RTSP."""
    cap = cv2.VideoCapture(source)
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        cv2.putText(frame, "No Signal", (220, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    else:
        frame = cv2.resize(frame, (640, 360))
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

def read_latest_annotated_frame(cam_id: str) -> np.ndarray | None:
    """Read the latest annotated frame written by the pipeline, if available."""
    path = LATEST_DIR / f"{cam_id}.jpg"
    if not path.exists():
        return None
    frame = cv2.imread(str(path))
    if frame is None:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

def camera_frame(cam) -> np.ndarray:
    annotated = read_latest_annotated_frame(cam.id)
    if annotated is not None:
        return annotated
    return read_frame_from_video(cam.source)

def overlay_label(img: np.ndarray, text: str, color=(0,255,0)) -> np.ndarray:
    """Overlay camera label on frame."""
    out = img.copy()
    cv2.rectangle(out, (0, 0), (len(text)*9+12, 22), (0,0,0), -1)
    cv2.putText(out, text, (6, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return out

def fetch_violations(limit=20):
    try:
        r = requests.get(f"{BACKEND_URL}/violations?limit={limit}", timeout=2)
        return r.json().get("violations", [])
    except Exception:
        return []

def fetch_stats():
    try:
        r = requests.get(f"{BACKEND_URL}/stats", timeout=2)
        return r.json()
    except Exception:
        return {}


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar(cfg):
    loader = get_loader()

    with st.sidebar:
        st.title("🦺 PPE Monitor")
        st.divider()

        # View mode toggle
        view = st.radio("View Mode", ["CCTV Grid (6)", "Single Camera"],
                        index=0 if st.session_state.view_mode == "grid" else 1)
        st.session_state.view_mode = "grid" if view.startswith("CCTV") else "single"

        st.divider()

        # Camera list with toggle
        st.subheader("📷 Cameras")
        for cam in cfg.cameras:
            col1, col2 = st.columns([3, 1])
            with col1:
                if st.button(f"{'🟢' if cam.active else '🔴'} {cam.name}",
                             key=f"cam_btn_{cam.id}",
                             use_container_width=True):
                    st.session_state.selected_cam = cam.id
                    st.session_state.view_mode = "single"
            with col2:
                active = st.checkbox("", value=cam.active, key=f"active_{cam.id}",
                                     label_visibility="collapsed")
                if active != cam.active:
                    loader.set_camera_active(cam.id, active)
                    st.rerun()

        st.divider()

        # Stats from backend
        st.subheader("📊 Stats")
        stats = fetch_stats()
        st.metric("Total Violations", stats.get("total", "—"))
        if stats.get("by_missing_ppe"):
            for ppe, cnt in stats["by_missing_ppe"].items():
                st.write(f"  🔴 No {ppe}: **{cnt}**")

        st.divider()
        st.caption("Pipeline: Phase 1-5 | FastAPI backend")


# ── Camera config panel ───────────────────────────────────────────────────────

def render_camera_config(cam, cfg):
    loader = get_loader()
    st.subheader(f"⚙️ Configure: {cam.name}")

    for zone in cam.zones:
        st.write(f"**Zone: {zone.name}**")
        selected_ppe = st.multiselect(
            f"Required PPE for {zone.id}",
            options=PPE_OPTIONS,
            default=zone.required_ppe,
            key=f"ppe_{cam.id}_{zone.id}",
        )
        if st.button(f"💾 Save PPE for {zone.id}", key=f"save_{cam.id}_{zone.id}"):
            loader.set_camera_ppe(cam.id, zone.id, selected_ppe)
            st.success(f"Saved: {selected_ppe}")
            st.rerun()

    st.divider()
    st.write("**Zone polygon** (edit config.yaml directly for custom polygon)")
    for zone in cam.zones:
        st.code(f"zone: {zone.id}\npolygon: {zone.polygon}")


# ── CCTV Grid View ────────────────────────────────────────────────────────────

def render_cctv_grid(cfg):
    st.subheader("🎥 CCTV Monitor — Live Feed")
    active_cams = [c for c in cfg.cameras if c.active]

    if not active_cams:
        st.warning("No active cameras. Enable cameras in the sidebar.")
        return

    # Build 3×2 grid
    rows = [active_cams[i:i+3] for i in range(0, len(active_cams), 3)]

    for row in rows:
        cols = st.columns(len(row))
        for col, cam in zip(cols, row):
            with col:
                frame = camera_frame(cam)
                frame = overlay_label(frame, f"[{cam.id}] {cam.name}")
                st.image(frame, use_column_width=True, caption=cam.name)
                if st.button(f"🔍 Select", key=f"sel_{cam.id}"):
                    st.session_state.selected_cam = cam.id
                    st.session_state.view_mode = "single"
                    st.rerun()


# ── Single Camera View ────────────────────────────────────────────────────────

def render_single_camera(cfg):
    cam_id = st.session_state.selected_cam
    cam = next((c for c in cfg.cameras if c.id == cam_id), None)

    if cam is None:
        st.info("Select a camera from the sidebar")
        return

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader(f"📷 {cam.name}")
        frame = camera_frame(cam)
        frame = overlay_label(frame, f"[{cam.id}] {cam.name}", color=(0,255,0))
        st.image(frame, use_column_width=True)

        if st.button("◀ Back to Grid"):
            st.session_state.view_mode = "grid"
            st.rerun()

    with col2:
        render_camera_config(cam, cfg)

    # Recent violations for this camera
    st.divider()
    st.subheader(f"🚨 Recent Violations — {cam.id}")
    violations = fetch_violations(limit=50)
    cam_vios = [v for v in violations if v.get("camera_id") == cam_id]

    if not cam_vios:
        st.info("No violations recorded for this camera yet.")
    else:
        for v in cam_vios[:10]:
            with st.container():
                st.markdown(
                    f"""<div class='violation-card'>
                    <b>🆔 {v['event_id']}</b><br>
                    📅 {v['timestamp']}<br>
                    📍 Zone: {v['zone_id']}<br>
                    ❌ Missing: {', '.join(v.get('missing_ppe', []))}<br>
                    👥 People: {v['summary'].get('total_people','-')} | 
                    Non-compliant: {v['summary'].get('non_compliant','-')}
                    </div>""",
                    unsafe_allow_html=True,
                )


# ── Violation Log Panel ───────────────────────────────────────────────────────

def render_violation_log():
    st.subheader("🚨 Violation Log")
    violations = fetch_violations(limit=30)

    if not violations:
        st.info("No violations yet — pipeline is monitoring ...")
        return

    for v in violations[:15]:
        with st.expander(
            f"[{v['camera_id']}] {v['zone_id']} — {v['timestamp'][:19]}",
            expanded=False,
        ):
            st.json(v)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    cfg = load_config()
    render_sidebar(cfg)

    # Main content area
    if st.session_state.view_mode == "grid":
        tab1, tab2 = st.tabs(["📺 Live Feed", "🚨 Violations"])
        with tab1:
            render_cctv_grid(cfg)
        with tab2:
            render_violation_log()
    else:
        render_single_camera(cfg)

    # Auto-refresh
    time.sleep(REFRESH_MS / 1000)
    st.rerun()


if __name__ == "__main__":
    main()
