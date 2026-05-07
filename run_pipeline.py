"""
run_pipeline.py
Main entry point. Starts all pipeline threads in order:
  Phase 1 → Config loader (hot reload)
  Phase 2 → Camera reader threads
  Phase 3 → Model worker threads (YOLO + ByteTrack)
  Phase 4 → Violation worker threads (zone + PPE + timer)
  Phase 5 → MinIO output + Alarm engine → FastAPI backend

Run this with:
  python run_pipeline.py

Then open the Streamlit dashboard separately:
  streamlit run dashboard/app.py
"""

import logging
import signal
import sys
import time
import os

os.makedirs(".cache/matplotlib", exist_ok=True)
os.makedirs(".cache/ultralytics", exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", os.path.abspath(".cache/matplotlib"))
os.environ.setdefault("YOLO_CONFIG_DIR", os.path.abspath(".cache/ultralytics"))

# ── Logging ───────────────────────────────────────────────────────────────────
os.makedirs("logs", exist_ok=True)
os.makedirs("violations", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/pipeline.log"),
    ],
)
logger = logging.getLogger("pipeline")


def main():
    logger.info("=" * 60)
    logger.info("  PPE Safety Pipeline  —  Starting up")
    logger.info("=" * 60)

    # ── Phase 1: Config ──────────────────────────────────────────────
    from config_loader import get_config_loader, ConfigLoader
    config_path = os.environ.get("PPE_CONFIG", "config.yaml")
    logger.info(f"Using config: {config_path}")
    loader = get_config_loader(config_path)
    cfg = loader.get()
    active_cameras = ConfigLoader.active_cameras(cfg)
    logger.info(f"Phase 1 ✓  Config loaded — {len(active_cameras)} active cameras")

    # ── Phase 2: Frame Queue + Camera Readers ────────────────────────
    from frame_queue import FrameQueue
    from camera_reader import CameraManager

    fq = FrameQueue(num_cameras=len(active_cameras))
    # Register all cameras
    for cam in active_cameras:
        fq.register_camera(cam.id)

    cam_mgr = CameraManager(cfg, fq)
    cam_mgr.start()
    logger.info(f"Phase 2 ✓  {len(active_cameras)} camera reader threads started")
    time.sleep(1)   # give cameras a moment to start buffering

    # ── Phase 3: Model Workers ────────────────────────────────────────
    from model_worker import ModelWorkerManager

    model_mgr = ModelWorkerManager(cfg, fq)
    model_mgr.start()
    logger.info(f"Phase 3 ✓  {len(active_cameras)} model worker threads started")
    time.sleep(2)   # wait for models to load

    # ── Phase 4: Violation Tracker + Workers ─────────────────────────
    from violation_tracker import ViolationTracker
    from violation_worker import ViolationWorkerManager
    from minio_output import MinioOutput
    from alarm_engine import AlarmEngine

    vio_tracker = ViolationTracker(
        threshold_seconds=cfg.violation.timer_threshold_seconds,
        cooldown_seconds=cfg.violation.cooldown_seconds,
    )

    # ── Phase 5: MinIO + Alarm Engine ────────────────────────────────
    minio = MinioOutput(cfg)
    alarm = AlarmEngine(cfg, minio)
    alarm.start()
    logger.info(f"Phase 5 ✓  Alarm engine started (MinIO: {minio.is_connected()})")

    # Violation workers use alarm.receive as callback
    vio_mgr = ViolationWorkerManager(
        cfg=cfg,
        frame_queue=fq,
        violation_tracker=vio_tracker,
        alarm_callback=alarm.receive,
    )
    vio_mgr.start()
    logger.info(f"Phase 4 ✓  {len(active_cameras)} violation worker threads started")

    logger.info("=" * 60)
    logger.info("  All phases running. Press Ctrl+C to stop.")
    logger.info(f"  Dashboard: streamlit run dashboard/app.py")
    logger.info(f"  Backend  : uvicorn backend.main:app --port 8000")
    logger.info("=" * 60)

    # ── Graceful shutdown ─────────────────────────────────────────────
    def shutdown(sig, frame):
        logger.info("\nShutting down pipeline ...")
        cam_mgr.stop()
        model_mgr.stop()
        vio_mgr.stop()
        alarm.stop()
        loader.stop_watch()
        logger.info("Pipeline stopped cleanly.")
        sys.exit(0)

    signal.signal(signal.SIGINT,  shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # ── Status loop ───────────────────────────────────────────────────
    while True:
        time.sleep(15)
        stats = fq.stats()
        cam_status = cam_mgr.status()
        model_status = model_mgr.status()
        logger.info(
            f"[STATUS] queues={stats} | "
            f"readers={cam_status} | "
            f"models={model_status}"
        )
        vio_tracker.prune_stale()


if __name__ == "__main__":
    main()
