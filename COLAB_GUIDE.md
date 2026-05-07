# Colab Quick Start

Upload `ppe_project_colab_gpu.zip` to Google Colab, then run:

```python
from google.colab import files
files.upload()
```

Unzip and install:

```bash
!unzip -q ppe_project_colab_gpu.zip
%cd ppe_project
!pip install -r requirements.txt
```

Confirm GPU:

```python
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")
```

Run a model sanity check:

```python
from ultralytics import YOLO
model = YOLO("models/hexmon_yolov8m_ppe.pt")
print(model.names)
```

Run the pipeline:

```bash
!PPE_CONFIG=config_colab.yaml python run_pipeline.py
```

For a visual dashboard in Colab, run these in separate cells.

Start the backend without blocking the notebook:

```python
import os, subprocess

env = os.environ.copy()
env["PPE_CONFIG"] = "config_colab.yaml"

backend_log = open("backend_colab.log", "w")
backend_proc = subprocess.Popen(
    ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"],
    env=env,
    stdout=backend_log,
    stderr=subprocess.STDOUT,
)
print("Backend started on port 8000")
```

Start the GPU pipeline without blocking the notebook:

```python
pipeline_log = open("pipeline_colab.log", "w")
pipeline_proc = subprocess.Popen(
    ["python", "run_pipeline.py"],
    env=env,
    stdout=pipeline_log,
    stderr=subprocess.STDOUT,
)
print("Pipeline started")
```

Check the pipeline log once. Do not use `tail -f` unless you want the cell to keep running forever.

```bash
!tail -80 pipeline_colab.log
```

Start Streamlit without blocking the notebook:

```python
streamlit_log = open("streamlit.log", "w")
streamlit_proc = subprocess.Popen(
    [
        "streamlit", "run", "dashboard/app.py",
        "--server.port", "8501",
        "--server.address", "0.0.0.0",
        "--server.headless", "true",
    ],
    env=env,
    stdout=streamlit_log,
    stderr=subprocess.STDOUT,
)
print("Streamlit started on port 8501")
```

Open the Streamlit dashboard with Colab's port viewer:

```python
from google.colab import output
output.serve_kernel_port_as_window(8501)
```

If the window does not open, run:

```python
from google.colab import output
output.serve_kernel_port_as_iframe(8501, width="100%", height=900)
```

Stop background processes when finished:

```python
for proc in [pipeline_proc, streamlit_proc, backend_proc]:
    proc.terminate()
```

Notes:
- `config.yaml` is CPU-safe for local laptop runs.
- `config_colab.yaml` is GPU-oriented and uses `fps_limit: 8`, `imgsz: 640`.
- The package includes one small sample video at `videos/video2.mp4`.
- If logs show `device=0` and `half=True`, CUDA/GPU is working.
- The dashboard shows latest annotated pipeline frames when `runtime/latest/cam_02.jpg` exists.
- `MinIO not available` is okay in Colab; snapshots will save locally.
- If CPU is too slow locally, keep `imgsz: 512` or try `imgsz: 416`.
