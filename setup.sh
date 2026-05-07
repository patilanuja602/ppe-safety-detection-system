#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# PPE Safety Pipeline — Setup Script
# Ubuntu 22.04 | Python 3.10.12 | CPU-only
# Usage: bash setup.sh
# ─────────────────────────────────────────────────────────────────────────────

set -e
echo "============================================="
echo "  PPE Safety Pipeline — Environment Setup"
echo "============================================="

PROJECT_DIR="$HOME/Downloads/ppe_project_c/ppe"
VENV_DIR="$PROJECT_DIR/venv"

# ── 1. System deps ─────────────────────────────────────────────────────────
echo "[1/6] Installing system packages ..."
sudo apt-get update -qq
sudo apt-get install -y -qq \
    python3.10 python3.10-venv python3-pip \
    libgl1-mesa-glx libglib2.0-0 \
    wget curl unzip

# ── 2. Python venv ─────────────────────────────────────────────────────────
echo "[2/6] Creating Python virtual environment ..."
python3.10 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

pip install --upgrade pip --quiet

# ── 3. Python packages ─────────────────────────────────────────────────────
echo "[3/6] Installing Python packages ..."
pip install -r "$PROJECT_DIR/requirements.txt" --quiet

# ── 4. Download ByteTrack config ────────────────────────────────────────────
echo "[4/6] Ensuring bytetrack.yaml is present ..."
BYTETRACK_YAML="$PROJECT_DIR/bytetrack.yaml"
if [ ! -f "$BYTETRACK_YAML" ]; then
    # ultralytics includes it, but just in case:
    python3 -c "
from ultralytics.cfg import get_cfg
import shutil, os
src = os.path.join(os.path.dirname(__import__('ultralytics').__file__), 'cfg', 'trackers', 'bytetrack.yaml')
if os.path.exists(src):
    shutil.copy(src, '$BYTETRACK_YAML')
    print('Copied bytetrack.yaml')
else:
    print('bytetrack.yaml already managed by ultralytics')
"
fi

# ── 5. MinIO server setup ───────────────────────────────────────────────────
echo "[5/6] Setting up MinIO ..."
MINIO_DIR="$HOME/minio"
mkdir -p "$MINIO_DIR/data"

if [ ! -f "$MINIO_DIR/minio" ]; then
    echo "  Downloading MinIO server ..."
    wget -q "https://dl.min.io/server/minio/release/linux-amd64/minio" \
         -O "$MINIO_DIR/minio"
    chmod +x "$MINIO_DIR/minio"
    echo "  MinIO downloaded to $MINIO_DIR/minio"
else
    echo "  MinIO already exists at $MINIO_DIR/minio"
fi

# Create MinIO startup script
cat > "$MINIO_DIR/start_minio.sh" << 'MINIO_EOF'
#!/bin/bash
export MINIO_ROOT_USER=minioadmin
export MINIO_ROOT_PASSWORD=minioadmin
~/minio/minio server ~/minio/data --console-address ":9001" &
echo "MinIO started: API=http://localhost:9000  Console=http://localhost:9001"
echo "  Login: minioadmin / minioadmin"
MINIO_EOF
chmod +x "$MINIO_DIR/start_minio.sh"

# ── 6. Create directory structure ───────────────────────────────────────────
echo "[6/6] Creating project directories ..."
mkdir -p "$PROJECT_DIR"/{violations,logs,backend,dashboard}

# Verify videos exist
echo ""
echo "============================================="
echo "  Checking video files ..."
echo "============================================="
for i in 1 2 3 4 5 6; do
    VIDEO="$PROJECT_DIR/videos/video${i}.mp4"
    if [ -f "$VIDEO" ]; then
        echo "  ✓ video${i}.mp4 found"
    else
        echo "  ✗ MISSING: $VIDEO"
        echo "    → Place your video files in $PROJECT_DIR/videos/"
    fi
done

# Verify model
MODEL="$PROJECT_DIR/best.pt"
if [ -f "$MODEL" ]; then
    echo "  ✓ best.pt found"
else
    echo "  ✗ MISSING: $MODEL"
fi

echo ""
echo "============================================="
echo "  Setup Complete!"
echo "============================================="
echo ""
echo "  Activate venv:    source $VENV_DIR/bin/activate"
echo ""
echo "  Start MinIO:      bash ~/minio/start_minio.sh"
echo ""
echo "  Start backend:    cd $PROJECT_DIR"
echo "                    uvicorn backend.main:app --host 0.0.0.0 --port 8000"
echo ""
echo "  Start pipeline:   cd $PROJECT_DIR"
echo "                    python run_pipeline.py"
echo ""
echo "  Start dashboard:  cd $PROJECT_DIR"
echo "                    streamlit run dashboard/app.py"
echo ""
echo "============================================="
