# MacBook Pro M5 (Apple Silicon ARM64) Migration Guide

## 1. Project Description
OpenVisionGuard — AI Surveillance & Behavioral Analytics OS (YOLOv8, OSNet-AIN Re-ID, FAISS, DeepFace/MediaPipe, FastAPI, React UI).

## 2. Supported Operating Systems
macOS (Apple Silicon ARM64) with PyTorch MPS/CPU; Linux x86_64 (NVIDIA CUDA / OpenVINO).

## 3. Python Version
Python 3.10–3.12

## 4. Node.js Version
Node.js 20+ LTS (`openvision-ui`)

## 5. Dependencies
`torch`, `torchvision`, `torchreid`, `ultralytics`, `opencv-python`, `faiss-cpu`, `fastapi`, `uvicorn`, `onnxruntime`, `mediapipe`, `deepface`, `groq`, React 19 + Vite.

## 6. Installation Commands
```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
cd openvision-ui && npm install
```

## 7. Environment Configuration
Set `GROQ_API_KEY` and PostgreSQL connection settings in `.env` (never committed).

## 8. Database Setup
PostgreSQL (optional `psycopg2-binary` / `sqlalchemy`) or local SQLite fallback.

## 9. Docker Requirements
`docker-compose.yml` available; use Apple Silicon ARM64 base images or `--platform linux/amd64` if OpenVINO x86 wheels are needed.

## 10. Hardware Requirements
8+ GB RAM; Apple Silicon MPS GPU (replaces NVIDIA CUDA for PyTorch). RTSP/USB cameras or local test videos.

## 11. Model Download Instructions
`yolov8s_openvino_model/` (`44.7 MB`) is included in repo. Standard YOLOv8 `.pt` weights auto-download via `ultralytics`; OSNet weights download via `torchreid`.

## 12. Execution Commands
```bash
uvicorn main:app --reload
cd openvision-ui && npm run dev
```

## 13. Testing Commands
```bash
pytest tests/ test_api.py
```

## 14. Known Migration Limitations
No NVIDIA CUDA on MacBook M5: configure PyTorch device to `mps` or `cpu`. OpenVINO runtime performance differs on ARM64 vs Intel x86; prefer `onnxruntime` or PyTorch MPS on macOS.
