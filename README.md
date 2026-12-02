# CropCare AI — Plant Leaf Disease Detection System

A deep-learning crop disease detection system featuring an **EfficientNet-B0** classifier in PyTorch, a **FastAPI** backend for image validation and inference, and a responsive **React (Vite)** web dashboard.

---

## Quick Start Guide

### 1) Prerequisites
- Python 3.10+
- Node.js 18+ (20+ recommended)

---

### 2) Dataset Setup
Download and unpack the canonical PlantVillage dataset (54,300+ images across 38 crop disease classes):

```bash
# In the project root:
source backend/.venv/bin/activate
python download_dataset.py
```
This downloads `plantvillage.zip` (~2 GB) from Hugging Face with resume support and extracts the color leaf images into `dataset/color/`.

---

### 3) Model Training (EfficientNet-B0)
To train the classifier on your dataset using your GPU/Metal Performance Shaders (Apple Silicon / Mac MPS) or CPU:

```bash
# Activate virtual environment
source backend/.venv/bin/activate

# Run training
python train.py --epochs 10 --batch-size 32 --device auto
```

Key training options:
- `--epochs`: Number of epochs (default: `10`)
- `--batch-size`: Batch size (default: `32`, reduce to `16` if low on memory)
- `--lr`: Learning rate (default: `3e-4`)
- `--device`: Compute device (`auto`, `mps`, `cuda`, or `cpu`)
- `--output-dir`: Checkpoint output folder (default: `backend/model`)

Training will automatically save:
- `backend/model/best_model.pth`: Top validation checkpoint
- `backend/model/classes.json`: Target category mappings (38 classes)
- `backend/model/training_summary.json`: Epoch loss, accuracy, and timings

---

### 4) Run the FastAPI Backend
Start the prediction API:

```bash
cd backend
source .venv/bin/activate
uvicorn main:app --reload --port 8000
```
- API health check: `http://127.0.0.1:8000/`
- Prediction endpoint: `POST http://127.0.0.1:8000/predict`

---

### 5) Run the React Frontend
In a new terminal:

```bash
cd frontend
npm install
npm run dev
```
Open the local URL Vite prints (typically `http://localhost:5173`).

---

## Architecture & Integration Details
1. **Frontend (`frontend/src/App.jsx`):**
   - Live backend health indicator (identifies if backend is online and model checkpoint is loaded).
   - Drag-and-drop leaf photo uploader with client-side image validation.
   - Real-time prediction display with top class, confidence meter, secondary candidates, and tailored agronomic advice.
   - Instant toggle between live **FastAPI ML Backend** and **UI Demo** mode.
2. **Backend (`backend/main.py`):**
   - Built on FastAPI with CORS support.
   - Validates image dimensions, MIME type, and bytes through PIL.
   - Normalizes image with standard ImageNet statistics ($256 \rightarrow 224$ crop).
   - Dynamically loads `backend/model/best_model.pth` and `backend/model/classes.json` on device (`mps`/`cuda`/`cpu`).
   - Returns predicted crop, disease name, top-3 candidates, confidence score, and specific agronomic guidance.
3. **Presentation (`Crop_Disease_Detection_Project.pptx`):**
   - 8-slide presentation detailing problem statement, methodology, evaluation, and system architecture.
