import os
import json
from pathlib import Path
from io import BytesIO

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

import torch
import torch.nn as nn
from torchvision import transforms, models

app = FastAPI(title="CropCare AI API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Paths for model checkpoints and class definitions
BASE_DIR = Path(__file__).resolve().parent
MODEL_SEARCH_PATHS = [
    BASE_DIR / "model" / "best_model.pth",
    BASE_DIR.parent / "backend" / "model" / "best_model.pth",
    BASE_DIR.parent / "best_model.pth",
]
CLASSES_SEARCH_PATHS = [
    BASE_DIR / "model" / "classes.json",
    BASE_DIR.parent / "backend" / "model" / "classes.json",
    BASE_DIR.parent / "classes.json",
]

# Standard ImageNet transform and lightweight TTA views for EfficientNet-B0 inference
_NORM = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
INFERENCE_TRANSFORMS = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    _NORM,
])
TTA_TRANSFORMS = [
    INFERENCE_TRANSFORMS,
    transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.ToTensor(),
        _NORM,
    ]),
    transforms.Compose([
        transforms.Resize(288),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        _NORM,
    ]),
]

_cached_model = None
_cached_classes = None
_device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu"))

def load_classes():
    global _cached_classes
    if _cached_classes is not None:
        return _cached_classes
    for p in CLASSES_SEARCH_PATHS:
        if p.exists():
            try:
                with open(p, "r") as f:
                    _cached_classes = json.load(f)
                    return _cached_classes
            except Exception as e:
                print(f"Error loading classes from {p}: {e}")
    # Fallback to standard 38 PlantVillage classes if file not yet written
    _cached_classes = [
        "Apple___Apple_scab", "Apple___Black_rot", "Apple___Cedar_apple_rust", "Apple___healthy",
        "Blueberry___healthy", "Cherry_(including_sour)___Powdery_mildew", "Cherry_(including_sour)___healthy",
        "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn_(maize)___Common_rust_",
        "Corn_(maize)___Northern_Leaf_Blight", "Corn_(maize)___healthy", "Grape___Black_rot",
        "Grape___Esca_(Black_Measles)", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)", "Grape___healthy",
        "Orange___Haunglongbing_(Citrus_greening)", "Peach___Bacterial_spot", "Peach___healthy",
        "Pepper,_bell___Bacterial_spot", "Pepper,_bell___healthy", "Potato___Early_blight",
        "Potato___Late_blight", "Potato___healthy", "Raspberry___healthy", "Soybean___healthy",
        "Squash___Powdery_mildew", "Strawberry___Leaf_scorch", "Strawberry___healthy",
        "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight",
        "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot",
        "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Target_Spot",
        "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus", "Tomato___healthy"
    ]
    return _cached_classes

def find_checkpoint():
    for p in MODEL_SEARCH_PATHS:
        if p.exists():
            return p
    return None

def get_model():
    global _cached_model
    if _cached_model is not None:
        return _cached_model

    ckpt_path = find_checkpoint()
    if not ckpt_path:
        return None

    classes = load_classes()
    num_classes = len(classes)
    print(f"Loading EfficientNet-B0 model checkpoint from {ckpt_path} with {num_classes} classes...")

    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3, inplace=True),
        nn.Linear(in_features, num_classes)
    )

    checkpoint = torch.load(ckpt_path, map_location=_device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(_device)
    model.eval()
    _cached_model = model
    return _cached_model

def parse_class_name(raw_name: str):
    """
    Parses 'Tomato___Early_blight' into readable crop and disease names.
    """
    if "___" in raw_name:
        crop_part, disease_part = raw_name.split("___", 1)
    else:
        crop_part, disease_part = "Plant", raw_name

    crop = crop_part.replace("_", " ").replace("(", " (").replace("  ", " ").strip()
    disease = disease_part.replace("_", " ").strip()

    is_healthy = disease.lower() == "healthy"
    if is_healthy:
        disease_title = "Healthy (No Disease Detected)"
    else:
        disease_title = disease.title()

    return crop.title(), disease_title, is_healthy

def get_disease_advice(crop: str, disease: str, is_healthy: bool):
    if is_healthy:
        return [
            f"The {crop.lower()} leaf shows no visual symptoms of infection.",
            "Continue standard crop management, balanced irrigation, and nutrition.",
            "Maintain routine field scouting to catch any early signs of pests or lesions."
        ]

    disease_lower = disease.lower()
    if "blight" in disease_lower:
        return [
            "Prune and destroy infected lower foliage to reduce fungal inoculum spread.",
            "Avoid overhead watering; irrigate at the base to keep leaves dry.",
            "Consider applying an approved copper-based or systemic fungicide if disease pressure is high.",
            "Practice at least a 2-3 year crop rotation with non-solanaceous crops."
        ]
    elif "rot" in disease_lower or "scab" in disease_lower:
        return [
            "Rake and remove fallen infected leaves and mummified fruits from around the base.",
            "Prune the canopy to improve air circulation and accelerate foliage drying.",
            "Apply protective fungicides (e.g., captan, sulfur, or copper) before rainy periods."
        ]
    elif "mildew" in disease_lower:
        return [
            "Ensure proper plant spacing and full sunlight exposure to reduce ambient humidity.",
            "Apply horticultural oils, neem oil, or potassium bicarbonate at the first sign of white powder.",
            "Remove heavily infected leaves to prevent spores from spreading to adjacent rows."
        ]
    elif "rust" in disease_lower:
        return [
            "Remove alternate host plants in nearby proximity if applicable (e.g. red cedars for apple rust).",
            "Apply recommended preventative fungicides early in the growing season.",
            "Select resistant crop cultivars for future planting cycles."
        ]
    elif "bacterial" in disease_lower:
        return [
            "Avoid working in or handling wet plants to prevent spreading bacteria across the field.",
            "Sanitize pruning shears and field tools between plants using a 10% bleach or alcohol solution.",
            "Apply preventative copper sprays during periods of warm, humid, or rainy weather."
        ]
    elif "virus" in disease_lower:
        return [
            "Remove and safely destroy severely infected plants immediately (viruses cannot be cured once inside the plant).",
            "Control insect vectors such as whiteflies, aphids, or thrips using reflective mulches or insecticidal soaps.",
            "Wash hands and sanitize equipment to prevent mechanical transmission of the virus."
        ]
    elif "mite" in disease_lower:
        return [
            "Spray the undersides of leaves with a strong jet of water to dislodge mites and webs.",
            "Apply insecticidal soap, horticultural oil, or introduce natural predators (phytoseiid mites).",
            "Maintain adequate soil moisture; drought-stressed plants are especially vulnerable to mite outbreaks."
        ]
    else:
        return [
            "Isolate affected plants if feasible and inspect neighboring foliage for similar symptoms.",
            "Ensure adequate air circulation and avoid excess nitrogen fertilization which promotes lush, susceptible tissue.",
            "Consult your local agricultural extension service or plant pathologist for targeted diagnosis."
        ]

@app.get("/health")
def health():
    ckpt = find_checkpoint()
    return {
        "status": "ok",
        "message": "CropCare AI API is operational",
        "model_status": "loaded" if ckpt else "awaiting_training",
        "checkpoint_path": str(ckpt) if ckpt else None,
        "num_classes": len(load_classes()),
        "device": str(_device)
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Accepts an uploaded plant leaf image, passes it through the trained EfficientNet-B0 model,
    and returns predicted crop, disease, confidence score, and management guidance.
    """
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Please upload a valid image file (JPG, PNG).")
    
    data = await file.read()
    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image must be 10 MB or smaller.")

    try:
        image = Image.open(BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Could not decode the uploaded image.")

    classes = load_classes()
    model = get_model()

    if model is None:
        # Checkpoint is not yet trained: return informative guidance for user
        return {
            "crop": "Tomato (example preview)",
            "disease": "Model Checkpoint Awaiting Training",
            "confidence": 0.0,
            "status": "pending_training",
            "advice": [
                "The trained model weights ('backend/model/best_model.pth') have not been generated yet.",
                "To train the model, run 'python train.py' in your terminal.",
                "Once training finishes, any uploaded leaf photo will be analyzed by your trained EfficientNet-B0 classifier.",
                "You can also use 'UI demo' mode in the selector to preview sample results."
            ],
            "note": "Awaiting model weights. Run 'python train.py' to begin training."
        }

    # Perform inference with 3-view TTA on trained PyTorch EfficientNet-B0 model
    try:
        tta_batch = torch.stack([tf(image) for tf in TTA_TRANSFORMS]).to(_device)
        with torch.no_grad():
            outputs = model(tta_batch)
            probabilities = torch.softmax(outputs, dim=1).mean(dim=0)

        top_prob, top_idx = torch.topk(probabilities, k=min(3, len(classes)))
        
        top_class_name = classes[top_idx[0].item()]
        confidence = float(top_prob[0].item())

        crop, disease, is_healthy = parse_class_name(top_class_name)
        advice = get_disease_advice(crop, disease, is_healthy)

        alternatives = []
        for i in range(1, len(top_idx)):
            alt_class = classes[top_idx[i].item()]
            alt_crop, alt_dis, _ = parse_class_name(alt_class)
            alternatives.append({
                "label": f"{alt_crop} - {alt_dis}",
                "confidence": round(float(top_prob[i].item()) * 100, 1)
            })

        note = f"Prediction generated by fine-tuned EfficientNet-B0 (3-view TTA) on {_device.type.upper()}."
        if confidence < 0.65:
            note += " Low confidence: try cropping or focusing more closely on a single leaf."

        return {
            "crop": crop,
            "disease": disease,
            "confidence": round(confidence, 4),
            "status": "model",
            "is_healthy": is_healthy,
            "raw_class": top_class_name,
            "top_alternatives": alternatives,
            "advice": advice,
            "note": note,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")


# Serve the built React (Vite) frontend from the same Render service.
# Expected project structure:
# CropCare_AI_Deploy/
#   backend/main.py
#   frontend/dist/index.html
FRONTEND_DIST = BASE_DIR.parent / "frontend" / "dist"

@app.get("/")
def frontend_home():
    index_file = FRONTEND_DIST / "index.html"
    if index_file.is_file():
        return FileResponse(index_file)
    return {
        "status": "frontend_not_built",
        "message": "React build not found. Run npm run build inside the frontend folder.",
        "api_health": "/health",
    }

@app.get("/{full_path:path}")
def frontend_routes(full_path: str):
    if not FRONTEND_DIST.is_dir():
        raise HTTPException(status_code=404, detail="Frontend build folder not found.")

    # Serve existing files (JS, CSS, images, favicon, etc.).
    requested_file = (FRONTEND_DIST / full_path).resolve()
    dist_root = FRONTEND_DIST.resolve()

    # Prevent paths outside the frontend build directory from being served.
    if dist_root in requested_file.parents and requested_file.is_file():
        return FileResponse(requested_file)

    # For React client-side routes, return index.html.
    index_file = FRONTEND_DIST / "index.html"
    if index_file.is_file():
        return FileResponse(index_file)

    raise HTTPException(status_code=404, detail="Frontend index.html not found.")
