from pathlib import Path
from typing import Any
import io


from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from .predict import predict

BASE_DIR = Path(__file__).resolve().parent.parent
app = FastAPI(title="Plantify API", version="1.0.0")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")



@app.get("/", response_class=HTMLResponse)
async def home():
    return (BASE_DIR / "static" / "index.html").read_text(encoding="utf-8")


def normalize_prediction(raw: Any) -> dict:
    """
    Adapt the output of your predict(image) function to:
    {"disease": "Tomato Early Blight", "confidence": 0.94}

    Accepted examples:
      {"disease": "...", "confidence": 0.94}
      ("Tomato Early Blight", 0.94)
    Confidence can be 0..1 or 0..100.
    """
    if isinstance(raw, dict):
        disease = raw.get("disease") or raw.get("class") or raw.get("label")
        confidence = raw.get("confidence")
    elif isinstance(raw, (tuple, list)) and len(raw) >= 2:
        disease, confidence = raw[0], raw[1]
    else:
        raise ValueError(
            "predict(image) must return a dict with disease/confidence "
            "or a tuple: (disease, confidence)."
        )

    if disease is None or confidence is None:
        raise ValueError("Prediction is missing disease or confidence.")

    confidence = float(confidence)
    if confidence <= 1:
        confidence *= 100
    confidence = max(0.0, min(100.0, confidence))

    return {"disease": str(disease), "confidence": round(confidence, 2)}


@app.post("/api/predict")
async def predict_plant(file: UploadFile = File(...)):
    if predict is None:
        raise HTTPException(
            status_code=503,
            detail="Model not connected. Update the import at the top of main.py."
        )

    if file.content_type not in {"image/jpeg", "image/png", "image/jpg", "image/webp"}:
        raise HTTPException(status_code=415, detail="Upload a JPG, PNG, or WEBP image.")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image must be 10 MB or smaller.")

    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.")

    try:
        # Your existing function receives a PIL RGB image.
        raw_result = predict(image)
        result = normalize_prediction(raw_result)
        return result
    except HTTPException:
        raise
    except Exception as exc:
        # Log the detailed error in the server terminal; keep API response simple.
        print(f"Prediction error: {exc}")
        raise HTTPException(status_code=500, detail="Prediction failed. Check the backend terminal.")


@app.get("/api/health")
async def health():
    return {"status": "ok", "model_connected": predict is not None}
