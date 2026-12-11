"""Serve the trained garment models with `python -m uvicorn api:app`."""

from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from core.config import CLASS_NAMES
from core.inference import REVIEW_CONFIDENCE, get_predictor

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
SUPPORTED_TYPES = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}
DEMO_DIR = Path(__file__).with_name("demo")
INSIDE_SAMPLE = Path(__file__).with_name("data") / "photo-pilot" / "photos" / "denim-jeans-inside_out.jpg"

app = FastAPI(title="Garment Condition Classifier")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def ready_predictor():
    try:
        return get_predictor()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.get("/")
def home():
    return {"message": "Garment AI API is running"}


@app.get("/health")
def health():
    predictor = ready_predictor()
    classes = predictor.active_classes()
    return {"status": "ready", "device": str(predictor.device), "classes": classes,
            "crop_model_ready": predictor.crop is not None, "missing_classes": [label for label in CLASS_NAMES if label not in classes],
            "review_confidence_threshold": REVIEW_CONFIDENCE}


@app.get("/demo", include_in_schema=False)
def demo_entry():
    return RedirectResponse("/demo/")


@app.get("/demo/", include_in_schema=False)
def demo():
    return FileResponse(DEMO_DIR / "index.html")


@app.get("/demo/sample-inside-out.jpg", include_in_schema=False)
def demo_inside_sample():
    return FileResponse(INSIDE_SAMPLE, media_type="image/jpeg")


app.mount("/demo", StaticFiles(directory=DEMO_DIR, check_dir=False), name="demo-assets")


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    expected_format = SUPPORTED_TYPES.get(file.content_type)
    if expected_format is None:
        raise HTTPException(status_code=400, detail="Please upload a JPG, PNG or WEBP image.")
    image_bytes = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not image_bytes:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="The upload exceeds the 10 MiB limit.")
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            if image.format != expected_format:
                raise HTTPException(status_code=400, detail="The image format does not match the upload type.")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise HTTPException(status_code=413, detail="The image exceeds the 25 megapixel limit.")
            image.load()
            result = ready_predictor().predict(image)
    except Image.DecompressionBombError as error:
        raise HTTPException(status_code=413, detail="The image exceeds the 25 megapixel limit.") from error
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(status_code=400, detail="The uploaded image cannot be read.") from error

    result["confidence"] = round(result["confidence"], 4)
    result["category_probabilities"] = {label: round(value, 4) for label, value in result["category_probabilities"].items()}
    return {"filename": file.filename, **result}
