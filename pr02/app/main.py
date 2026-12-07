import io
from fastapi import FastAPI, File, UploadFile, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from PIL import Image

from app.detector import detect_objects

app = FastAPI(title="Local YOLOv8 Object Detection")
templates = Jinja2Templates(directory="app/templates")


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/detect")
async def detect(
    image: UploadFile = File(...),  # Назва параметра відповідає 'image' з index.html
    conf: float = Query(0.25, ge=0.0, le=1.0)
):
    if not image.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400, 
            detail="Завантажений файл не є зображенням."
        )

    contents = await image.read()
    if len(contents) == 0:
        raise HTTPException(
            status_code=400, 
            detail="Файл порожній."
        )

    try:
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(
            status_code=400, 
            detail="Помилка зчитування файлу як зображення."
        )

    results = detect_objects(img, conf_threshold=conf)

    return results