"""Веб-рівень застосунку: сторінка з формою і JSON-ендпоінт."""

from pathlib import Path
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from . import weather

app = FastAPI(title="Погода — ПР1")
templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """Віддати сторінку з формою вводу міста."""
    return templates.TemplateResponse(
        request=request, 
        name="index.html", 
        context={"request": request, "result": None}
    )

@app.post("/", response_class=HTMLResponse)
async def search_weather(request: Request, city: str = Form("")):
    """Обробити форму пошуку погоди за назвою міста."""
    weather_data = weather.get_current_weather(city)
    return templates.TemplateResponse(
        request=request, 
        name="index.html", 
        context={"request": request, "result": weather_data}
    )

@app.get("/api/weather")
def api_weather(city: str):
    """Повернути поточну погоду в місті у форматі JSON."""
    result = weather.get_current_weather(city)
    if "error" in result:
        return {"detail": result["error"]}
    return result