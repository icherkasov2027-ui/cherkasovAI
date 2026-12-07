import json
from urllib.parse import parse_qs
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.llm import generate_response

app = FastAPI(title="AI Support Assistant")
templates = Jinja2Templates(directory="app/templates")

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/api/ask")
async def ask_assistant(request: Request):
    user_text = None

    # Зчитуємо байтовий потік один раз
    body_bytes = await request.body()
    
    # 1. Спробуємо розпарсити як JSON
    if body_bytes:
        try:
            data = json.loads(body_bytes.decode("utf-8"))
            if isinstance(data, dict):
                user_text = (
                    data.get("message") or 
                    data.get("query") or 
                    data.get("text") or 
                    data.get("prompt") or 
                    data.get("question") or
                    data.get("user_message") or
                    data.get("content")
                )
        except Exception:
            pass

    # 2. Якщо не JSON, розпарсимо як Form Data (URL-encoded)
    if not user_text and body_bytes:
        try:
            parsed = parse_qs(body_bytes.decode("utf-8"))
            for key in ["message", "query", "text", "prompt", "question", "user_message", "content"]:
                if key in parsed and parsed[key]:
                    user_text = parsed[key][0]
                    break
        except Exception:
            pass

    # 3. Перевірка параметрів URL (?message=...)
    if not user_text:
        user_text = (
            request.query_params.get("message") or 
            request.query_params.get("query") or 
            request.query_params.get("text")
        )

    if not user_text or not str(user_text).strip():
        raise HTTPException(status_code=400, detail="Звернення не може бути порожнім.")

    # Отримуємо відповідь від Gemini
    result = generate_response(str(user_text).strip())

    reply = result["response"]
    return {
        "response": reply,
        "answer": reply,
        "text": reply,
        "reply": reply,
        "message": reply,
        "result": reply,
        "model": result["model"],
        "execution_time_seconds": result["execution_time_seconds"]
    }