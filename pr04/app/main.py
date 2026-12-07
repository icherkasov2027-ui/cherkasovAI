import json
from typing import List, Dict, Any
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

from app.llm import generate_dialogue_response

app = FastAPI(title="AI Support Assistant - PR4")
templates = Jinja2Templates(directory="app/templates")

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/api/chat")
@app.post("/api/ask")
async def ask_assistant(request: Request):
    user_text = ""
    history = []

    body_bytes = await request.body()
    if body_bytes:
        try:
            data = json.loads(body_bytes.decode("utf-8"))
            user_text = data.get("message") or data.get("text") or data.get("query") or ""
            history = data.get("history") or []
        except Exception:
            pass

    if not user_text or not str(user_text).strip():
        raise HTTPException(status_code=400, detail="Звернення не може бути порожнім.")

    result = generate_dialogue_response(str(user_text).strip(), history)

    card = result["card_data"]
    client_reply = card["client_response"]
    updated_history = list(result["trimmed_history"])
    updated_history.append({"role": "user", "content": str(user_text).strip()})
    updated_history.append({"role": "assistant", "content": client_reply})

    return {
        "response": client_reply,
        "reply": client_reply,
        "answer": client_reply,
        "card": card,
        "card_data": card,
        "model": result["model"],
        "execution_time_seconds": result["execution_time_seconds"],
        "usage": result["usage"],
        "history": updated_history
    }