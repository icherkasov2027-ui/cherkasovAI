import os
import time
from openai import OpenAI, APIError, RateLimitError, AuthenticationError, APIConnectionError
from fastapi import HTTPException
from dotenv import load_dotenv

load_dotenv()

def get_context() -> str:
    """Зчитує правила магазину з файлу context.md"""
    context_path = os.path.join(os.path.dirname(__file__), "..", "context.md")
    try:
        with open(context_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Не вдалося прочитати файл правил context.md"
        )

def get_llm_client() -> tuple[OpenAI, str]:
    """Створює клієнт OpenAI для роботи з Gemini API"""
    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    model_name = os.getenv("LLM_MODEL", "gemini-2.5-flash")

    if not api_key:
        raise HTTPException(
            status_code=401,
            detail="API ключ не знайдено. Перевірте файл .env"
        )

    client = OpenAI(
        api_key=api_key,
        base_url=base_url
    )
    return client, model_name

def generate_response(user_message: str) -> dict:
    """Формує запит до мовної моделі та обробляє помилки"""
    client, model_name = get_llm_client()
    context = get_context()

    temperature = float(os.getenv("TEMPERATURE", 0.2))
    max_tokens = int(os.getenv("MAX_TOKENS", 1000))

    system_prompt = (
        "Ти — ввічливий та компетентний помічник служби підтримки інтернет-магазину.\n"
        "Твоє завдання — відповідати на звернення клієнтів ЧІТКО ТА ВИНЯТКОВО на основі правил магазину.\n\n"
        f"ПРАВИЛА МАГАЗИНУ:\n{context}\n\n"
        "ПРАВИЛА ВІДПОВІДІ:\n"
        "1. Якщо відповідь є в правилах — дай її своїми словами, зрозуміло для клієнта.\n"
        "2. Якщо відповіді немає в правилах — прямо скажи, що такої інформації немає в правилах магазину, і НІЧОГО НЕ ВИГАДУЙ.\n"
        "3. Якщо звернення незрозуміле або його можна зрозуміти по-різному — уточни у клієнта деталі."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message}
    ]

    start_time = time.time()

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        execution_time = round(time.time() - start_time, 3)
        reply_text = response.choices[0].message.content

        return {
            "response": reply_text,
            "model": model_name,
            "execution_time_seconds": execution_time
        }

    except AuthenticationError:
        raise HTTPException(status_code=401, detail="Помилка автентифікації: Недійсний API ключ.")
    except RateLimitError:
        raise HTTPException(status_code=429, detail="Перевищено ліміт запитів (429). Спробуйте трохи пізніше.")
    except APIConnectionError:
        raise HTTPException(status_code=504, detail="Таймаут або помилка з'єднання з сервісом LLM.")
    except APIError as e:
        raise HTTPException(status_code=500, detail=f"Помилка API провайдера: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Внутрішня помилка: {str(e)}")