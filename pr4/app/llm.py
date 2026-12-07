import os
import json
import time
from typing import List, Dict, Any, Tuple
from openai import OpenAI, APIError, RateLimitError, AuthenticationError, APIConnectionError
from fastapi import HTTPException
from dotenv import load_dotenv

from app.schema import AssistantResponse

load_dotenv()

def get_context() -> str:
    """Зчитує правила магазину з файлу context.md"""
    context_path = os.path.join(os.path.dirname(__file__), "..", "context.md")
    try:
        with open(context_path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception:
        raise HTTPException(status_code=500, detail="Помилка зчитування файлу context.md")

def get_llm_client() -> Tuple[OpenAI, str]:
    """Створює клієнт OpenAI для Gemini API"""
    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    model_name = os.getenv("LLM_MODEL", "gemini-1.5-flash")

    if not api_key:
        raise HTTPException(status_code=401, detail="Ключ API не знайдено у .env")

    return OpenAI(api_key=api_key, base_url=base_url), model_name

def estimate_tokens(text: str) -> int:
    """Приблизна оцінка кількості токенів для української мови"""
    return max(1, len(text) // 3)

def trim_history(history: List[Dict[str, str]], system_tokens: int, budget: int) -> List[Dict[str, str]]:
    """Скорочує історію діалогу, якщо перевищено бюджет токенів"""
    trimmed = list(history)
    while trimmed:
        history_str = json.dumps(trimmed, ensure_ascii=False)
        if system_tokens + estimate_tokens(history_str) <= budget:
            break
        if len(trimmed) >= 2:
            trimmed = trimmed[2:]
        else:
            trimmed.pop(0)
    return trimmed

def build_system_prompt() -> str:
    """Формує системну інструкцію зі специфікацією, правилами та прикладами (Few-shot)"""
    context = get_context()
    json_schema = json.dumps(AssistantResponse.model_json_schema(), ensure_ascii=False, indent=2)

    return f"""Ти — ввічливий помічник служби підтримки інтернет-магазину.
Твоя задача — відповідати клієнту та формувати структуровану картку звернення у JSON-форматі.

ПРАВИЛА МАГАЗИНУ:
{context}

СХЕМА ВІДПОВІДІ (JSON Schema):
{json_schema}

ОБМЕЖЕННЯ:
1. Відповідай Виключно у форматі JSON, що відповідає наданій JSON Schema.
2. Текст для клієнта пиши у полі 'client_response'.
3. Якщо відповіді немає в правилах, вкажи based_on_rules=false і зауваж клієнту, що такої інформації немає.
4. Якщо клієнт називає номер замовлення (наприклад, ORD-12345), збережи його у полі 'order_number'.

ПРИКЛАДИ ВІДПОВІДІ (FEW-SHOT):

Приклад 1 (Запитання про доставку):
User: Які у вас умови доставки?
Assistant JSON:
{{
  "client_response": "Доставка здійснюється Новою Поштою протягом 1-3 днів.",
  "topic": "Доставка",
  "based_on_rules": true,
  "needs_clarification": false,
  "transfer_to_operator": false,
  "order_number": null
}}

Приклад 2 (Запитання поза правилами):
User: Ви продаєте рибу?
Assistant JSON:
{{
  "client_response": "На жаль, у правилах нашого магазину немає інформації про продаж риби.",
  "topic": "Інше",
  "based_on_rules": false,
  "needs_clarification": false,
  "transfer_to_operator": false,
  "order_number": null
}}
"""

def generate_dialogue_response(
    user_message: str,
    history: List[Dict[str, str]]
) -> Dict[str, Any]:
    """Викликає LLM з урахуванням історії, бюджету токенів та повертає валидований JSON"""
    client, model_name = get_llm_client()
    system_prompt = build_system_prompt()

    # Підтримка назв змінних з .env
    budget = int(os.getenv("LLM_TOKEN_BUDGET") or os.getenv("TOKEN_BUDGET") or 3000)
    temperature = float(os.getenv("LLM_TEMPERATURE") or os.getenv("TEMPERATURE") or 0.2)
    max_tokens = int(os.getenv("LLM_MAX_TOKENS") or os.getenv("MAX_TOKENS") or 1000)

    system_tokens = estimate_tokens(system_prompt) + estimate_tokens(user_message)
    trimmed_history = trim_history(history, system_tokens, budget)

    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(trimmed_history)
    messages.append({"role": "user", "content": user_message})

    start_time = time.time()

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"}
        )

        execution_time = round(time.time() - start_time, 3)
        raw_content = response.choices[0].message.content

        try:
            validated_data = AssistantResponse.model_validate_json(raw_content)
        except Exception:
            validated_data = AssistantResponse(
                client_response="Вибачте, виникла внутрішня помилка формату відповіді.",
                topic="Інше",
                based_on_rules=False,
                needs_clarification=True,
                transfer_to_operator=True,
                order_number=None
            )

        usage_info = {
            "prompt_tokens": getattr(response.usage, "prompt_tokens", 0),
            "completion_tokens": getattr(response.usage, "completion_tokens", 0),
            "total_tokens": getattr(response.usage, "total_tokens", 0)
        }

        return {
            "card_data": validated_data.model_dump(),
            "model": model_name,
            "execution_time_seconds": execution_time,
            "usage": usage_info,
            "trimmed_history": trimmed_history
        }

    except AuthenticationError:
        raise HTTPException(status_code=401, detail="Помилка автентифікації ключа API.")
    except RateLimitError:
        raise HTTPException(status_code=429, detail="Перевищено ліміт запитів (429).")
    except APIConnectionError:
        raise HTTPException(status_code=504, detail="Таймаут з'єднання з LLM.")
    except APIError as e:
        raise HTTPException(status_code=500, detail=f"Помилка API: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Внутрішня помилка: {str(e)}")