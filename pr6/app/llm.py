from __future__ import annotations

import os
import time
import openai
from dotenv import load_dotenv

SYSTEM_PROMPT = """Ти — ввічливий та точний помічник за базою знань онлайн-магазину «Сузір'я».
Відповідай на запитання користувача, спираючись ВИКЛЮЧНО на надані джерела з бази знань.
Якщо в наданих джерелах немає відповіді, так і дай відповідь: «У базі знань немає інформації для відповіді на це запитання».
Не вигадуй фактів, яких немає в контексті."""


def generate_answer(query: str, sources: list) -> dict:
    """Генерує відповідь за допомогою мовної моделі з автоматичними повторними спробами при 503/429."""
    load_dotenv(override=True)

    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL")
    model_name = os.getenv("LLM_MODEL", "gemini-3.8-flash")
    temperature = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    max_tokens = int(os.getenv("LLM_MAX_TOKENS", "700"))
    timeout = float(os.getenv("LLM_TIMEOUT", "30"))

    if not api_key:
        return {
            "text": f"[Тестовий режим без API ключа] Знайдено джерел: {len(sources)}. Вкажіть LLM_API_KEY у файлі .env.",
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "model": "mock-model",
        }

    context_blocks = []
    for i, s in enumerate(sources, 1):
        title = getattr(s, "source", f"Джерело {i}")
        text = getattr(s, "text", str(s))
        context_blocks.append(f"[{i}] {title}:\n{text}")

    context_str = "\n\n".join(context_blocks)
    user_prompt = f"Контекст (джерела з бази знань):\n{context_str}\n\nЗапитання: {query}"

    client = openai.OpenAI(
        api_key=api_key,
        base_url=base_url if base_url else None,
        timeout=timeout,
    )

    max_retries = 3
    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
            )

            answer_text = response.choices[0].message.content
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            } if response.usage else None

            return {
                "text": answer_text,
                "usage": usage,
                "model": model_name,
            }
        except openai.APIStatusError as e:
            if e.status_code == 429:
                if attempt < max_retries:
                    time.sleep(15)
                    continue
                return {
                    "text": "Перевищено ліміт запитів (5 RPM на Free Tier). Зачекайте 1 хвилину та повторіть спробу.",
                    "usage": None,
                    "model": model_name,
                }
            elif e.status_code == 503 and attempt < max_retries:
                time.sleep(3 * attempt)
                continue
            return {
                "text": f"Помилка при зверненні до мовної моделі: {e}",
                "usage": None,
                "model": model_name,
            }
        except openai.APITimeoutError:
            return {
                "text": "Помилка: час очікування відповіді від Gemini вичерпано (тайм-аут). Спробуйте надіслати запит ще раз.",
                "usage": None,
                "model": model_name,
            }
        except Exception as e:
            return {
                "text": f"Помилка при зверненні до мовної моделі: {e}",
                "usage": None,
                "model": model_name,
            }