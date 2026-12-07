import os
import random
import time
from typing import Callable
from dotenv import load_dotenv
from openai import APIConnectionError, APITimeoutError, AuthenticationError, BadRequestError, OpenAI, RateLimitError
from .providers.base import Chunk, Provider, ProviderError, Request, Result
from .providers.mock import MockProvider

load_dotenv()

PROVIDER = os.getenv("LLM_PROVIDER", "openai")
FALLBACK = os.getenv("LLM_FALLBACK", "none")
TIMEOUT = float(os.getenv("LLM_TIMEOUT", "25"))
IDLE_TIMEOUT = float(os.getenv("LLM_IDLE_TIMEOUT", "10"))
TOTAL_TIMEOUT = float(os.getenv("LLM_TOTAL_TIMEOUT", "60"))
MAX_ATTEMPTS = int(os.getenv("LLM_MAX_ATTEMPTS", "3"))
BACKOFF_BASE = float(os.getenv("LLM_BACKOFF_BASE", "0.5"))
BACKOFF_MAX = float(os.getenv("LLM_BACKOFF_MAX", "8"))
MAX_CONCURRENT = int(os.getenv("LLM_MAX_CONCURRENT", "2"))
MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.3"))
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "600"))


class _OpenAICompatProvider:
    name = "openai"

    def __init__(self, model: str | None = None) -> None:
        self.model = model or os.getenv("LLM_MODEL") or MODEL
        self.base_url = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
        self.api_key = os.getenv("LLM_API_KEY", "")

    def complete(self, request: Request) -> Result:
        if not self.api_key:
            raise ProviderError("auth", "LLM_API_KEY не задано у .env", retryable=False)
        started = time.perf_counter()
        client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=TIMEOUT)
        use_model = request.model or self.model
        try:
            resp = client.chat.completions.create(
                model=use_model,
                messages=request.messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            )
        except APITimeoutError as exc:
            raise ProviderError("timeout", f"Таймаут запиту: {exc}", retryable=True) from exc
        except RateLimitError as exc:
            raise ProviderError("rate_limit", f"Ліміт запитів (429): {exc}", retryable=True) from exc
        except AuthenticationError as exc:
            raise ProviderError("auth", f"Помилка ключа API: {exc}", retryable=False) from exc
        except BadRequestError as exc:
            raise ProviderError("bad_request", f"Некоректний запит: {exc}", retryable=False) from exc
        except APIConnectionError as exc:
            raise ProviderError("unavailable", f"Помилка з'єднання: {exc}", retryable=True) from exc
        except Exception as exc:
            raise ProviderError("unknown", str(exc), retryable=False) from exc

        msg = resp.choices[0].message.content or ""
        usage = None
        if resp.usage:
            usage = {
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
                "total_tokens": resp.usage.total_tokens,
            }
        return Result(
            text=msg,
            provider=self.name,
            model=resp.model or use_model,
            usage=usage,
            finish_reason=resp.choices[0].finish_reason,
            elapsed=round(time.perf_counter() - started, 3),
        )

    def stream(self, request: Request):
        res = self.complete(request)
        yield Chunk(text=res.text, usage=res.usage, finish_reason=res.finish_reason)


def settings() -> dict:
    return {
        "provider": os.getenv("LLM_PROVIDER", PROVIDER),
        "fallback": os.getenv("LLM_FALLBACK", FALLBACK),
        "model": os.getenv("LLM_MODEL", MODEL),
        "timeout": TIMEOUT,
        "idle_timeout": IDLE_TIMEOUT,
        "total_timeout": TOTAL_TIMEOUT,
        "max_attempts": MAX_ATTEMPTS,
        "max_concurrent": MAX_CONCURRENT,
    }


def make_provider(name: str) -> Provider:
    if name == "mock":
        return MockProvider()
    if name == "openai":
        return _OpenAICompatProvider()
    return _OpenAICompatProvider(model=name)


def generate(request: Request, on_delta: Callable[[str], None],
             on_status: Callable[[dict], None], is_cancelled: Callable[[], bool]) -> Result:
    prov_name = os.getenv("LLM_PROVIDER", PROVIDER)
    fb_name = os.getenv("LLM_FALLBACK", FALLBACK)
    provider = make_provider(prov_name)
    last_err: ProviderError | None = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        if is_cancelled():
            raise ProviderError("cancelled", "Запит скасовано користувачем", retryable=False)
        on_status({"attempt": attempt, "provider": provider.name})
        try:
            res = provider.complete(request)
            try:
                from . import costs
                cost, est = costs.estimate(res.usage, res.model)
                res.cost = cost
                res.cost_estimated = est
            except Exception:
                pass
            if res.text:
                on_delta(res.text)
            return res
        except ProviderError as exc:
            last_err = exc
            if not exc.retryable or attempt == MAX_ATTEMPTS:
                break
            delay = min(BACKOFF_MAX, BACKOFF_BASE * (2 ** (attempt - 1))) + random.uniform(0, 0.2)
            time.sleep(delay)

    if fb_name and fb_name != "none":
        on_status({"attempt": 1, "provider": fb_name, "fallback": True})
        fb_provider = make_provider(fb_name)
        res = fb_provider.complete(request)
        if res.text:
            on_delta(res.text)
        return res

    assert last_err is not None
    raise last_err
