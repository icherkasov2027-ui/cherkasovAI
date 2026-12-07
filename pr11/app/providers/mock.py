import os
import random
import time
from typing import Iterator
from dotenv import load_dotenv
from .base import Chunk, ProviderError, Request, Result

load_dotenv()

FIRST_DELAY_MS = int(os.getenv("MOCK_FIRST_DELAY_MS", "50"))
DELAY_MS = int(os.getenv("MOCK_DELAY_MS", "5"))
FAILURE_RATE = float(os.getenv("MOCK_FAILURE_RATE", "0"))
FAILURE_KIND = os.getenv("MOCK_FAILURE_KIND", "unavailable")


class MockProvider:
    name = "mock"
    model = "mock-1"

    def _pick_text(self, request: Request) -> str:
        from app import samples
        req_id = (request.metadata or {}).get("request_id")
        by_id = getattr(samples, "_by_id", {})
        if req_id and isinstance(by_id, dict) and req_id in by_id:
            ex = by_id[req_id].get("reply_example")
            if isinstance(ex, str) and ex.strip():
                return ex
        user_msg = next((m.get("content", "") for m in reversed(request.messages) if m.get("role") == "user"), "")
        return f"Дякуємо за звернення! Ми перевірили інформацію щодо вашого запиту: {user_msg[:120]}"

    def _maybe_fail(self, request: Request) -> None:
        kind = (request.metadata or {}).get("mock_failure")
        if not kind and FAILURE_RATE > 0 and random.random() < FAILURE_RATE:
            kind = FAILURE_KIND
        if kind:
            raise ProviderError(kind=kind, message=f"Mock failure: {kind}", retryable=kind in {"timeout", "rate_limit", "unavailable"})

    def complete(self, request: Request) -> Result:
        started = time.perf_counter()
        self._maybe_fail(request)
        text = self._pick_text(request)
        prompt_tokens = sum(len(str(m.get("content", "")).split()) for m in request.messages) * 2
        completion_tokens = len(text.split()) * 2
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        return Result(
            text=text,
            provider=self.name,
            model=self.model,
            usage=usage,
            finish_reason="stop",
            elapsed=round(time.perf_counter() - started, 3),
        )

    def stream(self, request: Request) -> Iterator[Chunk]:
        res = self.complete(request)
        words = res.text.split(" ")
        for idx, w in enumerate(words):
            piece = w if idx == len(words) - 1 else w + " "
            is_last = idx == len(words) - 1
            yield Chunk(text=piece, usage=res.usage if is_last else None, finish_reason="stop" if is_last else None)
