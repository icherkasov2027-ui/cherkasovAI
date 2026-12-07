import time

from app.providers.base import ProviderError, Request
from app.providers.mock import MockProvider

req = Request(
    messages=[{"role": "user", "content": "x"}],
    max_tokens=600,
    temperature=0.3,
    metadata={"request_id": "d01"},
)

started = time.monotonic()
chunks = []
try:
    for chunk in MockProvider().stream(req):
        chunks.append(chunk.text)
    print(f"OK: {round(time.monotonic() - started, 2)} с, фрагментів {len(chunks)}")
except ProviderError as err:
    print(
        f"ПОМИЛКА kind={err.kind} retryable={err.retryable} "
        f"retry_after={err.retry_after} "
        f"фрагментів до збою={len(chunks)} "
        f"за {round(time.monotonic() - started, 2)} с"
    )