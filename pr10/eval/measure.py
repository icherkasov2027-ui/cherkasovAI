"""Вимірювання справжнього провайдера: час до першого фрагмента,
найбільша пауза між фрагментами і повний час. За цими числами
обирають LLM_TIMEOUT, LLM_IDLE_TIMEOUT і LLM_TOTAL_TIMEOUT.

Запуск із папки pr10:
    python eval/measure.py [кількість_запусків]
"""

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import drafting, samples  # noqa: E402
from app.gateway import IDLE_TIMEOUT, TIMEOUT, TOTAL_TIMEOUT, make_provider  # noqa: E402
from app.providers.base import ProviderError  # noqa: E402

REQUEST_ID = "d01"
OUT = Path(__file__).with_name("measure_results.json")


def one_run(provider, request) -> dict:
    started = time.monotonic()
    first = None
    last = started
    gaps: list[float] = []
    chunks = 0
    try:
        for chunk in provider.stream(request):
            if not chunk.text:
                continue
            now = time.monotonic()
            chunks += 1
            if first is None:
                first = now - started
            else:
                gaps.append(now - last)
            last = now
        return {"ok": True, "first": first, "max_gap": max(gaps, default=0.0),
                "total": time.monotonic() - started, "chunks": chunks}
    except ProviderError as e:
        return {"ok": False, "kind": e.kind, "first": first,
                "total": time.monotonic() - started, "chunks": chunks}


def main() -> None:
    runs_n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    provider = make_provider("openai")  # клієнт створюється тут, поза таймером
    request = drafting.build_request(samples.get(REQUEST_ID))

    runs = []
    for i in range(1, runs_n + 1):
        r = one_run(provider, request)
        runs.append(r)
        if r["ok"]:
            print(f"запуск {i}: перший={r['first']:.2f} с  "
                  f"макс_пауза={r['max_gap']:.2f} с  разом={r['total']:.2f} с  "
                  f"фрагментів={r['chunks']}")
        else:
            print(f"запуск {i}: ПОМИЛКА kind={r['kind']} разом={r['total']:.2f} с")

    ok = [r for r in runs if r["ok"]]
    summary = {}
    if ok:
        firsts = [r["first"] for r in ok]
        gaps = [r["max_gap"] for r in ok]
        totals = [r["total"] for r in ok]
        summary = {
            "first_median": statistics.median(firsts), "first_max": max(firsts),
            "gap_median": statistics.median(gaps), "gap_max": max(gaps),
            "total_median": statistics.median(totals), "total_max": max(totals),
        }
        print("\nПідсумок:")
        for k, v in summary.items():
            print(f"  {k}: {v:.2f} с")
    print(f"\nПоточні таймаути: на спробу={TIMEOUT} с, "
          f"бездіяльність={IDLE_TIMEOUT} с, разом={TOTAL_TIMEOUT} с")

    OUT.write_text(json.dumps({"timeouts": {"timeout": TIMEOUT, "idle": IDLE_TIMEOUT,
                                            "total": TOTAL_TIMEOUT},
                               "runs": runs, "summary": summary},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Збережено: {OUT}")


if __name__ == "__main__":
    main()