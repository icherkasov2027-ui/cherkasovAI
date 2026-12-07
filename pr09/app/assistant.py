import json
import os
import time
from dataclasses import dataclass, field
from dotenv import load_dotenv
from app import llm, tools

load_dotenv()

MAX_ROUNDS = int(os.getenv("TOOL_MAX_ROUNDS", "3"))


@dataclass
class ToolTrace:
    round: int
    name: str
    arguments: str
    status: str
    reason: str | None = None
    result: dict | list | str | None = None
    elapsed: float | None = None


@dataclass
class Answer:
    text: str
    calls: list[ToolTrace] = field(default_factory=list)
    rounds: int = 0
    stopped: str = "answer"
    model: str | None = None
    elapsed: dict = field(default_factory=dict)
    usage: dict | None = None


def answer(question: str, customer_id: str) -> Answer:
    ctx = tools.Context(customer_id=str(customer_id))
    messages = llm.build_messages(question)
    tool_specs = tools.specs()

    traces: list[ToolTrace] = []
    model_time = 0.0
    tools_time = 0.0
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    used_model = llm.MODEL

    for round_idx in range(1, MAX_ROUNDS + 1):
        try:
            res = llm.chat(messages, tool_specs, tool_choice="auto")
        except llm.LLMError as e:
            return Answer(
                text=f"Виникла технічна помилка під час звернення до моделі: {e}",
                calls=traces,
                rounds=round_idx,
                stopped="error",
                model=used_model,
                elapsed={"model": round(model_time, 3), "tools": round(tools_time, 3)},
                usage=total_usage,
            )

        used_model = res.get("model", used_model)
        model_time += res.get("elapsed", 0.0)
        u = res.get("usage") or {}
        total_usage["prompt_tokens"] += u.get("prompt_tokens", 0)
        total_usage["completion_tokens"] += u.get("completion_tokens", 0)
        total_usage["total_tokens"] += u.get("total_tokens", 0)

        tool_calls = res.get("tool_calls") or []
        if not tool_calls:
            return Answer(
                text=res.get("text") or "Не вдалося сформувати відповідь.",
                calls=traces,
                rounds=round_idx,
                stopped="answer",
                model=used_model,
                elapsed={"model": round(model_time, 3), "tools": round(tools_time, 3)},
                usage=total_usage,
            )

        messages.append(res["message"])

        for tc in tool_calls:
            fn = tc["function"]
            fn_name = fn["name"]
            raw_args = fn.get("arguments", "{}")

            t0 = time.perf_counter()
            tool_res = tools.call(fn_name, raw_args, ctx)
            dt = round(time.perf_counter() - t0, 4)
            tools_time += dt

            traces.append(
                ToolTrace(
                    round=round_idx,
                    name=fn_name,
                    arguments=raw_args,
                    status=tool_res.status,
                    reason=tool_res.reason,
                    result=tool_res.content,
                    elapsed=dt,
                )
            )

            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": json.dumps(tool_res.content, ensure_ascii=False),
            })

    return Answer(
        text="Не вдалося завершити обробку запиту в межах дозволеної кількості кроків.",
        calls=traces,
        rounds=MAX_ROUNDS,
        stopped="limit",
        model=used_model,
        elapsed={"model": round(model_time, 3), "tools": round(tools_time, 3)},
        usage=total_usage,
    )