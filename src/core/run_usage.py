"""pydantic-ai 실행 결과의 응답별 모델·토큰·비용. 결과 메타데이터(`llm_usage`)에 남겨 대체 모델 사용과 비용을 본다."""

from __future__ import annotations

from typing import Any


def run_usage(run_result: Any) -> list[dict[str, Any]]:
    """응답마다 {model, input, output, cache_read, cache_write, cost(USD 또는 None), finish}.

    비용은 응답에 담긴 값이 없으면 pydantic-ai의 가격표(genai-prices)로 계산하고, 가격표에 없는 모델은 None이다.
    """
    out: list[dict[str, Any]] = []
    for message in run_result.all_messages():
        if getattr(message, "kind", None) != "response":
            continue
        usage = message.usage
        cost = usage.cost
        if cost is None:
            try:
                cost = message.cost().total_price
            except LookupError:
                cost = None
        out.append(
            {
                "model": message.model_name,
                "input": usage.input_tokens,
                "output": usage.output_tokens,
                "cache_read": usage.cache_read_tokens,
                "cache_write": usage.cache_write_tokens,
                "cost": float(cost) if cost is not None else None,
                "finish": message.finish_reason,
            }
        )
    return out
