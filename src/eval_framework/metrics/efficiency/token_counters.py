from eval_framework.llm.base import BaseLLM
from eval_framework.metrics.base import Metric, MetricResult, MetricsAccumulator
from eval_framework.shared.types import Completion


class TokenCounts(Metric[Completion], MetricsAccumulator[Completion]):
    """Number of tokens the model generated for the completion, and how many of
    those were spent on reasoning (thinking).

    Reads the token counts backends already attach to the response, so no extra
    tokenisation is performed. Each value independently falls back to None when
    the backend did not report that particular count or when the sample errored.
    Reasoning counts are only exposed by some backends (e.g. OpenAI reasoning
    models via `usage.completion_tokens_details.reasoning_tokens`, or vLLM
    started with `--reasoning-parser`); non-reasoning models and backends that
    do not surface a per-response count return None for that key.
    """

    _NAME = "TokenCounts"

    def names(self) -> list[tuple[str, str | None]]:
        return [(self._NAME, "Completion"), (self._NAME, "Reasoning")]

    def display_name(self) -> str:
        return self._NAME

    def accumulator(self) -> MetricsAccumulator[Completion]:
        return self

    def calculate(self, response: Completion, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        values: dict[str, float | None] = {
            "Completion": response.raw_completion_num_tokens,
            "Reasoning": response.raw_completion_reasoning_num_tokens,
        }

        return [
            MetricResult(
                metric_name=f"{self._NAME}/{key}",
                value=value,
                higher_is_better=False,
            )
            for key, value in values.items()
        ]
