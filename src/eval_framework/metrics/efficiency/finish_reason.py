from eval_framework.llm.base import BaseLLM
from eval_framework.metrics.base import Metric, MetricResult, MetricsAccumulator
from eval_framework.shared.types import Completion


class FinishReason(Metric[Completion], MetricsAccumulator[Completion]):
    """Why the backend ended the generation, as one 0/1 indicator per reason.

    Averaged over a benchmark, each key becomes a rate: `FinishReason/Repetition`
    is the share of completions vLLM aborted through its `repetition_detection`
    sampling parameter (looping output), `FinishReason/Length` the share that hit
    `max_tokens`, and `FinishReason/Stop` the share that ended on their own (EOS
    or a stop sequence). Reasons outside these keys (e.g. `tool_calls`) count as
    0 for all of them.

    Reads the `finish_reason` backends already attach to the response. All values
    are None when the backend did not report one (e.g. HuggingFace) or when the
    sample errored, so such samples do not dilute the rates.
    """

    _NAME = "FinishReason"
    _REASONS = {"Stop": "stop", "Length": "length", "Repetition": "repetition"}

    def names(self) -> list[tuple[str, str | None]]:
        return [(self._NAME, key) for key in self._REASONS]

    def display_name(self) -> str:
        return self._NAME

    def accumulator(self) -> MetricsAccumulator[Completion]:
        return self

    def calculate(self, response: Completion, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        finish_reason = response.raw_completion_finish_reason
        if finish_reason is None:
            values: dict[str, float | None] = {key: None for key in self._REASONS}
        else:
            values = {key: float(finish_reason.lower() == reason) for key, reason in self._REASONS.items()}

        return [
            MetricResult(
                metric_name=f"{self._NAME}/{key}",
                value=value,
                higher_is_better=key == "Stop",
            )
            for key, value in values.items()
        ]
