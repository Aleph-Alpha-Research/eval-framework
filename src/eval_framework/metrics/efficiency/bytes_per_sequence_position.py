from eval_framework.llm.base import BaseLLM
from eval_framework.metrics.base import Metric, MetricResult, MetricsAccumulator
from eval_framework.shared.types import Completion, Loglikelihood


class BytesLoglikelihood(Metric[Loglikelihood], MetricsAccumulator[Loglikelihood]):
    _NAME = "Bytes"

    def names(self) -> list[tuple[str, str | None]]:
        return [(self._NAME, None)]

    def display_name(self) -> str:
        return self._NAME

    def accumulator(self) -> MetricsAccumulator[Loglikelihood]:
        return self

    def calculate(self, response: Loglikelihood, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        if response.concat_compression is None:
            value = None
        else:
            value = response.concat_compression.num_bytes

        return [MetricResult(metric_name=self._NAME, value=value, higher_is_better=True)]


class SequencePositionsLoglikelihood(Metric[Loglikelihood], MetricsAccumulator[Loglikelihood]):
    _NAME = "SequencePositions"

    def names(self) -> list[tuple[str, str | None]]:
        return [(self._NAME, None)]

    def display_name(self) -> str:
        return self._NAME

    def accumulator(self) -> MetricsAccumulator[Loglikelihood]:
        return self

    def calculate(self, response: Loglikelihood, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        if response.concat_compression is None:
            value = None
        else:
            value = response.concat_compression.num_tokens
        return [MetricResult(metric_name=self._NAME, value=value, higher_is_better=True)]


class BytesCompletion(Metric[Completion], MetricsAccumulator[Completion]):
    _NAME = "Bytes"

    def names(self) -> list[tuple[str, str | None]]:
        return [(self._NAME, None)]

    def display_name(self) -> str:
        return self._NAME

    def accumulator(self) -> MetricsAccumulator[Completion]:
        return self

    def calculate(self, response: Completion, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        if response.concat_compression is None:
            value = None
        else:
            value = response.concat_compression.num_bytes

        return [MetricResult(metric_name=self._NAME, value=value, higher_is_better=True)]


class SequencePositionsCompletion(Metric[Completion], MetricsAccumulator[Completion]):
    _NAME = "SequencePositions"

    def names(self) -> list[tuple[str, str | None]]:
        return [(self._NAME, None)]

    def display_name(self) -> str:
        return self._NAME

    def accumulator(self) -> MetricsAccumulator[Completion]:
        return self

    def calculate(self, response: Completion, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        if response.concat_compression is None:
            value = None
        else:
            value = response.concat_compression.num_tokens
        return [MetricResult(metric_name=self._NAME, value=value, higher_is_better=True)]
