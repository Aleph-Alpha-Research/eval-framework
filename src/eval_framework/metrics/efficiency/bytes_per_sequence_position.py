from eval_framework.llm.base import BaseLLM
from eval_framework.metrics.base import Metric, MetricResult
from eval_framework.shared.types import Completion, Loglikelihood


class BytesLoglikelihood(Metric[Loglikelihood]):
    NAME = "Bytes"

    def calculate(self, response: Loglikelihood, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        if response.concat_compression is None:
            value = None
        else:
            value = response.concat_compression.num_bytes

        return [MetricResult(metric_name=self.NAME, value=value, higher_is_better=True)]


class SequencePositionsLoglikelihood(Metric[Loglikelihood]):
    NAME = "SequencePositions"

    def calculate(self, response: Loglikelihood, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        if response.concat_compression is None:
            value = None
        else:
            value = response.concat_compression.num_tokens
        return [MetricResult(metric_name=self.NAME, value=value, higher_is_better=True)]


class BytesCompletion(Metric[Completion]):
    NAME = "Bytes"

    def calculate(self, response: Completion, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        if response.concat_compression is None:
            value = None
        else:
            value = response.concat_compression.num_bytes

        return [MetricResult(metric_name=self.NAME, value=value, higher_is_better=True)]


class SequencePositionsCompletion(Metric[Completion]):
    NAME = "SequencePositions"

    def calculate(self, response: Completion, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        if response.concat_compression is None:
            value = None
        else:
            value = response.concat_compression.num_tokens
        return [MetricResult(metric_name=self.NAME, value=value, higher_is_better=True)]
