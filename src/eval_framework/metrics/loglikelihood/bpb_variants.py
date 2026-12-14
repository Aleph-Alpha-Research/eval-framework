"""Extended bits-per-byte for loglikelihood responses.

Emits the standard ``BitsPerByte`` ratio, corpus-aggregation fields, and prefix
BPB when per-token logprobs exist.
"""

from eval_framework.llm.base import BaseLLM
from eval_framework.metrics.base import Metric, MetricResult, MetricsAccumulator
from eval_framework.metrics.loglikelihood.bpb_variants_common import (
    PREFIX_METRIC_NAMES,
    STANDARD_METRIC_NAMES,
    compute_all_bpb_results,
)
from eval_framework.shared.types import Loglikelihood


class BitsPerByteVariantsLoglikelihood(Metric[Loglikelihood], MetricsAccumulator[Loglikelihood]):
    """Standard BPB plus prefix, prior, and corpus companion fields."""

    _NAME = "BitsPerByteVariants"

    def names(self) -> list[tuple[str, str | None]]:
        return [(name, None) for name in (*STANDARD_METRIC_NAMES, *PREFIX_METRIC_NAMES)]

    def display_name(self) -> str:
        return self._NAME

    def accumulator(self) -> MetricsAccumulator[Loglikelihood]:
        return self

    def calculate(self, response: Loglikelihood, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        return compute_all_bpb_results(response)
