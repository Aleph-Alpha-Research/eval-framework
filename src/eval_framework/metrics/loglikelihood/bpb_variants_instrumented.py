"""Deprecated ``BitsPerByteVariantsLoglikelihood`` wrapper."""

from eval_framework.llm.base import BaseLLM
from eval_framework.metrics.base import Metric, MetricResult, MetricsAccumulator
from eval_framework.metrics.loglikelihood.bpb_variants_common import (
    ALIAS_RULE,
    STANDARD_METRIC_NAMES,
    compute_all_bpb_results,
    compute_standard_bpb_results,
    list_ground_truth_candidates,
    select_ground_truth,
    standard_bpb_error,
)
from eval_framework.shared.types import Loglikelihood

__all__ = [
    "ALIAS_RULE",
    "InstrumentedBitsPerByte",
    "compute_standard_bpb_results",
    "list_ground_truth_candidates",
    "select_ground_truth",
    "standard_bpb_error",
]


class InstrumentedBitsPerByte(Metric[Loglikelihood], MetricsAccumulator[Loglikelihood]):
    """Use ``BitsPerByteVariantsLoglikelihood`` instead."""

    _NAME = "BitsPerByteVariants"

    def names(self) -> list[tuple[str, str | None]]:
        return [(name, None) for name in STANDARD_METRIC_NAMES]

    def display_name(self) -> str:
        return self._NAME

    def accumulator(self) -> MetricsAccumulator[Loglikelihood]:
        return self

    def calculate(self, response: Loglikelihood, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        results = compute_all_bpb_results(response)
        return [r for r in results if r.metric_name.startswith("BitsPerByte")]
