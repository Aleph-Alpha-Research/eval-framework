"""Deprecated wrapper for prefix BPB. Use ``BitsPerByteVariantsLoglikelihood``."""

from eval_framework.llm.base import BaseLLM
from eval_framework.metrics.base import Metric, MetricResult, MetricsAccumulator
from eval_framework.metrics.loglikelihood.bpb_variants_common import (
    ALIAS_RULE,
    K0,
    K_ENTRY,
    K_RATE,
    compute_prefix_bpb_results,
    select_ground_truth,
)
from eval_framework.shared.types import Error, Loglikelihood

__all__ = [
    "ALIAS_RULE",
    "K0",
    "K_ENTRY",
    "K_RATE",
    "PrefixBitsPerByte",
    "compute_prefix_bpb_results",
]


class PrefixBitsPerByte(Metric[Loglikelihood], MetricsAccumulator[Loglikelihood]):
    """Use ``BitsPerByteVariantsLoglikelihood`` instead."""

    _NAME = "PrefixBPB"
    _SIDECARS = ("PrefixBPB_rate", "PrefixBPB_entryCost", "PrefixBPB_contentBytes")

    def names(self) -> list[tuple[str, str | None]]:
        return [(name, None) for name in (self._NAME, *self._SIDECARS)]

    def display_name(self) -> str:
        return self._NAME

    def accumulator(self) -> MetricsAccumulator[Loglikelihood]:
        return self

    def _all_error(self, message: str, response: Loglikelihood) -> list[MetricResult]:
        err = Error(error_class="ValueError", message=message, traceback="")
        names = (self._NAME, *self._SIDECARS)
        return [MetricResult(metric_name=n, value=None, higher_is_better=False, error=err) for n in names]

    def calculate(self, response: Loglikelihood, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        ground_truth = select_ground_truth(response)
        if ground_truth is None:
            return self._all_error("No ground-truth answer found in loglikelihoods", response)

        results = compute_prefix_bpb_results(response, ground_truth)
        if not results:
            return self._all_error(
                "No per-token logprobs available for the ground truth (backend did not emit them)", response
            )
        return results
