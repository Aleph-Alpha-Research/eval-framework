"""Extended bits-per-byte for loglikelihood responses.

Emits the standard ``BitsPerByte`` ratio, corpus-aggregation fields, and prefix
BPB when per-token logprobs exist.
"""

from eval_framework.llm.base import BaseLLM
from eval_framework.metrics.base import Metric, MetricResult, MetricsAccumulator
from eval_framework.metrics.loglikelihood.bpb_variants_common import compute_all_bpb_results
from eval_framework.shared.types import Loglikelihood


class BitsPerByteVariantsLoglikelihood(Metric[Loglikelihood], MetricsAccumulator[Loglikelihood]):
    """Standard BPB plus prefix, prior, and corpus companion fields."""

    NAME = "BitsPerByteVariants"

    def accumulator(self) -> MetricsAccumulator[Loglikelihood]:
        return self

    def calculate(self, response: Loglikelihood, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        return compute_all_bpb_results(response)
