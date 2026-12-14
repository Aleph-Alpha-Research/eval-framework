from typing import Any

from eval_framework.external.ifeval_impl.utils import process_results
from eval_framework.llm.base import BaseLLM
from eval_framework.metrics.base import Metric, MetricResult, MetricsAccumulator
from eval_framework.shared.types import BaseMetricContext, Completion, extract_context_metric


class IFEvalMetricContext(BaseMetricContext):
    key: int
    instruction_id_list: list[str]
    prompt: str
    additional_kwargs: list[dict[str, Any]]


class IFEvalMetric(Metric[Completion], MetricsAccumulator[Completion]):
    _NAME = "IFEval"

    def names(self) -> list[tuple[str, str | None]]:
        return [
            (self._NAME, "prompt_level_strict_acc"),
            (self._NAME, "prompt_level_loose_acc"),
            (self._NAME, "inst_level_strict_acc"),
            (self._NAME, "inst_level_loose_acc"),
        ]

    def display_name(self) -> str:
        return self._NAME

    def accumulator(self) -> MetricsAccumulator[Completion]:
        return self

    def calculate(self, response: Completion, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        context = extract_context_metric(response, IFEvalMetricContext)

        grading = process_results(context, [response.completion])

        results = [
            MetricResult(
                metric_name=f"{self._NAME}/prompt_level_strict_acc",
                value=float(grading["prompt_level_strict_acc"]),
                higher_is_better=True,
            ),
            MetricResult(
                metric_name=f"{self._NAME}/prompt_level_loose_acc",
                value=float(grading["prompt_level_loose_acc"]),
                higher_is_better=True,
            ),
        ]
        # this framework does not support a custom aggregation step (see agg_inst_level_acc()) so work around
        # by returning the result for each instruction as a separate MetricResult
        results += [
            MetricResult(
                metric_name=f"{self._NAME}/inst_level_strict_acc",
                value=float(v),
                higher_is_better=True,
            )
            for v in grading["inst_level_strict_acc"]
        ]
        results += [
            MetricResult(
                metric_name=f"{self._NAME}/inst_level_loose_acc",
                value=float(v),
                higher_is_better=True,
            )
            for v in grading["inst_level_loose_acc"]
        ]
        return results
