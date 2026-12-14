"""DROP completion metrics: F1 and exact match."""

from eval_framework.external.drop_process_results import process_results
from eval_framework.llm.base import BaseLLM
from eval_framework.metrics.base import Metric, MetricResult, MetricsAccumulator
from eval_framework.shared.types import (
    BaseMetricContext,
    Completion,
    extract_context_metric,
)


class DropMetricContext(BaseMetricContext):
    """Context for DROP completion metrics. answer_tuples: list of gold answers (each a list of strings)."""

    answer_tuples: list[list[str]]


class DropF1ExactMatch(Metric[Completion], MetricsAccumulator[Completion]):
    """DROP F1 and exact match. Requires DropMetricContext with answer_tuples."""

    _NAME = "Drop F1"

    def names(self) -> list[tuple[str, str | None]]:
        return [(self._NAME, "f1"), (self._NAME, "exact_match")]

    def display_name(self) -> str:
        return self._NAME

    def accumulator(self) -> MetricsAccumulator[Completion]:
        return self

    def calculate(self, response: Completion, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        context = extract_context_metric(response, DropMetricContext)
        # Gold: list of tuples (stored as list of lists)
        answer_tuples = [list(a) for a in context.answer_tuples]
        # Parse completion: comma-separated spans or single string
        raw = (response.completion or "").strip()
        pred_spans = [s.strip() for s in raw.split(",") if s.strip()] if raw else []
        if not pred_spans:
            pred_spans = [raw]

        doc = {"answers": answer_tuples}
        out = process_results(doc, pred_spans)

        return [
            MetricResult(
                metric_name=f"{self._NAME}/{key}",
                value=out[key],
                higher_is_better=True,
            )
            for key in ("f1", "exact_match")
        ]
