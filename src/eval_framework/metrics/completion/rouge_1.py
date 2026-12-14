from eval_framework.exceptions import LogicError
from eval_framework.llm.base import BaseLLM
from eval_framework.metrics.base import Metric, MetricResult, MetricsAccumulator
from eval_framework.metrics.completion.f1 import calculate_f1
from eval_framework.shared.types import Completion


class ROUGE_1(Metric[Completion], MetricsAccumulator[Completion]):
    """ROUGE-1"""

    _NAME = "ROUGE-1"

    def names(self) -> list[tuple[str, str | None]]:
        return [(self._NAME, None)]

    def display_name(self) -> str:
        return self._NAME

    def accumulator(self) -> MetricsAccumulator[Completion]:
        return self

    def calculate(self, response: Completion, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        if response.completion == "":
            return [MetricResult(metric_name=self._NAME, value=0.0, higher_is_better=True)]
        if None in response.ground_truth_list:
            raise LogicError("When calculating ROUGE-1 ground_truth cannot be None.")

        # ROUGE-1 captures word sequence similarity by focusing on unigrams
        rouge = max([_calculate_rouge_1(response.completion, gt) for gt in response.ground_truth_list])  # type: ignore[arg-type]
        return [MetricResult(metric_name=self._NAME, value=float(rouge), higher_is_better=True)]


def _calculate_rouge_1(candidate: str, reference: str) -> float:
    """
    Calculate ROUGE-1 precision, recall, and F1 score between candidate and reference texts.
    """

    # Tokenize the candidate and reference summaries
    candidate_tokens = candidate.split()
    reference_tokens = reference.split()

    return calculate_f1(reference_tokens, candidate_tokens)
