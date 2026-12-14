from eval_framework.exceptions import LogicError
from eval_framework.llm.base import BaseLLM
from eval_framework.metrics.base import Metric, MetricResult, MetricsAccumulator
from eval_framework.metrics.completion.f1 import calculate_f1
from eval_framework.shared.types import Completion


class ROUGE_2(Metric[Completion], MetricsAccumulator[Completion]):
    """ROUGE-2"""

    _NAME = "ROUGE-2"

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
            raise LogicError("When calculating ROUGE-2 ground_truth cannot be None.")

        # ROUGE-2 captures word sequence similarity by focusing on bigrams,
        # which makes it sensitive to the order and co-occurrence of words to some extent.
        rouge = max([_calculate_rouge_2(response.completion, gt) for gt in response.ground_truth_list])  # type: ignore[arg-type]
        return [MetricResult(metric_name=self._NAME, value=float(rouge), higher_is_better=True)]


def _generate_bigrams(tokens: list[str]) -> list[tuple[str, str]]:
    """Generate bigrams from a list of tokens."""
    return [(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)]


def _calculate_rouge_2(completion: str, ground_truth: str) -> float:
    """
    Calculate ROUGE-2 precision, recall, and F1 score between candidate and reference texts.
    """

    # Tokenize the candidate and reference summaries
    candidate_tokens = completion.split()
    reference_tokens = ground_truth.split()

    # Generate bigrams for candidate and reference
    candidate_bigrams = _generate_bigrams(candidate_tokens)
    reference_bigrams = _generate_bigrams(reference_tokens)

    return calculate_f1(reference_bigrams, candidate_bigrams)
