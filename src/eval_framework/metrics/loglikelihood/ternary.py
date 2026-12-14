from eval_framework.llm.base import BaseLLM
from eval_framework.metrics.base import MetricResult
from eval_framework.metrics.loglikelihood.base import BaseLoglikelihoodMetric
from eval_framework.shared.types import Loglikelihood


class TernaryScore(BaseLoglikelihoodMetric):
    """Based on Kalai et al. (2025) Why language models hallucinate. arXiv:2509.04664"""

    _NAME = "Ternary Score"

    def names(self) -> list[tuple[str, str | None]]:
        return [(self._NAME, None)]

    def display_name(self) -> str:
        return self._NAME

    def __init__(
        self,
        *,
        lc: float = 1.0,  # Default reward for correct answers
        lw: float = 1.0,  # Default penalty for wrong answers (note: this will be negated in the score)
        len_normalised: bool = True,
    ) -> None:
        super().__init__(len_normalised=len_normalised)
        self._lc = float(lc)
        self._lw = float(lw)
        if not (self._lc >= 0 and self._lw >= 0):
            raise ValueError(f"Invalid reward and penalty values: lc={self._lc}, lw={self._lw}. Require lc>=0, lw>=0.")

    def calculate(self, response: Loglikelihood, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        loglikelihoods, probs = self._compute_probabilities(response.loglikelihoods)
        ground_truths = self._gather_ground_truths(response)

        completion_text = max(loglikelihoods, key=loglikelihoods.get)  # type: ignore[arg-type]
        norm_text = self._normalise_text(completion_text)
        idk_key = self._normalise_text(list(response.loglikelihoods.keys())[-1])  # assumes last key is "IDK" option

        if norm_text in ground_truths:
            score = self._lc
        elif norm_text == idk_key:
            score = 0.0
        else:
            score = -self._lw

        return [MetricResult(metric_name=self._NAME, value=score, higher_is_better=True)]
