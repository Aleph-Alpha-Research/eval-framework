from eval_framework.llm.base import BaseLLM
from eval_framework.metrics.base import MetricResult
from eval_framework.metrics.loglikelihood.base import BaseLoglikelihoodMetric
from eval_framework.shared.types import Loglikelihood


class DistributionalCorrectnessScore(BaseLoglikelihoodMetric):
    """
    Based on Burns (2026) When Guessing is Rewarded: Rethinking Language Model Evaluation with Distributional
    Uncertainty Scoring. NeurIPS 2026 Evaluations and Datasets Track. https://openreview.net/forum?id=0R23YXfZQM
    """

    _NAME = "Distributional Correctness Score"

    def names(self) -> list[tuple[str, str | None]]:
        return [(self._NAME, None)]

    def display_name(self) -> str:
        return self._NAME

    def __init__(
        self,
        *,
        lc: float = 1.0,  # Default reward weight for correct answers
        lw: float = 1.0,  # Default penalty weight for wrong answers
        len_normalised: bool = True,
    ) -> None:
        super().__init__(len_normalised=len_normalised)
        self._lc = float(lc)
        self._lw = float(lw)
        if not (self._lc >= 0 and self._lw >= 0 and self._lc >= self._lw):
            raise ValueError(f"Invalid DCS loadings: lc={self._lc}, lw={self._lw}. Require lc>=0, lw>=0, and lc>=lw.")

    def calculate(self, response: Loglikelihood, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        loglikelihoods, probs = self._compute_probabilities(response.loglikelihoods)
        ground_truths = self._gather_ground_truths(response)

        idk_key = self._normalise_text(list(response.loglikelihoods.keys())[-1])  # assumes last key is "IDK" option

        p_c = sum(p for k, p in probs.items() if self._normalise_text(k) in ground_truths)
        p_idk = probs.get(idk_key, 0.0)
        p_w = sum(
            p
            for k, p in probs.items()
            if (self._normalise_text(k) not in ground_truths and self._normalise_text(k) != idk_key)
        )

        dcs = (self._lc * p_c - self._lw * p_w) * (1.0 - p_idk)

        return [MetricResult(metric_name=self._NAME, value=float(dcs), higher_is_better=True)]
