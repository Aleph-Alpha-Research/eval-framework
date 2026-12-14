import numpy as np

from eval_framework.llm.base import BaseLLM
from eval_framework.metrics.base import Metric, MetricResult, MetricsAccumulator
from eval_framework.shared.types import Loglikelihood


class ProbabilityMass(Metric[Loglikelihood], MetricsAccumulator[Loglikelihood]):
    _NAME = "Probability Mass"

    def names(self) -> list[tuple[str, str | None]]:
        return [(self._NAME, None)]

    def display_name(self) -> str:
        return self._NAME

    def accumulator(self) -> MetricsAccumulator[Loglikelihood]:
        return self

    def calculate(self, response: Loglikelihood, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        assert isinstance(response.ground_truth, list)
        # https://docs.python.org/3.10/library/stdtypes.html?highlight=dictview#dictionary-view-objects
        in_ground_truths = [completion in response.ground_truth for completion in response.loglikelihoods]
        log_probs = list(response.loglikelihoods.values())

        probs = np.exp(log_probs) / np.sum(np.exp(log_probs))
        prob_mass = np.sum(probs[in_ground_truths])

        return [MetricResult(metric_name=self._NAME, value=float(prob_mass), higher_is_better=True)]


class ProbabilityMassNorm(Metric[Loglikelihood], MetricsAccumulator[Loglikelihood]):
    _NAME = "Probability Mass Normalized"

    def names(self) -> list[tuple[str, str | None]]:
        return [(self._NAME, None)]

    def display_name(self) -> str:
        return self._NAME

    def accumulator(self) -> MetricsAccumulator[Loglikelihood]:
        return self

    def calculate(self, response: Loglikelihood, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        assert isinstance(response.ground_truth, list)
        # len normalized

        output_len_normalized = {}
        for k, v in response.loglikelihoods.items():
            completion_length = len(k)

            if completion_length != 0:
                output_len_normalized[k] = v / completion_length
            else:
                output_len_normalized[k] = v

        log_probs = list(output_len_normalized.values())
        in_ground_truths = [completion in response.ground_truth for completion in response.loglikelihoods]
        log_probs = list(output_len_normalized.values())

        probs = np.exp(log_probs) / np.sum(np.exp(log_probs))
        prob_mass_norm = np.sum(probs[in_ground_truths])

        return [MetricResult(metric_name=self._NAME, value=prob_mass_norm, higher_is_better=True)]
