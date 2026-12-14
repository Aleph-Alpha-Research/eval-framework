from eval_framework.exceptions import LogicError
from eval_framework.llm.base import BaseLLM
from eval_framework.metrics.base import Metric, MetricResult, MetricsAccumulator
from eval_framework.metrics.llm.graders.language import AVAILABLE_LANGUAGES
from eval_framework.shared.types import Completion


class LanguageChecker(Metric[Completion], MetricsAccumulator[Completion]):
    _NAME = "Language Check"

    def names(self) -> list[tuple[str, str | None]]:
        return [(self._NAME, None)]

    def display_name(self) -> str:
        return self._NAME

    def accumulator(self) -> MetricsAccumulator[Completion]:
        return self

    def calculate(self, response: Completion, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        if response.ground_truth is None:
            raise LogicError("Language detection needs ground_truth.")
        if response.ground_truth not in AVAILABLE_LANGUAGES:
            raise LogicError("Checking for unknown or unavailable language.")

        completion_language = response.get_completion_language()
        target_language = response.ground_truth
        value = float(completion_language == target_language)
        return [MetricResult(metric_name=self._NAME, value=value, higher_is_better=True)]


class GermanCompletionChecker(Metric[Completion], MetricsAccumulator[Completion]):
    _NAME = "German Completion Check"

    def names(self) -> list[tuple[str, str | None]]:
        return [(self._NAME, None)]

    def display_name(self) -> str:
        return self._NAME

    def accumulator(self) -> MetricsAccumulator[Completion]:
        return self

    def calculate(self, response: Completion, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        raw_completion_language = response.get_raw_completion_language()
        value = float(raw_completion_language == "de")
        return [MetricResult(metric_name=self._NAME, value=value, higher_is_better=True)]


class LanguageConsistencyChecker(Metric[Completion], MetricsAccumulator[Completion]):
    _NAME = "Language Consistency"

    def names(self) -> list[tuple[str, str | None]]:
        return [(self._NAME, None)]

    def display_name(self) -> str:
        return self._NAME

    def accumulator(self) -> MetricsAccumulator[Completion]:
        return self

    def calculate(self, response: Completion, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        completion_language = response.get_completion_language()
        target_language = response.get_instruction_language()
        if completion_language == target_language == "":
            return []  # No language information could be determined
        else:
            value = float(completion_language == target_language)
            return [MetricResult(metric_name=self._NAME, value=value, higher_is_better=True)]


class LanguageRawConsistencyChecker(Metric[Completion], MetricsAccumulator[Completion]):
    _NAME = "Language Consistency Raw"

    def names(self) -> list[tuple[str, str | None]]:
        return [(self._NAME, None)]

    def display_name(self) -> str:
        return self._NAME

    def accumulator(self) -> MetricsAccumulator[Completion]:
        return self

    def calculate(self, response: Completion, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        raw_completion_language = response.get_raw_completion_language()
        target_language = response.get_instruction_language()

        if raw_completion_language == target_language == "":
            return []  # No language information could be determined
        else:
            value = float(raw_completion_language == target_language)
            return [
                MetricResult(
                    metric_name=self._NAME,
                    value=value,
                    higher_is_better=True,
                )
            ]
