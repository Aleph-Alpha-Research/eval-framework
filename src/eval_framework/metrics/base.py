from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ConfigDict

from eval_framework.llm.base import BaseLLM
from eval_framework.metrics.aggregators.aggregators import Aggregator
from eval_framework.shared.types import Error


class MetricResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    metric_name: str
    value: float | None
    higher_is_better: bool
    llm_judge_prompt: str | None = None
    llm_judge_response: str | None = None
    code_execution_trace: str | None = None
    error: Error | None = None


class classproperty:
    def __init__(self, method: Any) -> None:
        self.method = method

    def __get__(self, instance: Any, cls: Any) -> Any:
        return self.method(cls)


class MetricsAccumulator[Response](ABC):
    """The scoring half of a metric for one run: ``prepare`` once over the run's responses, then
    ``calculate`` per response. ``Metric.accumulator`` creates one per run, so any state it keeps
    (pairing buffers, caches, failure streaks) dies with the run instead of leaking into the next."""

    @abstractmethod
    def calculate(self, response: Response, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        """Score one response. ``judge`` is the run's LLM judge, or ``None`` in a run configured
        without one. Metrics that score without a judge ignore it."""
        raise NotImplementedError

    def prepare(self, responses: list[Response]) -> None:
        """Prepare before calculating per-response results.
        This is needed for metrics that depend on variables derived from all of the responses."""


class Metric[Response](ABC):
    """A metric's identity and configuration, as benchmarks declare it and results are keyed by it.
    Scoring happens on the accumulator it creates; a metric whose ``calculate`` keeps no running
    state may subclass both and return itself."""

    NAME: str
    KEYS: list[str] | None = None
    # The aggregator determines how to aggregate the results of a metric for a single
    # sample over multiple runs (LLM calls). We default to averaging and thus making
    # macro averaging the overall computation default.
    AGGREGATORS: list[Aggregator] = []
    # Responses graded at once. Defaults to 1: e.g. the math metrics time out via signal.alarm(),
    # which is main-thread-only and a single process-wide timer.
    MAX_WORKERS: int = 1

    @classproperty
    def NAMES(cls) -> list[str]:
        if cls.KEYS is None:
            return [cls.NAME]
        return [f"{cls.NAME}/{k}" for k in cls.KEYS]

    def names(self) -> list[tuple[str, str | None]]:
        """The ``(metric_name, key)`` pairs ``calculate`` can emit, as persisted in result rows —
        for consumers that must predict a metric's emissions without running it.
        """
        pairs: list[tuple[str, str | None]] = []
        for name in self.NAMES:
            metric_name, _, key = name.partition("/")
            pairs.append((metric_name, key or None))
        return pairs

    def id(self) -> str:
        """Identifies this metric in persisted results: resume deduplication, aggregator dispatch,
        and the aggregated report keys. Stable across runs and unique within a benchmark."""
        return type(self).__name__

    @abstractmethod
    def accumulator(self) -> MetricsAccumulator[Response]:
        """The accumulator scoring this metric for one run."""
        raise NotImplementedError

    def is_judge_metric(self) -> bool:
        """Whether ``calculate`` scores with the run's LLM judge. We use this to decide wether to
        instantiate the judge in the first place.
        """
        return False
