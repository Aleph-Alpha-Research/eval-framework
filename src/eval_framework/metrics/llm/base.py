from eval_framework.metrics.base import BaseMetric, MetricResult
from eval_framework.shared.types import Completion


class BaseLLMJudgeMetric(BaseMetric[Completion]):
    """A metric scored by the run's LLM judge, which ``calculate`` receives. Subclassing this is
    what marks a task as judge-scored: the runners fail fast when the config has no judge, and the
    evaluation generator passes one."""

    # Judge calls are network-bound and hold no per-call state. Kept modest: this is the only
    # backpressure against the judge API's rate limit.
    MAX_WORKERS = 100

    def _create_metric_result(
        self,
        metric_name: str,
        higher_is_better: bool,
        value: float | None,
        llm_judge_prompt: str | None = None,
        llm_judge_response: str | None = None,
        code_execution_trace: str | None = None,
    ) -> MetricResult:
        """Helper method to create MetricResult with consistent structure."""
        return MetricResult(
            metric_name=metric_name,
            value=value,
            higher_is_better=higher_is_better,
            llm_judge_prompt=llm_judge_prompt,
            llm_judge_response=llm_judge_response,
            code_execution_trace=code_execution_trace,
        )
