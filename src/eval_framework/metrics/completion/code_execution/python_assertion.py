from llm_sandbox.exceptions import SandboxTimeoutError

from eval_framework.llm.base import BaseLLM
from eval_framework.metrics.base import Metric, MetricResult, MetricsAccumulator
from eval_framework.metrics.completion.code_execution.sandbox import DockerReturnedEmptyOutput, run_python_code
from eval_framework.shared.types import Completion


class CodeCompletionAssertion(Metric[Completion], MetricsAccumulator[Completion]):
    _NAME = "Code Completion Accuracy"
    IMAGE = "python:3.12-slim"
    RUNTIME_CONFIGS: dict[str, str] | None = {"mem_limit": "512m"}
    PACKAGES: list[str] | None = None

    def names(self) -> list[tuple[str, str | None]]:
        return [(self._NAME, None)]

    def display_name(self) -> str:
        return self._NAME

    def accumulator(self) -> MetricsAccumulator[Completion]:
        return self

    def calculate(self, response: Completion, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        # this will always be a list, if return is "" this will be an empty list
        code = response.completion
        try:
            output = run_python_code(
                code, image=self.IMAGE, runtime_configs=self.RUNTIME_CONFIGS, packages=self.PACKAGES
            )
        except (SandboxTimeoutError, DockerReturnedEmptyOutput):
            # The submitted code timed out (e.g. an infinite loop) -- a failing sample, not an infra
            # problem.
            import traceback

            return [
                MetricResult(
                    metric_name=self._NAME,
                    value=0.0,
                    higher_is_better=True,
                    code_execution_trace=traceback.format_exc(),
                )
            ]

        # Split and filter out empty strings
        output_parts = [part for part in output.split() if part.strip()]

        if not output_parts:
            last_output = ""
        else:
            last_output = output_parts[-1]

        success = last_output == "True"
        return [
            MetricResult(
                metric_name=self._NAME,
                value=1.0 if success else 0.0,
                higher_is_better=True,
                code_execution_trace=output,
            )
        ]


class HumanEvalPlusCodeCompletionAssertion(CodeCompletionAssertion):
    """CodeCompletionAssertion with numpy installed in the sandbox, needed by some HumanEvalPlus tests."""

    PACKAGES = ["numpy"]


class LBPPCodeCompletionAssertion(CodeCompletionAssertion):
    """CodeCompletionAssertion with the third-party packages some LBPP solutions and tests import."""

    PACKAGES = ["numpy", "pandas", "pytest"]
