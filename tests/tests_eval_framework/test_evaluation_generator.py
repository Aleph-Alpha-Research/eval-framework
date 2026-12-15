import threading
import time
from pathlib import Path

import pytest
import wandb

from eval_framework.evaluation_generator import EvaluationGenerator
from eval_framework.llm.base import BaseLLM
from eval_framework.metrics.aggregators.aggregators import IdentifierMean, PassAtK
from eval_framework.metrics.base import Metric, MetricResult, MetricsAccumulator
from eval_framework.metrics.llm.base import BaseLLMJudgeMetric
from eval_framework.response_generator import ResponseGenerator
from eval_framework.result_processors.base import Result
from eval_framework.result_processors.result_processor import ResultsFileProcessor
from eval_framework.shared.types import Completion, Error, Loglikelihood
from eval_framework.tasks.eval_config import EvalConfig
from tests.tests_eval_framework.conftest import MockLLM


class MockMetric:
    NAME = "MockMetric"

    def calculate(self, response: Completion | Loglikelihood, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        return [MetricResult(metric_name="MockMetric", value=1.0, higher_is_better=True)]


class MockPassAtKMetric(Metric, MetricsAccumulator):
    NAME = "ExactMatch"
    AGGREGATORS = [PassAtK(k=1), PassAtK(k=2)]

    def names(self) -> list[tuple[str, str | None]]:
        return [(self.NAME, None)]

    def accumulator(self) -> MetricsAccumulator:
        return self

    def calculate(self, response: Completion | Loglikelihood, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        return []


class MockIdentifierMeanMetric(Metric, MetricsAccumulator):
    NAME = "ExactMatch"
    AGGREGATORS = [IdentifierMean()]

    def names(self) -> list[tuple[str, str | None]]:
        return [(self.NAME, None)]

    def accumulator(self) -> MetricsAccumulator:
        return self

    def calculate(self, response: Completion | Loglikelihood, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        return []


PROBE_CONCURRENCY = 4


class SerialProbeMetric(Metric, MetricsAccumulator):
    """Records the peak number of overlapping calculate() calls."""

    NAME = "SerialProbe"
    lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0

    def names(self) -> list[tuple[str, str | None]]:
        return [(self.NAME, None)]

    def accumulator(self) -> MetricsAccumulator:
        return self

    def calculate(self, response: Completion | Loglikelihood, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        with SerialProbeMetric.lock:
            SerialProbeMetric.in_flight += 1
            SerialProbeMetric.max_in_flight = max(SerialProbeMetric.max_in_flight, SerialProbeMetric.in_flight)
        time.sleep(0.02)
        with SerialProbeMetric.lock:
            SerialProbeMetric.in_flight -= 1
        return [MetricResult(metric_name=self.NAME, value=float(response.result_id), higher_is_better=True)]


class JudgeProbeMetric(BaseLLMJudgeMetric):
    """No __init__, so the generator constructs it exactly like a real judge metric."""

    NAME = "JudgeProbe"
    MAX_WORKERS = PROBE_CONCURRENCY
    barrier = threading.Barrier(PROBE_CONCURRENCY, timeout=10)

    def names(self) -> list[tuple[str, str | None]]:
        return [(self.NAME, None)]

    def calculate(self, response: Completion, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        # Breaks on timeout rather than hanging if the calls are not truly concurrent.
        JudgeProbeMetric.barrier.wait()
        return [MetricResult(metric_name=self.NAME, value=float(response.result_id), higher_is_better=True)]


class FlakyJudge(MockLLM):
    """Fails its first call the way a throttled provider does, then answers."""

    def generate_from_messages(self, messages, *args, **kwargs):  # type: ignore[no-untyped-def]
        if self.generate_counter == 0:
            self.generate_counter += 1
            raise IndexError("list index out of range")
        return super().generate_from_messages(messages, *args, **kwargs)


class JudgeAnswerMetric(BaseLLMJudgeMetric):
    NAME = "JudgeAnswer"

    def names(self) -> list[tuple[str, str | None]]:
        return [(self.NAME, None)]

    def calculate(self, response: Completion, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        assert judge is not None
        answer = judge.generate_from_messages([[]])[0].completion
        return [MetricResult(metric_name=self.NAME, value=float("fake" in answer), higher_is_better=True)]


def _make_completions(count: int) -> list[Completion]:
    return [
        Completion(
            sample_id=i,
            result_id=i,
            subject="subject1",
            prompt="prompt",
            prompt_num_tokens=1,
            completion="completion",
            ground_truth="ground_truth",
            messages=[],
            raw_completion="completion",
            raw_completion_num_tokens=1,
        )
        for i in range(count)
    ]


def _evaluator_with_metadata(tmp_path: Path, **config_kwargs: object) -> EvaluationGenerator:
    """Run the response generator first so metadata.json exists, then return an evaluator."""
    llm = MockLLM()
    config = EvalConfig(
        output_dir=tmp_path,
        num_fewshot=0,
        num_samples=2,
        task_name="HumanEval_OLMES",
        llm_class=llm.__class__,
        **config_kwargs,  # type: ignore[arg-type]
    )
    file_processor = ResultsFileProcessor(tmp_path / "evaluator_test_output")
    ResponseGenerator(llm, config, file_processor).generate()
    return EvaluationGenerator(config, file_processor)


def test_run_metric_calculators_is_serial_by_default(tmp_path: Path) -> None:
    SerialProbeMetric.in_flight = 0
    SerialProbeMetric.max_in_flight = 0

    evaluator = _evaluator_with_metadata(tmp_path)
    evaluator.metrics = [SerialProbeMetric()]
    responses = _make_completions(8)

    results = evaluator._run_metric_calculators(responses)  # type: ignore[arg-type]

    assert SerialProbeMetric.max_in_flight == 1
    assert [r.value for r in results] == [float(i) for i in range(8)]


def test_run_metric_calculators_fans_out_judge_metrics(tmp_path: Path) -> None:
    JudgeProbeMetric.barrier.reset()

    evaluator = _evaluator_with_metadata(tmp_path, llm_judge_class=MockLLM)
    evaluator.metrics = [JudgeProbeMetric()]
    responses = _make_completions(2 * PROBE_CONCURRENCY)

    results = evaluator._run_metric_calculators(responses)  # type: ignore[arg-type]

    assert [r.value for r in results] == [float(i) for i in range(2 * PROBE_CONCURRENCY)]


def test_run_metric_calculators_retries_a_flaky_judge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Given a judge whose first call fails transiently
    monkeypatch.setattr("time.sleep", lambda _: None)
    evaluator = _evaluator_with_metadata(tmp_path, llm_judge_class=FlakyJudge)
    evaluator.metrics = [JudgeAnswerMetric()]

    # When
    results = evaluator._run_metric_calculators(_make_completions(1))  # type: ignore[arg-type]

    # Then the sample is scored from the judge's second answer rather than recorded as an error
    assert results[0].error is None
    assert results[0].value == 1.0


class _SignalsSecondResponseSaved(ResultsFileProcessor):
    saved = threading.Event()

    def append_metrics_results(self, results: list[Result]) -> None:
        super().append_metrics_results(results)
        if any(result.result_id == 1 for result in results):
            _SignalsSecondResponseSaved.saved.set()


class SlowFirstJudgeMetric(BaseLLMJudgeMetric):
    """Judges the first response only once the second's result is saved."""

    NAME = "SlowFirstJudge"
    MAX_WORKERS = 2

    def names(self) -> list[tuple[str, str | None]]:
        return [(self.NAME, None)]

    def calculate(self, response: Completion, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        if response.result_id == 0:
            assert _SignalsSecondResponseSaved.saved.wait(timeout=10), "the second result waited for the first"
        return [MetricResult(metric_name=self.NAME, value=float(response.result_id), higher_is_better=True)]


def test_save_as_completed_saves_a_result_while_an_earlier_one_is_computed(tmp_path: Path) -> None:
    # Given a judge metric whose first response takes until the second's result is saved
    _SignalsSecondResponseSaved.saved.clear()
    config = _evaluator_with_metadata(tmp_path, llm_judge_class=MockLLM).config
    processor = _SignalsSecondResponseSaved(tmp_path / "evaluator_test_output")
    evaluator = EvaluationGenerator(config, processor, save_as_completed=True)
    evaluator.metrics = [SlowFirstJudgeMetric()]

    # When
    results = evaluator._run_metric_calculators(_make_completions(2))  # type: ignore[arg-type]

    # Then results.jsonl lists them as computed, and the results keep the responses' order
    assert [result.result_id for result in processor.load_metrics_results()] == [1, 0]
    assert [result.result_id for result in results] == [0, 1]


class FailsFirstJudgeMetric(BaseLLMJudgeMetric):
    """Fails on the first response, and counts the responses it judges."""

    NAME = "FailsFirstJudge"
    MAX_WORKERS = 2
    lock = threading.Lock()
    judged = 0

    def names(self) -> list[tuple[str, str | None]]:
        return [(self.NAME, None)]

    def calculate(self, response: Completion, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        if response.result_id == 0:
            raise RuntimeError("judge gone")
        time.sleep(0.05)
        with FailsFirstJudgeMetric.lock:
            FailsFirstJudgeMetric.judged += 1
        return [MetricResult(metric_name=self.NAME, value=1.0, higher_is_better=True)]


def test_save_as_completed_stops_judging_once_a_judgment_fails(tmp_path: Path) -> None:
    # Given a judge metric that fails on the first of many responses
    FailsFirstJudgeMetric.judged = 0
    config = _evaluator_with_metadata(tmp_path, llm_judge_class=MockLLM).config
    evaluator = EvaluationGenerator(
        config, ResultsFileProcessor(tmp_path / "evaluator_test_output"), save_as_completed=True
    )
    evaluator.metrics = [FailsFirstJudgeMetric()]

    # When
    with pytest.raises(RuntimeError, match="judge gone"):
        evaluator._run_metric_calculators(_make_completions(40))  # type: ignore[arg-type]

    # Then the responses not yet being judged are left alone
    assert FailsFirstJudgeMetric.judged < 10


def test_evaluator_run_completions(tmp_path: Path) -> None:
    llm = MockLLM()

    config = EvalConfig(
        output_dir=tmp_path,
        num_fewshot=5,
        num_samples=2,
        task_name="HumanEval_OLMES",
        llm_class=llm.__class__,
    )

    test_output_dir = tmp_path / "evaluator_test_output"

    file_processor = ResultsFileProcessor(test_output_dir)
    response_generator = ResponseGenerator(llm, config, file_processor)

    _ = response_generator.generate()

    output_dir = Path(file_processor.output_dir)
    assert output_dir == test_output_dir
    assert (output_dir / "output.jsonl").exists()
    assert (output_dir / "metadata.json").exists()


def test_evaluator_run_eval(tmp_path: Path, wandb_run: wandb.Run) -> None:
    llm = MockLLM()
    config = EvalConfig(
        output_dir=tmp_path,
        num_fewshot=5,
        num_samples=2,
        task_name="HumanEval_OLMES",
        llm_class=llm.__class__,
    )

    test_output_dir = tmp_path / "evaluator_test_output"

    file_processor = ResultsFileProcessor(test_output_dir)
    evaluator = EvaluationGenerator(config, file_processor)

    with pytest.raises(ValueError):
        evaluator.run_eval()

    response_generator = ResponseGenerator(llm, config, file_processor)
    _ = response_generator.generate()

    _ = evaluator.run_eval()

    output_dir = Path(file_processor.output_dir)
    assert output_dir == test_output_dir
    assert (output_dir / "results.jsonl").exists()
    assert (output_dir / "aggregated_results.json").exists()


def test_evaluator_run_eval_no_completions(tmp_path: Path, wandb_run: wandb.Run) -> None:
    llm = MockLLM()
    config = EvalConfig(
        output_dir=tmp_path,
        num_fewshot=5,
        num_samples=2,
        task_name="HumanEval_OLMES",
        llm_class=llm.__class__,
    )

    test_output_dir = tmp_path / "evaluator_test_output"

    file_processor = ResultsFileProcessor(test_output_dir)
    evaluator = EvaluationGenerator(config, file_processor)

    with pytest.raises(ValueError) as exc_info:
        evaluator.run_eval()

    assert str(exc_info.value) == "No saved completions found. Generate the responses first."


def test_evaluator_run_all(tmp_path: Path, wandb_run: wandb.Run) -> None:
    llm = MockLLM()
    config = EvalConfig(
        output_dir=tmp_path,
        num_fewshot=5,
        num_samples=2,
        task_name="HumanEval_OLMES",
        llm_class=llm.__class__,
    )

    test_output_dir = tmp_path / "evaluator_test_output"

    file_processor = ResultsFileProcessor(test_output_dir)
    response_generator = ResponseGenerator(llm, config, file_processor)
    _ = response_generator.generate()

    evaluator = EvaluationGenerator(config, file_processor)
    _ = evaluator.run_eval()

    output_dir = Path(file_processor.output_dir)
    assert output_dir == test_output_dir
    assert (output_dir / "output.jsonl").exists()
    assert (output_dir / "metadata.json").exists()
    assert (output_dir / "results.jsonl").exists()
    assert (output_dir / "aggregated_results.json").exists()


def test_aggregate_results(tmp_path: Path) -> None:
    llm = MockLLM()
    config = EvalConfig(
        output_dir=tmp_path,
        num_fewshot=5,
        num_samples=2,
        task_name="HumanEval_OLMES",
        llm_class=llm.__class__,
    )
    evaluator = EvaluationGenerator(config, ResultsFileProcessor(tmp_path))

    responses = [
        ("subject1", "metric1", "key1", 5.0, None),
        ("subject1", "metric1", "key1", 2.0, None),
        (
            "subject1",
            "metric1",
            "key1",
            None,
            Error(error_class="AssertionError", message="asserted False!", traceback="just check the test data"),
        ),
        ("subject1", "metric1", "key1", 2.0, None),
        ("subject1", "metric1", "key2", 0.5, None),
        ("subject1", "metric1", "key2", 1.5, None),
        ("subject1", "metric1", "key2", None, None),
        ("subject1", "metric2", "key", 3.0, None),
        ("subject1", "metric2", "key", 3.0, None),
        ("subject1", "metric3", None, 20.0, None),
        ("subject2", "metric1", "key1", 4.0, None),
        ("subject2", "metric1", "key2", 0.0, None),
        (
            "subject2",
            "metric1",
            "key2",
            None,
            Error(error_class="AssertionError", message="asserted False!", traceback="just check the test data"),
        ),
        ("subject2", "metric2", "key", None, None),
        ("subject2", "metric3", None, 18.0, None),
    ]

    results = []
    for subject, metric_name, key, value, error in responses:
        results.append(
            Result(
                sample_id=0,
                result_id=0,
                metric_name=metric_name,
                num_fewshot=0,
                key=key,
                subject=subject,
                llm_name="llm_name",
                task_name="task_name",
                metric_class_name=metric_name,
                value=value,
                higher_is_better=True,
                error=error,
            )
        )

    aggregated_results = evaluator._aggregate_results(results)

    assert aggregated_results == pytest.approx(
        {
            "Average metric1": 2.0,  # mean of all key-subject pairs (3.0, 4.0, 1.0, 0.0)
            "Average metric1 (micro)": 15 / 7,  # plain mean of the 7 error-free values
            "Average metric1 (including Errors)": 1.8125,  # errors treated as 0: (2.25, 1.0, 4.0, 0.0)
            "Average metric1 - key1": 3.5,  # mean of means of subjects (3.0 and 4.0)
            "Average metric1 (including Errors) - key1": 3.125,  # errors as 0: (2.25, 4.0)
            "Average metric1 - key2": 0.5,
            "Average metric1 (including Errors) - key2": 0.5,  # errors as 0: (1.0, 0.0)
            "Average metric1 - subject1": 2.0,  # mean of means of keys (3.0 and 1.0)
            "Average metric1 (including Errors) - subject1": 1.625,  # errors as 0: (2.25, 1.0)
            "Average metric1 - subject2": 2.0,
            "Average metric1 (including Errors) - subject2": 2.0,  # errors as 0: (4.0, 0.0)
            "Average metric2": 3.0,  # NaNs are skipped in the mean calculation
            "Average metric2 (micro)": 3.0,
            "Average metric2 - subject1": 3.0,
            "Average metric2 - subject2": float("nan"),  # NaN appears
            # key in metric2 is not output because it's just a single submetric
            "Average metric3": 19.0,  # key=None case works
            "Average metric3 (micro)": 19.0,
            "Average metric3 - subject1": 20.0,
            "Average metric3 - subject2": 18.0,
            "ErrorFreeRatio metric1": 0.8,
            "ErrorFreeRatio metric1 - key1": 0.8,
            "ErrorFreeRatio metric1 - key2": 0.8,
            "ErrorFreeRatio metric1 - subject1": 0.8571428571428571,
            "ErrorFreeRatio metric1 - subject2": 0.6666666666666666,
            "ErrorFreeRatio metric2": 1.0,
            "ErrorFreeRatio metric2 - subject1": 1.0,
            "ErrorFreeRatio metric2 - subject2": 1.0,
            "ErrorFreeRatio metric3": 1.0,
            "ErrorFreeRatio metric3 - subject1": 1.0,
            "ErrorFreeRatio metric3 - subject2": 1.0,
            "StdErr metric1 - key1": 0.8660254037844386,
            "NumSamples metric1 - key1": 4,
            "StdErr metric1 - key2": 0.3535533905932738,
            "NumSamples metric1 - key2": 4,
            "StdErr metric1 - subject1": 0.4978909578906802,
            "NumSamples metric1 - subject1": 6,
            "StdErr metric1 - subject2": float(
                "nan"
            ),  # NaN appear, cannot compute the std of only one value (division by N-1)
            "NumSamples metric1 - subject2": 2,
            "StdErr metric1": float("nan"),
            "NumSamples metric1": 16,
            "StdErr metric2 - subject1": 0,
            "NumSamples metric2 - subject1": 2,
            "StdErr metric2 - subject2": float("nan"),
            "NumSamples metric2 - subject2": 1,
            "StdErr metric2": float("nan"),
            "NumSamples metric2": 3,
            "StdErr metric3 - subject1": float("nan"),
            "NumSamples metric3 - subject1": 1,
            "StdErr metric3 - subject2": float("nan"),
            "NumSamples metric3 - subject2": 1,
            "StdErr metric3": float("nan"),
            "NumSamples metric3": 2,
        },
        nan_ok=True,
    )


def test_aggregate_results_with_aggregators(tmp_path: Path) -> None:
    llm = MockLLM()
    config = EvalConfig(
        output_dir=tmp_path,
        num_fewshot=0,
        num_samples=2,
        task_name="HumanEval_OLMES",
        llm_class=llm.__class__,
    )
    evaluator = EvaluationGenerator(config, ResultsFileProcessor(tmp_path))
    evaluator.metrics = [MockPassAtKMetric()]

    responses = [
        ("subject1", "ExactMatch", "key1", 0, 1.0, None),
        ("subject1", "ExactMatch", "key1", 0, 1.0, None),
        ("subject1", "ExactMatch", "key1", 0, 0.0, None),
        ("subject1", "ExactMatch", "key1", 1, 0.0, None),
        ("subject1", "ExactMatch", "key2", 2, 1.0, None),
        ("subject2", "ExactMatch", "key1", 3, 1.0, None),
        ("subject2", "ExactMatch", "key2", 4, 0.0, None),
        (
            "subject2",
            "ExactMatch",
            "key1",
            5,
            None,
            Error(error_class="AssertionError", message="asserted False!", traceback="just check the test data"),
        ),
    ]

    results = []
    for subject, metric_name, key, sample_id, value, error in responses:
        results.append(
            Result(
                sample_id=sample_id,
                result_id=sample_id,
                metric_name=metric_name,
                num_fewshot=0,
                key=key,
                subject=subject,
                llm_name="llm_name",
                task_name="task_name",
                metric_class_name="MockPassAtKMetric",
                value=value,
                higher_is_better=True,
                error=error,
            )
        )

    aggregated = evaluator._aggregate_results_with_aggregators(results)
    # The pass@1 DF that gets aggregated is:
    # p1 s1 k1 2/3
    # p2 s1 k1 0
    # p3 s1 k2 1
    # p4 s2 k1 1
    # p5 s2 k2 0

    # The pass@2 DF that gets aggregated is:
    # p1 s1 k1 1
    # p2 s1 k1 0
    # p3 s1 k2 1
    # p4 s2 k1 1
    # p5 s2 k2 0
    assert aggregated == {
        "Pass@1 MockPassAtKMetric.ExactMatch": pytest.approx(((2 / 3 + 0) / 2 + 1 + 1 + 0) / 4),
        "Pass@1 MockPassAtKMetric.ExactMatch (micro)": pytest.approx((2 / 3 + 0 + 1 + 1 + 0) / 5),
        "Pass@1 ExactMatch - key1 - subject1": pytest.approx((2 / 3 + 0) / 2),
        "Pass@1 ExactMatch - key1 - subject2": 1,
        "Pass@1 ExactMatch - key2 - subject1": 1,
        "Pass@1 ExactMatch - key2 - subject2": 0.0,
        "Pass@2 MockPassAtKMetric.ExactMatch": pytest.approx((1 / 2 + 1 + 1 + 0) / 4),
        "Pass@2 MockPassAtKMetric.ExactMatch (micro)": pytest.approx((1 + 0 + 1 + 1 + 0) / 5),
        "Pass@2 ExactMatch - key1 - subject1": pytest.approx((1 + 0) / 2),
        "Pass@2 ExactMatch - key1 - subject2": 1,
        "Pass@2 ExactMatch - key2 - subject1": 1,
        "Pass@2 ExactMatch - key2 - subject2": 0.0,
    }


def test_aggregate_results_with_identifier_mean(tmp_path: Path) -> None:
    llm = MockLLM()
    config = EvalConfig(
        output_dir=tmp_path,
        num_fewshot=0,
        num_samples=2,
        task_name="HumanEval_OLMES",
        llm_class=llm.__class__,
    )
    evaluator = EvaluationGenerator(config, ResultsFileProcessor(tmp_path))
    evaluator.metrics = [MockIdentifierMeanMetric()]

    responses = [
        ("subject1", "ExactMatch", "key1", 0, 1.0, None),
        ("subject1", "ExactMatch", "key1", 0, 1.0, None),
        ("subject1", "ExactMatch", "key1", 0, 0.0, None),
        ("subject1", "ExactMatch", "key1", 1, 0.0, None),
        ("subject1", "ExactMatch", "key2", 2, 1.0, None),
        ("subject2", "ExactMatch", "key1", 3, 1.0, None),
        ("subject2", "ExactMatch", "key2", 4, 0.0, None),
        (
            "subject2",
            "ExactMatch",
            "key1",
            4,
            None,
            Error(error_class="AssertionError", message="asserted False!", traceback="just check the test data"),
        ),
    ]

    results = []
    for subject, metric_name, key, sample_id, value, error in responses:
        results.append(
            Result(
                sample_id=sample_id,
                result_id=sample_id,
                metric_name=metric_name,
                num_fewshot=0,
                key=key,
                subject=subject,
                llm_name="llm_name",
                task_name="task_name",
                metric_class_name="MockIdentifierMeanMetric",
                value=value,
                higher_is_better=True,
                error=error,
            )
        )

    aggregated = evaluator._aggregate_results_with_aggregators(results)

    # The aggregator with IdentifierMean DF that gets aggregated is:
    # p1 s1 k1 2/3
    # p2 s1 k1 0
    # p3 s1 k2 1
    # p4 s2 k1 1
    # p5 s2 k2 0
    #
    # First loop: groupby (key, subject) means → (1/3, 1.0, 1.0, 0) → overall mean = 0.5833
    assert aggregated == {
        "IdentifierMean MockIdentifierMeanMetric.ExactMatch": pytest.approx(((2 / 3 + 0) / 2 + 1 + 1 + 0) / 4),
        "IdentifierMean MockIdentifierMeanMetric.ExactMatch (micro)": pytest.approx((2 / 3 + 0 + 1 + 1 + 0) / 5),
        "IdentifierMean ExactMatch - key1 - subject1": pytest.approx((2 / 3 + 0) / 2),
        "IdentifierMean ExactMatch - key2 - subject1": 1,
        "IdentifierMean ExactMatch - key1 - subject2": 1,
        "IdentifierMean ExactMatch - key2 - subject2": 0,
    }
