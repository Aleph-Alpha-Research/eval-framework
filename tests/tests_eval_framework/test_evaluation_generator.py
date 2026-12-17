import math
import threading
import time
from collections import Counter
from collections.abc import Sequence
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
    def calculate(self, response: Completion | Loglikelihood, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        return [MetricResult(metric_name="MockMetric", value=1.0, higher_is_better=True)]


class MockPassAtKMetric(Metric, MetricsAccumulator):
    _NAME = "ExactMatch"
    AGGREGATORS = [PassAtK(k=1), PassAtK(k=2)]

    def names(self) -> list[tuple[str, str | None]]:
        return [(self._NAME, None)]

    def display_name(self) -> str:
        return self._NAME

    def accumulator(self) -> MetricsAccumulator:
        return self

    def calculate(self, response: Completion | Loglikelihood, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        return []


class MockIdentifierMeanMetric(Metric, MetricsAccumulator):
    _NAME = "ExactMatch"
    AGGREGATORS = [IdentifierMean()]

    def names(self) -> list[tuple[str, str | None]]:
        return [(self._NAME, None)]

    def display_name(self) -> str:
        return self._NAME

    def accumulator(self) -> MetricsAccumulator:
        return self

    def calculate(self, response: Completion | Loglikelihood, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        return []


PROBE_CONCURRENCY = 4


class SerialProbeMetric(Metric, MetricsAccumulator):
    """Records the peak number of overlapping calculate() calls."""

    _NAME = "SerialProbe"
    lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0

    def names(self) -> list[tuple[str, str | None]]:
        return [(self._NAME, None)]

    def display_name(self) -> str:
        return self._NAME

    def accumulator(self) -> MetricsAccumulator:
        return self

    def calculate(self, response: Completion | Loglikelihood, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        with SerialProbeMetric.lock:
            SerialProbeMetric.in_flight += 1
            SerialProbeMetric.max_in_flight = max(SerialProbeMetric.max_in_flight, SerialProbeMetric.in_flight)
        time.sleep(0.02)
        with SerialProbeMetric.lock:
            SerialProbeMetric.in_flight -= 1
        return [MetricResult(metric_name=self._NAME, value=float(response.result_id), higher_is_better=True)]


class JudgeProbeMetric(BaseLLMJudgeMetric):
    """No __init__, so the generator constructs it exactly like a real judge metric."""

    _NAME = "JudgeProbe"
    MAX_WORKERS = PROBE_CONCURRENCY
    barrier = threading.Barrier(PROBE_CONCURRENCY, timeout=10)

    def names(self) -> list[tuple[str, str | None]]:
        return [(self._NAME, None)]

    def display_name(self) -> str:
        return self._NAME

    def calculate(self, response: Completion, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        # Breaks on timeout rather than hanging if the calls are not truly concurrent.
        JudgeProbeMetric.barrier.wait()
        return [MetricResult(metric_name=self._NAME, value=float(response.result_id), higher_is_better=True)]


class FlakyJudge(MockLLM):
    """Fails its first call the way a throttled provider does, then answers."""

    def generate_from_messages(self, messages, *args, **kwargs):  # type: ignore[no-untyped-def]
        if self.generate_counter == 0:
            self.generate_counter += 1
            raise IndexError("list index out of range")
        return super().generate_from_messages(messages, *args, **kwargs)


class JudgeAnswerMetric(BaseLLMJudgeMetric):
    _NAME = "JudgeAnswer"

    def names(self) -> list[tuple[str, str | None]]:
        return [(self._NAME, None)]

    def display_name(self) -> str:
        return self._NAME

    def calculate(self, response: Completion, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        assert judge is not None
        answer = judge.generate_from_messages([[]])[0].completion
        return [MetricResult(metric_name=self._NAME, value=float("fake" in answer), higher_is_better=True)]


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


def test_run_metric_calculators_without_judge_config_fails_fast(tmp_path: Path) -> None:
    # Given a judge-scored task whose eval config sets no judge model
    evaluator = _evaluator_with_metadata(tmp_path)
    evaluator.metrics = [JudgeAnswerMetric()]

    # When / Then scoring refuses upfront instead of failing after other metrics have computed
    with pytest.raises(ValueError, match="llm_judge_class"):
        evaluator._run_metric_calculators(_make_completions(1))  # type: ignore[arg-type]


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

    assert str(exc_info.value) == "No saved completions found. Run 'run_completions' first."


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
    rows_of_cell: Counter[tuple[str, str, str | None]] = Counter()
    for subject, metric_name, key, value, error in responses:
        # As in a real run, the n-th row of a (subject, metric, key) cell scores the n-th sample of the subject.
        sample_id = rows_of_cell[subject, metric_name, key]
        rows_of_cell[subject, metric_name, key] += 1
        results.append(
            Result(
                sample_id=sample_id,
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
            # subject2 has one value per key and borrows the variance of subject1: 3 for key1, 0.5 for key2
            "StdErr metric1 - key1": math.sqrt(3 / 3 + 3 / 1) / 2,
            "NumSamples metric1 - key1": 4,
            "StdErr metric1 - key2": math.sqrt(0.5 / 2 + 0.5 / 1) / 2,
            "NumSamples metric1 - key2": 3,
            # subject1 has 3 samples, and the last has no key2 value. Each row counts by its distance from the mean of
            # its cell (3 for key1, 1 for key2), and the 2 rows of key2 carry the weight of 3 samples, 1.5 each:
            # 2 - 0.75, -1 + 0.75 and -1 have variance 21 / 16.
            "StdErr metric1 - subject1": math.sqrt(21 / 16 / 3) / 2,
            "NumSamples metric1 - subject1": 3,
            "StdErr metric1 - subject2": float(
                "nan"
            ),  # NaN appear, cannot compute the std of only one value (division by N-1)
            "NumSamples metric1 - subject2": 1,
            # subject2 has one sample and borrows the variance 21 / 16 of subject1
            "StdErr metric1": math.sqrt(21 / 16 / 3 + 21 / 16 / 1) / 4,
            "NumSamples metric1": 4,
            "StdErr metric2 - subject1": 0,
            "NumSamples metric2 - subject1": 2,
            "StdErr metric2 - subject2": float("nan"),
            "NumSamples metric2 - subject2": 0,
            "StdErr metric2": 0,  # subject2 has no value: `Average metric2` is the mean of subject1 alone
            "NumSamples metric2": 2,
            "StdErr metric3 - subject1": float("nan"),
            "NumSamples metric3 - subject1": 1,
            "StdErr metric3 - subject2": float("nan"),
            "NumSamples metric3 - subject2": 1,
            "StdErr metric3": float("nan"),
            "NumSamples metric3": 2,
        },
        nan_ok=True,
    )


def _aggregate_metric(tmp_path: Path, rows: Sequence[tuple[str, str | None, int, float]]) -> dict[str, float | None]:
    """Aggregate rows of (subject, key, sample_id, value) that all belong to one metric named "m"."""
    config = EvalConfig(output_dir=tmp_path, task_name="HumanEval_OLMES", llm_class=MockLLM)
    evaluator = EvaluationGenerator(config, ResultsFileProcessor(tmp_path))
    results = [
        Result(
            sample_id=sample_id,
            result_id=result_id,
            metric_name="m",
            num_fewshot=0,
            key=key,
            subject=subject,
            llm_name="llm_name",
            task_name="task_name",
            metric_class_name="m",
            value=value,
            higher_is_better=True,
        )
        for result_id, (subject, key, sample_id, value) in enumerate(rows)
    ]
    return evaluator._aggregate_results(results)


# The StdErr tests below share one building block, so every expected value can be checked by hand:
# a subject whose two samples score 0 and 2 has mean 1 and variance 2, so the variance of its mean is 2 / 2 = 1.
ZERO_AND_TWO = ((0, 0.0), (1, 2.0))


@pytest.mark.parametrize("num_subjects", [1, 2, 4])
def test_std_err_shrinks_with_the_number_of_subjects(tmp_path: Path, num_subjects: int) -> None:
    """`Average` is the mean of S subject means, each with variance 1: StdErr = sqrt(S) / S."""
    rows = [(f"subject{s}", None, sample_id, value) for s in range(num_subjects) for sample_id, value in ZERO_AND_TWO]

    assert _aggregate_metric(tmp_path, rows)["StdErr m"] == pytest.approx(1 / math.sqrt(num_subjects))


def test_std_err_with_subjects_of_different_size(tmp_path: Path) -> None:
    """Subject b scores (0, 2, 0, 2): variance 4/3 over 4 samples, so the variance of its mean is 1/3."""
    rows = [("a", None, sample_id, value) for sample_id, value in ZERO_AND_TWO]
    rows += [("b", None, sample_id, value) for sample_id, value in enumerate([0.0, 2.0, 0.0, 2.0])]

    assert _aggregate_metric(tmp_path, rows)["StdErr m"] == pytest.approx(math.sqrt(1 + 1 / 3) / 2)


def test_num_samples_counts_each_sample_once(tmp_path: Path) -> None:
    """Two subjects with two samples each are 4 samples, although their two keys make 8 rows."""
    rows = [
        (subject, key, sample_id, value)
        for subject in ("a", "b")
        for key in ("k1", "k2")
        for sample_id, value in ZERO_AND_TWO
    ]
    aggregated = _aggregate_metric(tmp_path, rows)

    assert aggregated["NumSamples m"] == 4
    assert aggregated["NumSamples m - k1"] == 4
    assert aggregated["NumSamples m - a"] == 2


def test_std_err_survives_a_subject_with_one_sample(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """One value has no variance of its own, so subject b borrows the variance 2 of subject a.

    Variance of the mean: 2 / 2 for a, 2 / 1 for b. StdErr = sqrt(1 + 2) / 2. A warning says that b borrowed.
    """
    rows = [("a", None, sample_id, value) for sample_id, value in ZERO_AND_TWO] + [("b", None, 0, 1.0)]

    assert _aggregate_metric(tmp_path, rows)["StdErr m"] == pytest.approx(math.sqrt(3) / 2)
    assert "1 of 2 subjects have a single sample" in caplog.text


def test_std_err_borrows_the_pooled_variance(tmp_path: Path) -> None:
    """The borrowed variance weights each subject by its samples minus one: (1 * 2 + 3 * 4/3) / 4 = 1.5.

    Subject a has variance 2 over 2 samples, b has 4/3 over 4, and c has one sample. A plain mean of 2 and 4/3
    would give 5/3. Variance of the mean: 2 / 2 for a, (4/3) / 4 for b, 1.5 / 1 for c.
    """
    rows = [("a", None, sample_id, value) for sample_id, value in ZERO_AND_TWO]
    rows += [("b", None, sample_id, value) for sample_id, value in enumerate([0.0, 2.0, 0.0, 2.0])]
    rows += [("c", None, 0, 1.0)]

    assert _aggregate_metric(tmp_path, rows)["StdErr m"] == pytest.approx(math.sqrt(1 + 1 / 3 + 1.5) / 3)


def test_std_err_is_nan_when_no_subject_has_two_samples(tmp_path: Path) -> None:
    """Without two samples in any subject there is no variance to borrow."""
    rows = [("a", None, 0, 0.0), ("b", None, 0, 2.0)]

    assert _aggregate_metric(tmp_path, rows)["StdErr m"] == pytest.approx(float("nan"), nan_ok=True)


def test_std_err_is_nan_when_the_average_is_infinite(tmp_path: Path) -> None:
    """An infinite value has no finite variance; it must not be replaced by a borrowed one."""
    rows = [("a", None, 0, 0.0), ("a", None, 1, math.inf)] + [("b", None, i, v) for i, v in ZERO_AND_TWO]
    aggregated = _aggregate_metric(tmp_path, rows)

    assert aggregated["Average m"] == math.inf
    assert aggregated["StdErr m"] == pytest.approx(float("nan"), nan_ok=True)


# Rows that share a subject and a sample_id come from one sample and move together.


@pytest.mark.parametrize(
    "copies", [2, 3], ids=["BitsPerByte emitted by two metric classes (#1337)", "three repeats of each sample"]
)
def test_std_err_ignores_copies_of_a_sample(tmp_path: Path, copies: int) -> None:
    """Scoring a sample several times adds rows, not samples: StdErr stays sqrt(2) / 2 as for two subjects."""
    rows = [
        (subject, None, sample_id, value)
        for subject in ("a", "b")
        for sample_id, value in ZERO_AND_TWO
        for _ in range(copies)
    ]

    assert _aggregate_metric(tmp_path, rows)["StdErr m"] == pytest.approx(math.sqrt(2) / 2)


def test_std_err_ignores_a_key_that_repeats_another(tmp_path: Path) -> None:
    """A second key with the same values says nothing new: StdErr stays sqrt(3) / 3 as for three subjects.

    Three subjects, because with two keys and two subjects the old formula is right by accident.
    """
    rows = [
        (subject, key, sample_id, value)
        for subject in ("a", "b", "c")
        for key in ("k1", "k2")
        for sample_id, value in ZERO_AND_TWO
    ]

    assert _aggregate_metric(tmp_path, rows)["StdErr m"] == pytest.approx(math.sqrt(3) / 3)


@pytest.mark.parametrize("subjects", [("a",), ("a", "b")], ids=["one subject", "two subjects"])
def test_std_err_of_one_hot_keys_is_zero(tmp_path: Path, subjects: tuple[str, ...]) -> None:
    """Each sample is 1 on exactly one key (like FinishReason), so `Average` is 1/3 whatever the model does."""
    keys = ("stop", "length", "repetition")
    rows = [
        (subject, key, sample_id, float(key == keys[sample_id % 2]))
        for subject in subjects
        for sample_id in range(3)
        for key in keys
    ]
    aggregated = _aggregate_metric(tmp_path, rows)

    assert aggregated["Average m"] == pytest.approx(1 / 3)
    assert aggregated["StdErr m"] == pytest.approx(0.0, abs=1e-12)


def test_std_err_when_a_sample_lacks_a_row(tmp_path: Path) -> None:
    """Each key is constant (0 and 10), so `Average` is 5 whatever is sampled: StdErr 0.

    Sample 2 lost its k2 row to a scoring error, so its rows average to 0 and those of the others to 5.
    That gap is the difference between the keys, not noise between samples.
    """
    rows = [("a", "k1", sample_id, 0.0) for sample_id in range(3)]
    rows += [("a", "k2", sample_id, 10.0) for sample_id in range(2)]
    aggregated = _aggregate_metric(tmp_path, rows)

    assert aggregated["Average m"] == pytest.approx(5.0)
    assert aggregated["StdErr m"] == pytest.approx(0.0, abs=1e-12)


def test_std_err_when_a_key_lacks_rows(tmp_path: Path) -> None:
    """k2 repeats k1 but has only the first two of four samples, so these two weigh three times the others.

    `Average` = ((x0 + x1 + x2 + x3) / 4 + (x0 + x1) / 2) / 2 = 3/8 * (x0 + x1) + 1/8 * (x2 + x3).
    With the variance 4/3 of the scores (0, 2, 0, 2), its variance is (2 * 9/64 + 2 * 1/64) * 4/3 = 5/12.
    """
    rows = [("a", "k1", sample_id, value) for sample_id, value in enumerate([0.0, 2.0, 0.0, 2.0])]
    rows += [("a", "k2", sample_id, value) for sample_id, value in ZERO_AND_TWO]

    assert _aggregate_metric(tmp_path, rows)["StdErr m"] == pytest.approx(math.sqrt(5 / 12))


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
