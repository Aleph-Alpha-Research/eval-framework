import pytest

from eval_framework.metrics.completion.accuracy_completion import (
    AccuracyCompletion,
    AccuracyCompletionNonTruncated,
)
from eval_framework.shared.types import Completion


@pytest.mark.parametrize(
    "response,expected_value",
    [
        pytest.param(
            Completion(
                sample_id=1,
                result_id=1,
                subject="test",
                ground_truth="correct",
                prompt="test",
                prompt_num_tokens=None,
                messages=None,
                completion="correct",
                raw_completion="correct",
                raw_completion_num_tokens=None,
            ),
            1.0,
            id="acc_exact_match",
        ),
        pytest.param(
            Completion(
                sample_id=1,
                result_id=1,
                subject="test",
                ground_truth="correct",
                prompt="test",
                prompt_num_tokens=None,
                messages=None,
                completion="wrong",
                raw_completion="wrong",
                raw_completion_num_tokens=None,
            ),
            0.0,
            id="acc_no_match",
        ),
    ],
)
def test_accuracy_completion(response: Completion, expected_value: float) -> None:
    metric = AccuracyCompletion()
    results = metric.calculate(response)
    assert len(results) == 1
    assert results[0].value == pytest.approx(expected_value)
    assert results[0].metric_name == "Accuracy Completion"
    assert results[0].higher_is_better is True


@pytest.mark.parametrize(
    "completion,finish_reason,expected_value",
    [
        ("4", "stop", 1.0),
        ("4", None, 1.0),
        ("4", "repetition", 1.0),
        ("4", "length", 0.0),
        ("4", "LENGTH", 0.0),
        ("5", "stop", 0.0),
        ("5", "length", 0.0),
        ("[invalid]", "stop", 0.0),
    ],
)
def test_accuracy_completion_non_truncated(completion: str, finish_reason: str | None, expected_value: float) -> None:
    response = Completion(
        sample_id=1,
        result_id=1,
        subject="test",
        ground_truth="4",
        prompt="test",
        prompt_num_tokens=None,
        messages=None,
        completion=completion,
        raw_completion=completion,
        raw_completion_num_tokens=None,
        raw_completion_finish_reason=finish_reason,
    )
    results = AccuracyCompletionNonTruncated().calculate(response)
    assert len(results) == 1
    assert results[0].value == pytest.approx(expected_value)
    assert results[0].metric_name == "Accuracy Completion"
    assert results[0].higher_is_better is True
