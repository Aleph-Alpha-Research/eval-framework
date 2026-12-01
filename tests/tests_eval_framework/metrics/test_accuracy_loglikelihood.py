import pytest

from eval_framework.metrics.loglikelihood.accuracy_loglikelihood import (
    AccuracyBayesianLoglikelihood,
    AccuracyLoglikelihood,
    AccuracyNormLoglikelihood,
)
from eval_framework.shared.types import Loglikelihood


def create_loglikelihood(
    loglikelihoods: dict[str, float],
    ground_truth: str | list[str],
) -> Loglikelihood:
    return Loglikelihood(
        sample_id=1,
        result_id=1,
        subject="test",
        ground_truth=ground_truth,
        prompt="test",
        prompt_num_tokens=None,
        loglikelihoods=loglikelihoods,
        loglikelihoods_num_tokens={},
    )


@pytest.mark.parametrize(
    "response,expected_value",
    [
        pytest.param(
            Loglikelihood(
                sample_id=1,
                result_id=1,
                subject="test",
                ground_truth="A",
                prompt="test",
                prompt_num_tokens=None,
                loglikelihoods={"A": -0.1, "B": -0.5},
                loglikelihoods_num_tokens={"A": -1, "B": -1},
            ),
            1.0,
            id="acc_with_loglikelihoods",
        ),
    ],
)
def test_accuracy_loglikelihood(response: Loglikelihood, expected_value: float) -> None:
    metric = AccuracyLoglikelihood()
    results = metric.calculate(response)
    assert len(results) == 1
    assert results[0].value == pytest.approx(expected_value)
    assert results[0].metric_name == "Accuracy Loglikelihood"
    assert results[0].higher_is_better is True


@pytest.mark.parametrize(
    "response,expected_value",
    [
        pytest.param(
            Loglikelihood(
                sample_id=1,
                result_id=1,
                subject="test",
                ground_truth=" ",
                prompt="test",
                prompt_num_tokens=None,
                loglikelihoods={" ": -1.0, "a": -2.0},
                loglikelihoods_num_tokens={" ": -1, "a": -1},
            ),
            1.0,
            id="acc_norm_white_space",
        ),
    ],
)
def test_accuracy_norm_loglikelihood(response: Loglikelihood, expected_value: float) -> None:
    metric = AccuracyNormLoglikelihood()
    results = metric.calculate(response)
    assert len(results) == 1
    assert results[0].value == pytest.approx(expected_value)
    assert results[0].metric_name == "Accuracy Normalized Loglikelihood"
    assert results[0].higher_is_better is True


def test_accuracy_bayesian_corrects_length_biased_scores() -> None:
    # Given a run whose loglikelihoods drop by about one nat per byte, with one response whose short
    # completion is genuinely most likely and one whose long ground truth narrowly loses to a short
    # completion on raw loglikelihoods
    short_favored_response = create_loglikelihood({"a": -1.0, "aaa": -5.0}, "a")
    length_biased_response = create_loglikelihood({"a": -1.0, "aaa": -1.2}, ["aaa", "other"])
    accumulator = AccuracyBayesianLoglikelihood().accumulator()
    accumulator.prepare([short_favored_response, length_biased_response])

    # When scoring both responses
    short_favored_results = accumulator.calculate(short_favored_response)
    length_biased_results = accumulator.calculate(length_biased_response)

    # Then removing the decay flips the length-biased response to its long ground truth,
    # while the genuinely short-favored response keeps its short winner
    assert length_biased_results[0].value == 1.0
    assert short_favored_results[0].value == 1.0
    assert length_biased_results[0].metric_name == "Accuracy Bayesian Loglikelihood"
    assert length_biased_results[0].higher_is_better is True


def test_accuracy_bayesian_measures_completion_length_in_utf8_bytes() -> None:
    # Given a run whose only decay evidence is a multibyte character: the two-byte "é" scores two
    # nats below the one-byte "a", a decay of two nats per byte (none if lengths were characters)
    accumulator = AccuracyBayesianLoglikelihood().accumulator()
    accumulator.prepare([create_loglikelihood({"a": -1.0, "é": -3.0}, "a")])

    # When scoring a response whose four-byte ground truth trails by less than that decay explains
    results = accumulator.calculate(create_loglikelihood({"a": -1.0, "éé": -4.0}, "éé"))

    # Then the byte-based correction awards it to the long ground truth
    assert results[0].value == 1.0


def test_accuracy_bayesian_scores_raw_loglikelihoods_without_length_variation() -> None:
    # Given a run whose completions all have the same byte length, offering no decay evidence
    accumulator = AccuracyBayesianLoglikelihood().accumulator()
    accumulator.prepare([create_loglikelihood({"a": -1.0, "b": -2.0}, "a")])

    # When scoring a response whose completions do differ in length
    results = accumulator.calculate(create_loglikelihood({"c": -1.0, "ccc": -1.5}, "c"))

    # Then no length correction is applied and the raw winner is credited
    assert results[0].value == 1.0
