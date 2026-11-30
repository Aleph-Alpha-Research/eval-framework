"""Specification of the Winogrande task.

The spec test builds the real benchmark (``winogrande_partial_eval``) over a fictional dataset and asserts the
assembled samples — so this file reads as Winogrande's prompt spec, with ``composed.py`` an implementation
detail. The registered task is partial evaluation: one item fans into two samples that score the shared
suffix under each option-augmented prefix. ``test_formatter_hash`` separately pins it against the real
HuggingFace data.
"""

from collections.abc import Callable
from typing import Any

import pytest

from eval_framework.benchmarks.winogrande import (
    WINOGRANDE_BENCHMARKS,
    winogrande_bpb,
    winogrande_bpb_olmes,
    winogrande_cloze,
    winogrande_mc,
    winogrande_mc_olmes,
    winogrande_partial_eval,
    winogrande_partial_eval_olmes,
    winogrande_partial_eval_olmes_xlarge,
)
from eval_framework.contract import Benchmark
from template_formatting.formatter import (
    BaseFormatter,
    ConcatFormatter,
    Llama3Formatter,
    Message,
    NoStripConcatFormatter,
    Role,
)
from tests.tests_eval_framework.benchmarks.utils import DatasetStub, assert_benchmark_formatter_hash, first_sample


@pytest.mark.formatter_hash
@pytest.mark.parametrize("formatter_cls", [Llama3Formatter, ConcatFormatter, NoStripConcatFormatter])
@pytest.mark.parametrize("benchmark", WINOGRANDE_BENCHMARKS, ids=lambda b: b.id())
def test_formatter_hash(benchmark: Benchmark, formatter_cls: type[BaseFormatter]) -> None:
    assert_benchmark_formatter_hash(benchmark, formatter_cls)


# Fictional row in the Winogrande format (NOT a real dataset example): a sentence with a blank "_" filled
# by option1 or option2; "answer" selects the correct one (1-based).
_EVAL_ROW: dict[str, Any] = {
    "sentence": "The trophy doesn't fit in the suitcase because _ is too large.",
    "option1": "the trophy",
    "option2": "the suitcase",
    "answer": "1",
}


def test_winogrande_partial_eval_fans_one_item_into_a_scored_pair() -> None:
    # Given the winogrande (partial-eval) benchmark over a single fictional item on its sample split (train)
    benchmark = winogrande_partial_eval(dataset=DatasetStub({"train": [_EVAL_ROW]}))

    # When we assemble its samples (zero-shot)
    samples = list(benchmark.create(0, None, None, seed=42).iterate_result_candidates(None, repeats=1))

    # Then one item becomes two samples scoring the same suffix under "prefix + option"; option1 is correct
    assert len(samples) == 2
    assert [s.ground_truth for s in samples] == ["True", "False"]
    assert all(s.possible_completions == [" is too large."] for s in samples)
    assert samples[0].messages[-1].content == "The trophy doesn't fit in the suitcase because the trophy"
    assert samples[1].messages[-1].content == "The trophy doesn't fit in the suitcase because the suitcase"


# ---------------------------------------------------------------------------
# BPB: OLMES' partial-eval format, scoring only the suffix under the correct option
# ---------------------------------------------------------------------------

# A row placed in the split a variant must NOT evaluate.
_OTHER_SPLIT_ROW: dict[str, Any] = {
    "sentence": "The cat chased the mouse until _ was too tired to run.",
    "option1": "the cat",
    "option2": "the mouse",
    "answer": "2",
}

# The first two OLMES demonstrations, each the sentence with its correct option filled in.
_OLMES_TWO_SHOT_MESSAGES = [
    Message(role=Role.USER, content="John moved the couch from the garage to the backyard to create space. The garage"),
    Message(role=Role.ASSISTANT, content=" is small."),
    Message(role=Role.USER, content="Dennis drew up a business proposal to present to Logan because Dennis"),
    Message(role=Role.ASSISTANT, content=" wants his investment."),
]
_BPB_EVAL_MESSAGES = [Message(role=Role.USER, content="The trophy doesn't fit in the suitcase because the trophy")]


def test_winogrande_bpb_olmes_twoshot_prompt() -> None:
    # Given the Winogrande BPB (OLMES) benchmark over one fictional row on its sample split (validation)
    benchmark = winogrande_bpb_olmes(dataset=DatasetStub({"validation": [_EVAL_ROW]}))
    # When we assemble its first sample (two-shot)
    sample = first_sample(benchmark, num_fewshot=2)
    # Then the first two OLMES demonstrations precede the sentence up to the correct option,
    # and only the rest of the sentence is scored:
    assert sample.messages == _OLMES_TWO_SHOT_MESSAGES + _BPB_EVAL_MESSAGES
    assert sample.ground_truth == " is too large."
    assert sample.possible_completions == [" is too large."]


def test_winogrande_bpb_fills_in_the_second_option_when_it_is_correct() -> None:
    # Given the Winogrande BPB benchmark over a row whose second option is correct
    benchmark = winogrande_bpb(dataset=DatasetStub({"validation": [_OTHER_SPLIT_ROW]}))
    # When we assemble its first sample
    sample = first_sample(benchmark, num_fewshot=0)
    # Then the prompt is completed with the second option
    assert sample.messages == [
        Message(role=Role.USER, content="The cat chased the mouse until the mouse"),
    ]
    assert sample.possible_completions == [" was too tired to run."]


@pytest.mark.parametrize("make_benchmark", [winogrande_bpb, winogrande_bpb_olmes], ids=["generic", "olmes"])
def test_winogrande_bpb_evaluates_the_validation_split(make_benchmark: Callable[..., Benchmark]) -> None:
    # Given the benchmark over a dataset whose train and validation splits hold different rows
    benchmark = make_benchmark(dataset=DatasetStub({"train": [_OTHER_SPLIT_ROW], "validation": [_EVAL_ROW]}))
    # When we assemble its first sample
    sample = first_sample(benchmark, num_fewshot=0)
    # Then it asks the validation row's sentence:
    assert sample.messages == _BPB_EVAL_MESSAGES


# ---------------------------------------------------------------------------
# Cloze and MC (generic): validation split, "option + suffix" scored in full
# ---------------------------------------------------------------------------


def test_winogrande_cloze_scores_each_option_with_the_suffix() -> None:
    # Given the Winogrande cloze benchmark over one fictional row on its sample split (validation)
    benchmark = winogrande_cloze(dataset=DatasetStub({"validation": [_EVAL_ROW]}))
    # When we assemble its first sample (zero-shot)
    sample = first_sample(benchmark, num_fewshot=0)
    # Then the sentence stops before the blank, and each option is scored together with the rest of the sentence:
    assert sample.messages == [Message(role=Role.USER, content="The trophy doesn't fit in the suitcase because")]
    assert sample.possible_completions == [" the trophy is too large.", " the suitcase is too large."]
    assert sample.ground_truth == " the trophy is too large."


def test_winogrande_mc_shows_option_and_suffix_as_lettered_choices() -> None:
    # Given the Winogrande MC benchmark over one fictional row on its sample split (validation)
    benchmark = winogrande_mc(dataset=DatasetStub({"validation": [_EVAL_ROW]}))
    # When we assemble its first sample (zero-shot)
    sample = first_sample(benchmark, num_fewshot=0)
    # Then "option + suffix" are the lettered choices and the letters are scored:
    assert sample.messages == [
        Message(
            role=Role.USER,
            content="Question: The trophy doesn't fit in the suitcase because\n"
            "A. the trophy is too large.\nB. the suitcase is too large.\n",
        ),
        Message(role=Role.ASSISTANT, content="Answer:"),
    ]
    assert sample.possible_completions == [" A", " B"]
    assert sample.ground_truth == " A"


# ---------------------------------------------------------------------------
# MC, OLMES (`winogrande:mc::olmes`): validation split, the first k OLMES demonstrations
# ---------------------------------------------------------------------------


def test_winogrande_mc_olmes_twoshot_prompt() -> None:
    # Given the Winogrande MC (OLMES) benchmark over one fictional row on its sample split (validation)
    benchmark = winogrande_mc_olmes(dataset=DatasetStub({"validation": [_EVAL_ROW]}))
    # When we assemble its first sample (two-shot)
    sample = first_sample(benchmark, num_fewshot=2)
    # Then the first two OLMES demonstrations precede the sentence with its blank as "___", and the two
    # options are space-prefixed lettered choices:
    assert sample.messages == [
        Message(
            role=Role.USER,
            content="Fill in the blank: John moved the couch from the garage to the backyard to create space. "
            "The ___ is small.\n A. garage\n B. backyard\n",
        ),
        Message(role=Role.ASSISTANT, content="Answer: A"),
        Message(
            role=Role.USER,
            content="Fill in the blank: Dennis drew up a business proposal to present to Logan because ___ wants "
            "his investment.\n A. Dennis\n B. Logan\n",
        ),
        Message(role=Role.ASSISTANT, content="Answer: A"),
        Message(
            role=Role.USER,
            content="Fill in the blank: The trophy doesn't fit in the suitcase because ___ is too large.\n"
            " A. the trophy\n B. the suitcase\n",
        ),
        Message(role=Role.ASSISTANT, content="Answer:"),
    ]
    assert sample.possible_completions == [" A", " B"]
    assert sample.ground_truth == " A"


# ---------------------------------------------------------------------------
# Partial evaluation, OLMES (`winogrande:rc::olmes:full`, `winogrande:rc::xlarge`)
# ---------------------------------------------------------------------------


def test_winogrande_partial_eval_olmes_twoshot_prompt() -> None:
    # Given the partial-eval (OLMES) benchmark over one fictional row on its sample split (validation)
    benchmark = winogrande_partial_eval_olmes(dataset=DatasetStub({"validation": [_EVAL_ROW]}))
    # When we assemble its samples (two-shot)
    samples = list(benchmark.create(2, None, None, seed=42).iterate_result_candidates(None, repeats=1))
    # Then both samples follow the first two OLMES demonstrations and score the suffix under each option:
    assert [s.messages for s in samples] == [
        _OLMES_TWO_SHOT_MESSAGES + _BPB_EVAL_MESSAGES,
        _OLMES_TWO_SHOT_MESSAGES
        + [Message(role=Role.USER, content="The trophy doesn't fit in the suitcase because the suitcase")],
    ]
    assert all(s.possible_completions == [" is too large."] for s in samples)
    assert [s.ground_truth for s in samples] == ["True", "False"]


@pytest.mark.parametrize(
    "make_benchmark, split",
    [(winogrande_partial_eval_olmes, "validation"), (winogrande_partial_eval_olmes_xlarge, "train")],
    ids=["olmes", "xlarge"],
)
def test_winogrande_partial_eval_olmes_evaluates_its_split(
    make_benchmark: Callable[..., Benchmark], split: str
) -> None:
    # Given the benchmark over a dataset whose train and validation splits hold different rows
    other_split = "train" if split == "validation" else "validation"
    benchmark = make_benchmark(dataset=DatasetStub({split: [_EVAL_ROW], other_split: [_OTHER_SPLIT_ROW]}))
    # When we assemble its first sample
    sample = first_sample(benchmark, num_fewshot=0)
    # Then it asks its own split's row:
    assert sample.messages == _BPB_EVAL_MESSAGES
