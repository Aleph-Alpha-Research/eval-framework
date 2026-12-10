"""Specification of the composed GPQA tasks.

Each spec test builds the real benchmark over fictional rows and asserts the assembled sample — so this file
reads as GPQA's prompt spec, with ``composed.py`` an implementation detail. GPQA shuffles the correct answer in
among the distractors, seeded from the option texts, so the fictional rows below have a fixed, reproducible
option order. ``test_formatter_hash`` pins every variant against the real (gated) HuggingFace data — it needs
Hugging Face auth (the CI hashing job provides a token).
"""

from dataclasses import dataclass
from typing import Any

import pytest

from eval_framework.benchmarks.cot import tulu_answer, tulu_answer_v2
from eval_framework.benchmarks.gpqa import (
    GPQA_BENCHMARKS,
    GpqaReader,
    LoglikelihoodStyle,
    gpqa_diamond_cot,
    gpqa_loglikelihood,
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
@pytest.mark.parametrize("benchmark", GPQA_BENCHMARKS, ids=lambda b: b.id())
def test_formatter_hash(benchmark: Benchmark, formatter_cls: type[BaseFormatter]) -> None:
    assert_benchmark_formatter_hash(benchmark, formatter_cls)


# ---------------------------------------------------------------------------
# Prompt spec: build the real benchmark over one fictional row, assert the assembled sample
# ---------------------------------------------------------------------------

# Fictional GPQA rows (NOT real examples). The reader shuffles the eval row's options deterministically to the
# order [4, 6, 5, 3] (correct: A) and the demonstration's to [Ampere, Ohm, Volt, Watt] (correct: B) — pinned in
# the expectations below.
_EVAL_ROW: dict[str, Any] = {
    "Question": "  What is 2+2?  ",  # surrounding whitespace is stripped by the reader
    "Correct Answer": "4",
    "Incorrect Answer 1": "3",
    "Incorrect Answer 2": "5",
    "Incorrect Answer 3": "6",
}
_FEWSHOT_ROW: dict[str, Any] = {
    "Question": "What is the SI unit of electrical resistance?",
    "Correct Answer": "Ohm",
    "Incorrect Answer 1": "Volt",
    "Incorrect Answer 2": "Ampere",
    "Incorrect Answer 3": "Watt",
}


@dataclass(frozen=True)
class _ExpectedPrompt:
    messages: list[Message]
    ground_truth: str
    possible_completions: list[str]


# MC shows the options as lettered choices and scores the letters; MC_OLMES space-prefixes the labels.
_MC = _ExpectedPrompt(
    messages=[
        Message(role=Role.USER, content="Question: What is 2+2?\nA. 4\nB. 6\nC. 5\nD. 3\n"),
        Message(role=Role.ASSISTANT, content="Answer:"),
    ],
    ground_truth=" A",
    possible_completions=[" A", " B", " C", " D"],
)
_MC_OLMES = _ExpectedPrompt(
    messages=[
        Message(role=Role.USER, content="Question: What is 2+2?\n A. 4\n B. 6\n C. 5\n D. 3\n"),
        Message(role=Role.ASSISTANT, content="Answer:"),
    ],
    ground_truth=" A",
    possible_completions=[" A", " B", " C", " D"],
)
# Cloze and BPB hide the options, so their messages are identical; only the scored completions differ.
_CLOZE_MESSAGES = [
    Message(role=Role.USER, content="Question: What is 2+2?\n"),
    Message(role=Role.ASSISTANT, content="Answer:"),
]
_CLOZE = _ExpectedPrompt(messages=_CLOZE_MESSAGES, ground_truth=" 4", possible_completions=[" 4", " 6", " 5", " 3"])
_BPB = _ExpectedPrompt(messages=_CLOZE_MESSAGES, ground_truth=" 4", possible_completions=[" 4"])
_ZERO_SHOT: dict[LoglikelihoodStyle, _ExpectedPrompt] = {
    "MC": _MC,
    "MC_OLMES": _MC_OLMES,
    "Cloze": _CLOZE,
    "BPB": _BPB,
}

# A demonstration is solved with the letter (MC, MC_OLMES) or the text (Cloze, BPB) of its correct option.
_DEMONSTRATION: dict[LoglikelihoodStyle, list[Message]] = {
    "MC": [
        Message(
            role=Role.USER,
            content="Question: What is the SI unit of electrical resistance?\nA. Ampere\nB. Ohm\nC. Volt\nD. Watt\n",
        ),
        Message(role=Role.ASSISTANT, content="Answer: B"),
    ],
    "MC_OLMES": [
        Message(
            role=Role.USER,
            content="Question: What is the SI unit of electrical resistance?\n"
            " A. Ampere\n B. Ohm\n C. Volt\n D. Watt\n",
        ),
        Message(role=Role.ASSISTANT, content="Answer: B"),
    ],
    "Cloze": [
        Message(role=Role.USER, content="Question: What is the SI unit of electrical resistance?\n"),
        Message(role=Role.ASSISTANT, content="Answer: Ohm"),
    ],
}
_DEMONSTRATION["BPB"] = _DEMONSTRATION["Cloze"]


@pytest.mark.parametrize("diamond", [False, True], ids=["full", "diamond"])
@pytest.mark.parametrize("style", _ZERO_SHOT)
def test_gpqa_loglikelihood_zeroshot_prompt(style: LoglikelihoodStyle, diamond: bool) -> None:
    # Given the benchmark over one fictional row
    benchmark = gpqa_loglikelihood(style, diamond=diamond, dataset=DatasetStub({"train": [_EVAL_ROW]}))
    # When we assemble its first sample (zero-shot)
    sample = first_sample(benchmark, num_fewshot=0)
    # Then it asks the question without a preamble, in the style's format
    expected = _ZERO_SHOT[style]
    assert sample.messages == expected.messages
    assert sample.ground_truth == expected.ground_truth
    assert sample.possible_completions == expected.possible_completions


@pytest.mark.parametrize("diamond", [False, True], ids=["full", "diamond"])
@pytest.mark.parametrize("style", _ZERO_SHOT)
def test_gpqa_loglikelihood_draws_demonstrations_from_the_other_questions(
    style: LoglikelihoodStyle, diamond: bool
) -> None:
    # Given the benchmark over two fictional rows of its only split
    benchmark = gpqa_loglikelihood(style, diamond=diamond, dataset=DatasetStub({"train": [_FEWSHOT_ROW, _EVAL_ROW]}))
    # When we assemble its first sample (one-shot)
    sample = first_sample(benchmark, num_fewshot=1)
    # Then the other row, solved, precedes the eval row's zero-shot prompt
    expected = _ZERO_SHOT[style]
    assert sample.messages == [*_DEMONSTRATION[style], *expected.messages]
    assert sample.ground_truth == expected.ground_truth
    assert sample.possible_completions == expected.possible_completions


def test_gpqa_diamond_cot_prompt() -> None:
    # COT: free-form generation — a reasoning frame around the parens-labelled options, no assistant cue.
    benchmark = gpqa_diamond_cot(dataset=DatasetStub({"train": [_EVAL_ROW]}))
    sample = first_sample(benchmark, num_fewshot=0, custom_subjects=["gpqa_diamond"])
    assert sample.messages == [
        Message(
            role=Role.USER,
            content="Answer the following multiple-choice question by giving the correct answer letter in "
            "parentheses. Provide CONCISE reasoning for the answer, and make sure to finish the response with "
            '"Therefore, the answer is (ANSWER_LETTER)" where (ANSWER_LETTER) is one of (A), (B), (C), (D), (E), etc.'
            "\n\nQuestion: What is 2+2?\n(A) 4\n(B) 6\n(C) 5\n(D) 3"
            "\n\nAnswer the above question and REMEMBER to finish your response with the exact phrase "
            '"Therefore, the answer is (ANSWER_LETTER)" where (ANSWER_LETTER) is one of (A), (B), (C), (D), (E), etc.',
        ),
    ]
    assert sample.ground_truth == "A"  # bare letter
    # The completion sample still carries the letters; inert for free-form, kept faithfully.
    assert sample.possible_completions == [" (A)", " (B)", " (C)", " (D)"]


# ---------------------------------------------------------------------------
# Reader: the deterministic, content-seeded option shuffle
# ---------------------------------------------------------------------------


def test_reader_shuffle_is_deterministic() -> None:
    # Given the same item, the shuffle (seeded by the option texts) yields the identical order every time.
    reader = GpqaReader()
    assert reader.read(_EVAL_ROW) == reader.read(dict(_EVAL_ROW))


def test_reader_places_correct_answer_at_correct_index() -> None:
    fields = GpqaReader().read(_EVAL_ROW)
    assert len(fields.choices) == 4
    assert fields.choices[fields.correct_index] == "4"  # the (preprocessed) correct answer


def test_reader_keeps_bracketed_text() -> None:
    # Square brackets in GPQA options are content, not markup. Stripping them would turn these four options
    # into "E = / 2" (three times) and "E = / 4".
    options = ["E = [a + b] / 2", "E = [a - b] / 2", "E = [a + b] / 4", "E = [a * b] / 2"]
    row = {**_EVAL_ROW, "Correct Answer": options[0], **{f"Incorrect Answer {i}": options[i] for i in (1, 2, 3)}}
    fields = GpqaReader().read(row)
    assert sorted(fields.choices) == sorted(options)
    assert fields.choices[fields.correct_index] == options[0]


# ---------------------------------------------------------------------------
# Answer extraction (runs at scoring time, not captured by the formatter hash) — exercised directly
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "completion, expected",
    [
        ("Therefore, the answer is (B)", "B"),
        ("Therefore, the answer is (J)", "J"),  # v1 accepts letters up to J
        ("Therefore, the answer is C", "[invalid]"),  # v1 requires parentheses
        ("", "[invalid]"),
    ],
)
def test_gpqa_cot_extracts_parenthesised_letter(completion: str, expected: str) -> None:
    answer = tulu_answer()
    assert answer.extract_answer(completion, context=None, ground_truth=None, messages=[]) == expected


@pytest.mark.parametrize(
    "completion, expected",
    [
        ("Therefore, the answer is (B)", "B"),
        ("Therefore, the answer is C", "C"),  # v2 does not require parentheses
        ("the correct answer is (d).", "D"),  # case-insensitive, upper-cased
        ("The answer is (A). Wait, actually the answer is (C).", "C"),  # last match wins
        ("Therefore, the answer is (E)", "[invalid]"),  # v2 only accepts A-D
        ("", "[invalid]"),
    ],
)
def test_gpqa_cot_v2_extracts_leniently(completion: str, expected: str) -> None:
    answer = tulu_answer_v2(4)
    assert answer.extract_answer(completion, context=None, ground_truth=None, messages=[]) == expected
