"""Specification of the composed Category Theory Benchmark task.

Dataset: https://huggingface.co/datasets/nimarasekh/category-theory-benchmark (four 10-question difficulty
configs: ``easy``, ``medium``, ``hard``, ``very_hard``). 0-shot free-form completion with verbatim prompts,
strict final-non-empty-line single-integer extraction, exact integer equality, and immediate failure on
``finish_reason == "length"``. ``test_formatter_hash`` pins the task against the real pinned HF data.
"""

from collections.abc import Sequence
from typing import Any, final, override

import pytest
from datasets import Dataset, DatasetDict
from openai.types.chat.completion_create_params import ResponseFormat

from eval_framework.benchmarks.category_theory import (
    CATEGORY_THEORY_BENCHMARKS,
    CATEGORY_THEORY_DATASET_PATH,
    CATEGORY_THEORY_SUBJECTS,
    category_theory,
    extract_final_line_integer,
)
from eval_framework.contract import Benchmark, ResponseType, ResultCandidate
from eval_framework.llm.base import BaseLLM
from eval_framework.shared.types import RawCompletion, RawLoglikelihood
from eval_framework.tasks.dataset_loading import DatasetLoader, DatasetPolicy
from eval_framework.tasks.dataset_revisions import pinned_by_framework
from eval_framework.tasks.registry import Registry
from eval_framework.tasks.task_names import register_all_tasks
from template_formatting.formatter import (
    BaseFormatter,
    ConcatFormatter,
    Llama3Formatter,
    Message,
    NoStripConcatFormatter,
    Role,
)
from tests.tests_eval_framework.benchmarks.utils import (
    DatasetStub,
    assert_benchmark_formatter_hash,
    first_sample,
    reported_scores,
)

_PINNED_SHA = "6ef87b2510b19e876f9c3aaca9f46fa0a6c5700e"


@pytest.mark.formatter_hash
@pytest.mark.parametrize("formatter_cls", [Llama3Formatter, ConcatFormatter, NoStripConcatFormatter])
@pytest.mark.parametrize("benchmark", CATEGORY_THEORY_BENCHMARKS, ids=lambda b: b.id())
def test_formatter_hash(benchmark: Benchmark, formatter_cls: type[BaseFormatter]) -> None:
    assert_benchmark_formatter_hash(benchmark, formatter_cls, num_fewshot=0)


# ---------------------------------------------------------------------------
# Helpers for multi-config subject tests and finish_reason end-to-end tests
# ---------------------------------------------------------------------------


@final
class _MultiConfigDatasetStub(DatasetPolicy, DatasetLoader):
    """In-memory dataset mapping HF config name -> split -> rows, recording every requested config."""

    def __init__(self, configs: dict[str, dict[str, list[dict[str, Any]]]]) -> None:
        self._configs = configs
        self.loaded_configs: list[str | None] = []

    @override
    def loader(self, custom_hf_revision: str | None) -> DatasetLoader:
        return self

    @override
    def documentation(self) -> str:
        return "fictional multi-config in-memory dataset"

    @override
    def load(self, name: str | None) -> DatasetDict:
        self.loaded_configs.append(name)
        assert name is not None and name in self._configs, f"Unexpected config: {name!r}"
        return DatasetDict({split: Dataset.from_list(rows) for split, rows in self._configs[name].items()})

    @override
    def metadata(self) -> dict[str, str]:
        return {"dataset_path": "stub"}


@final
class _FinishReasonStubLlm(BaseLLM):
    """Minimal LLM double returning a fixed completion and ``finish_reason``."""

    def __init__(self, completion: str, finish_reason: str | None) -> None:
        self._completion = completion
        self._finish_reason = finish_reason

    @override
    def generate_from_messages(
        self,
        messages: list[Sequence[Message]],
        stop_sequences: list[str] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        response_format: ResponseFormat | None = None,
    ) -> list[RawCompletion]:
        raise NotImplementedError

    @override
    def generate_from_samples(
        self,
        samples: list[ResultCandidate],
        stop_sequences: list[str] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        response_format: ResponseFormat | None = None,
    ) -> list[RawCompletion]:
        return [
            RawCompletion(
                prompt="stub",
                prompt_num_tokens=0,
                completion=self._completion,
                completion_num_tokens=0,
                finish_reason=self._finish_reason,
            )
            for _ in samples
        ]

    @override
    def logprobs(self, samples: list[ResultCandidate]) -> list[RawLoglikelihood]:
        raise NotImplementedError


def _make_row(qid: str, difficulty: str, prompt: str, answer: Any) -> dict[str, Any]:
    return {"id": qid, "difficulty": difficulty, "prompt": prompt, "answer": answer}


def _multi_tier_stub() -> _MultiConfigDatasetStub:
    return _MultiConfigDatasetStub(
        {
            "easy": {"test": [_make_row("e1", "easy", "Easy Q?\n", 20)]},
            "medium": {"test": [_make_row("m1", "medium", "Medium Q?\n", 168)]},
            "hard": {"test": [_make_row("h1", "hard", "Hard Q?\n", 7)]},
            "very_hard": {"test": [_make_row("v10", "very hard", r"Compute \(X\).\n", 2579890176)]},
        }
    )


def _score_with_finish_reason(
    benchmark: Benchmark, model_output: str, *, finish_reason: str | None, subject: str = "easy"
) -> dict[str, float | None]:
    evaluation = benchmark.create(num_fewshot=0, custom_subjects=[subject], custom_hf_revision=None, seed=42)
    sample = next(evaluation.iterate_result_candidates(1, repeats=1))
    (completion,) = evaluation.generate_completions(_FinishReasonStubLlm(model_output, finish_reason), [sample])
    scores: dict[str, float | None] = {}
    for metric in benchmark.metrics():
        acc = metric.accumulator()
        acc.prepare([completion])
        for result in acc.calculate(completion):
            scores[result.metric_name] = result.value
    return scores


# ---------------------------------------------------------------------------
# Registration, revision pinning, and generation bounds
# ---------------------------------------------------------------------------


def test_task_registration_and_metadata() -> None:
    reg = Registry()
    register_all_tasks(reg)

    assert "CategoryTheory_NimaRasekh_EN" in reg
    assert "categorytheory_nimarasekh_en" in reg
    benchmark = reg["CategoryTheory_NimaRasekh_EN"]
    assert benchmark.id() == "CategoryTheory_NimaRasekh_EN"
    assert benchmark.response_type() == ResponseType.COMPLETION
    assert benchmark.subjects() == ["easy", "medium", "hard", "very_hard"]
    metric_ids = [m.id() for m in benchmark.metrics()]
    assert "AccuracyCompletionNonTruncated" in metric_ids
    assert "FinishReason" in metric_ids

    evaluation = benchmark.create(num_fewshot=0, custom_subjects=None, custom_hf_revision=None, seed=42)
    assert evaluation.get_max_tokens() is None
    assert evaluation.get_stop_sequences() == []


def test_dataset_revision_is_pinned() -> None:
    loader = pinned_by_framework(CATEGORY_THEORY_DATASET_PATH).loader(None)
    assert loader.dataset_path == "nimarasekh/category-theory-benchmark"
    assert loader.revision == _PINNED_SHA


# ---------------------------------------------------------------------------
# Prompt preservation, ground truth, and 0-shot contract
# ---------------------------------------------------------------------------


def test_prompt_is_preserved_verbatim() -> None:
    raw_prompt = "In Set, compute B ⨿_A C.\n\nGive your final answer as a single integer.\n"
    row = _make_row("e4", "easy", raw_prompt, 7)
    benchmark = category_theory(dataset=DatasetStub({"test": [row]}))
    sample = first_sample(benchmark, num_fewshot=0, custom_subjects=["easy"])
    assert sample.messages == [Message(role=Role.USER, content=raw_prompt)]
    assert sample.ground_truth == "7"
    assert sample.possible_completions is None


@pytest.mark.parametrize("answer, expected", [(0, "0"), (-12, "-12"), (2579890176, "2579890176")])
def test_ground_truth_supports_zero_negative_and_int64(answer: int, expected: str) -> None:
    benchmark = category_theory(dataset=DatasetStub({"test": [_make_row("x", "hard", "Q?\n", answer)]}))
    sample = first_sample(benchmark, num_fewshot=0, custom_subjects=["hard"])
    assert sample.ground_truth == expected


@pytest.mark.parametrize("bad_answer", [True, "4", 4.0])
def test_ground_truth_rejects_non_integer(bad_answer: Any) -> None:
    benchmark = category_theory(dataset=DatasetStub({"test": [_make_row("x", "easy", "Q?\n", bad_answer)]}))
    with pytest.raises(TypeError, match="Expected integer answer"):
        first_sample(benchmark, num_fewshot=0, custom_subjects=["easy"])


def test_fewshot_is_rejected() -> None:
    benchmark = category_theory(dataset=_multi_tier_stub())
    with pytest.raises(ValueError, match="0-shot only"):
        benchmark.create(num_fewshot=1, custom_subjects=None, custom_hf_revision=None, seed=42)


# ---------------------------------------------------------------------------
# Difficulty tiers as subjects (backed by HF configs)
# ---------------------------------------------------------------------------


def test_default_subjects_cover_all_four_tiers_without_duplication() -> None:
    stub = _multi_tier_stub()
    benchmark = category_theory(dataset=stub)
    evaluation = benchmark.create(num_fewshot=0, custom_subjects=None, custom_hf_revision=None, seed=42)
    samples = list(evaluation.iterate_result_candidates(None, repeats=1))
    assert stub.loaded_configs == CATEGORY_THEORY_SUBJECTS
    assert [s.subject for s in samples] == ["easy", "medium", "hard", "very_hard"]
    assert [s.ground_truth for s in samples] == ["20", "168", "7", "2579890176"]


def test_single_tier_subject_selection() -> None:
    stub = _multi_tier_stub()
    benchmark = category_theory(dataset=stub)
    evaluation = benchmark.create(num_fewshot=0, custom_subjects=["hard"], custom_hf_revision=None, seed=42)
    samples = list(evaluation.iterate_result_candidates(None, repeats=1))
    assert stub.loaded_configs == ["hard"]
    assert len(samples) == 1
    assert samples[0].subject == "hard"
    assert samples[0].ground_truth == "7"


def test_multi_tier_and_wildcard_subject_selection() -> None:
    benchmark = category_theory(dataset=_multi_tier_stub())
    assert benchmark.subjects(["very_hard", "easy"]) == ["easy", "very_hard"]
    assert benchmark.subjects(["*"]) == ["easy", "medium", "hard", "very_hard"]


@pytest.mark.parametrize("bad_subject", ["all", "very hard", "unknown"])
def test_unknown_subject_is_rejected(bad_subject: str) -> None:
    benchmark = category_theory(dataset=_multi_tier_stub())
    with pytest.raises(ValueError, match="Unknown subject"):
        benchmark.create(num_fewshot=0, custom_subjects=[bad_subject], custom_hf_revision=None, seed=42)


# ---------------------------------------------------------------------------
# Answer extraction (final non-empty line, strictly one valid ASCII integer)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "completion, expected",
    [
        # Valid single-integer final lines
        ("4", "4"),
        ("  4  \n\n", "4"),
        ("0", "0"),
        ("-0", "0"),
        ("+4", "4"),
        ("-4", "-4"),
        ("004", "4"),
        ("-007", "-7"),
        ("Final answer: 4", "4"),
        ("Therefore the answer is 4.", "4"),
        ("Therefore the answer is -12.", "-12"),
        ("The answer is 4, obviously.", "4"),
        ("The answer is **4**.", "4"),
        ("The answer is (4).", "4"),
        ("The answer is (-4).", "-4"),
        (r"\boxed{4}", "4"),
        (r"$\boxed{-42}$", "-42"),
        (r"\(\boxed{4}\)", "4"),
        (r"\[4\]", "4"),
        ("1000", "1000"),
        ("1,000.", "1000"),
        ("+1,234", "1234"),
        ("-1,234", "-1234"),
        ("2579890176", "2579890176"),
        ("2,579,890,176", "2579890176"),
        (r"$\boxed{2,579,890,176}$", "2579890176"),
        # Earlier lines ignored; trailing blank lines skipped
        ("Step 1: 2 + 2 = 4\nStep 2: 4 + 3 = 7\n\nFinal answer: 7\n\n", "7"),
        ("Could be 3 or 4 earlier.\nTherefore the answer is -5.\n", "-5"),
        # Empty / missing integer
        ("", "[invalid]"),
        ("   \n\t\n  ", "[invalid]"),
        ("No numerical answer.", "[invalid]"),
        ("The answer was 4 above.\nNo number on this line.", "[invalid]"),
        ("--", "[invalid]"),
        # Multiple integers on final line
        ("It is either 3 or 4.", "[invalid]"),
        ("3, 4", "[invalid]"),
        ("3,4", "[invalid]"),
        ("20-4", "[invalid]"),
        ("1/2", "[invalid]"),
        ("2^3", "[invalid]"),
        ("1e5", "[invalid]"),
        ("H_1 = 4", "[invalid]"),
        # Decimals and malformed numbers
        ("4.5", "[invalid]"),
        ("4.0", "[invalid]"),
        ("4.0.", "[invalid]"),
        (".5", "[invalid]"),
        ("-0.5", "[invalid]"),
        ("1,23", "[invalid]"),
        ("1,2345", "[invalid]"),
        ("1234,567", "[invalid]"),
        ("--4", "[invalid]"),
        ("+-4", "[invalid]"),
        ("4..", "[invalid]"),
        ("4,,", "[invalid]"),
        # Non-ASCII digits rejected
        ("٤", "[invalid]"),
        # Exceeds Python's default int_max_str_digits (4300)
        ("9" * 5000, "[invalid]"),
    ],
)
def test_extract_final_line_integer(completion: str, expected: str) -> None:
    assert extract_final_line_integer(completion) == expected


# ---------------------------------------------------------------------------
# End-to-end exact integer grading and Rule-1 length-truncation handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "gold, model_output, expected_acc",
    [
        (4, "4", 1.0),
        (4, "+4", 1.0),
        (4, "004", 1.0),
        (4, "Final answer: 4", 1.0),
        (4, "Therefore the answer is 4.", 1.0),
        (4, r"\boxed{4}", 1.0),
        (0, "-0", 1.0),
        (-12, "Therefore the answer is -12.", 1.0),
        (2579890176, r"$\boxed{2,579,890,176}$", 1.0),
        (4, "5", 0.0),
        (4, "-4", 0.0),
        (4, "It is either 3 or 4.", 0.0),
        (4, "3, 4", 0.0),
        (4, "4.0", 0.0),
        (4, "No numerical answer.", 0.0),
        (4, "", 0.0),
    ],
)
def test_end_to_end_exact_integer_scoring(gold: int, model_output: str, expected_acc: float) -> None:
    benchmark = category_theory(dataset=DatasetStub({"test": [_make_row("t1", "hard", "Q?\n", gold)]}))
    scores = reported_scores(benchmark, model_output, custom_subjects=["hard"])
    assert scores["Accuracy Completion"] == pytest.approx(expected_acc)


@pytest.mark.parametrize(
    "finish_reason, model_output, expected_acc",
    [
        ("stop", "7", 1.0),
        ("length", "7", 0.0),  # Rule 1: truncated output fails even when last line matches gold
        ("LENGTH", r"\boxed{7}", 0.0),
        ("length", "", 0.0),
        (None, "7", 1.0),  # backend omits finish_reason -> fall back to exact match
    ],
)
def test_end_to_end_length_truncation_fails(finish_reason: str | None, model_output: str, expected_acc: float) -> None:
    benchmark = category_theory(dataset=DatasetStub({"test": [_make_row("h1", "hard", "Q?\n", 7)]}))
    scores = _score_with_finish_reason(benchmark, model_output, finish_reason=finish_reason, subject="hard")
    assert scores["Accuracy Completion"] == pytest.approx(expected_acc)
    if finish_reason is not None and finish_reason.lower() == "length":
        assert scores["FinishReason/Length"] == pytest.approx(1.0)
