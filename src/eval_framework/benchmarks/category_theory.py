"""Category Theory Benchmark: https://huggingface.co/datasets/nimarasekh/category-theory-benchmark

40 automatically gradable mathematical reasoning problems in category theory, higher category theory, and
related areas (homotopy theory, algebraic topology, homological algebra), partitioned into four 10-question
difficulty tiers (``easy``, ``medium``, ``hard``, ``very_hard``). Every item has a single exact integer gold
answer (``int64``; ``v10`` is ``2579890176``).

Grading semantics
-----------------
- **Prompt:** sent verbatim from the dataset's ``prompt`` field (0-shot, no preamble, no assistant cue).
- **Extraction:** inspects only the final non-empty line of the completion and requires it to contain
  **exactly one** valid ASCII integer (optional leading ``+``/``-``, optional strict thousands separators
  ``1,234,567``, optional single trailing sentence ``.`` or ``,``). Lines with zero integers, multiple
  integers, decimals, malformed comma groupings, repeated signs, or integers exceeding Python's string
  conversion digit limit return ``"[invalid]"``. Surrounding text on the final line (e.g.
  ``Final answer: 4``, ``Therefore the answer is 4.``, ``\\boxed{4}``) is accepted as long as that line
  contains a single integer.
- **Comparison:** both extracted and gold answers are canonicalized with ``str(int(...))`` so exact string
  comparison performs exact integer equality (``+4 == 4``, ``004 == 4``, ``-0 == 0``).
- **Length truncation:** scored via ``AccuracyCompletionNonTruncated``, so any response whose backend
  ``finish_reason`` is ``"length"`` is graded ``0.0`` even if the truncated final line happens to contain
  the gold integer. No ``max_tokens`` cap is hardcoded on the task itself; pass ``--max-tokens`` at runtime.

Subjects
--------
The four HF difficulty configs (``easy``, ``medium``, ``hard``, ``very_hard``) are exposed as subjects so
running without ``--task-subjects`` evaluates all 40 unique questions (with macro == micro average and
per-tier breakdowns), and ``--task-subjects hard`` evaluates a single tier. The dataset's ``all`` config is
intentionally omitted from ``CATEGORY_THEORY_SUBJECTS`` to avoid double-counting all 40 problems.
"""

import re
from typing import Any

from eval_framework.answer import ExtractFromCompletion
from eval_framework.composed import ComposedBenchmark
from eval_framework.contract import Benchmark
from eval_framework.eval_kind import Generative
from eval_framework.fewshot import NoFewShot
from eval_framework.metrics.completion.accuracy_completion import AccuracyCompletionNonTruncated
from eval_framework.subjects import ListOfSubjects
from eval_framework.tasks.dataset_loading import DatasetPolicy
from eval_framework.tasks.dataset_revisions import pinned_by_framework

CATEGORY_THEORY_DATASET_PATH = "nimarasekh/category-theory-benchmark"
CATEGORY_THEORY_SUBJECTS: list[str] = ["easy", "medium", "hard", "very_hard"]

_NUMBER_SPAN_RE = re.compile(r"[+-]*\.?[0-9][0-9.,]*")
_VALID_INT_RE = re.compile(r"^[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)$")


def extract_final_line_integer(completion_text: str) -> str:
    """Extract the unique valid integer from the final non-empty line, or return ``"[invalid]"``."""
    lines = [line.strip() for line in completion_text.splitlines() if line.strip()]
    if not lines:
        return "[invalid]"

    tokens = _NUMBER_SPAN_RE.findall(lines[-1])
    if len(tokens) != 1:
        return "[invalid]"

    token = tokens[0]
    if token.endswith((".", ",")):
        token = token[:-1]

    if not _VALID_INT_RE.fullmatch(token):
        return "[invalid]"

    try:
        return str(int(token.replace(",", "")))
    except ValueError:
        # Guards against degenerate outputs exceeding Python's int_max_str_digits limit (default 4300).
        return "[invalid]"


def _ground_truth(item: dict[str, Any]) -> str:
    answer = item["answer"]
    if isinstance(answer, bool) or not isinstance(answer, int):
        raise TypeError(f"Expected integer answer, got {type(answer).__name__}: {answer!r}")
    return str(answer)


def category_theory(dataset: DatasetPolicy | None = None) -> Benchmark:
    """Build ``CategoryTheory_NimaRasekh_EN`` (0-shot, exact integer answer on final non-empty line)."""
    kind = Generative(
        build_prompt=lambda item: item["prompt"],
        cue="",  # prompt already instructs the model to output a single integer; no assistant cue
        ground_truth=_ground_truth,
        metrics=[AccuracyCompletionNonTruncated()],
    )
    dataset_policy = dataset if dataset is not None else pinned_by_framework(CATEGORY_THEORY_DATASET_PATH)
    return ComposedBenchmark.compose(
        id="CategoryTheory_NimaRasekh_EN",
        kind=kind,
        answer=ExtractFromCompletion(extract_final_line_integer),
        sample_split="test",
        fewshot=NoFewShot(),
        subjects=ListOfSubjects(CATEGORY_THEORY_SUBJECTS),
        dataset_policy=dataset_policy,
    )


CATEGORY_THEORY_BENCHMARKS: list[Benchmark] = [category_theory()]
