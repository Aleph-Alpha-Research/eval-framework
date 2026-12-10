"""GPQA (Graduate-level Google-Proof Q&A): https://huggingface.co/datasets/Idavidrein/gpqa

Gated, expert-written multiple-choice science questions. Each item has one ``Correct Answer`` and three
``Incorrect Answer N`` distractors; the reader shuffles them together, seeded from the option texts so an
item's option order is stable across runs. The tasks evaluate GPQA's main set (448 questions) or the diamond subset.

- Loglikelihood, ``GPQA_EN_{MC,MC_OLMES,Cloze,BPB}[_Diamond]`` (no preamble, few-shots drawn from the same set;
  ``MC_OLMES`` space-prefixes the option labels, " A. …").
- Chain-of-thought, 0-shot on Diamond: ``GPQA_DIAMOND_COT`` / ``_V2`` share one prompt and differ only in how the
concluding answer letter is extracted.
"""

import hashlib
import random
from typing import Any, Literal, final, override

from eval_framework.answer import AnswerPolicy, PickFromCandidates
from eval_framework.benchmarks.cot import Cot, tulu3_cot_prompt, tulu_answer, tulu_answer_v2
from eval_framework.choices import ChoiceFields, ChoiceReader
from eval_framework.composed import ComposedBenchmark
from eval_framework.contract import Benchmark
from eval_framework.eval_kind import Choice
from eval_framework.fewshot import ChoiceRenderer, FewShot, NoFewShot, SampleSplit
from eval_framework.metrics.completion.accuracy_completion import AccuracyCompletion
from eval_framework.subjects import ListOfSubjects
from eval_framework.tasks.dataset_loading import DatasetPolicy
from eval_framework.tasks.dataset_revisions import pinned_by_framework
from eval_framework.tasks.task_style import BPBStyle, ClozeStyle, MCStyle, TaskStyler

GPQA_DATASET_PATH = "Idavidrein/gpqa"


def _preprocess(text: str | None) -> str:
    """Clean an answer option: strip it, replace ``[title]`` markers and collapse doubled spaces. Other square
    brackets are content (formulas, units, expressions) and are kept."""
    if text is None:
        return " "
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = text.replace("  ", " ")
    return text


@final
class GpqaReader(ChoiceReader):
    """Reads a GPQA item: three ``Incorrect Answer N`` distractors and the ``Correct Answer``, shuffled
    together. The shuffle is seeded from the (preprocessed) option texts, so the same item always yields the
    same option order regardless of the order in which items are evaluated."""

    @override
    def read(self, item: dict[str, Any]) -> ChoiceFields:
        choices = [_preprocess(item[f"Incorrect Answer {i}"]) for i in range(1, 4)]
        correct = _preprocess(item["Correct Answer"])
        seed = int(hashlib.sha256(f"{choices} {correct}".encode()).hexdigest(), 16)
        rng = random.Random(seed)
        rng.shuffle(choices)
        correct_index = rng.randint(0, 3)
        choices.insert(correct_index, correct)
        return ChoiceFields(raw_question=item["Question"].strip(), choices=choices, correct_index=correct_index)


# ---------------------------------------------------------------------------
# Loglikelihood tasks
# ---------------------------------------------------------------------------

LoglikelihoodStyle = Literal["MC", "MC_OLMES", "Cloze", "BPB"]
_STYLERS: dict[LoglikelihoodStyle, TaskStyler] = {
    "MC": MCStyle(),
    "MC_OLMES": MCStyle(space_prefixed_labels=True),
    "Cloze": ClozeStyle(),
    "BPB": BPBStyle(),
}


def _dataset_policy(dataset: DatasetPolicy | None, *, diamond: bool) -> DatasetPolicy:
    """The main set, or with ``diamond`` its Diamond subset, unless a ``dataset`` is injected."""
    if dataset is not None:
        return dataset
    return pinned_by_framework(GPQA_DATASET_PATH).with_hf_config("gpqa_diamond" if diamond else "gpqa_main")


def gpqa_loglikelihood(
    style: LoglikelihoodStyle, *, diamond: bool = False, dataset: DatasetPolicy | None = None
) -> Benchmark:
    """``GPQA_EN_{MC,MC_OLMES,Cloze,BPB}``, or with ``diamond`` ``GPQA_EN_{MC,MC_OLMES,Cloze,BPB}_Diamond``."""
    reader = GpqaReader()
    styler = _STYLERS[style]
    return ComposedBenchmark.compose(
        id=f"GPQA_EN_{style}{'_Diamond' if diamond else ''}",
        kind=Choice(reader, styler),
        answer=PickFromCandidates(),
        sample_split="train",  # GPQA's only split
        fewshot=FewShot(SampleSplit(), ChoiceRenderer(reader, styler)),
        dataset_policy=_dataset_policy(dataset, diamond=diamond),
    )


# ---------------------------------------------------------------------------
# Chain-of-thought tasks
# ---------------------------------------------------------------------------


def _gpqa_cot_candidates(keys: list[str]) -> list[str]:
    # COT is free-form, so these letter labels are not scored; they are carried alongside the sample to keep
    # it identical to the loglikelihood-shaped baseline (and thus its formatter hash).
    return [f" ({key})" for key in keys]


def _gpqa_diamond_cot(id: str, answer: AnswerPolicy, dataset: DatasetPolicy | None = None) -> Benchmark:
    return ComposedBenchmark.compose(
        id=id,
        kind=Cot(
            GpqaReader(),
            build_prompt=tulu3_cot_prompt,
            candidates=_gpqa_cot_candidates,
            metrics=[AccuracyCompletion()],
        ),
        answer=answer,
        sample_split="train",
        fewshot=NoFewShot(),
        subjects=ListOfSubjects(["gpqa_diamond"]),
        dataset_policy=dataset if dataset is not None else pinned_by_framework(GPQA_DATASET_PATH),
    )


def gpqa_diamond_cot(dataset: DatasetPolicy | None = None) -> Benchmark:
    return _gpqa_diamond_cot("GPQA_DIAMOND_COT", tulu_answer(), dataset)


def gpqa_diamond_cot_v2(dataset: DatasetPolicy | None = None) -> Benchmark:
    return _gpqa_diamond_cot("GPQA_DIAMOND_COT_V2", tulu_answer_v2(4), dataset)


GPQA_BENCHMARKS: list[Benchmark] = [
    *(gpqa_loglikelihood(style, diamond=diamond) for diamond in (False, True) for style in _STYLERS),
    gpqa_diamond_cot(),
    gpqa_diamond_cot_v2(),
]
