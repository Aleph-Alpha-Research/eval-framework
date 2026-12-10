"""German GPQA (Graduate-level Google-Proof Q&A, translated by ellamind).

https://huggingface.co/datasets/ellamind/gpqa-multilingual

ellamind's translation of GPQA's main set (448 questions), with ``is_diamond`` marking the 198 GPQA Diamond ones.
The translators flagged 51 rows (19 of them in Diamond), like ellamind's own evaluation, we drop them.

- Loglikelihood, ``GPQA_Ellamind_DE_{MC,MC_OLMES,Cloze,BPB}[_Diamond]``: formatted like ``GPQA_EN_*``, with
  German cue words.
- Chain-of-thought, ``GPQA_ELLAMIND_DIAMOND_COT_DE``.
"""

import re
from typing import Any, final, override

from eval_framework.answer import ExtractFromCompletion, PickFromCandidates, last_match
from eval_framework.benchmarks.cot import Cot
from eval_framework.benchmarks.gpqa import LoglikelihoodStyle
from eval_framework.choices import ChoiceFields, ChoiceReader
from eval_framework.composed import ComposedBenchmark
from eval_framework.contract import Benchmark
from eval_framework.eval_kind import Choice
from eval_framework.fewshot import ChoiceRenderer, FewShot, NoFewShot, SampleSplit
from eval_framework.metrics.completion.accuracy_completion import AccuracyCompletion
from eval_framework.metrics.completion.language_checker import GermanCompletionChecker
from eval_framework.subjects import ListOfSubjects
from eval_framework.tasks.dataset_loading import DatasetPolicy
from eval_framework.tasks.dataset_revisions import pinned_by_framework
from eval_framework.tasks.task_style import (
    BPBStyle,
    ClozeStyle,
    Language,
    MCStyle,
    TaskStyler,
    shuffle_correct_with_distractors,
)
from eval_framework.tasks.utils import get_n_letters

GPQA_ELLAMIND_DATASET_PATH = "ellamind/gpqa-multilingual"


@final
class GpqaReader(ChoiceReader):
    """Reads a GPQA item: a single ``incorrect_answers`` distractor set, shuffled in with the correct answer."""

    @override
    def read(self, item: dict[str, Any]) -> ChoiceFields:
        choices, correct_index = shuffle_correct_with_distractors(
            correct=item["correct_answer"],
            distractors=item["incorrect_answers"],
            seed_text=item["question"] + item["correct_answer"],
        )
        return ChoiceFields(raw_question=item["question"].strip(), choices=choices, correct_index=correct_index)


def _dataset_policy(dataset: DatasetPolicy | None, *, diamond: bool) -> DatasetPolicy:
    """The rows not flagged for review, or with ``diamond`` only the diamond ones among them. An injected
    ``dataset`` replaces the pinned one and is filtered the same way."""
    policy = dataset if dataset is not None else pinned_by_framework(GPQA_ELLAMIND_DATASET_PATH)
    policy = policy.subset(lambda row: not row["flag_for_review"], description="the rows not flagged for review")
    if diamond:
        return policy.subset(lambda row: row["is_diamond"], description="the diamond subset")
    return policy


# ---------------------------------------------------------------------------
# Loglikelihood tasks
# ---------------------------------------------------------------------------

_STYLERS: dict[LoglikelihoodStyle, TaskStyler] = {
    "MC": MCStyle.for_language(Language.DEU),
    "MC_OLMES": MCStyle.for_language(Language.DEU, space_prefixed_labels=True),
    "Cloze": ClozeStyle.for_language(Language.DEU),
    "BPB": BPBStyle.for_language(Language.DEU),
}


def gpqa_ellamind_loglikelihood(
    style: LoglikelihoodStyle, *, diamond: bool = False, dataset: DatasetPolicy | None = None
) -> Benchmark:
    """``GPQA_Ellamind_DE_{MC,MC_OLMES,Cloze,BPB}``, or with ``diamond``
    ``GPQA_Ellamind_DE_{MC,MC_OLMES,Cloze,BPB}_Diamond``."""
    reader = GpqaReader()
    styler = _STYLERS[style]
    return ComposedBenchmark.compose(
        id=f"GPQA_Ellamind_DE_{style}{'_Diamond' if diamond else ''}",
        kind=Choice(reader, styler),
        answer=PickFromCandidates(),
        sample_split="train",  # the dataset's only split
        fewshot=FewShot(SampleSplit(), ChoiceRenderer(reader, styler)),
        subjects=ListOfSubjects(["deu"]),
        dataset_policy=_dataset_policy(dataset, diamond=diamond),
    )


# ---------------------------------------------------------------------------
# Chain-of-thought task
# ---------------------------------------------------------------------------

_ANSWER_PHRASE = '"Daher ist die Antwort (ANTWORTBUCHSTABE)"'
_LETTER_CLAUSE = "wobei (ANTWORTBUCHSTABE) einer von (A), (B), (C), (D), (E) usw. ist."


def tulu3_cot_prompt_de(raw_question: str, choices: list[str]) -> str:
    """German translation of ``tulu3_cot_prompt`` (Figure 44 of the Tülu 3 paper,
    https://arxiv.org/pdf/2411.15124): the model reasons briefly and concludes with "Daher ist die Antwort
    (X)". The answer format is stated twice — once before the question and once as a reminder after it."""
    keys = get_n_letters(len(choices))
    options = "\n".join(f"({key}) {choice}" for key, choice in zip(keys, choices))
    return (
        "Beantworte die folgende Multiple-Choice-Frage, indem du den Buchstaben der richtigen "
        "Antwort in Klammern angibst. Begründe deine Antwort KURZ und beende deine Antwort "
        f"unbedingt mit {_ANSWER_PHRASE}, {_LETTER_CLAUSE}"
        f"\n\nFrage: {raw_question}\n{options}"
        "\n\nBeantworte die obige Frage und DENKE DARAN, deine Antwort mit genau dem Satz "
        f"{_ANSWER_PHRASE} abzuschließen, {_LETTER_CLAUSE}"
    )


def tulu_answer_de() -> ExtractFromCompletion:
    """Extracts the letter that ``tulu3_cot_prompt_de`` asks the model to conclude with, as leniently as
    ``tulu_answer_v2``: the last match wins, the parentheses are optional, and there is no stop sequence to
    cut the generation short. It also accepts the English "answer is X", because a model prompted in German
    often still concludes in English. The match is anchored on the answer phrase, so a bare "Antwort D" in the
    reasoning does not count. GPQA always has four options, so only A–D are accepted."""
    return ExtractFromCompletion(
        last_match(
            re.compile(r"\b(?:ist\s+die\s+Antwort|Antwort\s+ist|Antwort:|answer\s+is)\s*\(?([A-D])\b\)?", re.IGNORECASE)
        )
    )


def gpqa_ellamind_diamond_cot_de(dataset: DatasetPolicy | None = None) -> Benchmark:
    return ComposedBenchmark.compose(
        id="GPQA_ELLAMIND_DIAMOND_COT_DE",
        kind=Cot(
            GpqaReader(),
            build_prompt=tulu3_cot_prompt_de,
            metrics=[AccuracyCompletion(), GermanCompletionChecker()],
        ),
        answer=tulu_answer_de(),
        sample_split="train",
        fewshot=NoFewShot(),
        subjects=ListOfSubjects(["deu"]),
        dataset_policy=_dataset_policy(dataset, diamond=True),
    )


GPQA_ELLAMIND_BENCHMARKS: list[Benchmark] = [
    *(gpqa_ellamind_loglikelihood(style, diamond=diamond) for diamond in (False, True) for style in _STYLERS),
    gpqa_ellamind_diamond_cot_de(),
]
