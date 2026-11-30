"""Winogrande: https://huggingface.co/datasets/allenai/winogrande

Pronoun-resolution sentences with a blank ``_`` filled by ``option1`` or ``option2``; ``answer`` selects
the correct one. ``WinograndeReader``, ``WinograndeBPBReader`` and ``PartialEval`` live here and are reused by
the multilingual EllaMind variants. The variants:

* ``Winogrande_AllenAI_EN_Cloze`` — the options are hidden; the model is scored over "option + suffix".
* ``Winogrande_AllenAI_EN_MC`` — "option + suffix" are shown as lettered choices; the model is scored over the
  letters.
* ``Winogrande_AllenAI_EN_PartialEval`` — each item becomes two samples scoring the shared suffix under each
  option-augmented prefix, ``p(suffix | prefix + option)``, on the train split.
* ``Winogrande_AllenAI_EN_BPB`` — only the suffix under the correct option is scored, in OLMES' format.

These evaluate the validation split with demonstrations drawn at random from train, unless stated otherwise.
The ``_OLMES`` variants instead follow OLMES, showing the first ``num_fewshot`` of OLMES' fixed demonstrations:

* ``Winogrande_AllenAI_EN_MC_OLMES`` — the sentence with the blank as ``___`` and the two options as choices.
* ``Winogrande_AllenAI_EN_PartialEval_OLMES``, ``Winogrande_AllenAI_EN_PartialEval_OLMES_XLarge`` — mirror
  OLMo 3 Base Easy (``winogrande:rc::olmes:full``) and Base Main (``winogrande:rc::xlarge``).
* ``Winogrande_AllenAI_EN_BPB_OLMES`` — mirrors OLMo 3 Base Easy (``winogrande:rc:bpb::olmes:full``).
"""

from typing import TYPE_CHECKING, Any, final, override

from eval_framework.answer import PickFromCandidates
from eval_framework.choices import ChoiceFields, ChoiceReader
from eval_framework.composed import ComposedBenchmark
from eval_framework.contract import Benchmark
from eval_framework.eval_kind import Choice, EvalKind, SampleBody, assemble_messages
from eval_framework.fewshot import (
    ChoiceRenderer,
    FewShot,
    FewshotExample,
    FewShotSource,
    FewShotSplit,
    FirstOf,
    SampleSplit,
)
from eval_framework.metrics.loglikelihood.accuracy_loglikelihood import PartialEvalAccuracy
from eval_framework.subjects import ListOfSubjects
from eval_framework.tasks.dataset_loading import DatasetPolicy
from eval_framework.tasks.dataset_revisions import pinned_by_framework
from eval_framework.tasks.task_style import BPBStyle, ClozeStyle, MCStyle, TaskStyler
from template_formatting.formatter import Message

if TYPE_CHECKING:
    from eval_framework.metrics.base import BaseMetric

_WINOGRANDE_ANSWER_STR_TO_NUM = {"1": 0, "2": 1}

# OLMES' fixed demonstrations for Winogrande (its "OLMES:winogrande" few-shot source)
_OLMES_FEWSHOT_EXAMPLES: list[dict[str, Any]] = [
    {
        "sentence": "John moved the couch from the garage to the backyard to create space. The _ is small.",
        "option1": "garage",
        "option2": "backyard",
        "answer": "1",
    },
    {
        "sentence": "Dennis drew up a business proposal to present to Logan because _ wants his investment.",
        "option1": "Dennis",
        "option2": "Logan",
        "answer": "1",
    },
    {
        "sentence": "Felicia unexpectedly made fried eggs for breakfast in the morning for Katrina and now _ owes a "
        "favor.",
        "option1": "Felicia",
        "option2": "Katrina",
        "answer": "2",
    },
    {
        "sentence": "The circuit failed to power the television but kept the radio going, as the _ had a weak "
        "connection.",
        "option1": "television",
        "option2": "radio",
        "answer": "1",
    },
    {
        "sentence": "Neil told Craig that he has to take care of the child for the day because _ promised to do so.",
        "option1": "Neil",
        "option2": "Craig",
        "answer": "2",
    },
    {
        "sentence": "Emily was thrown out of the court for the lawsuit against Carrie because _ was the only one "
        "acting disruptively.",
        "option1": "Emily",
        "option2": "Carrie",
        "answer": "1",
    },
    {
        "sentence": "Rebecca was slimmer than Carrie, so _ started to worry about calories and a diet.",
        "option1": "Rebecca",
        "option2": "Carrie",
        "answer": "2",
    },
    {
        "sentence": "Amy was worried that her hair looked greasy, so she asked Monica, but _ regretted asking.",
        "option1": "Amy",
        "option2": "Monica",
        "answer": "1",
    },
    {
        "sentence": "The fish swam away from Neil and towards Robert because _ was pouring the food in the aquarium.",
        "option1": "Neil",
        "option2": "Robert",
        "answer": "2",
    },
    {
        "sentence": "James wanted to drink his cup of coffee but he could not until he added some water to cool it "
        "down. The _ is cold.",
        "option1": "water",
        "option2": "coffee",
        "answer": "1",
    },
]


@final
class WinograndeReader(ChoiceReader):
    """Reads a Winogrande item: the shown question is the sentence prefix (before the blank ``_``); each
    choice is an option completed by the shared suffix (after the blank)."""

    @override
    def read(self, item: dict[str, Any]) -> ChoiceFields:
        prefix, suffix = item["sentence"].split("_", 1)
        prefix = prefix.replace("  ", " ").strip()
        suffix = suffix.replace("  ", " ")
        return ChoiceFields(
            raw_question=prefix,
            choices=[item["option1"] + suffix, item["option2"] + suffix],
            correct_index=_WINOGRANDE_ANSWER_STR_TO_NUM[item["answer"]],
        )


@final
class WinograndeBPBReader(ChoiceReader):
    """Reads a Winogrande item OLMES' way for BPB: the shown question is the sentence up to the blank with the
    correct option filled in, and the only choice is the rest of the sentence."""

    @override
    def read(self, item: dict[str, Any]) -> ChoiceFields:
        prefix, suffix = item["sentence"].split("_", 1)
        correct_option = item[f"option{item['answer']}"]
        return ChoiceFields(raw_question=prefix + correct_option, choices=[suffix.strip()], correct_index=0)


# The prompt is the bare sentence: no question prefix, no cue, no newline before the scored suffix.
_BPB_STYLER = BPBStyle(question_prefix="", trailing_newline=False, cue_text="")


@final
class WinograndeMCReader(ChoiceReader):
    """Reads a Winogrande item OLMES' way for multiple choice: the shown question is the whole sentence with the
    blank widened to ``___``, and the choices are the two options."""

    @override
    def read(self, item: dict[str, Any]) -> ChoiceFields:
        return ChoiceFields(
            raw_question=item["sentence"].replace("_", "___"),
            choices=[item["option1"], item["option2"]],
            correct_index=_WINOGRANDE_ANSWER_STR_TO_NUM[item["answer"]],
        )


@final
class PartialEval(EvalKind):
    """Winogrande partial evaluation: one item becomes two samples, each scoring the shared sentence
    suffix under one option — ``p(suffix | prefix + option)``. ``PartialEvalAccuracy`` pairs the two
    (consecutive ids) and picks the option under which the suffix is likelier."""

    def __init__(self) -> None:
        self._reader = WinograndeReader()

    @override
    def metrics(self) -> list[type["BaseMetric"]]:
        return [PartialEvalAccuracy]

    @override
    def samples(self, item: dict[str, Any]) -> list[SampleBody]:
        prefix, suffix = item["sentence"].split("_", 1)
        prefix = prefix.replace("  ", " ")  # keep the trailing space so "prefix + option" is well-formed
        suffix = suffix.replace("  ", " ")
        correct_index = _WINOGRANDE_ANSWER_STR_TO_NUM[item["answer"]]
        return [
            SampleBody(
                prompt=f"{prefix}{option}",
                cue="",  # partial evaluation scores the suffix directly, with no assistant cue
                possible_completions=[suffix],
                ground_truth=str(opt_index == correct_index),
            )
            for opt_index, option in enumerate([item["option1"], item["option2"]])
        ]

    @override
    def messages(self, body: SampleBody, *, fewshot: list[FewshotExample], subject_label: str) -> list[Message]:
        return assemble_messages(fewshot, body)


def winogrande_partial_eval(dataset: DatasetPolicy | None = None) -> Benchmark:
    # Partial evaluation scores the suffix directly; its few-shot demonstrations render as ordinary cloze.
    fewshot_styler = ClozeStyle(question_prefix="", trailing_newline=False, cue_text="")
    dataset_policy = dataset if dataset is not None else pinned_by_framework("allenai/winogrande")
    return ComposedBenchmark.compose(
        id="Winogrande_AllenAI_EN_PartialEval",
        kind=PartialEval(),
        answer=PickFromCandidates(),
        sample_split="train",
        fewshot=FewShot(SampleSplit(), ChoiceRenderer(WinograndeReader(), fewshot_styler)),
        subjects=ListOfSubjects(["winogrande_xl"]),
        dataset_policy=dataset_policy,
    )


def _dataset_policy(dataset: DatasetPolicy | None) -> DatasetPolicy:
    return dataset if dataset is not None else pinned_by_framework("allenai/winogrande")


# The generic variants: the validation split, with demonstrations drawn at random from train.
_FROM_TRAIN = FewShotSplit("train")

# The OLMES variants: the first `num_fewshot` of OLMES' fixed demonstrations.
_OLMES_DEMONSTRATIONS = FirstOf(_OLMES_FEWSHOT_EXAMPLES, label="Winogrande (OLMES demonstrations)")

# The sentence-completion prompt: no question prefix, no cue, no newline before the scored continuation.
_SENTENCE_CLOZE = ClozeStyle(question_prefix="", trailing_newline=False, cue_text="")


def _winogrande_choice(
    id: str,
    reader: ChoiceReader,
    styler: TaskStyler,
    fewshot_source: FewShotSource,
    dataset: DatasetPolicy | None,
) -> Benchmark:
    return ComposedBenchmark.compose(
        id=id,
        kind=Choice(reader, styler),
        answer=PickFromCandidates(),
        sample_split="validation",
        fewshot=FewShot(fewshot_source, ChoiceRenderer(reader, styler)),
        subjects=ListOfSubjects(["winogrande_xl"]),
        dataset_policy=_dataset_policy(dataset),
    )


def _winogrande_partial_eval_olmes(id: str, sample_split: str, dataset: DatasetPolicy | None) -> Benchmark:
    # OLMES' demonstrations are the sentence up to the blank with the correct option filled in, then the rest.
    return ComposedBenchmark.compose(
        id=id,
        kind=PartialEval(),
        answer=PickFromCandidates(),
        sample_split=sample_split,
        fewshot=FewShot(_OLMES_DEMONSTRATIONS, ChoiceRenderer(WinograndeBPBReader(), _SENTENCE_CLOZE)),
        subjects=ListOfSubjects(["winogrande_xl"]),
        dataset_policy=_dataset_policy(dataset),
    )


def winogrande_cloze(dataset: DatasetPolicy | None = None) -> Benchmark:
    return _winogrande_choice("Winogrande_AllenAI_EN_Cloze", WinograndeReader(), _SENTENCE_CLOZE, _FROM_TRAIN, dataset)


def winogrande_mc(dataset: DatasetPolicy | None = None) -> Benchmark:
    return _winogrande_choice("Winogrande_AllenAI_EN_MC", WinograndeReader(), MCStyle(), _FROM_TRAIN, dataset)


def winogrande_mc_olmes(dataset: DatasetPolicy | None = None) -> Benchmark:
    """Matches OLMES `winogrande:mc::olmes`, which uses the full validation split. No OLMo 3 suite runs it."""
    styler = MCStyle(question_prefix="Fill in the blank: ", space_prefixed_labels=True)
    return _winogrande_choice(
        "Winogrande_AllenAI_EN_MC_OLMES", WinograndeMCReader(), styler, _OLMES_DEMONSTRATIONS, dataset
    )


def winogrande_partial_eval_olmes(dataset: DatasetPolicy | None = None) -> Benchmark:
    """Matches OLMo 3 Base Easy, OLMES `winogrande:rc::olmes:full`, which uses the full validation split.

    Unlike OLMES, double spaces in the sentence are collapsed (55 of 1,267 items).
    """
    return _winogrande_partial_eval_olmes("Winogrande_AllenAI_EN_PartialEval_OLMES", "validation", dataset)


def winogrande_partial_eval_olmes_xlarge(dataset: DatasetPolicy | None = None) -> Benchmark:
    """Mostly matches OLMo 3 Base Main, OLMES `winogrande:rc::xlarge`.

    They use a random 10,000 subset of train + validation. We use the largest single split `train` (40,398
    items) as the approximation, so this runs four times as many items. Unlike OLMES, double spaces in the
    sentence are collapsed.
    """
    return _winogrande_partial_eval_olmes("Winogrande_AllenAI_EN_PartialEval_OLMES_XLarge", "train", dataset)


def winogrande_bpb(dataset: DatasetPolicy | None = None) -> Benchmark:
    """OLMES-style BPB with demonstrations drawn randomly from train: given the sentence up to the blank with the
    correct option filled in, scores only the rest, e.g. prompt: "…, so Anna", BPB continuation: " won the race."."""
    return _winogrande_choice("Winogrande_AllenAI_EN_BPB", WinograndeBPBReader(), _BPB_STYLER, _FROM_TRAIN, dataset)


def winogrande_bpb_olmes(dataset: DatasetPolicy | None = None) -> Benchmark:
    """Matches OLMo 3 Base Easy, OLMES `winogrande:rc:bpb::olmes:full`: given the sentence up to the blank with the
    correct option filled in, scores only the rest, e.g. prompt: "…, so Anna", BPB continuation: " won the race."."""
    return _winogrande_choice(
        "Winogrande_AllenAI_EN_BPB_OLMES", WinograndeBPBReader(), _BPB_STYLER, _OLMES_DEMONSTRATIONS, dataset
    )


WINOGRANDE_BENCHMARKS: list[Benchmark] = [
    winogrande_partial_eval(),
    winogrande_cloze(),
    winogrande_mc(),
    winogrande_mc_olmes(),
    winogrande_partial_eval_olmes(),
    winogrande_partial_eval_olmes_xlarge(),
    winogrande_bpb(),
    winogrande_bpb_olmes(),
]
