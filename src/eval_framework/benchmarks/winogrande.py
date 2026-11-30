"""Winogrande: https://huggingface.co/datasets/allenai/winogrande

Pronoun-resolution sentences with a blank ``_`` filled by ``option1`` or ``option2``; ``answer`` selects
the correct one. The registered task uses partial evaluation: each item becomes two samples that score the
shared sentence suffix under each option-augmented prefix — ``p(suffix | prefix + option)``. ``WinograndeReader``,
``WinograndeBPBReader`` and ``PartialEval`` live here and are reused by the multilingual EllaMind variants.

The BPB variants score only the suffix under the correct option, in OLMES' format:

* ``Winogrande_AllenAI_EN_BPB`` — the validation split, with demonstrations drawn at random from train.
* ``Winogrande_AllenAI_EN_BPB_OLMES`` — the validation split with the first ``num_fewshot`` of OLMES' fixed
  demonstrations. Matches OLMo 3 Base Easy, OLMES ``winogrande:rc:bpb::olmes:full``.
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
from eval_framework.tasks.task_style import BPBStyle, ClozeStyle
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


def winogrande_cloze(dataset: DatasetPolicy | None = None) -> Benchmark:
    # "Cloze" is the registered name, but the task is partial evaluation; its few-shot demonstrations
    # render as ordinary cloze (the prefix, then the correct option + suffix).
    fewshot_styler = ClozeStyle(question_prefix="", trailing_newline=False, cue_text="")
    dataset_policy = dataset if dataset is not None else pinned_by_framework("allenai/winogrande")
    return ComposedBenchmark.compose(
        id="WINOGRANDECloze",
        display_name="WinograndeCloze",
        kind=PartialEval(),
        answer=PickFromCandidates(),
        sample_split="train",
        fewshot=FewShot(SampleSplit(), ChoiceRenderer(WinograndeReader(), fewshot_styler)),
        subjects=ListOfSubjects(["winogrande_xl"]),
        dataset_policy=dataset_policy,
    )


def _winogrande_bpb(id: str, fewshot_source: FewShotSource, dataset: DatasetPolicy | None) -> Benchmark:
    reader = WinograndeBPBReader()
    dataset_policy = dataset if dataset is not None else pinned_by_framework("allenai/winogrande")
    return ComposedBenchmark.compose(
        id=id,
        kind=Choice(reader, _BPB_STYLER),
        answer=PickFromCandidates(),
        sample_split="validation",
        fewshot=FewShot(fewshot_source, ChoiceRenderer(reader, _BPB_STYLER)),
        subjects=ListOfSubjects(["winogrande_xl"]),
        dataset_policy=dataset_policy,
    )


def winogrande_bpb(dataset: DatasetPolicy | None = None) -> Benchmark:
    """OLMES-style BPB with demonstrations drawn randomly from train: given the sentence up to the blank with the
    correct option filled in, scores only the rest, e.g. prompt: "…, so Anna", BPB continuation: " won the race."."""
    return _winogrande_bpb("Winogrande_AllenAI_EN_BPB", FewShotSplit("train"), dataset)


def winogrande_bpb_olmes(dataset: DatasetPolicy | None = None) -> Benchmark:
    """Matches OLMo 3 Base Easy, OLMES `winogrande:rc:bpb::olmes:full`: given the sentence up to the blank with the
    correct option filled in, scores only the rest, e.g. prompt: "…, so Anna", BPB continuation: " won the race."."""
    demonstrations = FirstOf(_OLMES_FEWSHOT_EXAMPLES, label="Winogrande (OLMES demonstrations)")
    return _winogrande_bpb("Winogrande_AllenAI_EN_BPB_OLMES", demonstrations, dataset)


WINOGRANDE_BENCHMARKS: list[Benchmark] = [winogrande_cloze(), winogrande_bpb(), winogrande_bpb_olmes()]
