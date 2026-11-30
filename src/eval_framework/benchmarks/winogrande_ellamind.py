"""German Winogrande (EllaMind) tasks.

https://huggingface.co/datasets/ellamind/winogrande-multilingual

The sentence contains a blank ``_`` filled by ``option1`` or ``option2``; ``answer`` selects the correct
one. Cloze and MC score the two full "option + suffix" completions; partial evaluation instead scores the
shared suffix under each option-augmented prefix. BPB scores only the suffix under the correct option, in
OLMES' format (see ``winogrande.py``).
"""

from eval_framework.answer import PickFromCandidates
from eval_framework.benchmarks.winogrande import (
    SENTENCE_BPB,
    SENTENCE_CLOZE,
    PartialEval,
    WinograndeBPBReader,
    WinograndeReader,
)
from eval_framework.choices import ChoiceReader
from eval_framework.composed import ComposedBenchmark
from eval_framework.contract import Benchmark
from eval_framework.fewshot import ChoiceRenderer, FewShot, SampleSplit
from eval_framework.subjects import ListOfSubjects
from eval_framework.tasks.dataset_loading import DatasetPolicy
from eval_framework.tasks.dataset_revisions import pinned_by_framework
from eval_framework.tasks.task_style import Language, MCStyle, TaskStyler


def _winogrande_dataset(dataset: DatasetPolicy | None) -> DatasetPolicy:
    return dataset if dataset is not None else pinned_by_framework("ellamind/winogrande-multilingual")


def _winogrande_choice(id: str, reader: ChoiceReader, styler: TaskStyler, dataset: DatasetPolicy | None) -> Benchmark:
    return ComposedBenchmark.choice(
        id=id,
        reader=reader,
        styler=styler,
        sample_split="validation",
        fewshot_split="validation",
        subjects=ListOfSubjects(["deu"]),
        dataset_policy=_winogrande_dataset(dataset),
    )


def winogrande_ellamind_cloze_de(dataset: DatasetPolicy | None = None) -> Benchmark:
    return _winogrande_choice("Winogrande_Ellamind_DE_Cloze", WinograndeReader(), SENTENCE_CLOZE, dataset)


def winogrande_ellamind_mc_de(dataset: DatasetPolicy | None = None) -> Benchmark:
    styler = MCStyle.for_language(Language.DEU)
    return _winogrande_choice("Winogrande_Ellamind_DE_MC", WinograndeReader(), styler, dataset)


def winogrande_ellamind_partial_eval_de(dataset: DatasetPolicy | None = None) -> Benchmark:
    # Partial evaluation scores the suffix directly; its few-shot demonstrations render as ordinary cloze.
    return ComposedBenchmark.compose(
        id="Winogrande_Ellamind_DE_PartialEval",
        kind=PartialEval(),
        answer=PickFromCandidates(),
        sample_split="validation",
        fewshot=FewShot(SampleSplit(), ChoiceRenderer(WinograndeReader(), SENTENCE_CLOZE)),
        subjects=ListOfSubjects(["deu"]),
        dataset_policy=_winogrande_dataset(dataset),
    )


def winogrande_ellamind_bpb_de(dataset: DatasetPolicy | None = None) -> Benchmark:
    """OLMES-style BPB: given the sentence up to the blank with the correct option filled in, scores only the
    rest, e.g. prompt: "…, weil Anna", BPB continuation: " schneller lief."."""
    return _winogrande_choice("Winogrande_Ellamind_DE_BPB", WinograndeBPBReader(), SENTENCE_BPB, dataset)


WINOGRANDE_ELLAMIND_BENCHMARKS: list[Benchmark] = [
    winogrande_ellamind_cloze_de(),
    winogrande_ellamind_mc_de(),
    winogrande_ellamind_partial_eval_de(),
    winogrande_ellamind_bpb_de(),
]
