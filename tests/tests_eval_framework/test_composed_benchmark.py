import random
from typing import Any, override

import pytest
from datasets import Dataset, DatasetDict

from eval_framework.answer import ExtractFromCompletion, PickFromCandidates
from eval_framework.choices import ChoiceFields, ChoiceReader
from eval_framework.composed import ComposedBenchmark, ComposedEval
from eval_framework.contract import ResponseType, ResultCandidate
from eval_framework.eval_kind import Choice, Generative, SampleBody, assemble_messages
from eval_framework.fewshot import (
    ChoiceRenderer,
    FewShot,
    FewshotExample,
    FewShotPolicy,
    FewShotSplit,
    NoFewShot,
    SampleSplit,
)
from eval_framework.llm.base import BaseLLM
from eval_framework.metrics.base import Metric, MetricResult, MetricsAccumulator
from eval_framework.metrics.efficiency.bytes_per_sequence_position import (
    BytesLoglikelihood,
    SequencePositionsLoglikelihood,
)
from eval_framework.shared.types import BaseMetricContext
from eval_framework.subjects import ListOfSubjects, Subject, Subjects, SubjectsSelector
from eval_framework.tasks.dataset_loading import DatasetLoader, DatasetPolicy
from eval_framework.tasks.task_style import TaskStyle, TaskStyler
from template_formatting.formatter import ConcatFormatter, Message, Role
from tests.tests_eval_framework.benchmarks.utils import DatasetStub, first_sample
from tests.tests_eval_framework.conftest import MockLLM


class _DummyReader(ChoiceReader):
    """A dummy reader: passed only to satisfy construction for doubles that never read (they override
    the styling methods, or raise before styling)."""

    @override
    def read(self, item: dict[str, Any]) -> ChoiceFields:
        return ChoiceFields(raw_question="", choices=[], correct_index=0)


class _DummyDatasetLoader(DatasetLoader):
    """A no-op loader for doubles that never load a dataset."""

    @override
    def load(self, name: str | None) -> DatasetDict:
        return DatasetDict()

    @override
    def metadata(self) -> dict[str, str]:
        return {}


class _DummyDatasetPolicy(DatasetPolicy):
    """A no-op policy for benchmark doubles that never load a dataset."""

    @override
    def loader(self, custom_hf_revision: str | None) -> DatasetLoader:
        return _DUMMY_LOADER

    @override
    def documentation(self) -> str:
        return ""


_DUMMY_READER = _DummyReader()
_DUMMY_LOADER = _DummyDatasetLoader()
_DUMMY_RNG = random.Random(0)
_DUMMY_SPLIT = "test"
_DUMMY_SELECTOR: SubjectsSelector = ListOfSubjects(["subject"])
_DUMMY_EVAL_SUBJECTS: Subjects = (Subject(load_key="subject", label="subject"),)


class _DummyStyler(TaskStyler):
    """A dummy styler for tests that need a ComposedEval with a (loglikelihood) styler but never render
    a prompt."""

    response_type = ResponseType.LOGLIKELIHOODS
    metrics: list[Metric] = []
    task_style = TaskStyle.MULTIPLE_CHOICE
    question_prefix = ""

    @override
    def get_instruction_text(self, raw_question: str, choices: list[str]) -> str:
        return ""

    @override
    def get_ground_truth(self, choices: list[str], correct_index: int) -> str:
        return ""

    @override
    def get_possible_completions(self, choices: list[str], correct_index: int | None = None) -> list[str] | None:
        return []

    @override
    def get_cue_text(self) -> str:
        return ""


class _FakeMetric(Metric[Any], MetricsAccumulator[Any]):
    _NAME = "FakeMetric"

    @override
    def names(self) -> list[tuple[str, str | None]]:
        return [(self._NAME, None)]

    @override
    def display_name(self) -> str:
        return self._NAME

    @override
    def accumulator(self) -> MetricsAccumulator[Any]:
        return self

    @override
    def calculate(self, response: Any, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        return []


class _StubTaskStyler(TaskStyler):
    """A stub styler whose declared metrics the metrics test reads back."""

    response_type = ResponseType.LOGLIKELIHOODS
    metrics: list[Metric] = [_FakeMetric()]
    task_style = TaskStyle.MULTIPLE_CHOICE
    question_prefix = ""

    @override
    def get_instruction_text(self, raw_question: str, choices: list[str]) -> str:
        return ""

    @override
    def get_ground_truth(self, choices: list[str], correct_index: int) -> str:
        return ""

    @override
    def get_possible_completions(self, choices: list[str], correct_index: int | None = None) -> list[str] | None:
        return None

    @override
    def get_cue_text(self) -> str:
        return ""


def _make_benchmark(
    *,
    id: str = "dummy-benchmark",
    display_name: str | None = None,
    styler: TaskStyler | None = None,
    reader: ChoiceReader = _DUMMY_READER,
    sample_split: str = _DUMMY_SPLIT,
    fewshot: FewShotPolicy | None = None,
    subjects: SubjectsSelector = _DUMMY_SELECTOR,
    dataset_policy: DatasetPolicy | None = None,
    headline_score: str | None = None,
) -> ComposedBenchmark:
    """Build a ``ComposedBenchmark`` for tests, defaulting to dummies for every argument the test does not provide."""
    resolved_styler = styler or _DummyStyler()
    return ComposedBenchmark.compose(
        id=id,
        display_name=display_name,
        kind=Choice(reader=reader, styler=resolved_styler),
        answer=PickFromCandidates(),
        sample_split=sample_split,
        fewshot=fewshot or FewShot(SampleSplit(), ChoiceRenderer(reader, resolved_styler)),
        subjects=subjects,
        dataset_policy=dataset_policy or _DummyDatasetPolicy(),
        headline_score=headline_score,
    )


def _make_eval(
    *,
    display_name: str = "dummy-eval",
    num_fewshot: int = 0,
    reader: ChoiceReader = _DUMMY_READER,
    loader: DatasetLoader = _DUMMY_LOADER,
    styler: TaskStyler | None = None,
    sample_split: str = _DUMMY_SPLIT,
    fewshot: FewShotPolicy | None = None,
    subjects: Subjects = _DUMMY_EVAL_SUBJECTS,
    rnd: random.Random = _DUMMY_RNG,
) -> ComposedEval:
    """Build a ``ComposedEval`` for tests, defaulting to dummies for every argument the test does not provide."""
    resolved_styler = styler or _DummyStyler()
    policy = fewshot or FewShot(SampleSplit(), ChoiceRenderer(reader, resolved_styler))
    return ComposedEval(
        display_name=display_name,
        kind=Choice(reader=reader, styler=resolved_styler),
        answer=PickFromCandidates(),
        loader=loader,
        sample_split=sample_split,
        fewshot=policy.bind(num_fewshot),
        subjects=subjects,
        rnd=rnd,
    )


def test_subjects_resolves_tokens_through_its_selector() -> None:
    # Given a selector that records how it is invoked and labels its single slice
    class _SpySelector(SubjectsSelector):
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        @override
        def select(self, tokens: list[str]) -> Subjects:
            self.calls.append(tokens)
            return (Subject(load_key="a/1.jsonl", label="('a', 1)"),)

    selector = _SpySelector()
    benchmark = _make_benchmark(subjects=selector)

    # When asking for the subjects of a filtered run and of an unfiltered one
    filtered = benchmark.subjects(["a,*"])
    unfiltered = benchmark.subjects()

    # Then the tokens reach the selector verbatim ("no selection" = all) and the labels come back
    assert filtered == unfiltered == ["('a', 1)"]
    assert selector.calls == [["a,*"], []]


def test_create_forwards_custom_subjects_to_its_selector() -> None:
    # Given a selector that records how create invokes it (selection itself is tested in test_subjects.py)
    class _SpySelector(SubjectsSelector):
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        @override
        def select(self, tokens: list[str]) -> Subjects:
            self.calls.append(tokens)
            return (Subject(load_key=None, label="dummy"),)

    selector = _SpySelector()
    benchmark = _make_benchmark(subjects=selector)

    # When creating evals with a selection and without one
    benchmark.create(0, ["b"], None)
    benchmark.create(0, None, None)

    # Then create forwards the tokens verbatim, mapping "no selection" to the empty (all) list
    assert selector.calls == [["b"], []]


def test_create_resolves_loader_through_policy_with_revision_override() -> None:
    # Given a policy that spies on how create invokes it
    class _SpyPolicy(DatasetPolicy):
        def __init__(self) -> None:
            self.calls: list[str | None] = []

        @override
        def loader(self, custom_hf_revision: str | None) -> DatasetLoader:
            self.calls.append(custom_hf_revision)
            return _DUMMY_LOADER

        @override
        def documentation(self) -> str:
            return ""

    policy = _SpyPolicy()

    # When creating an eval with a revision override
    _make_benchmark(dataset_policy=policy).create(0, None, "custom-sha")

    # Then create forwards the override to the policy
    assert policy.calls == ["custom-sha"]


def test_markdown_doc_renders_policy_dataset_section_and_example() -> None:
    # Given a policy whose loader serves a fixture dataset (no network) and documents itself
    class _FixtureLoader(DatasetLoader):
        @override
        def load(self, name: str | None) -> DatasetDict:
            return DatasetDict({_DUMMY_SPLIT: Dataset.from_list([{"x": 1}, {"x": 2}])})

        @override
        def metadata(self) -> dict[str, str]:
            return {}

    class _FixturePolicy(DatasetPolicy):
        @override
        def loader(self, custom_hf_revision: str | None) -> DatasetLoader:
            return _FixtureLoader()

        @override
        def documentation(self) -> str:
            return "FIXTURE DATASET DOC"

    # When rendering the benchmark's documentation
    doc = _make_benchmark(dataset_policy=_FixturePolicy()).markdown_doc([ConcatFormatter()])

    # Then the policy's dataset section and an example prompt both appear
    assert "## Dataset\n\nFIXTURE DATASET DOC" in doc
    assert "## Example prompt" in doc


def test_display_name_defaults_to_id() -> None:
    benchmark = _make_benchmark(id="the-id")
    assert benchmark.display_name() == "the-id"


def test_a_benchmark_names_the_headline_score_it_was_composed_with() -> None:
    benchmark = _make_benchmark(headline_score="Average Accuracy Loglikelihood")
    assert benchmark.headline_score() == "Average Accuracy Loglikelihood"


def test_id_stays_on_benchmark_display_name_reaches_eval() -> None:
    benchmark = _make_benchmark(id="the-id", display_name="Nice Name")
    assert (benchmark.id(), benchmark.display_name()) == ("the-id", "Nice Name")

    # id is a Benchmark concept; only display_name reaches the eval
    task = benchmark.create(0, None, None)
    assert task.display_name() == "Nice Name"


def test_metrics_combine_styler_and_response_type_metrics() -> None:
    # A benchmark's metrics are its styler's own metrics plus the ones its response type requires.
    benchmark = _make_benchmark(styler=_StubTaskStyler())
    assert {type(metric) for metric in benchmark.metrics()} == {
        _FakeMetric,
        BytesLoglikelihood,
        SequencePositionsLoglikelihood,
    }


def test_get_metadata_reports_dataset_path_from_loader() -> None:
    # Given an eval whose loader reports a dataset path
    class _LoaderStub(DatasetLoader):
        @override
        def load(self, name: str | None) -> DatasetDict:
            return DatasetDict()

        @override
        def metadata(self) -> dict[str, str]:
            return {"dataset_path": "some/dataset"}

    task = _make_eval(loader=_LoaderStub())

    # Then get_metadata reports that dataset path
    assert task.get_metadata()["dataset_path"] == "some/dataset"


def test_message_sampling() -> None:
    # Given a reader that reads item["question"], a styler that echoes it + a cue,
    class _Reader(ChoiceReader):
        @override
        def read(self, item: dict[str, Any]) -> ChoiceFields:
            return ChoiceFields(raw_question=item["question"], choices=[], correct_index=0)

    class _Styler(_DummyStyler):
        @override
        def get_instruction_text(self, raw_question: str, choices: list[str]) -> str:
            return f"instruction: {raw_question}"

        @override
        def get_cue_text(self) -> str:
            return "the cue"

    # and a loader serving one row in the sample split
    class _Loader(DatasetLoader):
        @override
        def load(self, name: str | None) -> DatasetDict:
            return DatasetDict({_DUMMY_SPLIT: Dataset.from_list([{"question": "the goal"}])})

        @override
        def metadata(self) -> dict[str, str]:
            return {}

    task = _make_eval(reader=_Reader(), styler=_Styler(), loader=_Loader())

    # When iterating samples, then the instruction is the evaluated USER turn and the cue the ASSISTANT turn
    [sample] = list(task.iterate_result_candidates(None, repeats=1))
    assert sample.messages == [
        Message(role=Role.USER, content="instruction: the goal"),
        Message(role=Role.ASSISTANT, content="the cue"),
    ]


def test_num_samples_caps_per_subject_not_in_total() -> None:
    # Given an eval over two subjects, each served three items,
    class _Loader(DatasetLoader):
        @override
        def load(self, name: str | None) -> DatasetDict:
            return DatasetDict({_DUMMY_SPLIT: Dataset.from_list([{"q": 1}, {"q": 2}, {"q": 3}])})

        @override
        def metadata(self) -> dict[str, str]:
            return {}

    subjects = (Subject(load_key="a", label="a"), Subject(load_key="b", label="b"))
    task = _make_eval(loader=_Loader(), subjects=subjects)

    # When capping at two samples
    samples = list(task.iterate_result_candidates(num_samples=2, repeats=1))

    # Then num_samples caps per subject: two from each; ids restart at 0 per subject
    assert [sample.subject for sample in samples] == ["a", "a", "b", "b"]
    assert [sample.sample_id for sample in samples] == [0, 1, 0, 1]


def test_result_candidates_repeat_each_sample_consecutively_with_per_subject_ids() -> None:
    # Given an eval over two subjects, each served three items,
    class _Loader(DatasetLoader):
        @override
        def load(self, name: str | None) -> DatasetDict:
            return DatasetDict({_DUMMY_SPLIT: Dataset.from_list([{"q": 1}, {"q": 2}, {"q": 3}])})

        @override
        def metadata(self) -> dict[str, str]:
            return {}

    subjects = (Subject(load_key="a", label="a"), Subject(load_key="b", label="b"))
    task = _make_eval(loader=_Loader(), subjects=subjects)

    # When capping at two samples, each repeated three times
    candidates = list(task.iterate_result_candidates(2, repeats=3))

    # Then the cap counts samples, not candidates; repeats of a sample are consecutive, share its sample_id
    # and are told apart by result_id; both ids restart at 0 per subject
    assert [c.subject for c in candidates] == ["a"] * 6 + ["b"] * 6
    assert [c.sample_id for c in candidates] == [0, 0, 0, 1, 1, 1] * 2
    assert [c.result_id for c in candidates] == [0, 1, 2, 3, 4, 5] * 2
    # and every repeat carries its sample's prompt and ground truth unchanged
    samples = list(task.iterate_result_candidates(2, repeats=1))
    for candidate in candidates:
        [sample] = [s for s in samples if (s.subject, s.sample_id) == (candidate.subject, candidate.sample_id)]
        assert (candidate.messages, candidate.ground_truth) == (sample.messages, sample.ground_truth)


def test_initial_prompt_is_prepended_once_before_the_first_fewshot_example() -> None:
    # Given a reader/styler pair that echoes each item's question,
    class _Reader(ChoiceReader):
        @override
        def read(self, item: dict[str, Any]) -> ChoiceFields:
            return ChoiceFields(raw_question=item["question"], choices=[], correct_index=0)

    class _Styler(_DummyStyler):
        @override
        def get_instruction_text(self, raw_question: str, choices: list[str]) -> str:
            return f"instruction: {raw_question}"

        @override
        def get_cue_text(self) -> str:
            return "the cue"

        @override
        def initial_prompt(self, subject_label: str) -> str | None:
            return f"About {subject_label}."

    # and a benchmark over one eval row and one fewshot row, with a subject-templated initial prompt
    reader, styler = _Reader(), _Styler()
    benchmark = _make_benchmark(
        reader=reader,
        styler=styler,
        fewshot=FewShot(FewShotSplit("train"), ChoiceRenderer(reader, styler)),
        dataset_policy=DatasetStub({"test": [{"question": "eval q"}], "train": [{"question": "shot q"}]}),
    )

    # When assembling a 1-shot sample, then the subject-templated initial prompt appears exactly once,
    # at the top of the first (fewshot) USER message
    sample = first_sample(benchmark, num_fewshot=1)
    assert sample.messages == [
        Message(role=Role.USER, content="About subject.\n\ninstruction: shot q"),
        Message(role=Role.ASSISTANT, content="the cue"),
        Message(role=Role.USER, content="instruction: eval q"),
        Message(role=Role.ASSISTANT, content="the cue"),
    ]


def test_no_fewshot_benchmark_rejects_a_fewshot_request_at_creation() -> None:
    # Given a benchmark whose few-shot policy is NoFewShot (0-shot only),
    benchmark = _make_benchmark(fewshot=NoFewShot())

    # When creating it with a non-zero shot count, then it fails fast — before any dataset is touched.
    with pytest.raises(ValueError, match="0-shot only"):
        benchmark.create(1, None, None)


def test_no_fewshot_benchmark_allows_zero_shot_creation() -> None:
    # A NoFewShot benchmark still creates normally at 0-shot.
    benchmark = _make_benchmark(fewshot=NoFewShot())
    assert benchmark.create(0, None, None) is not None


def test_get_metadata_reports_fewshot_split_from_the_policy() -> None:
    # A separate few-shot split surfaces in metadata; NoFewShot contributes no split at all.
    sampled = FewShot(FewShotSplit("dev"), ChoiceRenderer(_DUMMY_READER, _DummyStyler()))
    assert _make_eval(fewshot=sampled).get_metadata()["fewshot_split"] == "dev"
    assert "fewshot_split" not in _make_eval(fewshot=NoFewShot()).get_metadata()


def test_get_metadata_reports_the_kinds_extra_metadata() -> None:
    # The kind's own metadata is merged in — for a Choice eval that is the styler's task style,
    # so results record which prompt style produced them.
    assert _make_eval().get_metadata()["task_style"] == TaskStyle.MULTIPLE_CHOICE.value


def test_choice_wires_the_kind_and_fewshot_from_one_reader_and_styler() -> None:
    # ComposedBenchmark.choice takes the reader + styler once and drives both the scored Choice and the
    # few-shot demonstrations, so a 1-shot sample styles the demonstration and the eval item identically.
    class _Reader(ChoiceReader):
        @override
        def read(self, item: dict[str, Any]) -> ChoiceFields:
            return ChoiceFields(raw_question=item["q"], choices=["x", "y"], correct_index=0)

    class _Styler(_DummyStyler):
        @override
        def get_instruction_text(self, raw_question: str, choices: list[str]) -> str:
            return f"Q: {raw_question}"

        @override
        def get_cue_text(self) -> str:
            return "A:"

        @override
        def get_ground_truth(self, choices: list[str], correct_index: int) -> str:
            return f" {choices[correct_index]}"

    benchmark = ComposedBenchmark.choice(
        id="c",
        reader=_Reader(),
        styler=_Styler(),
        sample_split="test",
        fewshot_split="train",
        dataset_policy=DatasetStub({"test": [{"q": "eval"}], "train": [{"q": "shot"}]}),
    )

    # The demonstration (USER prompt, ASSISTANT cue + answer) and the eval item share the styler's formatting.
    sample = first_sample(benchmark, num_fewshot=1)
    assert sample.messages == [
        Message(role=Role.USER, content="Q: shot"),
        Message(role=Role.ASSISTANT, content="A: x"),
        Message(role=Role.USER, content="Q: eval"),
        Message(role=Role.ASSISTANT, content="A:"),
    ]


def test_assemble_messages_places_history_between_demonstrations_and_user_turn() -> None:
    # Given a conversational body with a system prompt, an answer cue and two history turns
    body = SampleBody(
        prompt="final question",
        cue="Answer:",
        possible_completions=[],
        ground_truth=None,
        system_prompt="be terse",
        history=[
            Message(role=Role.USER, content="first request"),
            Message(role=Role.ASSISTANT, content="first reply"),
        ],
    )

    # When the messages are assembled with one demonstration
    messages = assemble_messages([FewshotExample(prompt="demo question", answer="demo answer")], body)

    # Then the conversation sits verbatim between the demonstrations and the item's user turn
    assert messages == [
        Message(role=Role.SYSTEM, content="be terse"),
        Message(role=Role.USER, content="demo question"),
        Message(role=Role.ASSISTANT, content="demo answer"),
        Message(role=Role.USER, content="first request"),
        Message(role=Role.ASSISTANT, content="first reply"),
        Message(role=Role.USER, content="final question"),
        Message(role=Role.ASSISTANT, content="Answer:"),
    ]


def test_generative_derives_the_cue_from_the_item_when_given_a_callable() -> None:
    # Given a generative kind whose cue varies per item (a per-language code fence)
    kind = Generative(
        build_prompt=lambda item: item["text"],
        cue=lambda item: f"```{item['language']}\n",
        ground_truth=lambda item: item["code"],
        metrics=[],
    )

    # When reading one item's sample
    [body] = kind.samples({"text": "Reverse a list.", "language": "go", "code": "func reverse() {}"})

    # Then the cue is rendered from that item
    assert body.cue == "```go\n"


def test_generative_lets_the_item_decide_whether_there_is_a_system_turn() -> None:
    # Given a generative kind whose system prompt comes from per-item data that may be empty
    kind = Generative(
        build_prompt=lambda item: item["question"],
        cue="",
        ground_truth=lambda item: None,
        metrics=[],
        system_prompt=lambda item: item["instructions"] or None,
    )

    # When reading an item with instructions and one without
    [with_instructions] = kind.samples({"question": "q", "instructions": "be terse"})
    [without_instructions] = kind.samples({"question": "q", "instructions": ""})

    # Then only the item with instructions gets a SYSTEM turn
    assert kind.messages(with_instructions, fewshot=[], subject_label="s") == [
        Message(role=Role.SYSTEM, content="be terse"),
        Message(role=Role.USER, content="q"),
    ]
    assert kind.messages(without_instructions, fewshot=[], subject_label="s") == [
        Message(role=Role.USER, content="q"),
    ]


def test_model_cleanup_runs_before_answer_extraction() -> None:
    # Given an LLM whose cleanup marks what it touched and an answer policy whose extraction does the same.
    # Extraction must run on cleaned text (e.g. after the model's reasoning trace is stripped), never on the
    # raw completion.
    class _MarkerLLM(MockLLM):
        @override
        def post_process_completion(self, completion: str, sample: ResultCandidate) -> str:
            return f"MODEL[{completion}]"

    task = ComposedEval(
        display_name="marker-eval",
        kind=Generative(build_prompt=lambda item: item["question"], cue="", ground_truth=lambda item: None, metrics=[]),
        answer=ExtractFromCompletion(lambda completion_text: f"EXTRACT[{completion_text}]"),
        loader=_DUMMY_LOADER,
        sample_split=_DUMMY_SPLIT,
        fewshot=NoFewShot().bind(0),
        subjects=_DUMMY_EVAL_SUBJECTS,
        rnd=_DUMMY_RNG,
    )
    sample = ResultCandidate(
        sample_id=0,
        result_id=0,
        subject="stub",
        ground_truth=None,
        messages=[Message(role=Role.USER, content="a question")],
        possible_completions=None,
    )

    # When generating the completion
    [completion] = task.generate_completions(_MarkerLLM(), [sample])

    # Then the extraction wraps the model's cleanup, which wraps the raw generation
    assert completion.completion == f"EXTRACT[MODEL[{completion.raw_completion}]]"


def test_choice_derives_the_samples_context_from_the_item() -> None:
    # Like Generative, a choice benchmark may derive per-item metric context; it lands on the sample unchanged.
    class _ItemContext(BaseMetricContext):
        item_id: str

    benchmark = ComposedBenchmark.choice(
        id="c",
        reader=_DUMMY_READER,
        styler=_DummyStyler(),
        sample_split="test",
        fewshot_split="test",
        dataset_policy=DatasetStub({"test": [{"q": "eval", "id": "q-1"}]}),
        context=lambda item: _ItemContext(item_id=item["id"]),
    )

    assert first_sample(benchmark, num_fewshot=0).context == _ItemContext(item_id="q-1")


def test_choice_sample_has_no_context_by_default() -> None:
    benchmark = ComposedBenchmark.choice(
        id="c",
        reader=_DUMMY_READER,
        styler=_DummyStyler(),
        sample_split="test",
        fewshot_split="test",
        dataset_policy=DatasetStub({"test": [{"q": "eval"}]}),
    )

    assert first_sample(benchmark, num_fewshot=0).context is None
