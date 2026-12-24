import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from eval_framework.contract import Benchmark, Eval, ResponseType
from eval_framework.llm.base import BaseLLM
from eval_framework.main import ScoredByAnotherJudgeError, Stage, main, score
from eval_framework.metrics.base import Metric, MetricResult
from eval_framework.metrics.llm.base import BaseLLMJudgeMetric
from eval_framework.result_processors.result_processor import generate_output_dir
from eval_framework.shared.types import Completion
from eval_framework.tasks.eval_config import EvalConfig
from eval_framework.tasks.registry import Registry, registry, with_registry
from template_formatting.formatter import BaseFormatter
from tests.tests_eval_framework.conftest import MockLLM
from tests.tests_eval_framework.mock_wandb import MockWandb


class _Judge(MockLLM):
    """A judge built from `judge_model_args`, as the real ones are."""

    def __init__(self, model_name: str = "judge") -> None:
        super().__init__()


class _JudgeVerdict(BaseLLMJudgeMetric):
    NAME = "JudgeVerdict"

    def names(self) -> list[tuple[str, str | None]]:
        return [(self.NAME, None)]

    def calculate(self, response: Completion, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        assert judge is not None
        answer = judge.generate_from_messages([[]])[0].completion
        return [MetricResult(metric_name=self.NAME, value=float("fake" in answer), higher_is_better=True)]


class _JudgedBenchmark(Benchmark):
    """A registered benchmark with its metrics replaced by a judge-scored one."""

    def __init__(self, benchmark: Benchmark) -> None:
        self._benchmark = benchmark

    def id(self) -> str:
        return "JudgedBenchmark"

    def display_name(self) -> str:
        return "JudgedBenchmark"

    def response_type(self) -> ResponseType:
        return self._benchmark.response_type()

    def metrics(self) -> list[Metric]:
        return [_JudgeVerdict()]

    def subjects(self, tokens: list[str] | None = None) -> list[str]:
        return self._benchmark.subjects(tokens)

    def create(
        self,
        num_fewshot: int,
        custom_subjects: list[str] | None,
        custom_hf_revision: str | None,
        seed: int | None = None,
    ) -> Eval:
        return self._benchmark.create(num_fewshot, custom_subjects, custom_hf_revision, seed=seed)

    def markdown_doc(self, formatters: Sequence[BaseFormatter]) -> str:
        return ""


@pytest.fixture
def judged_task() -> Iterator[str]:
    judged = Registry()
    judged.add(_JudgedBenchmark(registry()["HumanEval_OLMES"]))
    with with_registry(judged):
        yield "JudgedBenchmark"


def _config(tmp_path: Path, task_name: str = "HumanEval_OLMES", **kwargs: Any) -> EvalConfig:
    return EvalConfig(output_dir=tmp_path, num_samples=2, task_name=task_name, llm_class=MockLLM, **kwargs)


def _files(directory: Path) -> set[str]:
    return {path.name for path in directory.iterdir()}


def _scoring_judge(directory: Path) -> tuple[str | None, dict[str, Any]]:
    """The judge the folder's scoring.json names."""
    scoring = json.loads((directory / "scoring.json").read_text())
    return scoring["llm_judge_class"], scoring["judge_model_args"]


def _generate(config: EvalConfig) -> Path:
    """Generate `config`'s responses with a `MockLLM` and return the directory holding them."""
    llm = MockLLM()
    main(llm, config, stage=Stage.GENERATE)
    return generate_output_dir(llm.name, config)


class _FailsOnSecondCall(MockLLM):
    """A `MockLLM` whose server goes away after the first response."""

    @property
    def name(self) -> str:
        return MockLLM.__name__  # the folder holding the responses is named after the model

    def generate_from_messages(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        if self.generate_counter == 1:
            raise RuntimeError("server gone")
        return super().generate_from_messages(messages, *args, **kwargs)


def _interrupted_generation(config: EvalConfig) -> Path:
    """Start generating `config`'s responses, stop after the first, and return the directory holding it."""
    llm = _FailsOnSecondCall()
    with pytest.raises(RuntimeError, match="server gone"):
        main(llm, config, stage=Stage.GENERATE)
    output_dir = generate_output_dir(llm.name, config)
    assert len((output_dir / "output.jsonl").read_text().splitlines()) == 1
    return output_dir


def test_generate_stage_saves_the_responses_and_no_scores(tmp_path: Path) -> None:
    # Given
    config = _config(tmp_path)

    # When
    output_dir = _generate(config)

    # Then
    assert _files(output_dir) == {"metadata.json", "output.jsonl", "evaluation.log"}


def test_generate_stage_starts_no_wandb_run(tmp_path: Path, mock_wandb: MockWandb) -> None:
    # Given a config logging to W&B
    config = _config(tmp_path, wandb_project="project")

    # When
    _generate(config)

    # Then the W&B run is left to the invocation that scores
    assert mock_wandb.run is None


def test_score_writes_the_scores_next_to_the_responses(tmp_path: Path) -> None:
    # Given a generation
    output_dir = _generate(_config(tmp_path))

    # When
    score(output_dir)

    # Then
    assert _files(output_dir) == {
        "metadata.json",
        "output.jsonl",
        "evaluation.log",
        "results.jsonl",
        "aggregated_results.json",
        "scoring.log",
        "scoring.json",
    }


def test_scoring_a_generation_gives_the_scores_of_a_run_in_one_go(tmp_path: Path) -> None:
    # Given the same task run in one go and as a generation
    main(MockLLM(), _config(tmp_path / "one_go"))
    output_dir = _generate(_config(tmp_path / "staged"))

    # When
    score(output_dir)

    # Then both hold the same scores
    one_go = tmp_path / "one_go" / output_dir.relative_to(tmp_path / "staged")
    assert (output_dir / "aggregated_results.json").read_text() == (one_go / "aggregated_results.json").read_text()


def test_score_needs_a_generation(tmp_path: Path) -> None:
    # Given a directory no generation saved anything into
    # When / Then
    with pytest.raises(ValueError, match="No generation"):
        score(tmp_path)


def test_score_refuses_an_unfinished_generation(tmp_path: Path) -> None:
    # Given a generation that stopped after its first response
    output_dir = _interrupted_generation(_config(tmp_path))

    # When / Then scoring refuses instead of scoring the responses so far
    with pytest.raises(ValueError, match="has not finished"):
        score(output_dir)
    assert not (output_dir / "results.jsonl").exists()


def test_main_refuses_to_score_an_unfinished_generation_before_starting_a_wandb_run(
    tmp_path: Path, mock_wandb: MockWandb
) -> None:
    # Given a generation that stopped after its first response
    config = _config(tmp_path, wandb_project="project")
    output_dir = _interrupted_generation(config)

    # When / Then
    with pytest.raises(ValueError, match="has not finished"):
        main(MockLLM(), config, stage=Stage.SCORE)
    assert mock_wandb.run is None
    assert not (output_dir / "scoring.log").exists()


def test_main_refuses_to_score_without_a_generation_and_leaves_nothing_behind(
    tmp_path: Path, mock_wandb: MockWandb
) -> None:
    # Given a config nothing was generated for
    config = _config(tmp_path, wandb_project="project")

    # When / Then
    with pytest.raises(ValueError, match="No generation"):
        main(MockLLM(), config, stage=Stage.SCORE)
    assert mock_wandb.run is None
    assert not generate_output_dir(MockLLM().name, config).exists()


def test_generating_again_finishes_an_interrupted_generation_so_it_can_be_scored(tmp_path: Path) -> None:
    # Given a generation that stopped after its first response
    config = _config(tmp_path)
    output_dir = _interrupted_generation(config)

    # When generating again, then scoring
    _generate(config)
    results = score(output_dir)

    # Then every response is scored
    assert len((output_dir / "output.jsonl").read_text().splitlines()) == 2
    assert results


def test_generating_needs_no_judge(tmp_path: Path, judged_task: str) -> None:
    # Given a judge-scored task and a config without a judge
    config = _config(tmp_path, judged_task)

    # When
    output_dir = _generate(config)

    # Then
    assert (output_dir / "output.jsonl").exists()


def test_a_run_in_one_go_fails_before_generating_without_the_judge_its_task_needs(
    tmp_path: Path, judged_task: str
) -> None:
    # Given a judge-scored task and a config without a judge
    llm = MockLLM()

    # When / Then
    with pytest.raises(ValueError, match="llm_judge_class"):
        main(llm, _config(tmp_path, judged_task))
    assert llm.generate_counter == 0


def test_score_fails_before_scoring_without_the_judge_its_task_needs(tmp_path: Path, judged_task: str) -> None:
    # Given a generation of a judge-scored task
    output_dir = _generate(_config(tmp_path, judged_task))

    # When / Then scoring without a judge refuses before computing any metric
    with pytest.raises(ValueError, match="llm_judge_class"):
        score(output_dir)
    assert not (output_dir / "results.jsonl").exists()


def test_score_scores_with_the_judge_it_is_given(tmp_path: Path, judged_task: str) -> None:
    # Given a generation of a judge-scored task, made without a judge
    output_dir = _generate(_config(tmp_path, judged_task))

    # When
    results = score(output_dir, _Judge, {"model_name": "a"})

    # Then the judge scored every response
    assert [r.metric_name for r in results] == ["JudgeVerdict", "JudgeVerdict"]
    assert all(r.error is None for r in results)


def test_score_records_the_judge_in_scoring_json_without_its_secrets(tmp_path: Path) -> None:
    # Given a generation, made without a judge
    output_dir = _generate(_config(tmp_path))
    generated = (output_dir / "metadata.json").read_text()

    # When scoring it with a judge given an API key and a server address
    score(output_dir, _Judge, {"model_name": "a", "api_key": "secret", "base_url": "http://judge.example.com/v1"})

    # Then scoring.json names the judge, leaving out the key and address, and metadata.json stays the generation's
    assert _scoring_judge(output_dir) == ("_Judge", {"model_name": "a"})
    assert json.loads((output_dir / "scoring.json").read_text()).keys() == {"llm_judge_class", "judge_model_args"}
    assert (output_dir / "metadata.json").read_text() == generated


def test_score_records_no_judge_it_refuses(tmp_path: Path, judged_task: str) -> None:
    # Given a generation of a judge-scored task, made with a judge
    output_dir = _generate(_config(tmp_path, judged_task, llm_judge_class=_Judge, judge_model_args={"model_name": "a"}))

    # When scoring it without a judge, which the task needs
    with pytest.raises(ValueError, match="llm_judge_class"):
        score(output_dir)

    # Then no judge is recorded
    assert not (output_dir / "scoring.json").exists()


def test_generating_again_leaves_the_judge_of_the_saved_scores(tmp_path: Path, judged_task: str) -> None:
    # Given a generation made without a judge, then scored with one
    config = _config(tmp_path, judged_task)
    output_dir = _generate(config)
    score(output_dir, _Judge, {"model_name": "a"})

    # When generating again, which leaves the scores in place
    _generate(config)

    # Then scoring.json still names the judge the scores came from, and metadata.json the generation's lack of one
    assert _scoring_judge(output_dir) == ("_Judge", {"model_name": "a"})
    assert json.loads((output_dir / "metadata.json").read_text())["llm_judge_class"] is None


def test_score_refuses_a_folder_another_judge_scored(tmp_path: Path, judged_task: str) -> None:
    # Given a generation one judge scored
    output_dir = _generate(_config(tmp_path, judged_task))
    score(output_dir, _Judge, {"model_name": "a"})

    # When / Then scoring it with another judge refuses, rather than keep the first judge's scores under its name
    with pytest.raises(ScoredByAnotherJudgeError, match="holds scores by the judge"):
        score(output_dir, _Judge, {"model_name": "b"})
    assert _scoring_judge(output_dir) == ("_Judge", {"model_name": "a"})


def test_a_run_in_one_go_writes_the_files_it_always_has(tmp_path: Path, judged_task: str) -> None:
    # Given a judge-scored task
    config = _config(tmp_path, judged_task, llm_judge_class=_Judge, judge_model_args={"model_name": "a"})

    # When it runs in one go
    main(MockLLM(), config)

    # Then its folder holds what it held before scoring could run on its own: no scoring.json, the judge being
    # in metadata.json
    output_dir = generate_output_dir(MockLLM().name, config)
    assert _files(output_dir) == {
        "metadata.json",
        "output.jsonl",
        "evaluation.log",
        "results.jsonl",
        "aggregated_results.json",
    }
    assert json.loads((output_dir / "metadata.json").read_text())["llm_judge_class"] == "_Judge"


def test_score_takes_the_judge_of_scores_given_in_one_go_from_their_metadata(tmp_path: Path, judged_task: str) -> None:
    # Given a folder scored in one go, so that only its metadata.json names the judge
    config = _config(tmp_path, judged_task, llm_judge_class=_Judge, judge_model_args={"model_name": "a"})
    main(MockLLM(), config)
    output_dir = generate_output_dir(MockLLM().name, config)

    # When / Then scoring it with another judge refuses, and with its own judge scores
    with pytest.raises(ValueError, match="holds scores by the judge"):
        score(output_dir, _Judge, {"model_name": "b"})
    score(output_dir, _Judge, {"model_name": "a"})
    assert _scoring_judge(output_dir) == ("_Judge", {"model_name": "a"})


def test_score_scores_again_with_the_same_judge(tmp_path: Path, judged_task: str) -> None:
    # Given a generation a judge scored
    output_dir = _generate(_config(tmp_path, judged_task))
    first = score(output_dir, _Judge, {"model_name": "a"})

    # When scoring it again with the same judge, as when finishing an interrupted scoring
    again = score(output_dir, _Judge, {"model_name": "a"})

    # Then it is not refused, and the scores stay those of the first scoring
    assert [r.value for r in again] == [r.value for r in first]


def test_score_takes_another_judge_for_a_task_scored_without_one(tmp_path: Path) -> None:
    # Given a generation of a task with no judge metric, scored with some judge
    output_dir = _generate(_config(tmp_path))
    first = score(output_dir, _Judge, {"model_name": "a"})

    # When scoring it again with another judge, which none of its metrics calls
    again = score(output_dir, _Judge, {"model_name": "b"})

    # Then it is not refused: its scores are the same whatever the judge
    assert [r.value for r in again] == [r.value for r in first]


def test_rescore_scores_a_folder_another_judge_scored_anew(tmp_path: Path, judged_task: str) -> None:
    # Given a generation one judge scored
    output_dir = _generate(_config(tmp_path, judged_task))
    score(output_dir, _Judge, {"model_name": "a"})

    # When rescoring it with another judge
    results = score(output_dir, _Judge, {"model_name": "b"}, rescore=True)

    # Then that judge scored every response, and is named as the judge of the scores
    assert [r.metric_name for r in results] == ["JudgeVerdict", "JudgeVerdict"]
    assert len((output_dir / "results.jsonl").read_text().splitlines()) == 2
    assert _scoring_judge(output_dir) == ("_Judge", {"model_name": "b"})


def test_rescore_without_the_judge_its_task_needs_keeps_the_scores(tmp_path: Path, judged_task: str) -> None:
    # Given a generation of a judge-scored task, which a judge scored
    output_dir = _generate(_config(tmp_path, judged_task))
    score(output_dir, _Judge, {"model_name": "a"})
    scored = {name: (output_dir / name).read_text() for name in _files(output_dir) - {"scoring.log"}}

    # When / Then rescoring it without a judge refuses before deleting anything
    with pytest.raises(ValueError, match="llm_judge_class"):
        score(output_dir, rescore=True)
    assert {name: (output_dir / name).read_text() for name in scored} == scored


def test_scoring_alone_logs_the_generations_metadata_to_wandb(tmp_path: Path) -> None:
    # Given a generation
    config = _config(tmp_path)
    output_dir = _generate(config)

    # When an invocation scores it
    with patch("eval_framework.main._wandb_run") as wandb_run:
        main(MockLLM(), config, stage=Stage.SCORE)

    # Then the W&B run gets the metadata the generation saved, timings included
    wandb_config = wandb_run.call_args.args[2]
    assert wandb_config["end_time"] == json.loads((output_dir / "metadata.json").read_text())["end_time"]


def test_main_scores_a_generation_by_its_folder_with_a_judge_generating_lacked(
    tmp_path: Path, judged_task: str
) -> None:
    # Given a generation of a judge-scored task, made without a judge
    output_dir = _generate(_config(tmp_path, judged_task))
    with_judge = _config(tmp_path, judged_task, llm_judge_class=_Judge, judge_model_args={"model_name": "a"})

    # When an invocation with the judge scores the generation's folder
    with patch("eval_framework.main._wandb_run") as wandb_run:
        results = main(MockLLM(), with_judge, stage=Stage.SCORE, generation_dir=output_dir)

    # Then the judge scored every response, the scores sit next to them, and W&B learns which judge scored
    assert [r.metric_name for r in results] == ["JudgeVerdict", "JudgeVerdict"]
    assert (output_dir / "results.jsonl").exists()
    assert wandb_run.call_args.args[2]["llm_judge_class"] == "_Judge"


def test_main_records_the_judge_that_scores_a_generation_by_its_folder(tmp_path: Path, judged_task: str) -> None:
    # Given a generation of a judge-scored task, made without a judge
    output_dir = _generate(_config(tmp_path, judged_task))
    with_judge = _config(tmp_path, judged_task, llm_judge_class=_Judge, judge_model_args={"model_name": "a"})

    # When an invocation with the judge scores the generation's folder
    with patch("eval_framework.main._wandb_run"):
        main(MockLLM(), with_judge, stage=Stage.SCORE, generation_dir=output_dir)

    # Then the folder's scoring.json names the judge its scores came from
    assert _scoring_judge(output_dir) == ("_Judge", {"model_name": "a"})


def test_main_refuses_to_score_a_folder_another_judge_scored_before_starting_a_wandb_run(
    tmp_path: Path, judged_task: str
) -> None:
    # Given a generation one judge scored
    output_dir = _generate(_config(tmp_path, judged_task))
    score(output_dir, _Judge, {"model_name": "a"})
    other_judge = _config(tmp_path, judged_task, llm_judge_class=_Judge, judge_model_args={"model_name": "b"})

    # When / Then an invocation with another judge refuses to score the generation's folder
    with patch("eval_framework.main._wandb_run") as wandb_run:
        with pytest.raises(ValueError, match="holds scores by the judge"):
            main(MockLLM(), other_judge, stage=Stage.SCORE, generation_dir=output_dir)
    wandb_run.assert_not_called()


def test_main_takes_a_generation_dir_only_to_score(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="needs stage=Stage.SCORE"):
        main(MockLLM(), _config(tmp_path), stage=Stage.GENERATE, generation_dir=tmp_path)


def test_main_refuses_to_score_a_generation_as_another_task(tmp_path: Path) -> None:
    # Given a generation of one task
    output_dir = _generate(_config(tmp_path))

    # When / Then scoring its folder as another task refuses
    with pytest.raises(ValueError, match="task_name"):
        main(MockLLM(), _config(tmp_path, "ARC"), stage=Stage.SCORE, generation_dir=output_dir)
    assert not (output_dir / "results.jsonl").exists()


def test_main_scores_what_an_earlier_invocation_generated(tmp_path: Path) -> None:
    # Given an invocation that only generated
    config = _config(tmp_path)
    assert main(MockLLM(), config, stage=Stage.GENERATE) == []
    llm = MockLLM()

    # When
    results = main(llm, config, stage=Stage.SCORE)

    # Then it scores without calling the model
    assert results
    assert llm.generate_counter == 0
