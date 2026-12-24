import glob
import importlib.metadata
import json
from argparse import Namespace
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest

from eval_framework.llm.openai import OpenAIModel
from eval_framework.main import Stage
from eval_framework.run import _build_config, _build_config_from_generation, parse_args, run, run_with_kwargs
from eval_framework.utils.llama_server import LLAMA_SERVER_BASE_URL
from tests.tests_eval_framework.conftest import MockLLM


@pytest.fixture(autouse=True)
def llama_server() -> Iterator[Mock]:
    """No test may launch a real llama-server."""
    with patch("eval_framework.run.llama_server") as mock:
        yield mock


class NamedMockLLM(MockLLM):
    """Stands in for OpenAIModel, which always receives a model_name."""

    def __init__(self, model_name: str) -> None:
        super().__init__()


def _namespace(tmp_path: Path, task_name: str, judge_model_args: list[str]) -> Namespace:
    return Namespace(
        num_samples=4,
        max_tokens=None,
        num_fewshot=0,
        task_name=task_name,
        hf_revision=None,
        wandb_project="test-project",
        wandb_entity="test-entity",
        wandb_run_id="test-run",
        wandb_upload_results=True,
        output_dir=tmp_path,
        hf_upload_dir="",
        hf_upload_repo="",
        llm_args=["model_name=mock"],
        judge_model_args=judge_model_args,
        batch_size=2,
        task_subjects=None,
        description="",
        extra_tasks_dir=None,
        save_logs=True,
        delete_output_dir_after_upload=False,
        repeats=1,
        task_suite=None,
    )


@patch("eval_framework.run.OpenAIModel", NamedMockLLM)
@patch("argparse.ArgumentParser.parse_args")
def test_run(mock_parse_args: Mock, tmp_path: Path) -> None:
    version_str = f"v{importlib.metadata.version('eval_framework')}"
    task_name = "ARC"
    mock_parse_args.return_value = _namespace(tmp_path, task_name, judge_model_args=["model_name=judge"])

    run()

    results_path = str(tmp_path / "NamedMockLLM" / f"{version_str}_{task_name}" / "*" / "results.jsonl")
    results_files = glob.glob(results_path)
    assert len(results_files) == 1


@patch("eval_framework.run.OpenAIModel", NamedMockLLM)
@patch("argparse.ArgumentParser.parse_args")
def test_run_no_judge_model(mock_parse_args: Mock, tmp_path: Path) -> None:
    version_str = f"v{importlib.metadata.version('eval_framework')}"
    task_name = "ARC"
    mock_parse_args.return_value = _namespace(tmp_path, task_name, judge_model_args=[])

    run()

    results_path = str(tmp_path / "NamedMockLLM" / f"{version_str}_{task_name}" / "*" / "results.jsonl")
    results_files = glob.glob(results_path)
    assert len(results_files) == 1


@patch("eval_framework.run.OpenAIModel", NamedMockLLM)
@patch("argparse.ArgumentParser.parse_args")
def test_run_generates_and_scores_in_separate_invocations(mock_parse_args: Mock, tmp_path: Path) -> None:
    # Given an invocation that stops after generating
    namespace = _namespace(tmp_path, "ARC", judge_model_args=[])
    mock_parse_args.return_value = Namespace(**vars(namespace), stage="generate")
    run()
    assert glob.glob(str(tmp_path / "**" / "output.jsonl"), recursive=True)
    assert not glob.glob(str(tmp_path / "**" / "results.jsonl"), recursive=True)

    # When a second invocation with the same arguments scores
    mock_parse_args.return_value = Namespace(**vars(namespace), stage="score")
    run()

    # Then
    assert len(glob.glob(str(tmp_path / "**" / "results.jsonl"), recursive=True)) == 1


@patch("eval_framework.run.OpenAIModel", NamedMockLLM)
@patch("argparse.ArgumentParser.parse_args")
def test_run_scores_a_generation_by_its_folder_with_a_judge_generating_lacked(
    mock_parse_args: Mock, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given a generation made without a judge, whose folder the invocation printed
    namespace = vars(_namespace(tmp_path, "ARC", judge_model_args=[])) | {"wandb_project": None}
    mock_parse_args.return_value = Namespace(**namespace, stage=Stage.GENERATE)
    run()
    generation_dir = Path(capsys.readouterr().out.splitlines()[-1])
    assert (generation_dir / "output.jsonl").exists()

    # (Scoring by the arguments alone looks for a folder whose name includes the judge, and finds none)
    with_judge = namespace | {"judge_model_args": ["model_name=judge"]}
    mock_parse_args.return_value = Namespace(**with_judge, stage=Stage.SCORE)
    with pytest.raises(ValueError, match="No generation"):
        run()

    # When an invocation with the judge scores the generation's folder
    mock_parse_args.return_value = Namespace(**with_judge, stage=Stage.SCORE, generation_dir=generation_dir)
    run()

    # Then the scores are saved next to the responses
    assert (generation_dir / "results.jsonl").exists()


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (["--stage", "generate"], "needs --stage score"),
        (["--stage", "score", "--task-suite", "suite.yaml"], "cannot be combined with --task-suite"),
    ],
)
def test_parse_args_takes_a_generation_dir_only_to_score_one_task(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], args: list[str], error: str
) -> None:
    monkeypatch.setattr("sys.argv", ["eval_framework", "--generation-dir", "out", *args])

    with pytest.raises(SystemExit):
        parse_args()
    assert error in capsys.readouterr().err


def _saved_generation(generation_dir: Path, **metadata: Any) -> Path:
    """Save the metadata.json of a generation the command line made into `generation_dir`."""
    generation_dir.mkdir(parents=True)
    defaults = {
        "llm_name": "OpenAIModel",
        "llm_class": "OpenAIModel",
        "llm_args": {"model_name": "m", "temperature": 0.5},
        "task_name": "ARC",
        "task_subjects": None,
        "num_fewshot": 3,
        "num_samples": 2,
        "max_tokens": None,
        "hf_revision": None,
        "batch_size": 1,
        "repeats": 1,
    }
    (generation_dir / "metadata.json").write_text(json.dumps(defaults | metadata))
    return generation_dir


def test_build_config_from_generation_takes_the_generations_arguments_from_its_folder(tmp_path: Path) -> None:
    # Given a generation saved under an output dir, by a model whose name holds a slash
    generation_dir = _saved_generation(tmp_path / "out" / "org" / "model" / "v1_ARC" / "config", llm_name="org/model")

    # When a command line with other generation arguments and a judge scores it
    kwargs = _kwargs({}, {"model_name": "judge"}) | {"num_fewshot": 0, "num_samples": 4}
    config = _build_config_from_generation(kwargs, generation_dir)

    # Then the generation's arguments are the folder's, the judge the command line's
    assert (config.num_fewshot, config.num_samples) == (3, 2)
    assert config.llm_args == {"model_name": "m", "temperature": 0.5}
    assert config.judge_model_args == {"model_name": "judge"}
    # and uploads name the folder relative to the output dir it was saved under
    assert config.output_dir == tmp_path / "out"


@pytest.mark.parametrize(
    ("metadata", "kwargs", "error"),
    [
        ({"llm_class": "MockLLM"}, {}, "not made by the command line"),
        ({"llm_args": {"temperature": 0.5}}, {}, "not made by the command line"),
        ({}, {"task_name": "MMLU"}, "--task-name is 'MMLU'"),
        ({}, {"llm_args": {"model_name": "other"}}, "--llm-args model_name is 'other'"),
        ({"llm_name": "other"}, {}, "is not laid out as"),
    ],
)
def test_build_config_from_generation_refuses_what_it_cannot_score(
    tmp_path: Path, metadata: dict[str, Any], kwargs: dict[str, Any], error: str
) -> None:
    generation_dir = _saved_generation(tmp_path / "OpenAIModel" / "v1_ARC" / "config", **metadata)

    with pytest.raises(ValueError, match=error):
        _build_config_from_generation(_kwargs({}, {}) | {"task_name": None} | kwargs, generation_dir)


def _kwargs(llm_args: dict[str, str], judge_model_args: dict[str, str]) -> dict:
    return {
        **vars(_namespace(Path("dummy"), "ARC", judge_model_args=[])),
        "llm_args": llm_args,
        "judge_model_args": judge_model_args,
        "repeats": 1,
    }


def test_build_config_with_judge() -> None:
    config = _build_config(_kwargs({"model_name": "m"}, {"model_name": "judge"}))

    assert config.llm_class is OpenAIModel
    assert config.llm_args == {"model_name": "m"}
    assert config.llm_judge_class is OpenAIModel
    assert config.judge_model_args == {"model_name": "judge"}
    assert config.task_name == "ARC"
    assert config.repeats == 1


def test_build_config_without_judge() -> None:
    config = _build_config(_kwargs({"model_name": "m"}, {}))

    assert config.llm_judge_class is None


@pytest.mark.parametrize(
    ("llm_args", "judge_model_args", "match"),
    [
        ({}, {}, "llm_args must set model_name"),
        ({"model_name": "m"}, {"temperature": "0"}, "judge_model_args must set model_name"),
    ],
)
def test_build_config_requires_model_names(
    llm_args: dict[str, str], judge_model_args: dict[str, str], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _build_config(_kwargs(llm_args, judge_model_args))


def test_run_with_kwargs_stays_remote_without_self_host_flag(llama_server: Mock) -> None:
    with patch("eval_framework.run._run_single_task") as run_single_task:
        run_with_kwargs({"llm_args": {"model_name": "m"}})

    assert run_single_task.call_args.args[0] == {"llm_args": {"model_name": "m"}}
    llama_server.assert_not_called()


def test_run_with_kwargs_self_host_flag_starts_and_stops_the_server(llama_server: Mock) -> None:
    with patch("eval_framework.run._run_single_task") as run_single_task:
        run_with_kwargs({"llm_args": {"model_name": "org/model-GGUF"}, "self_host": True, "output_dir": "out"})

    assert run_single_task.call_args.args[0]["llm_args"] == {
        "model_name": "org/model-GGUF",
        "base_url": LLAMA_SERVER_BASE_URL,
        "api_key": "no-key",
    }
    assert "self_host" not in run_single_task.call_args.args[0]
    llama_server.assert_called_once_with("org/model-GGUF", Path("out"))
    llama_server.return_value.__enter__.assert_called_once()
    llama_server.return_value.__exit__.assert_called_once()


def test_run_with_kwargs_self_host_flag_starts_no_server_to_score(llama_server: Mock) -> None:
    # Given the arguments a self-hosted generation ran with
    kwargs = {"llm_args": {"model_name": "org/model-GGUF"}, "self_host": True, "output_dir": "out"}
    with patch("eval_framework.run._run_single_task") as run_single_task:
        run_with_kwargs({**kwargs, "stage": Stage.GENERATE})
    generated_with = run_single_task.call_args.args[0]["llm_args"]

    # When they score
    with patch("eval_framework.run._run_single_task") as run_single_task:
        run_with_kwargs({**kwargs, "stage": Stage.SCORE})

    # Then no server starts for scoring, and the llm_args, which name the responses' folder, are the same
    llama_server.assert_called_once()
    assert run_single_task.call_args.args[0]["llm_args"] == generated_with


@pytest.mark.parametrize(
    "kwargs",
    [
        {"llm_args": {}},
        {"llm_args": {"model_name": "m", "base_url": "http://other/v1"}},
        {"llm_args": {"model_name": "m"}, "task_suite": "suite.yaml"},
    ],
)
def test_run_with_kwargs_self_host_flag_rejects_conflicting_arguments(
    llama_server: Mock, kwargs: dict[str, Any]
) -> None:
    with pytest.raises(ValueError, match="--self-host"):
        run_with_kwargs({**kwargs, "self_host": True})

    llama_server.assert_not_called()
