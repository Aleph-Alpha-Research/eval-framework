import json
import logging
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import wandb

from eval_framework.evaluation_generator import EvaluationGenerator
from eval_framework.llm.base import BaseLLM
from eval_framework.response_generator import ResponseGenerator
from eval_framework.result_processors.base import Result
from eval_framework.result_processors.hf_uploader import HFUploader
from eval_framework.result_processors.result_processor import ResultsFileProcessor, generate_output_dir
from eval_framework.result_processors.wandb_uploader import WandbUploader
from eval_framework.tasks.eval_config import EvalConfig, ScoringConfig
from eval_framework.tasks.registry import registry
from eval_framework.utils.constants import RED, RESET
from eval_framework.utils.logging import setup_logging

logger = logging.getLogger(__name__)

# Scoring on its own logs to a file of its own: the logging setup truncates its file, which would wipe the
# generation's log.
_SCORING_LOG = "scoring.log"
# Names the judge of the folder's scores. Only scoring on its own writes it: generating again rewrites
# metadata.json, and a run in one go keeps its judge there.
_SCORING_FILE = "scoring.json"


class Stage(StrEnum):
    """The part of an evaluation an invocation runs.

    The stages hand over through the output directory, so each can be its own invocation:
    generation needs the evaluated model, scoring only the judge.
    """

    ALL = "all"
    GENERATE = "generate"
    SCORE = "score"


class ScoredByAnotherJudgeError(ValueError):
    """Scoring refused, because the folder holds scores a judge other than the one given gave.

    A ValueError, as every refusal to score is, of its own class so that a caller can tell it apart: the remedy
    is deleting those scores, which `score(..., rescore=True)` does and a caller may offer to do.
    """


def main(
    llm: BaseLLM,
    config: EvalConfig,
    verbosity: int = 1,
    stage: Stage = Stage.ALL,
    *,
    generation_dir: Path | None = None,
    resumable: bool = False,
) -> list[Result]:
    """Runs the entire evaluation process: responses generation and evaluation.

    `stage` runs one of the two alone: `generate` stops once the responses are saved, and `score` scores
    the responses an earlier `generate` with the same config saved.

    `generation_dir` makes `score` score the responses saved in that folder instead of the one `config` names,
    so the judge or the model's server address may differ from the generation's. The scores are saved there too.

    `resumable` is for runs that may be stopped at any time and run again to continue: scoring then loses less
    to a stop, see `EvaluationGenerator`'s `save_as_completed`.
    """
    if generation_dir is not None and stage is not Stage.SCORE:
        raise ValueError("generation_dir names the responses to score, so it needs stage=Stage.SCORE.")
    output_dir = generation_dir if generation_dir is not None else generate_output_dir(llm.name, config)
    if stage is Stage.SCORE:
        # Before the folder, its log or a W&B run exist, so that a refused score leaves none of them behind.
        _require_finished_generation(output_dir)
        if generation_dir is not None:
            _require_generation_of(generation_dir, llm.name, config.task_name)
        _require_no_scores_by_another_judge(output_dir, config)

    # Set up centralized logging early
    log_filename = _SCORING_LOG if stage is Stage.SCORE else "evaluation.log"
    setup_logging(output_dir=output_dir, log_level=verbosity, log_filename=log_filename)
    logger.info(f"Output directory for evaluation: {output_dir}")

    logger.info(f"{RED}[ Running {'full evaluation' if stage is Stage.ALL else stage.value} process ------- ]{RESET}")
    logger.info(f"Evaluating {llm.name} on {config.task_name}")
    logger.info(f"Configuration: num_fewshot={config.num_fewshot}, num_samples={config.num_samples}")
    logger.info(f"Output directory: {output_dir}")

    file_processor = ResultsFileProcessor(output_dir)

    # Returns before the W&B run starts, so that generating alone creates none.
    if stage is Stage.GENERATE:
        generator = ResponseGenerator(llm, config, file_processor)
        generator.generate()
        return []

    # Scoring alone never calls the model, so it needs no response generator.
    response_generator = ResponseGenerator(llm, config, file_processor) if stage is Stage.ALL else None
    # Built before generating, so that a task missing its judge fails before any response is generated.
    evaluator = EvaluationGenerator(config, file_processor, save_as_completed=resumable)

    if response_generator is not None:
        wandb_config = response_generator._get_metadata()
    else:
        wandb_config = _scoring_wandb_config(file_processor, config)
    with _wandb_run(config, llm.name, wandb_config):
        if response_generator is not None:
            response_generator.generate()
        else:
            # Only scoring on its own names its judge in scoring.json: a run in one go leaves its folder as it
            # always has, with the judge in its metadata.json.
            _record_judge(file_processor, config)
        results = evaluator.run_eval()
        _upload_and_clean_up(llm.name, config, output_dir)

    return results


def _scoring_wandb_config(file_processor: ResultsFileProcessor, config: EvalConfig) -> dict[str, Any]:
    """The W&B config of a run that only scores: the generation's saved metadata, timings included.

    The judge is the one scoring now: the generation saved whichever its own invocation had, often none.
    """
    return {**file_processor.load_metadata(), **_judge_metadata(config)}


@contextmanager
def _wandb_run(config: EvalConfig, llm_name: str, wandb_config: dict[str, Any]) -> Iterator[None]:
    """Run the block inside the W&B run that logs and uploads the evaluation's results."""
    with wandb.init(
        entity=config.wandb_entity,
        project=config.wandb_project,
        group=(config.wandb_group or llm_name)[:127],
        job_type=config.task_name[:63],
        id=config.wandb_run_id,  # none starts a new run
        config=wandb_config,
        resume="allow",
        mode=_wandb_mode(config.wandb_project),
        settings=wandb.Settings(disable_code=True),  # ("wandb-history" artifacts not needed)
    ):
        for additional_artifact in os.getenv("WANDB_ADDITIONAL_ARTIFACT_REFERENCES", "").split(","):
            if additional_artifact.strip():
                wandb.use_artifact(additional_artifact.strip())
        yield


def _upload_and_clean_up(llm_name: str, config: EvalConfig, output_dir: Path) -> None:
    """Upload `output_dir` to HF and W&B as `config` asks, then delete it if it asks that too."""
    upload_success = False
    for uploader in [HFUploader(config), WandbUploader(config)]:
        upload_success |= uploader.upload(llm_name, config, output_dir)

    if config.delete_output_dir_after_upload and upload_success:
        logger.warning(f"Deleting output directory '{output_dir}' after successful upload(s)!")
        shutil.rmtree(output_dir, ignore_errors=True)
        if output_dir.exists() and any(output_dir.iterdir()):
            logger.warning("Could not delete output directory, some files remain.")


def score(
    output_dir: Path,
    llm_judge_class: type[BaseLLM] | None = None,
    judge_model_args: dict[str, Any] | None = None,
    verbosity: int = 1,
    *,
    rescore: bool = False,
    resumable: bool = False,
) -> list[Result]:
    """Scores the responses a generation saved in `output_dir`, and saves the scores next to them.

    What `main` does with `stage=Stage.SCORE`, for callers that have the generation's directory rather than
    the config it was generated with. Unlike `main`, it neither logs to W&B nor uploads. The judge is saved in
    the folder's scoring.json, as every scoring on its own saves its own.

    `rescore` deletes the scores the folder already holds, e.g. another judge's, and scores all of it anew. They
    are deleted only once the judge is known to suit the task, so a scoring refused for its judge keeps them.

    `resumable` is as `main`'s.
    """
    _require_finished_generation(output_dir)
    file_processor = ResultsFileProcessor(output_dir)
    metadata = file_processor.load_metadata()
    config = ScoringConfig(
        task_name=metadata["task_name"],
        num_fewshot=metadata["num_fewshot"],
        llm_judge_class=llm_judge_class,
        judge_model_args=judge_model_args or {},
    )
    # Built first, so that a task missing its judge fails before the folder changes: before its scores are
    # deleted, its log started or its judge recorded.
    evaluator = EvaluationGenerator(config, file_processor, save_as_completed=resumable)
    if rescore:
        _delete_scores(output_dir)
    else:
        _require_no_scores_by_another_judge(output_dir, config)
    setup_logging(output_dir=output_dir, log_level=verbosity, log_filename=_SCORING_LOG)
    logger.info(f"Scoring the responses in {output_dir}")

    _record_judge(file_processor, config)
    return evaluator.run_eval()


def _delete_scores(output_dir: Path) -> None:
    """Delete the scores an earlier scoring saved in `output_dir`, complete or not, and the judge it named."""
    for name in ("results.jsonl", "aggregated_results.json", _SCORING_FILE):
        (output_dir / name).unlink(missing_ok=True)


def _record_judge(file_processor: ResultsFileProcessor, config: EvalConfig | ScoringConfig) -> None:
    """Save the judge that scores now in the folder's scoring.json.

    metadata.json names the judge the generation's invocation had, often none, and generating again rewrites it,
    so the judge of the scores gets a file only scoring on its own writes. Saved before scoring, so that the scores an
    interrupted scoring leaves are attributed to their judge too. Serialized as the config serializes it, so
    without its api_key and base_url.
    """
    scoring_file = file_processor.output_dir / _SCORING_FILE
    scoring_file.write_text(json.dumps(_judge_metadata(config), indent=2, sort_keys=True))


def _judge_metadata(config: EvalConfig | ScoringConfig) -> dict[str, Any]:
    """The judge entries of `config`, as scoring.json and metadata.json hold them."""
    return config.model_dump(mode="json", include={"llm_judge_class", "judge_model_args"})


def _judge_of_scores(output_dir: Path) -> dict[str, Any]:
    """The judge entries of the judge that gave the folder's scores.

    From its scoring.json, which only scoring on its own writes. A folder without one was scored in one go, by
    the judge its metadata.json names.
    """
    scoring_file = output_dir / _SCORING_FILE
    saved = json.loads((scoring_file if scoring_file.is_file() else output_dir / "metadata.json").read_text())
    return {key: saved.get(key) for key in ("llm_judge_class", "judge_model_args")}


def _require_no_scores_by_another_judge(output_dir: Path, config: EvalConfig | ScoringConfig) -> None:
    """Refuse to score a folder that holds scores a judge other than `config`'s gave.

    Scoring skips every response that already has a score, so that judge would score none of them, while
    scoring.json would name it as theirs. The same judge may score again, which finishes an interrupted scoring.
    A task with no judge metric gives the same scores whatever the judge, so any judge may add to them.
    Reads the files directly, as `_require_finished_generation` does.
    """
    if not (output_dir / "results.jsonl").is_file():
        return
    if not any(metric.is_judge_metric() for metric in registry()[config.task_name].metrics()):
        return
    saved = _judge_of_scores(output_dir)
    judge = _judge_metadata(config)
    if any(saved.get(key) != value for key, value in judge.items()):
        raise ScoredByAnotherJudgeError(
            f"'{output_dir}' holds scores by the judge {saved.get('llm_judge_class')} "
            f"{saved.get('judge_model_args')}, not {judge['llm_judge_class']} {judge['judge_model_args']}. "
            "Delete its results.jsonl and aggregated_results.json (`score(..., rescore=True)` does) to score it "
            "with this judge."
        )


def _require_finished_generation(output_dir: Path) -> None:
    """Refuse to score a folder whose generation is missing, was interrupted or is still running.

    Reads the files directly: a `ResultsFileProcessor` would create the folder.
    """
    metadata_file = output_dir / "metadata.json"
    if not metadata_file.is_file() or not (output_dir / "output.jsonl").is_file():
        raise ValueError(
            f"No generation in '{output_dir}'. Generate its responses first (stage `generate`) with the same "
            "arguments, or name the generation's folder (--generation-dir, or generation_dir in Python)."
        )
    # The response generator saves metadata.json before the first response and adds end_time only after
    # the last one, so a generation without end_time has responses missing.
    if "end_time" not in json.loads(metadata_file.read_text()):
        raise ValueError(
            f"The generation in '{output_dir}' has not finished: it was interrupted or is still running. Run "
            "stage `generate` again with the same arguments; it continues where it stopped."
        )


def _require_generation_of(generation_dir: Path, llm_name: str, task_name: str) -> None:
    """Refuse to score a generation under a model or task other than its own."""
    metadata = json.loads((generation_dir / "metadata.json").read_text())
    for key, expected in (("llm_name", llm_name), ("task_name", task_name)):
        if metadata.get(key) != expected:
            raise ValueError(f"The generation in '{generation_dir}' has {key} '{metadata.get(key)}', not '{expected}'.")


def _wandb_mode(project: str | None) -> Literal["online", "disabled"] | None:
    """
    Checks to see if a WandB API key is found. If not, wandb starts in offline mode.
    """
    if project is None:
        logger.warning("No WandB project specified, disabling logging.")
        return "disabled"
    else:
        try:
            api_key = wandb.api.api_key
            if api_key is None:
                logger.warning(
                    """No wandb API key found. Disabling Wandb logging.
                    If you have a WandB account set the environment variable 'WANDB_API_KEY'"""
                )
                return "disabled"
            else:
                logger.info("Wandb login detected. Using online mode.")
        except Exception as e:
            logger.warning(f"Wandb login check failed: {e}. Disabling Wandb logging.")
            return "disabled"
    return "online"
