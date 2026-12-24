import argparse
import datetime
import json
import logging
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

from eval_framework.llm.openai import OpenAIModel
from eval_framework.main import Stage, main
from eval_framework.metrics.completion.code_execution.sandbox import close_pools
from eval_framework.result_processors.result_processor import generate_output_dir
from eval_framework.tasks.eval_config import EvalConfig
from eval_framework.tasks.task_loader import load_extra_tasks
from eval_framework.utils.llama_server import LLAMA_SERVER_BASE_URL, llama_server
from eval_framework.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--extra-tasks-dir",
        type=Path,
        default=None,
        required=False,
        help="Directory containing additional task plugin modules to load.",
    )
    parser.add_argument(
        "--llm-args",
        type=str,
        nargs="+",
        default=(),
        required=False,
        help="The arguments to pass to the LLM as key=value pairs.",
    )
    parser.add_argument(
        "--self-host",
        action="store_true",
        help="Serve `model_name` (a Hugging Face GGUF repo) with llama.cpp's llama-server for this run. "
        "No API key is needed.",
    )
    parser.add_argument(
        "--num-samples", type=int, required=False, help="The number of samples per subject to evaluate."
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        required=False,
        help="The maximum number of tokens to generate for each sample. Overwrites any task default value.",
    )
    parser.add_argument(
        "--num-fewshot", type=int, required=False, default=0, help="The number of fewshot examples to use."
    )
    parser.add_argument(
        "--repeats",
        type=int,
        required=False,
        default=1,
        help="The number of times to repeat each sample in the evaluation.",
    )
    parser.add_argument("--task-name", type=str, required=False, help="The name of the task to evaluate.")
    parser.add_argument(
        "--task-suite",
        type=Path,
        required=False,
        default=None,
        help=(
            "Path to a task suite definition file (.yaml or .py). "
            "Mutually exclusive with --task-name. Runs all tasks defined in the suite."
        ),
    )
    parser.add_argument(
        "--task-subjects",
        type=str,
        nargs="+",
        required=False,
        help=(
            "The subjects of the task to evaluate. If empty, all subjects are evaluated. Subjects in the form of "
            "tuples can be specified in a comma-delimited way, possibly using wildcard * in some dimensions of a "
            "tuple, e.g., 'DE_DE, *' or 'FR_FR, astronomy'."
        ),
    )
    parser.add_argument(
        "--hf-revision",
        type=str,
        required=False,
        default=None,
        help="A tag name, a branch name, or commit hash for the task HF dataset.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default="outputs",
        required=False,
        help="The path for the evaluation outputs.",
    )
    parser.add_argument(
        "--hf-upload-repo",
        type=str,
        default="Aleph-Alpha/evaluation-results",
        required=False,
        help="Customizable path for the HuggingFace git repository where runs will be stored.",
    )
    parser.add_argument(
        "--hf-upload-dir",
        type=str,
        default="",
        required=False,
        help="Folder name for the HuggingFace git repository where runs will be stored.",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default=None,
        required=False,
        help=(
            "The name of the Weights & Biases project to log runs to. "
            "The environment variable WANDB_API_KEY must be set."
        ),
    )
    parser.add_argument(
        "--wandb-entity",
        type=str,
        default=None,
        required=False,
        help="The name of the Weights & Biases entity to log runs to. Defaults to the user's default entity.",
    )
    parser.add_argument(
        "--wandb-run-id",
        type=str,
        default=None,
        required=False,
        help=(
            "The ID of an existing Weights & Biases run to resume. "
            "If not given, creates a new run. If given and exists, "
            "will continue the run but will overwrite the Python command logged in wandb."
        ),
    )
    parser.add_argument(
        "--wandb-upload-results",
        action=argparse.BooleanOptionalAction,
        required=False,
        default=True,
        help=("Whether to upload results as an artifact to Weights & Biases (default: True). Needs `--wandb-project`."),
    )
    parser.add_argument(
        "--description",
        type=str,
        required=False,
        help="Description of the run. This will be added to the metadata of the run to help with bookkeeping.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        required=False,
        help=(
            "Size of batch of samples to send to the LLM for evaluation in parallel. "
            "Use 1 for sequential running (default)."
        ),
    )
    parser.add_argument(
        "--save-logs",
        action="store_true",
        default=True,
        required=False,
        help="Whether to save logs to a file in the output directory (default: True).",
    )

    parser.add_argument(
        "--judge-model-args",
        type=str,
        required=False,
        nargs="+",
        default=(),
        help="The args of the judge model used.",
    )
    parser.add_argument(
        "--resource-cleanup",
        action="store_true",
        required=False,
        default=False,
        help=("Add this flag to free up GPU resources between response generation and evaluation"),
    )
    parser.add_argument(
        "--stage",
        type=Stage,
        choices=list(Stage),
        default=Stage.ALL,
        required=False,
        help=(
            "The part of the evaluation to run. `generate` saves the model's responses and needs no judge; "
            "`score` scores the responses an earlier `generate` with the same arguments saved and does not "
            "call the model, so its server can be shut down in between. Defaults to `all`, which runs both."
        ),
    )
    parser.add_argument(
        "--generation-dir",
        type=Path,
        default=None,
        required=False,
        help=(
            "With `--stage score`: the folder of the generation to score, as `--stage generate` printed it. The "
            "generation's own arguments (task, model, samples, ...) come from the folder, so the judge, W&B and "
            "HuggingFace arguments are the only ones to give. The scores are saved in the folder."
        ),
    )
    parser.add_argument(
        "--delete-output-dir-after-upload",
        action="store_true",
        required=False,
        default=False,
        help=("Add this flag to remove the output directory after a successful upload to HF or WandB."),
    )
    parser.add_argument(
        "-v",
        "--verbosity",
        type=int,
        nargs="?",
        default=1,
        choices=[0, 1, 2],
        help="Set the logging verbosity level: 0=critical, 1=info, 2=debug",
    )

    llm_args: dict[str, Any] = {}
    args = parser.parse_args()

    for arg in args.llm_args:
        if "=" in arg:
            key, value = arg.split("=", 1)

            # Handle nested keys like "sampling_params.temperature=0.7"
            if "." in key:
                nested_key, sub_key = key.split(".", 1)
                if nested_key not in llm_args:
                    llm_args[nested_key] = {}
                llm_args[nested_key][sub_key] = value
            else:
                llm_args[key] = value

    args.llm_args = llm_args

    judge_model_args = {}
    for arg in args.judge_model_args:
        if "=" in arg:
            key, value = arg.split("=", 1)
            judge_model_args[key] = value

    args.judge_model_args = judge_model_args

    if args.task_suite and args.task_name:
        parser.error("--task-suite and --task-name are mutually exclusive.")
    if getattr(args, "generation_dir", None) is not None:
        if Stage(getattr(args, "stage", Stage.ALL)) is not Stage.SCORE:
            parser.error("--generation-dir names the responses to score, so it needs --stage score.")
        if args.task_suite:
            parser.error("--generation-dir names one task's generation, so it cannot be combined with --task-suite.")

    return args


def _build_config(kwargs: dict) -> EvalConfig:
    llm_args, judge_model_args = kwargs["llm_args"], kwargs["judge_model_args"]
    # `OpenAIModel` serves both the model and the judge and cannot be built without a `model_name`.
    if "model_name" not in llm_args:
        raise ValueError("llm_args must set model_name, e.g. `--llm-args model_name=gpt-4o-mini`.")
    if judge_model_args and "model_name" not in judge_model_args:
        raise ValueError("judge_model_args must set model_name, e.g. `--judge-model-args model_name=gpt-4o`.")

    return EvalConfig(
        llm_class=OpenAIModel,
        llm_args=llm_args,
        num_samples=kwargs["num_samples"],
        max_tokens=kwargs["max_tokens"],
        num_fewshot=kwargs["num_fewshot"],
        task_name=kwargs["task_name"],
        task_subjects=kwargs["task_subjects"],
        hf_revision=kwargs["hf_revision"],
        output_dir=kwargs["output_dir"],
        hf_upload_dir=kwargs["hf_upload_dir"],
        hf_upload_repo=kwargs["hf_upload_repo"],
        wandb_entity=kwargs["wandb_entity"],
        wandb_project=kwargs["wandb_project"],
        wandb_run_id=kwargs["wandb_run_id"],
        wandb_group=kwargs.get("wandb_group"),
        wandb_upload_results=kwargs["wandb_upload_results"],
        llm_judge_class=OpenAIModel if judge_model_args else None,
        judge_model_args=judge_model_args,
        batch_size=kwargs["batch_size"],
        description=kwargs["description"],
        delete_output_dir_after_upload=kwargs["delete_output_dir_after_upload"],
        repeats=kwargs["repeats"],
    )


# What a generation ran with, which scoring its folder (--generation-dir) takes from the folder's metadata.
_GENERATION_ARGS = (
    "task_name",
    "task_subjects",
    "num_fewshot",
    "num_samples",
    "max_tokens",
    "hf_revision",
    "llm_args",
    "batch_size",
    "repeats",
)


def _build_config_from_generation(kwargs: dict, generation_dir: Path) -> EvalConfig:
    """The config to score the generation saved in `generation_dir`.

    The generation's own arguments come from its metadata, whatever `kwargs` gives for them; the judge, W&B and
    HuggingFace ones come from `kwargs`.
    """
    metadata_file = generation_dir / "metadata.json"
    if not metadata_file.is_file():
        raise ValueError(f"No generation in '{generation_dir}': it has no metadata.json.")
    metadata = json.loads(metadata_file.read_text())

    saved_llm_args = metadata.get("llm_args") or {}
    # The command line always generates with OpenAIModel and a model_name; other generations come from Python.
    if metadata.get("llm_class") != OpenAIModel.__name__ or "model_name" not in saved_llm_args:
        raise ValueError(
            f"The generation in '{generation_dir}' was not made by the command line. Score it from Python with "
            "eval_framework.main.score()."
        )
    for flag, given, saved in (
        ("--task-name", kwargs.get("task_name"), metadata.get("task_name")),
        ("--llm-args model_name", (kwargs.get("llm_args") or {}).get("model_name"), saved_llm_args["model_name"]),
    ):
        if given is not None and given != saved:
            raise ValueError(f"{flag} is '{given}', but the generation in '{generation_dir}' has '{saved}'.")

    generation_kwargs = {arg: metadata[arg] for arg in _GENERATION_ARGS}
    return _build_config({**kwargs, **generation_kwargs, "output_dir": _output_root(generation_dir, metadata)})


def _output_root(generation_dir: Path, metadata: dict[str, Any]) -> Path:
    """The --output-dir a generation was saved under, which uploads name the folder relative to.

    `generate_output_dir` saves it in <root>/<llm name>/<version>_<task>/<config>, and an llm name may hold slashes.
    """
    llm_name = Path(metadata["llm_name"])
    model_dir = generation_dir.parent.parent
    if len(model_dir.parts) < len(llm_name.parts) or Path(*model_dir.parts[-len(llm_name.parts) :]) != llm_name:
        raise ValueError(
            f"'{generation_dir}' is not laid out as <output-dir>/{llm_name}/<version>_<task>/<config>, as "
            "--stage generate saves it."
        )
    return generation_dir.parents[len(llm_name.parts) + 1]


def _run_single_task(kwargs: dict) -> None:
    # Setup logging for the output directory
    output_dir = kwargs.get("output_dir", "results")
    log_level = kwargs.get("verbosity", 1)
    setup_logging(output_dir, log_level=log_level)

    logger.info(kwargs)

    now = datetime.datetime.now()
    logger.info(f"starting time: {now}")

    if kwargs.get("extra_tasks_dir"):
        load_extra_tasks(kwargs["extra_tasks_dir"])

    stage = Stage(kwargs.get("stage", Stage.ALL))
    # Absolute, so that uploads can name it relative to the --output-dir it is under.
    generation_dir = Path(kwargs["generation_dir"]).resolve() if kwargs.get("generation_dir") else None
    if generation_dir is not None:
        config = _build_config_from_generation(kwargs, generation_dir)
    else:
        config = _build_config(kwargs)
    llm = config.llm_class(**config.llm_args)
    main(llm=llm, config=config, verbosity=log_level, stage=stage, generation_dir=generation_dir)

    logger.info(f"time since start: {datetime.datetime.now() - now}")
    if stage is Stage.GENERATE:
        # The last line on stdout, for a script to pass on as --generation-dir.
        print(generate_output_dir(llm.name, config).resolve())


def run_with_kwargs(kwargs: dict) -> None:
    # Without --self-host there is no server to manage.
    server: AbstractContextManager = nullcontext()
    if kwargs.pop("self_host", False):
        llm_args = kwargs.get("llm_args", {})
        if "model_name" not in llm_args or "base_url" in llm_args:
            raise ValueError("--self-host needs `model_name` in --llm-args and cannot be combined with `base_url`.")
        # A suite can override `model_name` or `base_url` per task, so results could be recorded
        # under a model other than the one served here.
        if kwargs.get("task_suite") is not None:
            raise ValueError("--self-host cannot be combined with --task-suite.")
        # llama-server needs no key, but the OpenAI SDK rejects an empty one.
        kwargs["llm_args"] = {"api_key": "no-key", **llm_args, "base_url": LLAMA_SERVER_BASE_URL}
        # Scoring never calls the model, so it serves none. Its llm_args stay those generating had: they
        # name the folder the responses were saved in.
        if Stage(kwargs.get("stage", Stage.ALL)) is not Stage.SCORE:
            server = llama_server(llm_args["model_name"], Path(kwargs.get("output_dir", "outputs")))
    task_suite_path = kwargs.pop("task_suite", None)

    try:
        with server:
            if task_suite_path is not None:
                from eval_framework.suite import TaskSuite, run_suite

                output_dir = kwargs.get("output_dir", "outputs")
                log_level = kwargs.get("verbosity", 1)
                setup_logging(output_dir, log_level=log_level)

                suite = TaskSuite.load(task_suite_path)
                logger.info(f"Loaded task suite '{suite.name}' from {task_suite_path}")
                result = run_suite(suite, kwargs)
                logger.info(f"Suite '{suite.name}' completed. Aggregates: {result.aggregates}")
            else:
                _run_single_task(kwargs)
    finally:
        close_pools()


def run() -> None:
    run_with_kwargs(vars(parse_args()))


# Enable execution via `python -m eval_framework.run`. Useful for
# debugging via `debugpy -m eval_framework.run`
if __name__ == "__main__":
    run()
