import hashlib
import importlib.metadata
import io
import json
import logging
import os
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

import jsonlines
from pydantic import RootModel

from eval_framework.result_processors.base import Result, ResultProcessor
from eval_framework.shared.types import Completion, Loglikelihood
from eval_framework.tasks.eval_config import EvalConfig

MAIN = "eval_framework_results"
logger = logging.getLogger(__name__)


class ResultsFileProcessor(ResultProcessor):
    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def save_metadata(self, metadata: dict) -> None:
        with open(self.output_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2, sort_keys=True)

    def load_metadata(self) -> dict:
        metadata_file = self.output_dir / "metadata.json"
        if os.path.exists(metadata_file):
            with open(metadata_file) as f:
                return json.load(f)
        else:
            logger.info("No metadata found.")
            return {}

    def save_responses(self, responses: list[Completion | Loglikelihood]) -> None:
        with jsonlines.open(self.output_dir / "output.jsonl", "w") as f:
            for response in responses:
                f.write(response.model_dump(mode="json", serialize_as_any=True))

    def save_response(self, response: Completion | Loglikelihood) -> None:
        _append_lines(self.output_dir / "output.jsonl", [response.model_dump(mode="json", serialize_as_any=True)])

    def load_responses(self) -> list[Completion | Loglikelihood]:
        output_file = self.output_dir / "output.jsonl"
        broken_file = output_file.with_suffix(f".jsonl.broken.{datetime.now().strftime('%Y%m%d_%H%M%S')}")

        try:
            Item = RootModel[Loglikelihood | Completion]
            with jsonlines.open(output_file, "r") as f:
                responses = [Item.model_validate(x).root for x in f]
        except FileNotFoundError:
            logger.info("No saved completions found.")
            responses = []
        except (json.decoder.JSONDecodeError, jsonlines.jsonlines.InvalidLineError):
            logger.info(f"Error decoding JSON, the file is corrupted. It will be renamed to {broken_file} and ignored")
            output_file.rename(broken_file)
            responses = []

        ids_list = [(resp.result_id, resp.subject) for resp in responses]
        if len(ids_list) != len(set(ids_list)):
            logger.info(
                f"Error: {len(ids_list) - len(set(ids_list))} duplicate response IDs found, the file is corrupted. "
                f"It will be renamed to {broken_file} and ignored"
            )
            output_file.rename(broken_file)
            responses = []

        return responses

    def save_metrics_results(self, results: list[Result]) -> None:
        with jsonlines.open(self.output_dir / "results.jsonl", "w") as f:
            for result in results:
                f.write(result.model_dump(mode="json"))

    def save_metrics_result(self, result: Result) -> None:
        _append_lines(self.output_dir / "results.jsonl", [result.model_dump(mode="json")])

    def append_metrics_results(self, results: list[Result]) -> None:
        _append_lines(self.output_dir / "results.jsonl", [result.model_dump(mode="json") for result in results])

    def save_aggregated_results(self, results: dict[str, float | None]) -> None:
        with open(self.output_dir / "aggregated_results.json", "w") as f:
            json.dump(results, f, indent=4, sort_keys=True)

    def load_metrics_results(self) -> list[Result]:
        results_file = self.output_dir / "results.jsonl"
        try:
            with jsonlines.open(results_file, "r") as f:
                result_data = [Result.model_validate(x) for x in f]
            return result_data
        except FileNotFoundError:
            logger.info("No saved metrics found.")
            return []


def _append_lines(path: Path, objects: Iterable[Any]) -> None:
    """Append `objects` to the JSON lines file `path` in one write.

    Lines appended one by one could be cut apart by a stop: a line from its newline, which breaks the file, or a
    response's results for a metric from each other, which resuming would take as complete. A stop does not cut
    a single write apart.
    """
    buffer = io.StringIO()
    with jsonlines.Writer(buffer) as writer:
        writer.write_all(objects)
    if text := buffer.getvalue():
        with open(path, "ab") as f:
            f.write(text.encode("utf-8"))


def generate_output_dir(llm_name: str, config: EvalConfig) -> Path:
    # get the package version
    version_str = f"v{importlib.metadata.version('eval_framework')}"

    # Handle None values for num_fewshot and num_samples
    fewshot_str = f"fewshot_{config.num_fewshot}" if config.num_fewshot is not None else "fewshot_None"
    samples_str = f"samples_{config.num_samples}" if config.num_samples is not None else "samples_None"
    tokens_str = f"tokens_{config.max_tokens}" if config.max_tokens is not None else ""

    # Serialize key parameters for inclusion in the name
    params_str = f"{fewshot_str}__{samples_str}"
    if tokens_str:
        params_str += f"__{tokens_str}"

    # Serialize the full config for hashing
    # Convert the config to a dict and sort keys to ensure consistent hashing
    config_json = config.model_json_robust_subset_dump()
    config_hash = hashlib.sha256(config_json.encode("utf-8")).hexdigest()[:5]  # Short hash of 5 characters

    # Include the hash in the directory name
    dir_name = f"{params_str}_{config_hash}"

    # Combine all components to form the full output directory path
    output_dir = config.output_dir / llm_name / f"{version_str}_{config.task_name}" / dir_name

    return output_dir
