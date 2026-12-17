import ast
import json
from pathlib import Path
from typing import Annotated, Any

from pydantic import BeforeValidator, Field, field_serializer, field_validator

from eval_framework.base_config import BaseConfig
from eval_framework.llm.base import BaseLLM
from eval_framework.utils.constants import ROOT_DIR

# Keys that don't impact actual evaluation results and should be excluded from config dumps for hashing purposes.
KEYS_UNRELATED_TO_RESULTS = {
    "output_dir",
    "wandb_project",
    "wandb_entity",
    "wandb_run_id",
    "wandb_group",
    "wandb_upload_results",
    "hf_upload_dir",
    "hf_upload_repo",
    "description",
    "save_intermediate_results",
    "save_logs",
    "delete_output_dir_after_upload",
}


class ScoringConfig(BaseConfig):
    """What scoring saved responses depends on, besides the responses themselves.

    Scoring a generation on its own builds one from the generation's metadata and the judge to score with.
    A run that also generates scores with its `EvalConfig`, which has these fields too;
    `EvalConfig.scoring_config()` derives one from it.
    """

    # Every field here, with its validation and serialization, is `EvalConfig`'s too, and scoring takes
    # either class: keep them in sync. test_eval_config_validation.py checks that they are.
    task_name: str
    num_fewshot: Annotated[int, Field(ge=0)] = 0
    save_intermediate_results: Annotated[bool, BeforeValidator(lambda v: True if v is None else v)] = True
    llm_judge_class: type[BaseLLM] | None = None
    judge_model_args: dict[str, Any] = Field(default_factory=dict)

    def llm_judge(self) -> BaseLLM:
        assert self.llm_judge_class is not None, "The llm_judge_class must be defined in the config."
        return self.llm_judge_class(**self.judge_model_args)

    @field_validator("judge_model_args", mode="before")
    @classmethod
    def validate_judge_model_args(cls, value: dict[str, Any]) -> dict[str, Any]:
        typed_value = {}
        for k, v in value.items():
            try:  # maybe this llm argument is actually a number?
                if "." in str(v):
                    v = float(v)
                else:
                    v = int(v)
            except (ValueError, TypeError):  # not a number, or None
                pass
            typed_value[k] = v
        return typed_value

    @field_serializer("llm_judge_class")
    def serialize_llm_judge_class(self, value: type[BaseLLM] | None) -> str | None:
        """Serialize the class into its fully qualified name."""
        if value:
            return value.__name__
        return None

    @field_serializer("judge_model_args")
    def serialize_judge_model_args(self, value: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in value.items() if k not in ("api_key", "base_url")}


class EvalConfig(BaseConfig):
    output_dir: Path = ROOT_DIR
    wandb_project: str | None = None
    wandb_entity: str | None = None
    wandb_run_id: str | None = None
    wandb_group: str | None = None
    wandb_upload_results: Annotated[bool, BeforeValidator(lambda v: True if v is None else v)] = True
    hf_upload_dir: str | None = None
    hf_upload_repo: str | None = None
    num_fewshot: Annotated[int, Field(ge=0)] = 0
    num_samples: Annotated[int | None, Field(ge=1)] = 10  # Allows None or int
    max_tokens: int | None = None
    task_name: str
    task_subjects: list[str] | None = None
    hf_revision: str | None = None
    llm_class: type[BaseLLM]
    llm_args: dict[str, Any] = Field(default_factory=dict)
    llm_judge_class: type[BaseLLM] | None = None
    judge_model_args: dict[str, Any] = Field(default_factory=dict)
    batch_size: Annotated[int, Field(ge=1)] = 1
    description: str | None = None
    save_intermediate_results: Annotated[bool, BeforeValidator(lambda v: True if v is None else v)] = True
    save_logs: Annotated[bool, BeforeValidator(lambda v: True if v is None else v)] = True
    delete_output_dir_after_upload: Annotated[bool, BeforeValidator(lambda v: False if v is None else v)] = False
    # how many times to repeat a single sample
    # can be used to reduce variance of tasks with low number of samples, e.g. AIME24
    repeats: Annotated[int, BeforeValidator(lambda v: 1 if v is None else v), Field(ge=1)] = 1
    # Adding a new member? Remember to update KEYS_UNRELATED_TO_RESULTS if it doesn't impact eval results.

    def llm_judge(self) -> BaseLLM:
        assert self.llm_judge_class is not None, "The llm_judge_class must be defined in the config."
        return self.llm_judge_class(**self.judge_model_args)

    def scoring_config(self) -> ScoringConfig:
        return ScoringConfig(
            task_name=self.task_name,
            num_fewshot=self.num_fewshot,
            save_intermediate_results=self.save_intermediate_results,
            llm_judge_class=self.llm_judge_class,
            judge_model_args=self.judge_model_args,
        )

    @field_serializer("output_dir")
    def serialize_output_dir(self, value: Path) -> str:
        return str(value)

    @field_validator("output_dir", mode="before")
    @classmethod
    def validate_output_dir(cls, value: str | Path) -> Path:
        if isinstance(value, str):
            return Path(value)
        return value

    @field_validator("llm_args", mode="before")
    @classmethod
    def validate_llm_args(cls, value: dict[str, Any]) -> dict[str, Any]:
        def convert_value(v: Any) -> Any:
            if isinstance(v, dict):
                # Recursively process nested dictionaries (like sampling_params)
                return {k: convert_value(nested_v) for k, nested_v in v.items()}
            elif isinstance(v, str):
                try:
                    # Try to evaluate as a Python literal (int, float, bool, None, list, dict, etc.)
                    return ast.literal_eval(v)
                except (ValueError, SyntaxError):
                    return v  # keep as string if not a valid literal
            else:
                return v  # already proper type

        return convert_value(value)

    @field_validator("judge_model_args", mode="before")
    @classmethod
    def validate_judge_model_args(cls, value: dict[str, Any]) -> dict[str, Any]:
        typed_value = {}
        for k, v in value.items():
            try:  # maybe this llm argument is actually a number?
                if "." in str(v):
                    v = float(v)
                else:
                    v = int(v)
            except (ValueError, TypeError):  # not a number, or None
                pass
            typed_value[k] = v
        return typed_value

    @field_serializer("llm_class")
    def serialize_llm_class(self, value: type[BaseLLM] | None) -> str | None:
        """Serialize the class into its fully qualified name."""
        if value:
            return value.__name__
        return None

    @field_serializer("llm_judge_class")
    def serialize_llm_judge_class(self, value: type[BaseLLM] | None) -> str | None:
        """Serialize the class into its fully qualified name."""
        if value:
            return value.__name__
        return None

    @field_serializer("judge_model_args")
    def serialize_judge_model_args(self, value: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in value.items() if k not in ("api_key", "base_url")}

    def model_json_dump(self) -> str:
        model_dump = self.model_dump(mode="json")
        return json.dumps(model_dump, sort_keys=True)

    def model_json_robust_subset_dump(self) -> str:
        model_dump = self.model_dump(mode="json", exclude=KEYS_UNRELATED_TO_RESULTS)
        return json.dumps(model_dump, sort_keys=True)
