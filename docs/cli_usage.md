# Using the CLI

The Eval-Framework CLI provides a flexible interface for evaluating LLMs across a wide range of benchmarks. Whether you're running evaluations locally or in a distributed environment, the CLI allows you to configure tasks, models, and metrics with ease.

## Command Structure

```bash
uv run eval_framework [OPTIONS]
```

### Model Selection

The evaluated model is always `eval_framework.llm.openai.OpenAIModel`. Configure it through `--llm-args`, which must
include `model_name` (e.g. `--llm-args model_name="gpt-4o-mini" base_url="http://localhost:8000/v1"`).

### Execution Configuration

**`--llm-args [LLM_ARGS ...]`**
Arguments to pass to the `OpenAIModel` constructor as key=value pairs. `model_name` is required.

**`--self-host`**
Serve `model_name` with llama.cpp for this run; see "Self-hosted model" below. No API key is needed.

**`--task-name TASK_NAME`**
The name of the task to evaluate.

**`--output-dir OUTPUT_DIR`**
The path for evaluation outputs.

**`--num-samples NUM_SAMPLES`**
The number of samples per subject to evaluate.

**`--num-fewshot NUM_FEWSHOT`**
The number of fewshot examples to use.

**`--max-tokens`**
The maximum number of tokens to generate for each sample. Overwrites any task default value.

**`--batch-size BATCH_SIZE`**
Size of batch of samples to send to the LLM for evaluation in parallel. Use 1 for sequential running (default).

**`--task-suite PATH_TO_TASK_SUITE_FILE`**
Path to a suite file (`.yaml` or `.py`) defining a set of tasks to run. Mutually exclusive with `--task-name`. Hyperparameter overrides and score aggregation methods can be configured within the suite file.

**`--stage {all,generate,score}`**
The part of the evaluation to run; defaults to `all`. `generate` saves the model's responses and needs no judge.
`score` scores the responses an earlier `generate` with the same arguments saved, without calling the model. Running
the two as separate invocations lets you shut the model's server down before scoring:

```bash
uv run eval_framework --llm-args model_name="gpt-4o-mini" --task-name "MMLU_COT" --stage generate
uv run eval_framework --llm-args model_name="gpt-4o-mini" --task-name "MMLU_COT" --stage score
```

`score` finds the responses by the folder its arguments name, and every argument but the W&B and HuggingFace ones goes
into that name: the judge (`--judge-model-args`), the server address (`base_url`) and the eval-framework version too.
To score with a judge the generation did not have, name the generation's folder with `--generation-dir` instead.

`generate` prints the folder it saved the responses in as its last line, and `score` refuses a generation that was
interrupted or is still running: run `generate` again with the same arguments to finish it. Results are uploaded to
Weights & Biases and HuggingFace by the invocation that scores.

**`--generation-dir PATH`**
With `--stage score`: the folder of the generation to score, as `--stage generate` printed it. The generation's own
arguments (task, model, samples, ...) come from the folder, so the judge, W&B and HuggingFace arguments are the only
ones to give. The scores are saved in the folder, next to the responses. For a task scored by an LLM judge:

```bash
DIR=$(uv run eval_framework --llm-args model_name="gpt-4o-mini" --task-name "$JUDGED_TASK" --stage generate | tail -1)
uv run eval_framework --stage score --generation-dir "$DIR" --judge-model-args model_name="gpt-4o"
```

Scoring on its own saves its judge in the folder's `scoring.json`, without `api_key` and `base_url`; `metadata.json`
describes the generation. A run in one go writes no `scoring.json`: its `metadata.json` names its judge. A folder keeps
the scores it already has; to score it again with another judge, delete its `results.jsonl` and
`aggregated_results.json` first. A task with no LLM-judge metric scores the same whatever the judge, so any judge may
score it again.


### Task Configuration

**`--task-subjects TASK_SUBJECTS [TASK_SUBJECTS ...]`**
The subjects of the task to evaluate. If empty, all subjects are evaluated. Subjects in the form of tuples can be specified in a comma-delimited way, possibly using wildcard * in some dimensions of a tuple.
Examples: `"DE_DE, *"` or `"FR_FR, astronomy"`

**`--hf-revision HF_REVISION`**
A tag name, a branch name, or commit hash for the task HF dataset.

### Judge Models

The LLM judge is always an `eval_framework.llm.openai.OpenAIModel`.

**`--judge-model-args JUDGE_MODEL_ARGS`**
Arguments to pass to the judge `OpenAIModel` constructor as key=value pairs; `model_name` is required (e.g.
`model_name="gpt-4o"`). Setting this enables the LLM judge, which is required for tasks scored with LLM-judge metrics.

### Logging & Tracking

**`--wandb-project WANDB_PROJECT`**
The name of the Weights & Biases project to log runs to.

**`--wandb-entity WANDB_ENTITY`**
The name of the Weights & Biases entity to log runs to. Defaults to the user's default entity.

**`--wandb-run-id WANDB_RUN_ID`**
The ID of an existing Weights & Biases run to resume. If not given, creates a new run. If given and exists, will continue the run but will overwrite the python command logged in WandB.

**`--wandb-upload-results` or `--no-wandb-upload-results`**
Whether to upload results as an artifact to Weights & Biases (default: True). Needs `--wandb-project` to be set.

**`--description DESCRIPTION`**
Description of the run. This will be added to the metadata of the run to help with bookkeeping.

**`--verbosity VERBOSITY`**
Set the logging verbosity level: 0=CRITICAL, 1=INFO, 2=DEBUG.

**`-h, --help`**
Show help message and exit.

## Running Models Behind an OpenAI-Compatible Endpoint

Any model served through an OpenAI-compatible API (the OpenAI API itself, vLLM, TGI, ...) can be evaluated with the
`OpenAIModel` class. The API key is read from `OPENAI_API_KEY`; pass `base_url` to target a self-hosted server:

```bash
uv run eval_framework \
    --llm-args model_name="Qwen/Qwen3-0.6B" base_url="http://localhost:8000/v1" \
    --task-name "MMLU_COT" \
    --task-subjects "abstract_algebra" \
    --output-dir ./eval_results \
    --num-samples 10
```

Every keyword argument of the `OpenAIModel` constructor can be set through `--llm-args`; see the
[Model Arguments guide](model_arguments.md) for the full list.

### Self-hosted model (`--self-host`)

With `--self-host`, the CLI serves the model itself with [llama.cpp](https://github.com/ggml-org/llama.cpp) and no API key
is needed. It runs `llama-server -hf <model_name>` on port 8080, so `model_name` must be a Hugging Face GGUF repository
(e.g. `Qwen/Qwen3-0.6B-GGUF`).

* The server is stopped when the run ends, and its log is written to `<output-dir>/llama-server.log`.
* `llama-server` must be on the `PATH` (`brew install llama.cpp`).
* Port 8080 must be free. To use a server you started yourself, drop `--self-host` and pass `base_url=...` instead.
* It cannot be combined with `--task-suite`, because a suite can set its own model per task.
* With `--stage score` no server is started, since scoring never calls the model. Keep `--self-host` on the invocation
  that scores a self-hosted generation all the same: it sets the `llm_args` the generation ran with, which name the
  folder its responses were saved in.

Ctrl-C stops the started server as well. If the run is terminated with SIGTERM instead (e.g. `kill`, or a cancelled
cluster job), the server may keep running; check with `pgrep llama-server`.

## Running a Task Suite

Task suites let you run multiple tasks in one command and aggregate their scores. You can define a suite in a `.yaml` file:

```yaml
# my_suite.yaml
name: my_suite
tasks:
  - tasks: MMLU
    num_samples: 100
    num_fewshot: 5
  - tasks: GSM8K
    num_samples: 50
    num_fewshot: 0
aggregates:
  - name: avg_accuracy
    metric: accuracy
    method: mean
```

Or equivalently in a `.py` file:

```python
# my_suite.py
from eval_framework.suite import SuiteAggregate, TaskSuite

suite = TaskSuite(
    name="my_suite",
    tasks=[
        TaskSuite(tasks="MMLU", num_samples=100, num_fewshot=5),
        TaskSuite(tasks="GSM8K", num_samples=50, num_fewshot=0),
    ],
    aggregates=[
        SuiteAggregate(name="avg_accuracy", metric="accuracy", method="mean"),
    ],
)
```

Then pass the suite file to the CLI:

```bash
uv run eval_framework \
    --llm-args model_name="gpt-4o-mini" \
    --task-suite my_suite.yaml \
    --output-dir ./eval_results
```
