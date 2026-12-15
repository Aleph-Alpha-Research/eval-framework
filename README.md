# Aleph Alpha Eval-Framework

[![Build Status](https://github.com/Aleph-Alpha-Research/eval-framework/actions/workflows/tests.yml/badge.svg)](https://github.com/Aleph-Alpha-Research/eval-framework/actions)
[![Version](https://img.shields.io/github/v/release/Aleph-Alpha-Research/eval-framework)](https://github.com/Aleph-Alpha-Research/eval-framework/releases)
[![PyPI](https://img.shields.io/pypi/v/eval-framework.svg)](https://pypi.org/project/eval-framework/)
[![License](https://img.shields.io/github/license/Aleph-Alpha-Research/eval-framework.svg)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://aleph-alpha-research.github.io/eval-framework/)

A suite of curated benchmarks for evaluating Large Language Models (LLMs).

## Key Features

- ✅ **Validated:** Benchmarks implemented in this suite are required to have reproduced published results.
- ⚖️ **Legal:** The data is legal to exist and to use. Some datasets are subject to third-party licenses.
- 📐 **Metrics:** Bayesian loglikelihood accuracy with a length correction fitted from the data
  ([paper](https://arxiv.org/abs/2607.12767)), BitsPerByte on answers with corpus- and prior-level variants, and the
  distributional-correctness score ([Burns, 2025](https://openreview.net/forum?id=fiMZJJzZ7g)).
- 🤷 **Abstention variants:** `ARC_IDK`, `MMLU_IDK`, `MMLU_PRO_IDK`, `PIQA_IDK` and `GoldenSwag_IDK` add a scored
  "I don't know" answer, so a model can decline instead of guessing. These tasks and the loglikelihood metrics
  above need the [Python API](#python-api) and a model served by vLLM; the CLI, including `--self-host`, cannot run
  them yet.
- 🌍 **European languages:** EllaMind translations of ARC, CommonsenseQA, GPQA, GSM8K, HellaSwag, PIQA and more, in
  German, French, Spanish and Italian.
- 📚 **250+ tasks:** including BigCodeBench, GoldenSwag, LBPP and MultiPL-E. Browse the
  [benchmarks source directory](https://github.com/Aleph-Alpha-Research/eval-framework/tree/main/src/eval_framework/benchmarks).

## Quick start

The quickstart runs a small model on your machine with [llama.cpp](https://github.com/ggml-org/llama.cpp). No API key is needed.
It requires [uv](https://docs.astral.sh/uv/getting-started/installation/), which also provides a suitable Python.

Install eval-framework, and llama.cpp, which provides the `llama-server` program that serves the model:

```bash
uv tool install git+https://github.com/Aleph-Alpha-Research/eval-framework
brew install llama.cpp   # macOS and Linux with Homebrew
```

On other platforms, install llama.cpp with the
[llama.cpp install guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/install.md). To work from a clone of
the repository, see the [installation guide](https://aleph-alpha-research.github.io/eval-framework/installation.html).

Then run a benchmark:

```bash
eval_framework \
    --self-host \
    --llm-args model_name=Qwen/Qwen3-0.6B-GGUF \
    --task-name MMLU_COT \
    --task-subjects abstract_algebra \
    --num-samples 10 \
    --max-tokens 1024 \
    --output-dir ./eval_results
```

**What happens here?**

- `--self-host` starts the model with llama.cpp and stops it when the run ends.
- It downloads the MMLU dataset and asks the model 10 abstract-algebra questions (the first run also downloads
the model).
- It writes the scores to `aggregated_results.json` and every prompt and answer to `output.jsonl`, in a run
folder under `./eval_results`.

**Example output** (from `aggregated_results.json`, shortened):

```json
{
    "Average Accuracy Completion": 0.2,
    "ErrorFreeRatio Accuracy Completion": 1.0
}
```

Scores are fractions between 0 and 1. This 0.6B model is only a smoke test that the pipeline works: it often
runs out of tokens or misses the required answer format, so expect a low score.

For all options, see the [CLI Usage Guide](https://aleph-alpha-research.github.io/eval-framework/cli_usage.html). For
full documentation, visit our [Docs Page](https://aleph-alpha-research.github.io/eval-framework/).

## Other models

Hosted or self-hosted, any OpenAI-compatible endpoint works:

```bash
# OpenAI
export OPENAI_API_KEY=...
eval_framework --llm-args model_name=gpt-4o-mini \
    --task-name MMLU_COT --task-subjects abstract_algebra --num-samples 10

# Your own server, e.g. vLLM
eval_framework --llm-args model_name=<served model> base_url=http://localhost:8000/v1 \
    --task-name MMLU_COT --task-subjects abstract_algebra --num-samples 10
```

## Python API

eval-framework can also be called from your own Python code instead of the command line. This is needed for custom
model classes and for the loglikelihood metrics, which also require a model served by vLLM. Add it to your own project
with `uv add eval-framework`.

```python
from pathlib import Path

from eval_framework.llm.openai import OpenAIModel
from eval_framework.main import main
from eval_framework.tasks.eval_config import EvalConfig

config = EvalConfig(
    llm_class=OpenAIModel,
    llm_args={"model_name": "gpt-4o-mini"},  # plus e.g. "base_url" for any OpenAI-compatible endpoint
    task_name="MMLU_COT",
    task_subjects=["abstract_algebra"],
    num_samples=10,  # per subject; None evaluates the whole split
    output_dir=Path("outputs"),
)

results = main(llm=config.llm_class(**config.llm_args), config=config)
```

`main` generates the model's responses and scores them in one go. To run the two separately, e.g. to shut the
model's server down before an LLM judge scores, call it with `stage=Stage.GENERATE` and later with
`stage=Stage.SCORE` and the same config (`Stage` is in `eval_framework.main`). The judge is part of the folder the
config names, so to score with a judge the generation did not have, also pass the generation's folder as
`generation_dir`. To score a generation from its directory alone, without logging to W&B or uploading, call
`eval_framework.main.score(directory, llm_judge_class, judge_model_args)`. Scoring refuses a generation that was
interrupted or is still running. Scoring on its own saves its judge in the folder's `scoring.json` (a run in one go
keeps it in `metadata.json`, as it always has), and a folder keeps the scores it already has: to score it again with
another judge, delete its `results.jsonl` and `aggregated_results.json` first, or call `score` with `rescore=True`,
which deletes them once the judge is known to suit the task.

Running `main` or `score` again continues an interrupted run, and a stop loses only the batch of responses being
generated. For runs that may be stopped at any time, e.g. on preemptible machines, pass `resumable=True` to both: an
LLM judge's results are then saved as each comes in, so a stop also loses only the judge calls in flight.

## Citation

If you use `eval-framework` in your research, please cite:

```bibtex
@software{eval_framework,
  author={Aleph Alpha Research},
  title={Aleph Alpha Eval Framework},
  year={2026},
  version = {x.y.z},
  url={https://github.com/Aleph-Alpha-Research/eval-framework}
}
```

## License

This project is licensed under the [Apache License 2.0](LICENSE).

The constituent tasks' datasets can be subject to specific, more restrictive license terms by third parties. By using `eval-framework` you agree to adhere to and be bound by such license terms in the individual case.

---

This project has received funding from the European Union’s Digital Europe Programme under grant agreement No. 101195233 (OpenEuroLLM).

The contents of this publication are the sole responsibility of the OpenEuroLLM consortium and do not necessarily reflect the opinion of the European Union.

<p align="center">
  <img src="https://raw.githubusercontent.com/Aleph-Alpha-Research/eval-framework/main/docs/OELLM_1.png" width="100" style="margin-right: 50px;"/>
  <img src="https://raw.githubusercontent.com/Aleph-Alpha-Research/eval-framework/main/docs/OELLM_2.png" width="350"/>
</p>
