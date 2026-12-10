"""Specification of the composed LEXam tasks.

``test_formatter_hash`` pins each task against the real data; the offline tests pin the assembled prompts, the
answer extraction, the language filter and the few-shot filter against fictional rows.
"""

import pytest

from eval_framework.benchmarks.lexam import LEXAM_BENCHMARKS, lexam_cot, lexam_loglikelihood
from eval_framework.contract import Benchmark
from template_formatting.formatter import BaseFormatter, ConcatFormatter, Llama3Formatter, Message, Role
from tests.tests_eval_framework.benchmarks.utils import (
    DatasetStub,
    StubLlm,
    assert_benchmark_formatter_hash,
    first_sample,
)


@pytest.mark.formatter_hash
@pytest.mark.parametrize("formatter_cls", [Llama3Formatter, ConcatFormatter])
@pytest.mark.parametrize("benchmark", LEXAM_BENCHMARKS, ids=lambda b: b.id())
def test_formatter_hash(benchmark: Benchmark, formatter_cls: type[BaseFormatter]) -> None:
    num_fewshot = 0 if "_COT_" in benchmark.id() else 1  # the CoT tasks are 0-shot only
    assert_benchmark_formatter_hash(benchmark, formatter_cls, num_fewshot=num_fewshot)


def _row(statements: list[str], choices: list[str], gold: int, language: str = "en") -> dict[str, object]:
    """A fictional row following the LEXam-Benchmark/LEXam schema. NOT a real example."""
    numerals = ["i", "ii", "iii"]
    listed = "\n".join(f"{numeral}. {statement}" for numeral, statement in zip(numerals, statements))
    return {
        "question": f"Which of the following statements is/are correct?\n{listed}\n",
        "choices": str(choices),  # LEXam stores the options as a stringified Python list
        "gold": gold,
        "language": language,
        "course": "Contract Law",
    }


_EVAL_ROW = _row(["Contracts bind the parties.", "Courts never apply statutes."], ["i", "ii", "i and ii", "none"], 0)


def test_prompt_lists_lettered_options_scored_over_letters() -> None:
    # Given one English row
    dataset = DatasetStub({"test": [_EVAL_ROW]})
    # When the first sample is assembled
    sample = first_sample(lexam_loglikelihood("en", "MC", dataset=dataset), num_fewshot=0)
    # Then the preamble and the question with its statements precede the lettered options, scored over the letters
    assert sample.messages == [
        Message(
            role=Role.USER,
            content="The following are multiple choice questions (with answers) about law.\n\n"
            "Question: Which of the following statements is/are correct?\n"
            "i. Contracts bind the parties.\nii. Courts never apply statutes.\n"
            "A. i\nB. ii\nC. i and ii\nD. none\n",
        ),
        Message(role=Role.ASSISTANT, content="Answer:"),
    ]
    assert sample.possible_completions == [" A", " B", " C", " D"]
    assert sample.ground_truth == " A"


def test_cloze_hides_the_options_and_scores_their_full_texts() -> None:
    # Given one English row
    dataset = DatasetStub({"test": [_EVAL_ROW]})
    # When the first Cloze sample is assembled
    sample = first_sample(lexam_loglikelihood("en", "Cloze", dataset=dataset), num_fewshot=0)
    # Then the prompt shows only the question, without claiming multiple choice, and each option's text is scored
    assert sample.messages == [
        Message(
            role=Role.USER,
            content="The following are questions (with answers) about law.\n\n"
            "Question: Which of the following statements is/are correct?\n"
            "i. Contracts bind the parties.\nii. Courts never apply statutes.\n",
        ),
        Message(role=Role.ASSISTANT, content="Answer:"),
    ]
    assert sample.possible_completions == [" i", " ii", " i and ii", " none"]
    assert sample.ground_truth == " i"


def test_bpb_scores_only_the_gold_option_text() -> None:
    # Given one English row
    dataset = DatasetStub({"test": [_EVAL_ROW]})
    # When the first BPB sample is assembled
    sample = first_sample(lexam_loglikelihood("en", "BPB", dataset=dataset), num_fewshot=0)
    # Then only the gold option's text is scored
    assert sample.possible_completions == [" i"]
    assert sample.ground_truth == " i"


def test_cot_prompt_names_the_course_and_appends_the_options_to_the_raw_question() -> None:
    # Given one row whose question ends with a newline
    dataset = DatasetStub({"test": [_EVAL_ROW]})
    # When the first CoT sample is assembled
    sample = first_sample(lexam_cot(None, dataset=dataset), num_fewshot=0)
    # Then it is a single user turn naming the course, with the options appended to the unstripped question
    (message,) = sample.messages
    assert message.role == Role.USER
    assert message.content.startswith("You are an expert in Contract Law and address legal issues")
    assert " Correct Answer: ###C### \n" in message.content
    assert message.content.endswith(
        "Question:\n Which of the following statements is/are correct?\n"
        "i. Contracts bind the parties.\nii. Courts never apply statutes.\n"
        "\nA. i\nB. ii\nC. i and ii\nD. none\n\nAnswer:"
    )
    assert sample.ground_truth == "A"


@pytest.mark.parametrize(
    ("model_output", "scored_answer"),
    [
        ("Format: ###C###. Reasoning... Correct Answer: ###B###", "B"),  # the last marker wins
        ("The answer is B.", "[invalid]"),  # no marker: scored as wrong
    ],
)
def test_cot_scores_the_last_answer_marker(model_output: str, scored_answer: str) -> None:
    # Given a CoT eval and a model producing the given output
    dataset = DatasetStub({"test": [_EVAL_ROW]})
    evaluation = lexam_cot(None, dataset=dataset).create(
        num_fewshot=0, custom_subjects=None, custom_hf_revision=None, seed=42
    )
    sample = next(evaluation.iterate_result_candidates(1, repeats=1))
    # When the output is scored
    (completion,) = evaluation.generate_completions(StubLlm(model_output), [sample])
    # Then the letter of the last ###X### marker is the answer
    assert completion.completion == scored_answer


def test_pooled_cot_covers_both_languages_with_the_english_prompt() -> None:
    # Given a German row ahead of an English one
    german = _row(["Verträge binden die Parteien."], ["i", "keine der Aussagen"], 0, language="de")
    dataset = DatasetStub({"test": [german, _EVAL_ROW]})
    evaluation = lexam_cot(None, dataset=dataset).create(
        num_fewshot=0, custom_subjects=None, custom_hf_revision=None, seed=42
    )
    # When all samples are assembled
    samples = list(evaluation.iterate_result_candidates(None, repeats=1))
    # Then both rows are evaluated, each with the original English prompt
    assert len(samples) == 2
    assert all(sample.messages[0].content.startswith("You are an expert in") for sample in samples)


def test_german_cot_prompt_is_german() -> None:
    # Given one German row
    german = _row(["Verträge binden die Parteien."], ["i", "keine der Aussagen"], 0, language="de")
    dataset = DatasetStub({"test": [german]})
    # When the first German CoT sample is assembled
    sample = first_sample(lexam_cot("de", dataset=dataset), num_fewshot=0)
    # Then the instructions are German, while the answer marker stays the one the scoring extracts
    (message,) = sample.messages
    assert message.content.startswith("Sie sind Experte für Contract Law")
    assert " Richtige Antwort: ###C### \n" in message.content
    assert message.content.endswith("\nA. i\nB. keine der Aussagen\n\nAntwort:")


def test_german_questions_are_framed_in_german() -> None:
    # Given one German row
    german = _row(["Verträge binden die Parteien."], ["i", "keine der Aussagen"], 0, language="de")
    dataset = DatasetStub({"test": [german]})
    # When the first sample is assembled
    sample = first_sample(lexam_loglikelihood("de", "MC", dataset=dataset), num_fewshot=0)
    # Then the preamble, question prefix and answer cue are German
    assert sample.messages == [
        Message(
            role=Role.USER,
            content="Es folgen Multiple-Choice-Fragen (mit Antworten) zum Thema Recht.\n\n"
            "Frage: Which of the following statements is/are correct?\n"
            "i. Verträge binden die Parteien.\n"
            "A. i\nB. keine der Aussagen\n",
        ),
        Message(role=Role.ASSISTANT, content="Antwort:"),
    ]


def test_only_rows_of_the_tasks_language_are_evaluated() -> None:
    # Given a German row ahead of an English one
    german = _row(["Verträge binden die Parteien."], ["i", "keine der Aussagen"], 0, language="de")
    dataset = DatasetStub({"test": [german, _EVAL_ROW]})
    # When the first sample of each language's task is assembled
    de_sample = first_sample(lexam_loglikelihood("de", "MC", dataset=dataset), num_fewshot=0)
    en_sample = first_sample(lexam_loglikelihood("en", "MC", dataset=dataset), num_fewshot=0)
    # Then each task sees only its own language's row
    assert "Verträge binden die Parteien." in de_sample.messages[0].content
    assert "Contracts bind the parties." in en_sample.messages[0].content


def test_demonstrations_skip_items_sharing_a_statement() -> None:
    # Given a row sharing a statement with the evaluated one, and a row sharing none
    sharing = _row(["Contracts bind the parties.", "Debts expire after a while."], ["i", "ii", "i and ii", "none"], 2)
    disjoint = _row(["Owners may sell their property."], ["i", "none"], 0)
    dataset = DatasetStub({"test": [_EVAL_ROW, sharing, disjoint]})
    # When the first sample is assembled with one demonstration
    sample = first_sample(lexam_loglikelihood("en", "MC", dataset=dataset), num_fewshot=1)
    # Then only the row sharing no statement can be demonstrated
    demonstration = sample.messages[0].content
    assert "Owners may sell their property." in demonstration
    assert "Contracts bind the parties." not in demonstration
