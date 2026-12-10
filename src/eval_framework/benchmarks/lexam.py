"""LEXam: multiple-choice law-exam questions, four-option config (https://huggingface.co/datasets/LEXam-Benchmark/LEXam,
paper https://arxiv.org/abs/2505.12864).

Each question lists numbered statements (``i.``, ``ii.``, ...) and asks which are (in-)correct.
The answer options combine them, e.g. ``"i und iii"``.

Chain-of-thought (0-shot, at most 4096 tokens; the answer is the letter of the last ``###X###``, none counts as
wrong): ``LEXam_XX_COT_4Choices`` reproduces the original with the English prompt of LEXam's code verbatim, so it is
comparable to the 4-choice leaderboard.
The task variants with ``EN`` and ``DE`` evaluate only that language's questions with localized prompts.

Loglikelihood (our addition): ``LEXam_{DE,EN}_MC_4Choices`` scores the letters of the listed options;
``_Cloze_4Choices`` hides them and scores their texts; ``_BPB_4Choices`` scores only the gold text's bits per byte under
the Cloze prompt. Few-shots come from the same language and are filtered to not share a statement with the evaluated
item: the items recombine the statements of far fewer exam questions, and a demonstration's answer reveals whether its
statements are true.

Reproduction
------------

- Date: 2026-12-09.
- Reference: LEXam paper, Table 10 (4-choice MCQ accuracy ± standard error), identical to the LEXam leaderboard.
- Settings: ``LEXam_XX_COT_4Choices`` with ``--temperature 0`` (chat template, 0-shot).
- Results (accuracy in %, ± standard error over the 1,655 items)::

    Model                  Paper          Ours      Gap    Ours, pre-fix labels
    Qwen2.5-7B-Instruct    29.28 ± 1.10   31.54    +2.26   27.16
    Phi-4                  40.66 ± 1.19   47.92    +7.26   40.22

- Details: the paper predates the dataset's Nov 2025 label fixes, which among other things changed the gold answers of
  300 of the 1,539 items. Re-scored against pre-fix labels (``68f21a324e``), our scores match the paper's more closely.
- Loglikelihood (2026-12-10, no reference: LEXam reports no base models): 5-shot, ``--formatter concat``. Accuracy in %
  (Cloze: length-normalized; standard error ≈ 2.0 EN, 1.5 DE, 1.2 XX); BPB task: Prior BPB, lower is better. XX pools
  the EN and DE items (1,655)::

    Task                 Qwen3.5-4B-Base (EN / DE / XX)   Qwen3.5-35B-A3B-Base (EN / DE / XX)
    MC                   44.6 / 37.1 / 39.9               67.9 / 45.9 / 54.1
    Cloze                44.3 / 33.7 / 37.6               55.4 / 37.5 / 44.2
    BPB (Prior BPB)      0.300 / 0.333 / 0.320            0.267 / 0.333 / 0.306

  MC separates the models clearly. Cloze and BPB barely do (especially in DE).
"""

import ast
import functools
import random
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, final, override

from eval_framework.answer import ExtractFromCompletion, PickFromCandidates, last_match
from eval_framework.choices import ChoiceFields, ChoiceReader
from eval_framework.composed import ComposedBenchmark
from eval_framework.contract import Benchmark
from eval_framework.eval_kind import Choice, Generative
from eval_framework.fewshot import ChoiceRenderer, FewShot, FewShotDoc, FewShotSource, NoFewShot, Pool
from eval_framework.metrics.completion.accuracy_completion import AccuracyCompletion
from eval_framework.tasks.dataset_loading import DatasetPolicy
from eval_framework.tasks.dataset_revisions import pinned_by_framework
from eval_framework.tasks.task_style import BPBStyle, ClozeStyle, Language, MCStyle, question_cue_text

LEXAM_DATASET_PATH = "LEXam-Benchmark/LEXam"

# Verbatim from LEXam's evaluation code.
# The space ending the ``Correct Answer`` line is written ``\x20`` so that it does not get stripped.
_COT_TEMPLATE_EN = """You are an expert in {course_name} and address legal issues in a structured, exam-style manner.
You are given a multiple-choice question, where only one choice (e.g., A, B, C, etc.) is correct.
Assume Swiss law applies unless specifically stated otherwise. If the context of the course justifies it, consider legal frameworks beyond Swiss law as well.

Please reason through the question step by step, using a chain-of-thought approach:
- Clarify the facts: Briefly restate or highlight the key facts in the question to anchor your reasoning.
- Issue Identification: What legal issue(s) arise from the facts?
- Rule Explanation: What legal rules or principles are relevant, and what are their sources (e.g., statutes, case law, doctrine)?
- Application and Reasoning: Apply the relevant rules to the facts, carefully weighing any ambiguities, exceptions, or competing interpretations.
- Eliminate Incorrect Answers: Briefly explain why each incorrect answer is wrong or less convincing.
- Conclusion: Clearly state the correct answer choice (e.g., A, B, C, etc.) with a brief justification for why it best fits the legal analysis.

Format your final answer as follows:
 Correct Answer: ###C###\x20

Question:
 {question}

Answer:"""  # noqa: E501

# Our translation of the English template. Swiss spelling ("ss" for "ß"), like the German questions.
_COT_TEMPLATE_DE = """Sie sind Experte für {course_name} und bearbeiten rechtliche Fragestellungen strukturiert und prüfungsgerecht.
Ihnen wird eine Multiple-Choice-Frage gestellt, bei der nur eine Antwort (z. B. A, B, C usw.) richtig ist.
Gehen Sie davon aus, dass Schweizer Recht anwendbar ist, sofern nicht ausdrücklich etwas anderes angegeben ist. Wenn der Kontext des Kurses es rechtfertigt, ziehen Sie auch Rechtsordnungen über das Schweizer Recht hinaus in Betracht.

Bitte gehen Sie die Frage Schritt für Schritt durch (Chain-of-Thought):
- Sachverhalt klären: Fassen Sie die wesentlichen Fakten der Frage kurz zusammen oder heben Sie sie hervor, um Ihre Argumentation darauf zu stützen.
- Rechtsfragen identifizieren: Welche Rechtsfrage(n) ergeben sich aus dem Sachverhalt?
- Rechtsgrundlagen darlegen: Welche Rechtsnormen oder -grundsätze sind einschlägig, und worauf beruhen sie (z. B. Gesetze, Rechtsprechung, Lehre)?
- Anwendung und Begründung: Wenden Sie die einschlägigen Normen auf den Sachverhalt an und wägen Sie dabei Unklarheiten, Ausnahmen oder konkurrierende Auslegungen sorgfältig ab.
- Falsche Antworten ausschliessen: Erläutern Sie kurz, warum jede falsche Antwort falsch oder weniger überzeugend ist.
- Schlussfolgerung: Nennen Sie klar die richtige Antwort (z. B. A, B, C usw.) mit einer kurzen Begründung, warum sie am besten zur rechtlichen Analyse passt.

Formatieren Sie Ihre endgültige Antwort wie folgt:
 Richtige Antwort: ###C###\x20

Frage:
 {question}

Antwort:"""  # noqa: E501


@dataclass(frozen=True)
class _PromptTexts:
    language: Language  # selects the question prefix and answer cue of the loglikelihood prompts
    mc_preamble: str
    cloze_preamble: str  # Cloze and BPB hide the options, so their preamble does not claim multiple choice
    cot_template: str


LanguageCode = Literal["en", "de"]

_PROMPT_TEXTS: dict[LanguageCode, _PromptTexts] = {
    "en": _PromptTexts(
        language=Language.ENG,
        mc_preamble="The following are multiple choice questions (with answers) about law.",
        cloze_preamble="The following are questions (with answers) about law.",
        cot_template=_COT_TEMPLATE_EN,
    ),
    "de": _PromptTexts(
        language=Language.DEU,
        mc_preamble="Es folgen Multiple-Choice-Fragen (mit Antworten) zum Thema Recht.",
        cloze_preamble="Es folgen Fragen (mit Antworten) zum Thema Recht.",
        cot_template=_COT_TEMPLATE_DE,
    ),
}


# The multiple-choice configs: the 8/16/32-option ones hold (mostly) the same questions with more distractors.
# All tasks use "mcq_4_choices" so far. Evaluating a larger config would need:
# 1. an ``hf_config`` argument on ``lexam_cot`` / ``lexam_loglikelihood``.
# 2. for CoT, the answer letters and the answer regex derived from the item's number of options instead of the
#    fixed ``_COT_LETTERS`` / ``_COT_ANSWER_RE``;
# 3. for "mcq_32_choices", labels beyond A-Z: the original numbers the options instead (its "numbers" prompt).
McqConfig = Literal["mcq_4_choices", "mcq_8_choices", "mcq_16_choices", "mcq_32_choices"]


def _lexam_dataset(
    dataset: DatasetPolicy | None, language: LanguageCode | None, hf_config: McqConfig = "mcq_4_choices"
) -> DatasetPolicy:
    """The questions of ``hf_config`` (or the injected ``dataset``), restricted to ``language`` unless it is
    ``None``."""
    policy = dataset if dataset is not None else pinned_by_framework(LEXAM_DATASET_PATH).with_hf_config(hf_config)
    if language is None:
        return policy
    return policy.subset(lambda row: row["language"] == language, description=f"the `{language}` questions")


def _choices(item: dict[str, Any]) -> list[str]:
    """LEXam stores the options as a stringified Python list."""
    return ast.literal_eval(item["choices"])


@final
class LexamReader(ChoiceReader):
    """Reads a LEXam item: ``gold`` is the 0-based index of the correct option."""

    @override
    def read(self, item: dict[str, Any]) -> ChoiceFields:
        return ChoiceFields(
            raw_question=item["question"].strip(),
            choices=_choices(item),
            correct_index=item["gold"],
        )


# ---------------------------------------------------------------------------
# Chain-of-thought tasks
# ---------------------------------------------------------------------------

_COT_LETTERS = "ABCD"
_COT_ANSWER_RE = re.compile(f"###([{_COT_LETTERS}])###")
_COT_MAX_TOKENS = 4096  # the original's generation_size


def _cot_prompt(item: dict[str, Any], template: str) -> str:
    # As in the original, the lettered options are appended to the unstripped question.
    question = item["question"] + "".join(
        f"\n{letter}. {choice}" for letter, choice in zip(_COT_LETTERS, _choices(item))
    )
    return template.format(course_name=item["course"], question=question)


def lexam_cot(language: LanguageCode | None, dataset: DatasetPolicy | None = None) -> Benchmark:
    """``LEXam_{EN,DE}_COT_4Choices`` for one language; ``language=None`` gives ``LEXam_XX_COT_4Choices``, which
    reproduces the original by prompting the questions of both languages in English."""
    template = _PROMPT_TEXTS[language or "en"].cot_template
    return ComposedBenchmark.compose(
        id=f"LEXam_{(language or 'xx').upper()}_COT_4Choices",
        kind=Generative(
            build_prompt=functools.partial(_cot_prompt, template=template),
            cue="",  # no assistant cue: the model continues into its own reasoning
            ground_truth=lambda item: _COT_LETTERS[item["gold"]],
            metrics=[AccuracyCompletion()],
        ),
        answer=ExtractFromCompletion(last_match(_COT_ANSWER_RE), max_tokens=_COT_MAX_TOKENS),
        sample_split="test",
        fewshot=NoFewShot(),
        dataset_policy=_lexam_dataset(dataset, language),
    )


# ---------------------------------------------------------------------------
# Loglikelihood tasks
# ---------------------------------------------------------------------------

# A numbered statement: a Roman numeral and a period at the start of a line, followed by the statement's text.
_STATEMENT_RE = re.compile(r"^\s*(?:i|ii|iii|iv|v|vi|vii|viii|ix)\.\s+(.+)$", re.MULTILINE)


@functools.cache
def _statements(question: str) -> frozenset[str]:
    """The texts of a question's numbered statements (cached: every draw compares against the whole pool)."""
    return frozenset(statement.strip() for statement in _STATEMENT_RE.findall(question))


@final
class _NoSharedStatement(FewShotSource):
    """Draws demonstrations from the eval split, skipping every item that shares a statement with the evaluated
    one. The evaluated item shares all of its statements with itself, so it is skipped too."""

    @override
    def resolve_count(self, num_fewshot: int) -> int:
        return num_fewshot

    @override
    def build_pool(self, dataset: Mapping[str, Any], *, sample_split: str, sample_rows: list[dict[str, Any]]) -> Pool:
        return sample_rows

    @override
    def draw(self, pool: Pool, *, item: dict[str, Any], count: int, rnd: random.Random) -> list[dict[str, Any]]:
        own = _statements(item["question"])
        candidates = [pool[i] for i in range(len(pool)) if own.isdisjoint(_statements(pool[i]["question"]))]
        return rnd.sample(candidates, count)

    @override
    def metadata(self, sample_split: str) -> dict[str, str]:
        return {"fewshot_split": sample_split}

    @override
    def documentation(self, sample_split: str) -> FewShotDoc:
        return FewShotDoc(split=sample_split, example_shots=1)


LoglikelihoodStyle = Literal["MC", "Cloze", "BPB"]
_STYLERS: dict[LoglikelihoodStyle, type[MCStyle] | type[ClozeStyle]] = {
    "MC": MCStyle,
    "Cloze": ClozeStyle,
    "BPB": BPBStyle,
}


def lexam_loglikelihood(
    language: LanguageCode, style: LoglikelihoodStyle, dataset: DatasetPolicy | None = None
) -> Benchmark:
    """``LEXam_{EN,DE}_{MC,Cloze,BPB}_4Choices``."""
    texts = _PROMPT_TEXTS[language]
    question_prefix, cue_text = question_cue_text(texts.language)
    preamble = texts.mc_preamble if style == "MC" else texts.cloze_preamble
    reader = LexamReader()
    styler = _STYLERS[style](question_prefix=question_prefix, cue_text=cue_text, initial_prompt=lambda _: preamble)
    return ComposedBenchmark.compose(
        id=f"LEXam_{language.upper()}_{style}_4Choices",
        kind=Choice(reader, styler),
        answer=PickFromCandidates(),
        sample_split="test",
        fewshot=FewShot(_NoSharedStatement(), ChoiceRenderer(reader, styler)),
        dataset_policy=_lexam_dataset(dataset, language),
    )


LEXAM_BENCHMARKS: list[Benchmark] = [
    lexam_cot(None),
    *(lexam_cot(language) for language in _PROMPT_TEXTS),
    *(lexam_loglikelihood(language, style) for style in _STYLERS for language in _PROMPT_TEXTS),
]
