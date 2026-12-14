"""
Minerva-style MATH completion metric: exact_match and exact_match_flex.
"""

import logging

from eval_framework.llm.base import BaseLLM
from eval_framework.metrics.aggregators.aggregators import PassAtK
from eval_framework.metrics.base import Metric, MetricResult, MetricsAccumulator
from eval_framework.metrics.completion.minerva_math_utils import (
    extract_answers,
    is_equiv_hendrycks,
    is_equiv_minerva,
)
from eval_framework.shared.types import Completion

logger = logging.getLogger(__name__)


class MathMinervaCompletion(Metric[Completion], MetricsAccumulator[Completion]):
    """
    Minerva MATH: reports Exact Match and Exact Match (Flex).
    Uses raw_completion to extract multiple candidates; primary for exact_match,
    all candidates with both Minerva and Hendrycks equivalence for exact_match_flex.

    English Minerva extraction is the default. Subclasses select other
    final-answer styles by overriding ``COT_STYLE`` / ``RELAXED``.
    """

    _NAME = "Math Minerva Completion"
    AGGREGATORS = [PassAtK()]

    # Defaults; subclasses override these class attributes to define variants.
    COT_STYLE: str = "minerva"
    RELAXED: bool = False

    def names(self) -> list[tuple[str, str | None]]:
        return [(self._NAME, "Exact"), (self._NAME, "Exact Flex")]

    def display_name(self) -> str:
        return self._NAME

    def accumulator(self) -> MetricsAccumulator[Completion]:
        return self

    def __init__(
        self,
        use_cot: bool = True,
        cot_style: str | None = None,
        relaxed: bool | None = None,
    ) -> None:
        self.use_cot = use_cot
        self.cot_style = cot_style if cot_style is not None else self.COT_STYLE
        self.relaxed = relaxed if relaxed is not None else self.RELAXED

    def calculate(self, response: Completion, *, judge: BaseLLM | None = None) -> list[MetricResult]:
        gold = response.ground_truth
        if isinstance(gold, list):
            gold = gold[0] if gold else None
        assert gold, f"No ground truth available for {response.subject}_{response.result_id}"

        raw = response.raw_completion or response.completion
        all_candidates = extract_answers(
            raw,
            use_cot=self.use_cot,
            cot_style=self.cot_style,
            relaxed=self.relaxed,
        )
        # Grading can be killed by the pod's memory limit; the last line seen names the sample.
        logger.info("Grading %s_%s gold=%r candidates=%r", response.subject, response.result_id, gold, all_candidates)

        exact_match = 0.0
        if all_candidates:
            primary = all_candidates[0]
            if is_equiv_minerva(primary, gold):
                exact_match = 1.0

        exact_match_flex = float(
            any(
                is_equiv_minerva(candidate, gold) or is_equiv_hendrycks(candidate, gold) for candidate in all_candidates
            )
        )

        return [
            MetricResult(metric_name=f"{self._NAME}/Exact", value=exact_match, higher_is_better=True),
            MetricResult(metric_name=f"{self._NAME}/Exact Flex", value=exact_match_flex, higher_is_better=True),
        ]


class MathMinervaCompletionRelaxed(MathMinervaCompletion):
    """MathMinervaCompletion with relaxed=True by default (flexible final-answer matching)."""

    _NAME = "Math Minerva Completion Relaxed"
    RELAXED = True


class MathMinervaCompletionDE(MathMinervaCompletion):
    """MathMinervaCompletion with German final-answer extraction (``Finale Antwort: …``)."""

    _NAME = "Math Minerva Completion DE"
    COT_STYLE = "minerva_de"


class MathMinervaCompletionRelaxedDE(MathMinervaCompletionDE):
    """MathMinervaCompletionDE with relaxed=True by default."""

    _NAME = "Math Minerva Completion Relaxed DE"
    RELAXED = True


class MathMinervaCompletionFR(MathMinervaCompletion):
    """MathMinervaCompletion with French final-answer extraction (``Réponse finale : …``)."""

    _NAME = "Math Minerva Completion FR"
    COT_STYLE = "minerva_fr"


class MathMinervaCompletionRelaxedFR(MathMinervaCompletionFR):
    """MathMinervaCompletionFR with relaxed=True by default."""

    _NAME = "Math Minerva Completion Relaxed FR"
    RELAXED = True
