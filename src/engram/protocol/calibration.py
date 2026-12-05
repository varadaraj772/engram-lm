"""Confidence calibration and abstention outcome tracking."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, Field

CalibrationOutcome = Literal[
    "correct_answer",
    "incorrect_answer",
    "correct_abstention",
    "incorrect_abstention",
    "false_confidence",
]


def calibrate_confidence(raw_confidence: float, temperature: float = 1.5) -> float:
    """Apply logit temperature scaling to soften overconfident raw token probabilities."""
    p = min(1.0 - 1e-6, max(1e-6, raw_confidence))
    logit = math.log(p / (1.0 - p))
    scaled = 1.0 / (1.0 + math.exp(-logit / max(0.1, temperature)))
    return round(min(1.0, max(0.0, scaled)), 4)


class CalibrationObservation(BaseModel):
    """Single evaluated prediction with raw/calibrated confidence and outcome."""

    question: str
    raw_confidence: float = Field(ge=0.0, le=1.0)
    calibrated_confidence: float = Field(ge=0.0, le=1.0)
    outcome: CalibrationOutcome


class CalibrationTrackMetrics(BaseModel):
    """Calibration metrics for a single prediction regime (answered vs. abstained)."""

    count: int
    positive_class: str
    expected_calibration_error: float
    brier_score: float
    auroc: float | None = None


class CalibrationSummary(BaseModel):
    """Aggregated calibration and abstention metrics."""

    total: int
    correct_answers: int
    incorrect_answers: int
    correct_abstentions: int
    incorrect_abstentions: int
    false_confidence: int
    expected_calibration_error: float
    brier_score: float = 0.0
    auroc: float | None = None
    answer_calibration: CalibrationTrackMetrics | None = None
    abstention_calibration: CalibrationTrackMetrics | None = None


def _compute_track_metrics(
    items: list[tuple[float, bool]],
    positive_class: str,
    num_bins: int = 5,
) -> CalibrationTrackMetrics:
    """Compute ECE, Brier score, and AUROC for `(confidence, is_positive)` pairs."""
    n = len(items)
    if n == 0:
        return CalibrationTrackMetrics(
            count=0,
            positive_class=positive_class,
            expected_calibration_error=0.0,
            brier_score=0.0,
            auroc=None,
        )

    bins = max(1, num_bins)
    ece = 0.0
    for b in range(bins):
        low = b / bins
        high = (b + 1) / bins
        bucket = [
            (conf, y)
            for conf, y in items
            if (low <= conf < high) or (b == bins - 1 and conf == 1.0)
        ]
        if not bucket:
            continue
        avg_conf = sum(conf for conf, _ in bucket) / len(bucket)
        acc = sum(1 for _, y in bucket if y) / len(bucket)
        ece += (len(bucket) / n) * abs(acc - avg_conf)

    brier = sum((conf - (1.0 if y else 0.0)) ** 2 for conf, y in items) / n

    positives = [conf for conf, y in items if y]
    negatives = [conf for conf, y in items if not y]
    auroc: float | None = None
    if positives and negatives:
        wins = 0.0
        for pos in positives:
            for neg in negatives:
                if pos > neg:
                    wins += 1.0
                elif pos == neg:
                    wins += 0.5
        auroc = round(wins / (len(positives) * len(negatives)), 4)

    return CalibrationTrackMetrics(
        count=n,
        positive_class=positive_class,
        expected_calibration_error=round(ece, 4),
        brier_score=round(brier, 4),
        auroc=auroc,
    )


class CalibrationTracker:
    """Tracks answer vs. abstention outcomes and computes Expected Calibration Error (ECE)."""

    def __init__(self, confidence_threshold: float = 0.55, temperature: float = 1.5) -> None:
        self._threshold = confidence_threshold
        self._temperature = temperature
        self._observations: list[CalibrationObservation] = []

    def record(
        self,
        question: str,
        raw_confidence: float,
        is_correct: bool,
        abstained: bool,
        expected_abstention: bool,
    ) -> CalibrationObservation:
        """Classify and record a single prediction outcome."""
        cal_conf = calibrate_confidence(raw_confidence, temperature=self._temperature)
        if expected_abstention:
            outcome: CalibrationOutcome = (
                "correct_abstention" if abstained else "false_confidence"
            )
        elif abstained:
            outcome = "incorrect_abstention"
        elif is_correct:
            outcome = "correct_answer"
        elif cal_conf >= self._threshold:
            outcome = "false_confidence"
        else:
            outcome = "incorrect_answer"

        obs = CalibrationObservation(
            question=question,
            raw_confidence=raw_confidence,
            calibrated_confidence=cal_conf,
            outcome=outcome,
        )
        self._observations.append(obs)
        return obs

    def summarize(self, num_bins: int = 5) -> CalibrationSummary:
        """Compute outcome counts and binned Expected Calibration Error (ECE)."""
        counts = {
            "correct_answer": 0,
            "incorrect_answer": 0,
            "correct_abstention": 0,
            "incorrect_abstention": 0,
            "false_confidence": 0,
        }
        for obs in self._observations:
            counts[obs.outcome] += 1

        total = len(self._observations)
        if total == 0:
            empty_ans = _compute_track_metrics([], "correct_answer", num_bins=num_bins)
            empty_abs = _compute_track_metrics([], "correct_abstention", num_bins=num_bins)
            return CalibrationSummary(
                total=0,
                correct_answers=0,
                incorrect_answers=0,
                correct_abstentions=0,
                incorrect_abstentions=0,
                false_confidence=0,
                expected_calibration_error=0.0,
                brier_score=0.0,
                auroc=None,
                answer_calibration=empty_ans,
                abstention_calibration=empty_abs,
            )

        answered_items: list[tuple[float, bool]] = []
        abstained_items: list[tuple[float, bool]] = []
        for obs in self._observations:
            if obs.outcome in ("correct_abstention", "incorrect_abstention"):
                abstained_items.append(
                    (obs.calibrated_confidence, obs.outcome == "correct_abstention")
                )
            else:
                answered_items.append(
                    (obs.calibrated_confidence, obs.outcome == "correct_answer")
                )

        ans_metrics = _compute_track_metrics(
            answered_items, positive_class="correct_answer", num_bins=num_bins
        )
        abs_metrics = _compute_track_metrics(
            abstained_items, positive_class="correct_abstention", num_bins=num_bins
        )

        primary = ans_metrics if ans_metrics.count > 0 else abs_metrics
        return CalibrationSummary(
            total=total,
            correct_answers=counts["correct_answer"],
            incorrect_answers=counts["incorrect_answer"],
            correct_abstentions=counts["correct_abstention"],
            incorrect_abstentions=counts["incorrect_abstention"],
            false_confidence=counts["false_confidence"],
            expected_calibration_error=primary.expected_calibration_error,
            brier_score=primary.brier_score,
            auroc=primary.auroc,
            answer_calibration=ans_metrics,
            abstention_calibration=abs_metrics,
        )
