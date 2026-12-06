"""Fixed-class classification metrics with trading-session uncertainty blocks."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

CLASS_ORDER = ("DOWN", "FLAT", "UP")


def directional_metrics(directions, outcomes, eligible):
    """Score issued calls, counting FLAT outcomes as misses and gaps in coverage."""
    signals = np.asarray(directions)
    actual = np.asarray(outcomes)
    by_side = {}
    for side in ("UP", "DOWN"):
        mask = signals == side
        count = int(mask.sum())
        hits = int((actual[mask] == side).sum())
        by_side[side] = {"calls": count, "correct": hits, "hit_rate": hits / count if count else None}
    calls = sum(row["calls"] for row in by_side.values())
    correct = sum(row["correct"] for row in by_side.values())
    return {"calls": calls, "eligible": eligible, "correct": correct,
            "coverage": calls / eligible if eligible else None,
            "hit_rate": correct / calls if calls else None, "by_side": by_side}


def metric_summary(labels, probabilities, confidence_threshold: float = 0.55) -> dict:
    """Evaluate every eligible observation, including abstentions, in fixed class order."""
    y = np.asarray(labels, dtype=str)
    p = np.asarray(probabilities, dtype=float)
    if len(y) == 0:
        return {"observations": 0, "status": "no eligible observations"}
    if p.shape != (len(y), 3) or not np.isfinite(p).all():
        raise ValueError("Probabilities must be a finite N x 3 matrix.")
    if (p < 0).any() or not np.allclose(p.sum(axis=1), 1):
        raise ValueError("Probabilities must be nonnegative and sum to one.")
    if not set(y).issubset(CLASS_ORDER):
        raise ValueError("Unknown target class.")
    indices = np.array([CLASS_ORDER.index(value) for value in y])
    pred = np.array(CLASS_ORDER)[p.argmax(axis=1)]
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=list(CLASS_ORDER), zero_division=0
    )
    confidence = p.max(axis=1)
    covered = confidence >= confidence_threshold
    correct = y == pred
    bins = []
    for lower, upper in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
        mask = (confidence >= lower) & ((confidence < upper) if upper < 1 else (confidence <= upper))
        bins.append({"lower": float(lower), "upper": float(upper), "count": int(mask.sum()),
                     "mean_confidence": float(confidence[mask].mean()) if mask.any() else None,
                     "accuracy": float(correct[mask].mean()) if mask.any() else None})
    ece = sum(item["count"] / len(y) * abs(item["mean_confidence"] - item["accuracy"])
              for item in bins if item["count"])
    present = support > 0
    return {
        "observations": len(y), "class_order": list(CLASS_ORDER),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(recall[present].mean()),
        "precision_macro": float(precision.mean()), "recall_macro": float(recall.mean()),
        "f1_macro": float(f1.mean()),
        "log_loss": float(-np.log(np.clip(p[np.arange(len(y)), indices], 1e-15, 1)).mean()),
        "brier_multiclass": float(np.square(p - np.eye(3)[indices]).sum(axis=1).mean()),
        "confusion_matrix": confusion_matrix(y, pred, labels=list(CLASS_ORDER)).tolist(),
        "per_class": {label: {"precision": float(precision[i]), "recall": float(recall[i]),
                              "f1": float(f1[i]), "support": int(support[i])}
                      for i, label in enumerate(CLASS_ORDER)},
        "confidence_threshold": confidence_threshold, "coverage": float(covered.mean()),
        "abstention_rate": float(1 - covered.mean()),
        "covered_accuracy": float(correct[covered].mean()) if covered.any() else None,
        "calibration_bins": bins, "expected_calibration_error": float(ece),
    }


def session_bootstrap(labels, probabilities, sessions, *, seed=42, samples=200,
                      comparator_probabilities=None, baseline_predictions=None, min_sessions=5) -> dict:
    """Resample whole dates, retaining same-date observations across every symbol.

    Intervals describe this held-out sample, not live trading feasibility. Five blocks
    is a minimal computational gate, not a guarantee of inferential reliability.
    """
    y = np.asarray(labels, dtype=str)
    p = np.asarray(probabilities, dtype=float)
    dates = np.asarray(sessions, dtype=str)
    unique = np.unique(dates)
    if len(unique) < min_sessions or samples < 2:
        return {"status": "insufficient session blocks", "session_blocks": len(unique),
                "minimum_sessions": min_sessions, "intervals": None}
    truth = np.array([CLASS_ORDER.index(v) for v in y])
    correct = (p.argmax(axis=1) == truth).astype(float)
    loss = -np.log(np.clip(p[np.arange(len(y)), truth], 1e-15, 1))
    comparison = None
    if comparator_probabilities is not None:
        cp = np.asarray(comparator_probabilities)
        comparison = -np.log(np.clip(cp[np.arange(len(y)), truth], 1e-15, 1)) - loss
    # All metrics are row-weighted. Aggregate once per date so longer research
    # runs can resample paired stock/session observations without copying bars.
    day = np.searchsorted(unique, dates)
    sizes = np.bincount(day)
    totals = {"accuracy": np.bincount(day, weights=correct),
              "log_loss": np.bincount(day, weights=loss)}
    if comparison is not None:
        totals["log_loss_improvement_over_frequency"] = np.bincount(day, weights=comparison)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(unique), size=(samples, len(unique)))
    observations = sizes[draws].sum(axis=1)
    results = {name: counts[draws].sum(axis=1) / observations for name, counts in totals.items()}
    if baseline_predictions:
        baseline_scores = []
        for predicted in baseline_predictions.values():
            hits = np.bincount(day, weights=np.asarray(predicted) == truth)
            baseline_scores.append(hits[draws].sum(axis=1) / observations)
        results["accuracy_gain_over_best_baseline"] = results["accuracy"] - np.max(baseline_scores, axis=0)
    return {"status": "computed", "session_blocks": len(unique), "samples": samples, "seed": seed,
            "method": "95% percentile trading-session block bootstrap; stocks share date blocks",
            "caution": "Few dates, serial dependence and regime changes can make intervals unstable.",
            "intervals": {name: {"lower": float(np.quantile(values, 0.025)),
                                 "upper": float(np.quantile(values, 0.975))}
                          for name, values in results.items()}}


def evaluate_groups(frame: pd.DataFrame, probabilities, label_column: str,
                    confidence_threshold: float) -> dict:
    result = {}
    for column in ("symbol", "session"):
        result[f"per_{column}"] = {
            str(value): metric_summary(frame.iloc[positions][label_column],
                                       probabilities[positions], confidence_threshold)
            for value, positions in frame.groupby(column, sort=True).indices.items()
        }
    return result
