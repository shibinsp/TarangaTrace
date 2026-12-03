"""Chronological, train-only fitted forecasting models for the BAR prototype."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..movement import movement_sign
from .evaluation import CLASS_ORDER, evaluate_groups, metric_summary, session_bootstrap

MODEL_NAMES = ("majority", "frequency", "persistence", "no_change", "logistic_regression")


@dataclass
class SessionSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    metadata: dict


def chronological_split(frame: pd.DataFrame, horizon: int, *, embargo_sessions: int = 1,
                        holdout_sessions: int | None = None, train_fraction: float = 0.6, validation_fraction: float = 0.2) -> SessionSplit:
    """Split the union of dates across symbols; purge incomplete/cross-date labels.

    Date assignment never depends on labels, prices, feature values or symbol order.
    Embargo drops the last configured dates from train and validation, before the
    next partition starts. Target windows must end on their originating session.
    """
    if horizon not in (1, 5):
        raise ValueError("Supported BAR horizons are 1 and 5 minutes.")
    if embargo_sessions < 0 or int(embargo_sessions) != embargo_sessions:
        raise ValueError("embargo_sessions must be a nonnegative integer.")
    if not (0 < train_fraction < 1 and 0 < validation_fraction < 1 and train_fraction + validation_fraction < 1):
        raise ValueError("Split fractions must leave nonempty train, validation and test fractions.")
    required = {"session", "timestamp", "symbol", f"y_{horizon}", f"target_time_{horizon}"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing split columns: {sorted(missing)}")
    sessions = sorted(frame["session"].dropna().astype(str).unique())
    n_train = int(len(sessions) * train_fraction)
    n_val = int(len(sessions) * validation_fraction)
    if holdout_sessions is not None:
        if type(holdout_sessions) is not int or not 0 < holdout_sessions < len(sessions):
            raise ValueError("Insufficient sessions or invalid holdout_sessions for fixed holdout.")
        development = len(sessions) - holdout_sessions
        n_train = int(development * (train_fraction / (train_fraction + validation_fraction)))
        n_val = development - n_train
    raw = {"train": sessions[:n_train], "validation": sessions[n_train:n_train + n_val],
           "test": sessions[n_train + n_val:]}
    assigned = {key: dates[:-embargo_sessions] if embargo_sessions and key != "test" else dates
                for key, dates in raw.items()}
    if any(not dates for dates in assigned.values()):
        raise ValueError("Insufficient sessions for chronological train/validation/test and configured embargo.")
    partitions = {}
    counts = {}
    for key, dates in assigned.items():
        part = frame.loc[frame["session"].astype(str).isin(dates)].copy()
        targets = pd.to_datetime(part[f"target_time_{horizon}"], utc=True).dt.tz_convert("Asia/Kolkata")
        timestamps = pd.to_datetime(part["timestamp"], utc=True).dt.tz_convert("Asia/Kolkata")
        target_sessions = targets.dt.strftime("%Y-%m-%d")
        keep = (part[f"y_{horizon}"].isin(CLASS_ORDER) & targets.notna()
                & target_sessions.eq(part["session"].astype(str)) & target_sessions.isin(dates)
                & (targets == timestamps + pd.Timedelta(minutes=horizon)))
        counts[key] = {"before_label_purge": len(part), "after_label_purge": int(keep.sum()),
                       "purged_labels": int((~keep).sum())}
        partitions[key] = part.loc[keep].sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    return SessionSplit(**partitions, metadata={
        "date_assignment": assigned, "raw_date_assignment": raw,
        "embargo_sessions": embargo_sessions,
        "embargo_dates": {key: [d for d in raw[key] if d not in assigned[key]] for key in ("train", "validation")},
        "label_counts": counts, "total_sessions": len(sessions),
        "split_policy": "Shared chronological session dates across stocks; same-session exact-horizon labels only",
    })


@dataclass
class FittedModel:
    feature_columns: tuple[str, ...]
    horizon: int
    seed: int
    confidence_threshold: float
    movement_threshold_bps: float
    training_probabilities: np.ndarray
    estimator: Pipeline | None
    selected_name: str
    training_digest: str
    data_mode: str = "UNKNOWN"

    @property
    def fingerprint(self) -> str:
        payload = {"schema": "tarangatrace-v1", "data_mode": self.data_mode, "features": self.feature_columns,
                   "horizon": self.horizon, "seed": self.seed,
                   "confidence_threshold": self.confidence_threshold,
                   "movement_threshold_bps": self.movement_threshold_bps,
                   "selected_name": self.selected_name, "training_digest": self.training_digest,
                   "priors": self.training_probabilities.tolist()}
        if self.estimator is not None:
            scaler = self.estimator.named_steps["scale"]
            clf = self.estimator.named_steps["classifier"]
            payload["estimator"] = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                                    "classes": clf.classes_.tolist(), "coef": clf.coef_.tolist(),
                                    "intercept": clf.intercept_.tolist()}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]

    def probabilities(self, frame: pd.DataFrame, name: str | None = None) -> np.ndarray:
        name = name or self.selected_name
        if name not in MODEL_NAMES:
            raise ValueError(f"Unknown model: {name}")
        n = len(frame)
        if name == "frequency" or (name == "logistic_regression" and self.estimator is None):
            return np.tile(self.training_probabilities, (n, 1))
        if name == "logistic_regression":
            raw = self.estimator.predict_proba(frame.loc[:, self.feature_columns])
            p = np.full((n, 3), 1e-12)
            for i, label in enumerate(self.estimator.classes_):
                p[:, CLASS_ORDER.index(str(label))] = raw[:, i]
            return p / p.sum(axis=1, keepdims=True)
        if name == "majority":
            indices = np.repeat(self.training_probabilities.argmax(), n)
        elif name == "no_change":
            indices = np.repeat(CLASS_ORDER.index("FLAT"), n)
        else:
            returns = frame["ret_1"].to_numpy(dtype=float)
            indices = movement_sign(returns, self.movement_threshold_bps) + 1
        p = np.full((n, 3), 1e-12)
        p[np.arange(n), indices] = 1 - 2e-12
        return p

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return explicit abstentions for nonfinite feature rows; never infer missing data."""
        missing = set(self.feature_columns).union({"symbol", "timestamp", "session", "close", "ret_1"}) - set(frame.columns)
        if missing:
            raise ValueError(f"Missing prediction columns: {sorted(missing)}")
        out = frame.loc[:, ["symbol", "timestamp", "session", "close"]].copy().reset_index(drop=True)
        out.rename(columns={"close": "current_price"}, inplace=True)
        required = list(dict.fromkeys([*self.feature_columns, "ret_1", "close"]))
        valid = np.isfinite(frame[required].to_numpy(dtype=float)).all(axis=1) & (frame["close"].to_numpy() > 0)
        if "data_quality_status" in frame:
            valid &= frame["data_quality_status"].astype(str).str.upper().isin(["VALID", "OK"]).to_numpy()
        if "is_stale" in frame:
            valid &= ~frame["is_stale"].fillna(True).to_numpy(dtype=bool)
        p = np.full((len(frame), 3), 1 / 3)
        if valid.any():
            p[valid] = self.probabilities(frame.loc[valid])
        for i, label in enumerate(CLASS_ORDER):
            out[f"p_{label.lower()}"] = p[:, i]
        out["predicted_direction"] = np.array(CLASS_ORDER)[p.argmax(axis=1)]
        out["confidence"] = p.max(axis=1)
        out["direction"] = np.where(valid & (out["confidence"] >= self.confidence_threshold),
                                    out["predicted_direction"], "ABSTAIN")
        out["data_quality_status"] = np.where(valid, "VALID", "INVALID_OR_STALE")
        out["abstention_reason"] = np.where(~valid, "invalid_or_stale_data",
                                            np.where(out["direction"] == "ABSTAIN", "insufficient_confidence", ""))
        out["horizon_minutes"] = self.horizon
        out["model_version"] = self.fingerprint
        out["model_name"] = self.selected_name
        out["data_mode"] = self.data_mode
        out["detected_pattern"] = frame["detected_pattern"].to_numpy() if "detected_pattern" in frame else "not_assigned"
        return out


@dataclass
class ExperimentResult:
    model: FittedModel
    predictions: pd.DataFrame
    report: dict


def _eligible(frame: pd.DataFrame, feature_columns: Sequence[str]) -> pd.DataFrame:
    required = list(dict.fromkeys([*feature_columns, "ret_1", "close"]))
    valid = np.isfinite(frame[required].to_numpy(dtype=float)).all(axis=1)
    valid &= frame["close"].to_numpy() > 0
    if "data_quality_status" in frame:
        valid &= frame["data_quality_status"].astype(str).str.upper().isin(["VALID", "OK"]).to_numpy()
    if "is_stale" in frame:
        valid &= ~frame["is_stale"].fillna(True).to_numpy(dtype=bool)
    return frame.loc[valid].reset_index(drop=True)


def train_and_evaluate(frame: pd.DataFrame, feature_columns: Sequence[str], horizon: int = 1,
                       *, seed: int = 42, confidence_threshold: float = 0.55,
                       movement_threshold_bps: float = 5.0, embargo_sessions: int = 1,
                       holdout_sessions: int | None = None, bootstrap_samples: int = 200, data_mode: str = "UNKNOWN",
                       freeze_callback=None) -> ExperimentResult:
    """Select by validation log loss, freeze, then evaluate an untouched date holdout.

    The confidence and movement thresholds are inputs fixed before this call; they
    are never optimized against the test set. No retraining on validation is done.
    """
    if not feature_columns or len(set(feature_columns)) != len(feature_columns):
        raise ValueError("An explicit nonempty unique feature list is required.")
    if any(c.startswith(("y_", "target_", "future_")) for c in feature_columns):
        raise ValueError("Target and future columns cannot be training features.")
    if not (0 <= confidence_threshold <= 1):
        raise ValueError("confidence_threshold must be between 0 and 1.")
    if not np.isfinite(movement_threshold_bps) or movement_threshold_bps < 0:
        raise ValueError("movement_threshold_bps must be finite and nonnegative.")
    missing = set(feature_columns).union({"ret_1", "close"}) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing feature columns: {sorted(missing)}")
    split = chronological_split(frame, horizon, embargo_sessions=embargo_sessions, holdout_sessions=holdout_sessions)
    train, validation, test = [_eligible(getattr(split, name), feature_columns)
                               for name in ("train", "validation", "test")]
    if any(part.empty for part in (train, validation, test)):
        raise ValueError("No eligible feature/label rows in a split after warmup and purging.")
    label = f"y_{horizon}"
    counts = train[label].value_counts()
    priors = np.array([counts.get(c, 0) for c in CLASS_ORDER], dtype=float) + 1.0
    priors /= priors.sum()
    estimator = None
    if train[label].nunique() > 1:
        estimator = Pipeline([("scale", StandardScaler()), ("classifier", LogisticRegression(
            random_state=seed, max_iter=1000, C=1.0, solver="lbfgs"))])
        estimator.fit(train.loc[:, feature_columns], train[label])
    digest_cols = list(dict.fromkeys(["timestamp", "symbol", *feature_columns, "ret_1", label]))
    training_digest = hashlib.sha256(pd.util.hash_pandas_object(train[digest_cols], index=False).values.tobytes()).hexdigest()
    model = FittedModel(tuple(feature_columns), horizon, seed, confidence_threshold,
                        movement_threshold_bps, priors, estimator, "frequency", training_digest, data_mode)
    validation_metrics = {name: metric_summary(validation[label], model.probabilities(validation, name), confidence_threshold)
                          for name in MODEL_NAMES}
    # Ties prefer simple calibrated frequency probabilities over fitted complexity.
    preference = ("frequency", "majority", "persistence", "no_change", "logistic_regression")
    model.selected_name = min(preference, key=lambda name: validation_metrics[name]["log_loss"])
    frozen_fingerprint = model.fingerprint
    if freeze_callback is not None:
        freeze_callback(model, {"model_version": frozen_fingerprint, "selected_model": model.selected_name,
                                "horizon_minutes": horizon, "validation": validation_metrics,
                                "split": split.metadata, "features": list(feature_columns),
                                "status": "FROZEN_BEFORE_TEST_PREDICTIONS"})
        if model.fingerprint != frozen_fingerprint:
            raise RuntimeError("Freeze callback must not mutate the fitted model.")
    test_probabilities = {name: model.probabilities(test, name) for name in MODEL_NAMES}
    test_metrics = {name: metric_summary(test[label], p, confidence_threshold) for name, p in test_probabilities.items()}
    selected_p = test_probabilities[model.selected_name]
    predictions = model.predict(test)
    predictions["actual_direction"] = test[label].to_numpy()
    predictions["target_timestamp"] = test[f"target_time_{horizon}"].to_numpy()
    if model.fingerprint != frozen_fingerprint:
        raise RuntimeError("Model changed during holdout evaluation.")
    calls = predictions[predictions["direction"].isin(("UP", "DOWN"))]
    correct_calls = int(calls["direction"].eq(calls["actual_direction"]).sum())
    report = {
        "directional_signals": {"calls": len(calls), "eligible": len(predictions), "correct": correct_calls,
                                "coverage": len(calls) / len(predictions),
                                "hit_rate": correct_calls / len(calls) if len(calls) else None},
        "horizon_minutes": horizon, "data_mode": data_mode, "seed": seed,
        "model_version": frozen_fingerprint, "selected_model": model.selected_name,
        "selection_criterion": "Lowest validation multiclass log loss; fixed preference order for exact ties",
        "class_order": list(CLASS_ORDER), "features": list(feature_columns),
        "movement_threshold_bps": movement_threshold_bps, "confidence_threshold": confidence_threshold,
        "training_class_counts": {c: int(counts.get(c, 0)) for c in CLASS_ORDER},
        "logistic_status": "fitted" if estimator is not None else "single training class: uses smoothed frequency fallback",
        "split": split.metadata,
        "eligible_rows": {name: len(part) for name, part in zip(("train", "validation", "test"), (train, validation, test))},
        "validation": validation_metrics, "test": test_metrics,
        "selected_test": test_metrics[model.selected_name],
        "bootstrap": session_bootstrap(test[label], selected_p, test["session"], seed=seed,
                                       samples=bootstrap_samples, comparator_probabilities=test_probabilities["frequency"],
                                       baseline_predictions={name: p.argmax(axis=1) for name, p in test_probabilities.items()
                                                             if name != "logistic_regression"}),
        "validation_status": "DEMONSTRATION_ONLY" if data_mode.upper() == "SYNTHETIC" or split.metadata["total_sessions"] < 30
                             else "EMPIRICAL_RESEARCH_ONLY",
        "metric_notes": ["All models use identical finite-feature observations.",
                         "Macro metrics include all three classes; balanced accuracy averages classes present in truth.",
                         "Multiclass Brier is the mean sum of squared class-probability errors (range 0 to 2).",
                         "Majority, persistence and no-change probabilities are nearly deterministic (epsilon 1e-12).",
                         "Class-frequency baseline uses training-only additive-one smoothing.",
                         "Classification metrics include low-confidence forecasts; coverage separately describes issued signals."],
        "limitations": ["Synthetic data cannot establish a market advantage.",
                        "BAR forecasts cannot resolve sub-minute price discovery or institution identity.",
                        "Bootstrap intervals do not by themselves demonstrate economic or trading feasibility.",
                        "Probability calibration is measured but no calibration model is fitted."],
        **evaluate_groups(test, selected_p, label, confidence_threshold),
    }
    return ExperimentResult(model, predictions, report)


def walk_forward_evaluate(frame: pd.DataFrame, feature_columns: Sequence[str], horizon: int = 1,
                          *, seed: int = 42, confidence_threshold: float = 0.55,
                          movement_threshold_bps: float = 5.0, embargo_sessions: int = 1,
                          holdout_sessions: int | None = None, folds: int = 3, evaluation_sessions: int = 2,
                          validation_sessions: int = 2, data_mode: str = "UNKNOWN") -> dict:
    """Expanding-window validation restricted to the outer experiment's pre-test dates.

    Each fold fits training-only scaling and models, uses a separate validation
    block for selection, then evaluates a disjoint forward block. All final holdout
    dates remain excluded. These are research diagnostics, not a new tuning loop.
    """
    if any(isinstance(v, bool) or int(v) != v or v < 1 for v in (folds, evaluation_sessions, validation_sessions)):
        raise ValueError("Fold counts and block lengths must be positive integers.")
    outer = chronological_split(frame, horizon, embargo_sessions=embargo_sessions, holdout_sessions=holdout_sessions)
    holdout = outer.metadata["date_assignment"]["test"]
    dates = sorted(str(day) for day in frame["session"].unique() if str(day) < holdout[0])
    results = []
    label = f"y_{horizon}"
    for fold in range(folds):
        evaluation_start = len(dates) - (folds - fold) * evaluation_sessions
        validation_end = evaluation_start - embargo_sessions
        validation_start = validation_end - validation_sessions
        train_end = validation_start - embargo_sessions
        if train_end < 3:
            return {"status": "insufficient pre-holdout sessions", "folds": [],
                    "excluded_final_holdout_dates": holdout}
        assigned = {"train": dates[:train_end], "validation": dates[validation_start:validation_end],
                    "evaluation": dates[evaluation_start:evaluation_start + evaluation_sessions]}
        parts = {}
        for name, days in assigned.items():
            part = frame.loc[frame["session"].astype(str).isin(days)].copy()
            target = pd.to_datetime(part[f"target_time_{horizon}"], utc=True).dt.tz_convert("Asia/Kolkata")
            timestamp = pd.to_datetime(part["timestamp"], utc=True).dt.tz_convert("Asia/Kolkata")
            keep = part[label].isin(CLASS_ORDER) & target.dt.strftime("%Y-%m-%d").eq(part["session"].astype(str))
            keep &= target.eq(timestamp + pd.Timedelta(minutes=horizon))
            parts[name] = _eligible(part.loc[keep].sort_values(["timestamp", "symbol"]), feature_columns)
        train, validation, evaluation = [parts[name] for name in ("train", "validation", "evaluation")]
        if any(part.empty for part in parts.values()):
            return {"status": "insufficient eligible pre-holdout observations", "folds": [],
                    "excluded_final_holdout_dates": holdout}
        counts = train[label].value_counts()
        priors = np.array([counts.get(c, 0) for c in CLASS_ORDER], dtype=float) + 1
        priors /= priors.sum()
        estimator = None
        if train[label].nunique() > 1:
            estimator = Pipeline([("scale", StandardScaler()), ("classifier", LogisticRegression(
                random_state=seed, max_iter=1000, C=1.0, solver="lbfgs"))])
            estimator.fit(train.loc[:, feature_columns], train[label])
        digest_cols = list(dict.fromkeys(["timestamp", "symbol", *feature_columns, "ret_1", label]))
        digest = hashlib.sha256(pd.util.hash_pandas_object(train[digest_cols], index=False).values.tobytes()).hexdigest()
        model = FittedModel(tuple(feature_columns), horizon, seed, confidence_threshold,
                            movement_threshold_bps, priors, estimator, "frequency", digest, data_mode)
        preference = ("frequency", "majority", "persistence", "no_change", "logistic_regression")
        validation_metrics = {name: metric_summary(validation[label], model.probabilities(validation, name), confidence_threshold)
                              for name in preference}
        model.selected_name = min(preference, key=lambda name: validation_metrics[name]["log_loss"])
        probabilities = {name: model.probabilities(evaluation, name) for name in MODEL_NAMES}
        metrics = {name: metric_summary(evaluation[label], p, confidence_threshold) for name, p in probabilities.items()}
        results.append({"fold": fold + 1, "dates": assigned, "model_version": model.fingerprint,
                        "selected_model": model.selected_name, "validation": validation_metrics,
                        "evaluation": metrics, "eligible_rows": {name: len(part) for name, part in parts.items()},
                        **evaluate_groups(evaluation, probabilities[model.selected_name], label, confidence_threshold)})
    return {"status": "computed", "method": "Expanding training, separate validation, disjoint forward evaluation blocks",
            "data_mode": data_mode, "folds": results, "excluded_final_holdout_dates": holdout,
            "limitations": ["Pre-holdout diagnostic only; no final-test retuning.",
                            "Synthetic results cannot demonstrate a market advantage."]}
