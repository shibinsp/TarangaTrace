"""Pre-holdout negative controls and feature ablations.

These diagnostics are descriptive. They never inspect final-test prices, labels,
metrics or predictions and do not change the selected forecasting model.
"""
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .engine import _eligible, chronological_split
from .evaluation import CLASS_ORDER, metric_summary

# Fixed before any real data is supplied. A removed group's validation loss
# difference describes association, not the group's causal contribution.
ABLATION_GROUPS = {
    "momentum": ("ret_1", "ret_5", "acceleration", "ema_10_distance", "ema_20_distance"),
    "volatility": ("volatility_10",),
    "volume_context": ("volume_ratio", "bar_vwap_distance"),
    "candle_geometry": ("range_ratio", "body_ratio", "upper_wick_ratio", "lower_wick_ratio",
                        "breakout_strength", "breakdown_strength"),
    "time_of_day": ("time_sin", "time_cos"),
}


def _fit_logistic(train: pd.DataFrame, columns: Sequence[str], labels, seed: int):
    model = Pipeline([
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(random_state=seed, max_iter=1000, C=1.0,
                                           solver="lbfgs")),
    ])
    model.fit(train.loc[:, columns], labels)
    return model


def _three_class_probabilities(model, validation, columns):
    raw = model.predict_proba(validation.loc[:, columns])
    probabilities = np.full((len(validation), 3), 1e-12)
    for i, label in enumerate(model.classes_):
        probabilities[:, CLASS_ORDER.index(str(label))] = raw[:, i]
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def _volatility_experiment(train, validation, columns, label, seed):
    """Compare on identical rows using only earlier dates at the same stock/minute."""
    if "volatility_10" not in columns:
        return {"status": "volatility feature unavailable"}
    data = pd.concat([train.assign(development_train=True), validation.assign(development_train=False)],
                     ignore_index=True).sort_values(["timestamp", "symbol"])
    minute = data.timestamp.dt.hour * 60 + data.timestamp.dt.minute
    grouped = data.groupby([data.symbol, minute])["volatility_10"]
    prior = grouped.transform(lambda values: values.shift().rolling(20, min_periods=5).mean())
    data["relative_volatility"] = data.volatility_10 / prior.where(prior > 0)
    usable = data[np.isfinite(data.relative_volatility)]
    fit = usable[usable.development_train]
    score = usable[~usable.development_train]
    result = {"training_rows": len(fit), "validation_rows": len(score)}
    if fit[label].nunique() < 2 or score.empty:
        return {**result, "status": "insufficient comparable rows"}
    for name, inputs in (("reference", columns), ("candidate", (*columns, "relative_volatility"))):
        model = _fit_logistic(fit, inputs, fit[label], seed)
        metrics = metric_summary(score[label], _three_class_probabilities(model, score, inputs))
        result[name] = {key: metrics[key] for key in ("accuracy", "balanced_accuracy", "log_loss")}
    return {**result, "status": "computed"}


def validation_diagnostics(frame: pd.DataFrame, feature_columns: Sequence[str], horizon: int,
                           *, seed: int = 42, embargo_sessions: int = 1,
                           holdout_sessions: int | None = None, permutations: int = 20) -> dict:
    """Report same-row validation ablations and training-label permutation controls.

    Permutations occur within each training symbol/session, preserving each
    session's class counts while breaking its row-level predictor/target link.
    Validation outcomes remain untouched. This is not a formal independence test.
    """
    if type(permutations) is not int or permutations < 0:
        raise ValueError("permutations must be a nonnegative integer")
    if not feature_columns or len(set(feature_columns)) != len(feature_columns):
        raise ValueError("feature_columns must be nonempty and unique")
    if any(name.startswith(("y_", "future_", "target_")) for name in feature_columns):
        raise ValueError("Future or target columns cannot be diagnostic features")
    missing = set(feature_columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing diagnostic features: {sorted(missing)}")
    split = chronological_split(frame, horizon, embargo_sessions=embargo_sessions, holdout_sessions=holdout_sessions)
    train = _eligible(split.train, feature_columns)
    validation = _eligible(split.validation, feature_columns)
    if train.empty or validation.empty:
        return {"status": "insufficient eligible pre-holdout observations",
                "horizon_minutes": horizon, "train_rows": len(train),
                "validation_rows": len(validation)}
    label = f"y_{horizon}"
    if train[label].nunique() < 2:
        return {"status": "insufficient training classes",
                "horizon_minutes": horizon, "train_rows": len(train),
                "validation_rows": len(validation)}
    columns = tuple(feature_columns)
    actual = _fit_logistic(train, columns, train[label], seed)
    reference_loss = metric_summary(
        validation[label], _three_class_probabilities(actual, validation, columns))["log_loss"]
    ablations = {}
    for name, group in ABLATION_GROUPS.items():
        removed = tuple(value for value in group if value in columns)
        remaining = tuple(value for value in columns if value not in removed)
        if not removed or not remaining:
            continue
        model = _fit_logistic(train, remaining, train[label], seed)
        loss = metric_summary(validation[label], _three_class_probabilities(
            model, validation, remaining))["log_loss"]
        ablations[name] = {"removed_features": list(removed),
                           "validation_log_loss": loss,
                           "delta_vs_full": loss - reference_loss,
                           "validation_rows": len(validation)}
    rng = np.random.default_rng(seed)
    original = train[label].to_numpy(dtype=str)
    groups = list(train.groupby(["symbol", "session"], sort=True).indices.values())
    null_losses = []
    for _ in range(permutations):
        permuted = original.copy()
        for positions in groups:
            permuted[positions] = rng.permutation(original[positions])
        model = _fit_logistic(train, columns, permuted, seed)
        null_losses.append(metric_summary(validation[label], _three_class_probabilities(
            model, validation, columns))["log_loss"])
    return {
        "status": "computed", "scope": "TRAIN_AND_VALIDATION_ONLY",
        "horizon_minutes": horizon, "seed": seed, "permutations": permutations,
        "train_rows": len(train), "validation_rows": len(validation),
        "train_dates": split.metadata["date_assignment"]["train"],
        "validation_dates": split.metadata["date_assignment"]["validation"],
        "final_test_dates_excluded": split.metadata["date_assignment"]["test"],
        "full_feature_validation_log_loss": reference_loss,
        "relative_volatility_experiment": _volatility_experiment(train, validation, columns, label, seed),
        "ablations": ablations,
        "negative_control": {
            "method": "within-symbol/session training-label permutation; validation labels unchanged",
            "validation_log_loss_by_permutation": null_losses,
            "median_validation_log_loss": float(np.median(null_losses)) if null_losses else None,
        },
        "interpretation": "Exploratory pre-holdout diagnostics. Differences are not causal effects, "
                          "formal significance tests or evidence of market predictability.",
    }
