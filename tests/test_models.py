import numpy as np
import pandas as pd
import pytest

from tarangatrace.models import (
    CLASS_ORDER,
    chronological_split,
    metric_summary,
    train_and_evaluate,
    walk_forward_evaluate,
)


def prepared_data(sessions=30, one_class=False):
    rows = []
    rng = np.random.default_rng(17)
    for day in pd.bdate_range("2025-01-01", periods=sessions):
        stamps = pd.date_range(f"{day.date()} 09:16", periods=20, freq="min", tz="Asia/Kolkata")
        for symbol in ("RELIANCE", "INFY"):
            for index, stamp in enumerate(stamps):
                feature = rng.normal()
                label = "UP" if one_class else CLASS_ORDER[index % 3]
                rows.append({"symbol": symbol, "timestamp": stamp, "session": str(day.date()),
                             "close": 100 + index, "ret_1": feature / 1000, "feature": feature,
                             "y_1": label if index < 19 else None,
                             "y_5": label if index < 15 else None,
                             "target_time_1": stamp + pd.Timedelta(minutes=1) if index < 19 else pd.NaT,
                             "target_time_5": stamp + pd.Timedelta(minutes=5) if index < 15 else pd.NaT})
    return pd.DataFrame(rows)


def test_shared_chronological_dates_embargo_and_label_purge():
    frame = prepared_data()
    split = chronological_split(frame, 5)
    assert len(split.metadata["date_assignment"]["train"]) == 17
    assert len(split.metadata["date_assignment"]["validation"]) == 5
    assert len(split.metadata["date_assignment"]["test"]) == 6
    assert split.train["timestamp"].max() < split.validation["timestamp"].min()
    assert split.validation["timestamp"].max() < split.test["timestamp"].min()
    assert set(split.train["session"]).isdisjoint(split.test["session"])
    assert split.train.groupby("symbol")["session"].nunique().eq(17).all()
    assert split.metadata["label_counts"]["train"]["purged_labels"] == 17 * 2 * 5


def test_cross_session_and_wrong_horizon_labels_purged():
    frame = prepared_data()
    frame.loc[0, "target_time_1"] += pd.Timedelta(days=1)
    frame.loc[1, "target_time_1"] += pd.Timedelta(minutes=2)
    split = chronological_split(frame, 1)
    first_symbol = split.train[split.train["symbol"] == frame.iloc[0]["symbol"]]
    assert frame.iloc[0]["timestamp"] not in set(first_symbol["timestamp"])
    assert frame.iloc[1]["timestamp"] not in set(first_symbol["timestamp"])


def test_test_mutation_cannot_change_training_scaler_or_fingerprint():
    frame = prepared_data()
    first = train_and_evaluate(frame, ["feature", "ret_1"], data_mode="SYNTHETIC", bootstrap_samples=20)
    dates = first.report["split"]["date_assignment"]["test"]
    altered = frame.copy()
    test_mask = altered["session"].isin(dates)
    altered.loc[test_mask, ["feature", "ret_1"]] = 999
    altered.loc[test_mask, "y_1"] = "DOWN"
    second = train_and_evaluate(altered, ["feature", "ret_1"], data_mode="SYNTHETIC", bootstrap_samples=20)
    assert first.model.fingerprint == second.model.fingerprint
    assert first.report["selected_model"] == second.report["selected_model"]
    np.testing.assert_allclose(first.model.estimator.named_steps["scale"].mean_,
                               second.model.estimator.named_steps["scale"].mean_)
    train_days = first.report["split"]["date_assignment"]["train"]
    train = frame[frame["session"].isin(train_days) & frame["y_1"].notna()]
    np.testing.assert_allclose(first.model.estimator.named_steps["scale"].mean_, train[["feature", "ret_1"]].mean())


def test_reproducible_and_identical_baseline_observations():
    frame = prepared_data()
    frame.loc[frame.index % 13 == 0, "feature"] = np.nan
    a = train_and_evaluate(frame, ["feature", "ret_1"], bootstrap_samples=10)
    b = train_and_evaluate(frame, ["feature", "ret_1"], bootstrap_samples=10)
    pd.testing.assert_frame_equal(a.predictions, b.predictions)
    assert a.report == b.report
    assert all(metrics["observations"] == len(a.predictions) for metrics in a.report["test"].values())
    assert a.report["bootstrap"]["session_blocks"] == 6
    assert "log_loss_improvement_over_frequency" in a.report["bootstrap"]["intervals"]


def test_single_class_probabilities_keep_fixed_class_order():
    result = train_and_evaluate(prepared_data(one_class=True), ["feature", "ret_1"], bootstrap_samples=10)
    probs = result.predictions[["p_down", "p_flat", "p_up"]].to_numpy()
    assert result.model.estimator is None
    assert (probs.argmax(axis=1) == 2).all()
    np.testing.assert_allclose(probs.sum(axis=1), 1)
    assert result.report["class_order"] == ["DOWN", "FLAT", "UP"]


def test_missing_training_class_mapping_for_logistic():
    frame = prepared_data()
    frame["y_1"] = frame["y_1"].replace("FLAT", "UP")
    result = train_and_evaluate(frame, ["feature", "ret_1"], bootstrap_samples=10)
    p = result.model.probabilities(frame.iloc[:10], "logistic_regression")
    assert (p[:, 1] < 1e-10).all()
    np.testing.assert_allclose(p.sum(axis=1), 1)


def test_invalid_stale_and_low_confidence_rows_abstain():
    frame = prepared_data()
    result = train_and_evaluate(frame, ["feature", "ret_1"], confidence_threshold=1, bootstrap_samples=10)
    sample = frame.iloc[:3].copy()
    sample.loc[sample.index[0], "feature"] = np.nan
    sample["is_stale"] = [False, True, False]
    prediction = result.model.predict(sample)
    assert prediction["direction"].tolist() == ["ABSTAIN"] * 3
    assert prediction["abstention_reason"].tolist() == ["invalid_or_stale_data", "invalid_or_stale_data", "insufficient_confidence"]
    np.testing.assert_allclose(prediction[["p_down", "p_flat", "p_up"]].sum(axis=1), 1)


def test_manual_metrics_and_no_silent_label_leakage():
    metrics = metric_summary(["DOWN", "UP"], [[0.8, 0.1, 0.1], [0.2, 0.2, 0.6]])
    assert metrics["accuracy"] == 1
    assert metrics["log_loss"] == pytest.approx(-np.log(0.8 * 0.6) / 2)
    assert metrics["brier_multiclass"] == pytest.approx((0.06 + 0.24) / 2)
    with pytest.raises(ValueError, match="future"):
        train_and_evaluate(prepared_data(), ["y_1"])
    with pytest.raises(ValueError, match="Insufficient"):
        chronological_split(prepared_data(sessions=5), 1)


def test_freeze_callback_sees_no_test_metrics():
    seen = []

    def freeze(model, report):
        assert "test" not in report
        assert report["status"] == "FROZEN_BEFORE_TEST_PREDICTIONS"
        seen.append(model.fingerprint)

    result = train_and_evaluate(prepared_data(), ["feature", "ret_1"], freeze_callback=freeze, bootstrap_samples=10)
    assert seen == [result.model.fingerprint]


def test_walk_forward_excludes_final_holdout_and_has_disjoint_evaluation_dates():
    result = walk_forward_evaluate(prepared_data(), ["feature", "ret_1"], data_mode="SYNTHETIC")
    assert result["status"] == "computed"
    evaluated = set()
    prior_train_size = 0
    for fold in result["folds"]:
        dates = fold["dates"]
        assert set(dates["evaluation"]).isdisjoint(evaluated)
        evaluated.update(dates["evaluation"])
        assert len(dates["train"]) > prior_train_size
        prior_train_size = len(dates["train"])
        assert dates["train"][-1] < dates["validation"][0] < dates["evaluation"][0]
        assigned = {day for date_block in dates.values() for day in date_block}
        assert assigned.isdisjoint(result["excluded_final_holdout_dates"])


def test_fixed_holdout_shared_by_walk_forward_and_final_scoring():
    frame = prepared_data(sessions=32)
    expected = sorted(frame.session.unique())[-9:]
    result = train_and_evaluate(frame, ["feature", "ret_1"], holdout_sessions=9,
                                confidence_threshold=1.0, bootstrap_samples=10)
    folds = walk_forward_evaluate(frame, ["feature", "ret_1"], holdout_sessions=9)
    assert result.report["split"]["date_assignment"]["test"] == expected
    assert folds["excluded_final_holdout_dates"] == expected
    assert result.report["directional_signals"] == {
        "by_side": {side: {"calls": 0, "correct": 0, "hit_rate": None} for side in ("UP", "DOWN")},
        "calls": 0, "correct": 0, "eligible": len(result.predictions), "coverage": 0, "hit_rate": None}
    with pytest.raises(ValueError, match="Insufficient sessions"):
        chronological_split(frame, 5, holdout_sessions=60)


def test_accuracy_gain_uses_best_baseline_in_each_paired_draw():
    from tarangatrace.models import session_bootstrap

    # Each baseline wins on a different day. The selected model is correct every time.
    intervals = session_bootstrap(["UP", "UP"], [[0, 0, 1]] * 2, ["a", "b"],
                                  baseline_predictions={"a": [2, 0], "b": [0, 2]},
                                  samples=200, min_sessions=2)["intervals"]
    assert intervals["accuracy_gain_over_best_baseline"] == {"lower": 0, "upper": 0.5}


def test_directional_hit_rate_counts_flat_misses_and_missing_bars():
    from tarangatrace.models.evaluation import directional_metrics

    result = directional_metrics(["UP", "UP", "DOWN", "FLAT", "ABSTAIN"],
                                 ["UP", "FLAT", "UP", "FLAT", "DOWN"], 10)
    assert result["coverage"] == 0.3
    assert result["hit_rate"] == 1 / 3
    assert result["by_side"]["UP"] == {"calls": 2, "correct": 1, "hit_rate": 0.5}
    assert result["by_side"]["DOWN"] == {"calls": 1, "correct": 0, "hit_rate": 0.0}
