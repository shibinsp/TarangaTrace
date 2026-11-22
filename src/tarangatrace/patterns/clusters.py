"""Training-only clustering with descriptive unseen-state summaries.

No significance claim is made: inference with dependence, multiple-hypothesis
control and stable cross-regime replication remains a later research gate.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PATTERN_FEATURES = ["ret_5", "volatility_10", "volume_ratio", "body_ratio",
                    "ema_10_distance", "breakout_strength"]


class PatternEngine:
    def __init__(self, seed=42, clusters=4):
        self.seed = seed
        self.clusters = clusters
        self.pipeline = None

    def fit(self, training_frame):
        x = training_frame[PATTERN_FEATURES]
        x = x.loc[np.isfinite(x).all(axis=1)]
        if len(x) < self.clusters:
            raise ValueError("Insufficient training observations for pattern clustering")
        self.pipeline = make_pipeline(StandardScaler(), KMeans(
            n_clusters=self.clusters, n_init=10, random_state=self.seed))
        self.pipeline.fit(x)
        return self

    def predict(self, frame):
        if self.pipeline is None:
            raise ValueError("Fit patterns on training observations first")
        x = frame[PATTERN_FEATURES]
        valid = np.isfinite(x).all(axis=1)
        labels = pd.Series("UNAVAILABLE", index=frame.index, dtype="string")
        if valid.any():
            ids = self.pipeline.predict(x.loc[valid])
            labels.loc[valid] = [f"STATE_{value}" for value in ids]
        return labels

    def summarize(self, frame, horizon):
        x = frame.copy()
        x["pattern"] = self.predict(x)
        x = x.loc[x[f"y_{horizon}"].notna() & x.pattern.ne("UNAVAILABLE")]
        summaries = []
        for name, group in x.groupby("pattern", sort=True):
            returns = group[f"future_return_{horizon}"]
            summaries.append({"pattern": name, "occurrences": len(group),
                              "sessions": group.session.nunique(),
                              "up_frequency": float(group[f"y_{horizon}"].eq("UP").mean()),
                              "down_frequency": float(group[f"y_{horizon}"].eq("DOWN").mean()),
                              "mean_future_return": float(returns.mean()),
                              "median_future_return": float(returns.median()),
                              "future_return_std": float(returns.std()),
                              "status": "EXPLORATORY_NOT_VALIDATED"})
        return {"method": "training-only standardized k-means, k=4 fixed before test",
                "horizon_minutes": horizon, "patterns": summaries,
                "inference": "NOT TESTED: block uncertainty, multiple-testing correction, duration and regime stability"}
