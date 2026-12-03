"""Pre-registered experiment controls; changes create a new run."""
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class EngineConfig:
    seed: int = 42
    symbols: tuple[str, ...] = ("RELIANCE", "INFY", "HDFCBANK")
    horizons: tuple[int, ...] = (1, 5)
    movement_threshold_bps: float = 5.0
    confidence_threshold: float = 0.55
    embargo_sessions: int = 1
    cost_bps_per_side: tuple[float, ...] = (5.0, 10.0, 20.0)
    slippage_bps_per_side: float = 1.0
    delay_bars: tuple[int, ...] = (0, 1, 2)
    minimum_research_sessions: int = 30
    bootstrap_samples: int = 200
    diagnostic_permutations: int = 20
    timezone: str = "Asia/Kolkata"
    timestamp_convention: str = "bar_end"

    holdout_sessions: int | None = None

    def __post_init__(self):
        if self.holdout_sessions is not None and (type(self.holdout_sessions) is not int or self.holdout_sessions < 1):
            raise ValueError("holdout_sessions must be a positive integer or null")
        if (not self.symbols or len(set(self.symbols)) != len(self.symbols) or
            any(not isinstance(s, str) or not s.strip() or s != s.strip() for s in self.symbols)):
            raise ValueError("symbols must be unique and nonempty")
        if (not self.horizons or len(set(self.horizons)) != len(self.horizons) or
            any(type(h) is not int or h not in (1, 5) for h in self.horizons)):
            raise ValueError("Only independent 1- and 5-minute BAR horizons are implemented")
        if not math.isfinite(self.movement_threshold_bps) or self.movement_threshold_bps <= 0:
            raise ValueError("movement_threshold_bps must be positive")
        if not 0 <= self.confidence_threshold <= 1:
            raise ValueError("confidence_threshold must be between zero and one")
        if any(type(v) is not int for v in (self.seed, self.embargo_sessions,
                                          self.minimum_research_sessions, self.bootstrap_samples,
                                          self.diagnostic_permutations)):
            raise ValueError("Seed and session/bootstrap counts must be integers")
        if self.seed < 0 or self.embargo_sessions < 0 or self.minimum_research_sessions < 1:
            raise ValueError("Invalid session configuration")
        if self.bootstrap_samples < 0:
            raise ValueError("bootstrap_samples cannot be negative")
        if self.diagnostic_permutations < 0:
            raise ValueError("diagnostic_permutations cannot be negative")
        if not self.cost_bps_per_side or any(
            not math.isfinite(v) or v < 0
            for v in (*self.cost_bps_per_side, self.slippage_bps_per_side)
        ):
            raise ValueError("Costs and slippage must be finite and nonnegative")
        if not self.delay_bars or any(type(v) is not int or v < 0 for v in self.delay_bars):
            raise ValueError("Delay must be a nonnegative integer number of bars")
        if self.timezone != "Asia/Kolkata" or self.timestamp_convention != "bar_end":
            raise ValueError("Normalize input to Asia/Kolkata bar-end timestamps first")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def load(cls, path: str | Path):
        values = json.loads(Path(path).read_text())
        for field in ("symbols", "horizons", "cost_bps_per_side", "delay_bars"):
            if field in values:
                values[field] = tuple(values[field])
        return cls(**values)
