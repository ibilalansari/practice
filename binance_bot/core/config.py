"""Dataclass-based configuration with BINBOT_* environment variable overrides.

Usage
-----
    cfg = BotConfig.from_env()

Any field can be overridden via an environment variable whose name is the
upper-case field path joined with underscores, prefixed with ``BINBOT_``.

Examples::

    BINBOT_RISK_MAX_DRAWDOWN_PCT=0.05   # sets risk.max_drawdown_pct = 0.05
    BINBOT_EXECUTION_ORDER_SIZE_USD=200  # sets execution.order_size_usd = 200.0
    BINBOT_CAPITAL=50000                 # sets capital = 50000.0
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Sub-configs
# ---------------------------------------------------------------------------


@dataclass
class FeeConfig:
    """Binance spot fee structure (BNB discount not modelled)."""

    maker_pct: float = 0.001   # 0.1 %
    taker_pct: float = 0.001   # 0.1 %

    @property
    def roundtrip_taker(self) -> float:
        """Cost for a full round-trip assuming taker on both sides."""
        return self.taker_pct * 2


@dataclass
class SlippageConfig:
    """Conservative market-impact slippage model."""

    impact_factor: float = 0.10    # 10 % of order size / liquidity
    min_slippage_pct: float = 0.0001  # 0.01 % minimum
    max_slippage_pct: float = 0.005   # 0.5 % cap


@dataclass
class RiskConfig:
    """Position and portfolio-level risk limits."""

    max_position_usd: float = 1_000.0    # per-symbol open exposure
    max_total_exposure_usd: float = 10_000.0
    max_correlated_exposure_usd: float = 5_000.0  # per quote-asset group
    max_drawdown_pct: float = 0.10       # 10 % → kill switch
    min_roi_threshold: float = 0.0015    # 0.15 % net after fees
    max_opportunity_age_s: float = 5.0   # discard stale signals


@dataclass
class ExecutionConfig:
    """Order execution parameters."""

    order_size_usd: float = 500.0
    max_partial_fill_pct: float = 0.80   # accept fill ≥ 80 %
    leg_timeout_s: float = 3.0           # per-leg timeout
    race_condition_prob: float = 0.03    # 3 % chance of price move
    latency_mean_ms: float = 45.0
    latency_std_ms: float = 15.0


@dataclass
class DataConfig:
    """Market data parameters."""

    max_staleness_s: float = 2.0
    tick_interval_s: float = 0.1        # MockFeed tick rate
    misprint_rate: float = 0.04         # 4 % deliberate mispricings
    misprint_magnitude: float = 0.008   # 0.8 % price deviation for injected arbs
    order_book_depth: int = 5           # levels per side


@dataclass
class BotConfig:
    """Root configuration for the Binance arbitrage bot."""

    capital: float = 10_000.0
    paper_mode: bool = True

    fees: FeeConfig = field(default_factory=FeeConfig)
    slippage: SlippageConfig = field(default_factory=SlippageConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    data: DataConfig = field(default_factory=DataConfig)

    log_dir: str = "logs"
    dashboard: bool = True
    verbose: bool = False

    @classmethod
    def from_env(cls) -> "BotConfig":
        """Build config then apply BINBOT_* environment variable overrides."""
        cfg = cls()

        _override_float(cfg, "capital", "BINBOT_CAPITAL")
        _override_bool(cfg, "paper_mode", "BINBOT_PAPER_MODE")
        _override_bool(cfg, "dashboard", "BINBOT_DASHBOARD")
        _override_bool(cfg, "verbose", "BINBOT_VERBOSE")
        _override_str(cfg, "log_dir", "BINBOT_LOG_DIR")

        # fees
        _override_float(cfg.fees, "maker_pct", "BINBOT_FEES_MAKER_PCT")
        _override_float(cfg.fees, "taker_pct", "BINBOT_FEES_TAKER_PCT")

        # slippage
        _override_float(cfg.slippage, "impact_factor", "BINBOT_SLIPPAGE_IMPACT_FACTOR")

        # risk
        _override_float(cfg.risk, "max_position_usd", "BINBOT_RISK_MAX_POSITION_USD")
        _override_float(cfg.risk, "max_total_exposure_usd", "BINBOT_RISK_MAX_TOTAL_EXPOSURE_USD")
        _override_float(cfg.risk, "max_drawdown_pct", "BINBOT_RISK_MAX_DRAWDOWN_PCT")
        _override_float(cfg.risk, "min_roi_threshold", "BINBOT_RISK_MIN_ROI_THRESHOLD")
        _override_float(cfg.risk, "max_opportunity_age_s", "BINBOT_RISK_MAX_OPPORTUNITY_AGE_S")

        # execution
        _override_float(cfg.execution, "order_size_usd", "BINBOT_EXECUTION_ORDER_SIZE_USD")
        _override_float(cfg.execution, "leg_timeout_s", "BINBOT_EXECUTION_LEG_TIMEOUT_S")

        # data
        _override_float(cfg.data, "max_staleness_s", "BINBOT_DATA_MAX_STALENESS_S")
        _override_float(cfg.data, "tick_interval_s", "BINBOT_DATA_TICK_INTERVAL_S")
        _override_float(cfg.data, "misprint_rate", "BINBOT_DATA_MISPRINT_RATE")

        return cfg

    @classmethod
    def from_dict(cls, overrides: dict) -> "BotConfig":
        """Build config with programmatic overrides (for tests)."""
        cfg = cls()
        for key, val in overrides.items():
            parts = key.split(".")
            obj = cfg
            for part in parts[:-1]:
                obj = getattr(obj, part)
            setattr(obj, parts[-1], val)
        return cfg


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _override_float(obj: object, attr: str, env_key: str) -> None:
    raw = os.environ.get(env_key)
    if raw is not None:
        try:
            setattr(obj, attr, float(raw))
        except ValueError:
            pass


def _override_bool(obj: object, attr: str, env_key: str) -> None:
    raw = os.environ.get(env_key)
    if raw is not None:
        setattr(obj, attr, raw.lower() not in ("0", "false", "no", "off"))


def _override_str(obj: object, attr: str, env_key: str) -> None:
    raw = os.environ.get(env_key)
    if raw is not None:
        setattr(obj, attr, raw)
