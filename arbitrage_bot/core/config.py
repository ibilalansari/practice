"""
Centralized configuration for the arbitrage bot.

All parameters are grouped by subsystem and documented.
Override defaults via environment variables or a config dict.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class FeeConfig:
    """
    Fee model.

    Real-world reference (Polymarket, 2024):
    - No maker/taker fees for standard trades
    - 2% fee on *profits* at settlement (taken by UMA/Polymarket)
    - Gas costs on Polygon: typically $0.001–$0.01 per tx (negligible)

    We model a conservative scenario with per-trade fees
    to avoid overestimating profitability in backtests.
    """
    taker_fee_rate: float = 0.002       # 0.2% per trade side (conservative)
    maker_fee_rate: float = 0.001       # 0.1% per trade side (conservative)
    settlement_fee_rate: float = 0.02   # 2% of winning payout
    gas_cost_usd: float = 0.01          # fixed gas per transaction


@dataclass
class SlippageConfig:
    """
    Market impact / slippage model.

    We model slippage as linear price impact:
        impact = (order_size / available_liquidity) * impact_factor

    For thin prediction markets, impact_factor of 0.1–0.5 is realistic.
    A $100 order in a $1000 liquidity pool → 1–5% slippage per leg.
    """
    impact_factor: float = 0.15         # linear impact coefficient
    min_liquidity_threshold: float = 50.0   # USDC: skip if less available
    max_slippage_tolerance: float = 0.02    # 2% max acceptable slippage


@dataclass
class RiskConfig:
    """
    Risk management parameters.

    Kill switch triggers if peak-to-trough drawdown exceeds
    max_drawdown_pct. Position sizing is capped per market and in total.
    """
    max_position_per_market: float = 500.0   # USDC
    max_total_exposure: float = 5_000.0       # USDC across all markets
    max_drawdown_pct: float = 0.10            # 10% drawdown → kill switch
    min_roi_threshold: float = 0.005          # minimum 0.5% net ROI to trade
    max_age_seconds: float = 30.0             # reject stale opportunities
    max_correlated_exposure: float = 1_000.0  # USDC in same category
    concentration_limit: float = 0.20         # max 20% of portfolio per market


@dataclass
class ExecutionConfig:
    """
    Order execution parameters.
    """
    mode: str = "paper"                  # "paper" or "live"
    order_timeout_seconds: float = 10.0  # cancel unfilled orders after this
    max_retry_attempts: int = 3
    retry_delay_seconds: float = 0.5
    partial_fill_threshold: float = 0.80  # accept fill if >= 80% filled
    order_size_usd: float = 100.0         # default order size in USDC


@dataclass
class DataConfig:
    """
    Data ingestion configuration.
    """
    use_mock_feed: bool = True
    mock_update_interval_ms: float = 500.0    # ms between mock ticks
    stale_data_threshold_ms: float = 2000.0   # ms before data considered stale
    orderbook_depth: int = 10                 # levels to maintain per side
    # Real API endpoints (used when use_mock_feed=False)
    polymarket_ws_url: str = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
    polymarket_rest_url: str = "https://clob.polymarket.com"


@dataclass
class BotConfig:
    """Root configuration object."""
    fees: FeeConfig = field(default_factory=FeeConfig)
    slippage: SlippageConfig = field(default_factory=SlippageConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    data: DataConfig = field(default_factory=DataConfig)

    starting_capital: float = 10_000.0
    log_level: str = "INFO"
    scan_interval_ms: float = 100.0       # opportunity scan frequency


def load_config(overrides: dict | None = None) -> BotConfig:
    """
    Build config, applying any environment variable overrides.
    Environment variables take the form ARBOT_<SECTION>_<KEY>=value.
    Example: ARBOT_RISK_MAX_POSITION_PER_MARKET=200
    """
    cfg = BotConfig()

    # Environment overrides
    env_map = {
        "ARBOT_STARTING_CAPITAL": ("starting_capital", float),
        "ARBOT_EXECUTION_MODE": ("execution.mode", str),
        "ARBOT_EXECUTION_ORDER_SIZE": ("execution.order_size_usd", float),
        "ARBOT_RISK_MAX_DRAWDOWN": ("risk.max_drawdown_pct", float),
        "ARBOT_RISK_MIN_ROI": ("risk.min_roi_threshold", float),
        "ARBOT_FEES_TAKER": ("fees.taker_fee_rate", float),
        "ARBOT_USE_MOCK": ("data.use_mock_feed", lambda x: x.lower() == "true"),
        "ARBOT_LOG_LEVEL": ("log_level", str),
    }

    for env_var, (path, cast) in env_map.items():
        value = os.environ.get(env_var)
        if value is not None:
            parts = path.split(".")
            obj = cfg
            for part in parts[:-1]:
                obj = getattr(obj, part)
            setattr(obj, parts[-1], cast(value))

    # Dict overrides (used in tests)
    if overrides:
        for key, value in overrides.items():
            parts = key.split(".")
            obj = cfg
            for part in parts[:-1]:
                obj = getattr(obj, part)
            setattr(obj, parts[-1], value)

    return cfg
