"""Abstract base class for all arbitrage detection strategies."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from binance_bot.core.config import BotConfig
from binance_bot.core.models import ArbOpportunity
from binance_bot.data.cache import MarketCache


@dataclass
class StrategyStats:
    scans: int = 0
    opportunities_found: int = 0
    last_scan_s: float = 0.0
    last_opportunity_s: float = 0.0

    @property
    def hit_rate(self) -> float:
        return self.opportunities_found / self.scans if self.scans > 0 else 0.0


class BaseStrategy(ABC):
    """All strategies implement :meth:`scan` and receive a shared :class:`BotConfig`."""

    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self._stats = StrategyStats()

    @abstractmethod
    def scan(self, cache: MarketCache) -> list[ArbOpportunity]:
        """Inspect the cache and return any detected opportunities.

        Implementations must be synchronous and fast (<5 ms typical).
        The caller (scanner loop) runs this from an asyncio thread.
        """

    def _record_scan(self, opportunities: list[ArbOpportunity]) -> None:
        self._stats.scans += 1
        self._stats.last_scan_s = time.time()
        if opportunities:
            self._stats.opportunities_found += len(opportunities)
            self._stats.last_opportunity_s = time.time()

    @property
    def stats(self) -> StrategyStats:
        return self._stats

    @property
    def name(self) -> str:
        return self.__class__.__name__

    # ------------------------------------------------------------------
    # Shared fee / profit helpers
    # ------------------------------------------------------------------

    def _fee_cost(self, notional_usd: float, legs: int = 3) -> float:
        """Total taker fee across ``legs`` orders."""
        return notional_usd * self.cfg.fees.taker_pct * legs

    def _net_profit(self, gross_usd: float, notional_usd: float, legs: int = 3) -> float:
        """Subtract taker fees from gross profit."""
        return gross_usd - self._fee_cost(notional_usd, legs)

    def _net_roi(self, gross_pct: float, legs: int = 3) -> float:
        """Subtract per-leg taker fee percentage from gross percentage."""
        return gross_pct - self.cfg.fees.taker_pct * legs
