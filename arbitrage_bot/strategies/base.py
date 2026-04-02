"""
Base strategy interface.

All strategies must implement `scan()` which takes the current market cache
and returns a list of detected ArbOpportunity objects.

Strategies are pure computation — they do not execute trades.
The opportunity engine calls strategies, filters results through risk,
and dispatches to the execution engine.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Optional

from ..core.models import ArbOpportunity, MarketSnapshot
from ..core.config import BotConfig
from ..data.cache import MarketCache

logger = logging.getLogger(__name__)


class BaseStrategy(ABC):
    """
    Abstract base for all arbitrage strategies.

    Each strategy encapsulates one pattern of price inefficiency.
    Strategies are stateless between scans — all state lives in the cache.
    """

    def __init__(self, config: BotConfig):
        self._config = config
        self._scan_count = 0
        self._opportunities_found = 0

    @property
    def name(self) -> str:
        return self.__class__.__name__

    @abstractmethod
    def scan(self, cache: MarketCache) -> list[ArbOpportunity]:
        """
        Scan the current market state for opportunities.
        Must be non-blocking and return quickly (< 1ms target).
        """
        ...

    def _calc_fee_cost(self, order_size_usd: float) -> float:
        """Total fee cost for one order leg (taker model)."""
        return order_size_usd * self._config.fees.taker_fee_rate + self._config.fees.gas_cost_usd

    def _calc_settlement_cost(self, payout: float) -> float:
        """Settlement fee on winning payout."""
        return payout * self._config.fees.settlement_fee_rate

    def record_scan(self, found: int) -> None:
        self._scan_count += 1
        self._opportunities_found += found

    @property
    def stats(self) -> dict:
        return {
            "strategy": self.name,
            "scans": self._scan_count,
            "opportunities_found": self._opportunities_found,
            "hit_rate": (
                self._opportunities_found / self._scan_count
                if self._scan_count > 0 else 0.0
            ),
        }
