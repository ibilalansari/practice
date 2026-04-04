"""In-memory market data cache with staleness tracking.

MarketCache stores the latest MarketSnapshot per (exchange, symbol) key.
Strategies read from this cache instead of waiting for individual feed events.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from binance_bot.core.models import MarketSnapshot


@dataclass
class CacheEntry:
    snapshot: MarketSnapshot
    received_at: float = field(default_factory=time.time)
    update_count: int = 1

    @property
    def age_s(self) -> float:
        """Age based on the snapshot's own timestamp (data freshness, not receive time)."""
        return time.time() - self.snapshot.timestamp

    def is_stale(self, max_age_s: float) -> bool:
        return self.age_s > max_age_s


class MarketCache:
    """Thread-safe (asyncio-safe) in-memory cache for MarketSnapshot objects.

    Key format: ``"{exchange}:{symbol}"`` — e.g. ``"binance:BTCUSDT"``.
    """

    def __init__(self, max_staleness_s: float = 2.0) -> None:
        self.max_staleness_s = max_staleness_s
        self._data: dict[str, CacheEntry] = {}
        self._total_updates: int = 0

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def update(self, snapshot: MarketSnapshot) -> None:
        key = self._key(snapshot.exchange, snapshot.symbol)
        existing = self._data.get(key)
        count = existing.update_count + 1 if existing else 1
        self._data[key] = CacheEntry(snapshot=snapshot, received_at=time.time(), update_count=count)
        self._total_updates += 1

    def update_many(self, snapshots: list[MarketSnapshot]) -> None:
        for s in snapshots:
            self.update(s)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get(self, exchange: str, symbol: str) -> Optional[MarketSnapshot]:
        """Return snapshot regardless of staleness, or None if missing."""
        entry = self._data.get(self._key(exchange, symbol))
        return entry.snapshot if entry else None

    def get_fresh(self, exchange: str, symbol: str) -> Optional[MarketSnapshot]:
        """Return snapshot only if it is within max_staleness_s."""
        entry = self._data.get(self._key(exchange, symbol))
        if entry is None or entry.is_stale(self.max_staleness_s):
            return None
        return entry.snapshot

    def get_all(self, exchange: Optional[str] = None) -> list[MarketSnapshot]:
        """Return all snapshots, optionally filtered by exchange."""
        results = []
        for entry in self._data.values():
            if exchange is None or entry.snapshot.exchange == exchange:
                results.append(entry.snapshot)
        return results

    def get_all_fresh(self, exchange: Optional[str] = None) -> list[MarketSnapshot]:
        """Return only non-stale snapshots."""
        results = []
        for entry in self._data.values():
            if entry.is_stale(self.max_staleness_s):
                continue
            if exchange is None or entry.snapshot.exchange == exchange:
                results.append(entry.snapshot)
        return results

    def get_by_quote(self, quote_asset: str, exchange: Optional[str] = None) -> list[MarketSnapshot]:
        """Return all snapshots for a given quote asset (e.g. 'USDT')."""
        return [
            s for s in self.get_all_fresh(exchange)
            if s.quote_asset == quote_asset
        ]

    def is_stale(self, exchange: str, symbol: str) -> bool:
        entry = self._data.get(self._key(exchange, symbol))
        if entry is None:
            return True
        return entry.is_stale(self.max_staleness_s)

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    @property
    def symbol_count(self) -> int:
        return len(self._data)

    @property
    def fresh_count(self) -> int:
        return sum(1 for e in self._data.values() if not e.is_stale(self.max_staleness_s))

    @property
    def total_updates(self) -> int:
        return self._total_updates

    def update_rate(self, exchange: str, symbol: str) -> float:
        """Approximate update rate (updates/s) based on age and count."""
        entry = self._data.get(self._key(exchange, symbol))
        if entry is None or entry.age_s <= 0:
            return 0.0
        return entry.update_count / entry.age_s

    def summary(self) -> dict:
        return {
            "symbol_count": self.symbol_count,
            "fresh_count": self.fresh_count,
            "total_updates": self._total_updates,
            "stale_symbols": [
                k for k, e in self._data.items() if e.is_stale(self.max_staleness_s)
            ],
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _key(exchange: str, symbol: str) -> str:
        return f"{exchange}:{symbol}"
