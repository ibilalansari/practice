"""
In-memory market data cache with staleness tracking.

Thread-safe via asyncio locks. Designed for single-process use.
For multi-process or distributed deployment, swap for Redis (see RedisCache stub).

Cache stores the latest MarketSnapshot per market_id and provides
fast lookups for the opportunity scanner.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Optional

from ..core.models import MarketSnapshot

logger = logging.getLogger(__name__)


class MarketCache:
    """
    Fast in-memory cache for market snapshots.

    Key design properties:
    - O(1) lookup by market_id
    - Tracks last-update time for staleness checks
    - Supports bulk retrieval for cross-market scanning
    - Emits statistics for monitoring
    """

    def __init__(self, stale_threshold_ms: float = 2000.0):
        self._snapshots: dict[str, MarketSnapshot] = {}
        self._update_counts: dict[str, int] = {}
        self._stale_threshold_ms = stale_threshold_ms
        self._lock = asyncio.Lock()
        self._total_updates = 0

    async def update(self, snapshot: MarketSnapshot) -> None:
        async with self._lock:
            self._snapshots[snapshot.market_id] = snapshot
            self._update_counts[snapshot.market_id] = (
                self._update_counts.get(snapshot.market_id, 0) + 1
            )
            self._total_updates += 1

    def update_sync(self, snapshot: MarketSnapshot) -> None:
        """Non-async update — safe when called from non-async context."""
        self._snapshots[snapshot.market_id] = snapshot
        self._update_counts[snapshot.market_id] = (
            self._update_counts.get(snapshot.market_id, 0) + 1
        )
        self._total_updates += 1

    def get(self, market_id: str) -> Optional[MarketSnapshot]:
        return self._snapshots.get(market_id)

    def get_fresh(self, market_id: str) -> Optional[MarketSnapshot]:
        """Return snapshot only if not stale."""
        snap = self._snapshots.get(market_id)
        if snap and snap.age_ms <= self._stale_threshold_ms:
            return snap
        return None

    def get_all(self) -> list[MarketSnapshot]:
        """Return all cached snapshots."""
        return list(self._snapshots.values())

    def get_all_fresh(self) -> list[MarketSnapshot]:
        """Return only non-stale snapshots."""
        cutoff = self._stale_threshold_ms
        return [s for s in self._snapshots.values() if s.age_ms <= cutoff]

    def get_by_category(self, category: str) -> list[MarketSnapshot]:
        return [s for s in self._snapshots.values() if s.category == category]

    def get_by_tag(self, tag: str) -> list[MarketSnapshot]:
        return [s for s in self._snapshots.values() if tag in s.tags]

    def is_stale(self, market_id: str) -> bool:
        snap = self._snapshots.get(market_id)
        if not snap:
            return True
        return snap.age_ms > self._stale_threshold_ms

    @property
    def market_count(self) -> int:
        return len(self._snapshots)

    @property
    def fresh_count(self) -> int:
        return len(self.get_all_fresh())

    @property
    def total_updates(self) -> int:
        return self._total_updates

    def update_rate(self, market_id: str) -> int:
        """Total update count for a market (useful for monitoring)."""
        return self._update_counts.get(market_id, 0)

    def stats(self) -> dict:
        return {
            "markets_cached": self.market_count,
            "markets_fresh": self.fresh_count,
            "total_updates": self._total_updates,
            "stale_threshold_ms": self._stale_threshold_ms,
            "markets": {
                mid: {
                    "age_ms": round(snap.age_ms, 1),
                    "updates": self._update_counts.get(mid, 0),
                    "yes_ask": snap.yes_ask,
                    "no_ask": snap.no_ask,
                    "implied_sum": snap.implied_sum,
                }
                for mid, snap in self._snapshots.items()
            },
        }


# ---------------------------------------------------------------------------
# Redis cache stub — swap in for distributed deployment
# ---------------------------------------------------------------------------

class RedisCache:
    """
    Redis-backed cache for multi-process / distributed deployment.

    Serializes MarketSnapshot to JSON and stores with TTL.
    Requires: pip install redis[asyncio]

    Usage: replace MarketCache with RedisCache in the bot factory.
    """

    def __init__(self, host: str = "localhost", port: int = 6379, ttl_seconds: int = 5):
        self._host = host
        self._port = port
        self._ttl = ttl_seconds
        self._client = None

    async def connect(self) -> None:
        try:
            import redis.asyncio as aioredis  # type: ignore
            self._client = aioredis.Redis(host=self._host, port=self._port)
            await self._client.ping()
            logger.info("Connected to Redis at %s:%d", self._host, self._port)
        except ImportError:
            raise ImportError("Install redis: pip install redis[asyncio]")

    async def update(self, snapshot: MarketSnapshot) -> None:
        if not self._client:
            raise RuntimeError("Call connect() first")
        import json
        key = f"market:{snapshot.market_id}"
        # Simplified serialization — production would use msgpack or protobuf
        data = {
            "market_id": snapshot.market_id,
            "name": snapshot.name,
            "yes_ask": snapshot.yes_ask,
            "no_ask": snapshot.no_ask,
            "timestamp": snapshot.timestamp,
        }
        await self._client.setex(key, self._ttl, json.dumps(data))

    async def get(self, market_id: str):
        raise NotImplementedError("Full deserialization not implemented in stub")
