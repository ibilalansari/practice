"""Market data feeds.

MockFeed
--------
Generates synthetic Binance-style price data using an Ornstein-Uhlenbeck
(mean-reverting) process.  Every ``data.tick_interval_s`` it publishes a fresh
batch of MarketSnapshot objects to all registered subscribers.

4 % of ticks have deliberate mispricings injected to make triangular
arbitrage opportunities detectable by strategies.

LiveFeed (stub)
---------------
Connects to the Binance combined WebSocket stream and subscribes to
``<symbol>@bookTicker`` for all configured symbols.  The parsing is wired up
but live execution requires ``websockets`` (optional dependency).

Binance WebSocket docs:
  https://binance-docs.github.io/apidocs/spot/en/#individual-symbol-book-ticker-streams
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import random
import time
from typing import Callable, Coroutine, Optional

from binance_bot.core.config import BotConfig
from binance_bot.core.models import MarketSnapshot, OrderBook, PriceLevel
from binance_bot.data.normalizer import normalize_book_ticker

logger = logging.getLogger(__name__)

Subscriber = Callable[[list[MarketSnapshot]], Coroutine]


# ---------------------------------------------------------------------------
# Base price anchors (approximate as of 2024)
# ---------------------------------------------------------------------------

_BASE_PRICES: dict[str, float] = {
    "BTCUSDT":  65_000.0,
    "ETHUSDT":   3_200.0,
    "BNBUSDT":     600.0,
    "SOLUSDT":     170.0,
    "ETHBTC":      0.049_2,    # ETH/BTC ≈ 3200/65000
    "BNBBTC":      0.009_23,   # BNB/BTC ≈ 600/65000
    "BNBETH":      0.187_5,    # BNB/ETH ≈ 600/3200
    "SOLBTC":      0.002_615,  # SOL/BTC ≈ 170/65000
    "SOLETH":      0.053_12,   # SOL/ETH ≈ 170/3200
    "SOLBNB":      0.283_3,    # SOL/BNB ≈ 170/600
}

# Triangular cycles we want the mock to stay consistent for (and occasionally break)
_TRIANGLES: list[tuple[str, str, str]] = [
    ("BTCUSDT",  "ETHBTC",  "ETHUSDT"),   # USDT → BTC → ETH → USDT
    ("BTCUSDT",  "BNBBTC",  "BNBUSDT"),   # USDT → BTC → BNB → USDT
    ("ETHUSDT",  "BNBETH",  "BNBUSDT"),   # USDT → ETH → BNB → USDT
    ("BTCUSDT",  "SOLBTC",  "SOLUSDT"),   # USDT → BTC → SOL → USDT
    ("ETHUSDT",  "SOLETH",  "SOLUSDT"),   # USDT → ETH → SOL → USDT
]

# OU process parameters per symbol (theta, sigma as fraction of price)
_OU_PARAMS: dict[str, tuple[float, float]] = {
    "BTCUSDT":  (0.05, 0.0012),
    "ETHUSDT":  (0.05, 0.0015),
    "BNBUSDT":  (0.05, 0.0020),
    "SOLUSDT":  (0.05, 0.0025),
    "ETHBTC":   (0.05, 0.0010),
    "BNBBTC":   (0.05, 0.0012),
    "BNBETH":   (0.05, 0.0014),
    "SOLBTC":   (0.05, 0.0015),
    "SOLETH":   (0.05, 0.0018),
    "SOLBNB":   (0.05, 0.0020),
}

# Typical bid-ask spread per symbol (fraction of mid)
_SPREADS: dict[str, float] = {
    "BTCUSDT": 0.0001,
    "ETHUSDT": 0.0002,
    "BNBUSDT": 0.0003,
    "SOLUSDT": 0.0004,
    "ETHBTC":  0.0002,
    "BNBBTC":  0.0003,
    "BNBETH":  0.0003,
    "SOLBTC":  0.0004,
    "SOLETH":  0.0004,
    "SOLBNB":  0.0005,
}

_SECOND_EXCHANGE = "mock_b"   # simulated second exchange for cross-exchange arb


def _make_order_book(mid: float, spread_frac: float, depth: int = 5) -> tuple[OrderBook, float, float]:
    """Build a synthetic order book around a mid price.

    Returns (order_book, best_bid, best_ask).
    """
    half_spread = mid * spread_frac / 2
    best_bid = mid - half_spread
    best_ask = mid + half_spread

    bids = []
    asks = []
    for i in range(depth):
        # Exponentially decaying quantities away from touch
        qty_factor = math.exp(-0.4 * i)
        bid_price = best_bid * (1 - 0.0003 * i)
        ask_price = best_ask * (1 + 0.0003 * i)
        # Notional roughly $10k at touch, decaying
        bid_qty = (10_000 * qty_factor) / bid_price
        ask_qty = (10_000 * qty_factor) / ask_price
        bids.append(PriceLevel(round(bid_price, 8), round(bid_qty, 6)))
        asks.append(PriceLevel(round(ask_price, 8), round(ask_qty, 6)))

    bids.sort(key=lambda l: l.price, reverse=True)
    asks.sort(key=lambda l: l.price)

    return OrderBook(bids=bids, asks=asks), best_bid, best_ask


def _asset_from_symbol(symbol: str) -> tuple[str, str]:
    """Return (base, quote) from a known symbol."""
    from binance_bot.data.normalizer import _split_symbol
    return _split_symbol(symbol)


# ---------------------------------------------------------------------------
# MockFeed
# ---------------------------------------------------------------------------


class MockFeed:
    """Synthetic price feed using Ornstein-Uhlenbeck process.

    Publishes MarketSnapshot lists to all async subscribers on every tick.
    ``data.misprint_rate`` fraction of ticks inject a deliberate triangular
    mispricing to exercise the detector.
    """

    def __init__(self, cfg: BotConfig, rng_seed: Optional[int] = None) -> None:
        self.cfg = cfg
        self._rng = random.Random(rng_seed)
        self._subscribers: list[Subscriber] = []
        self._running = False
        self._tick_count = 0

        # OU state: current mid prices
        self._prices: dict[str, float] = dict(_BASE_PRICES)

        # Second exchange prices (tracked separately for cross-exchange arb)
        self._prices_b: dict[str, float] = {
            sym: p * (1.0 + self._rng.uniform(-0.0005, 0.0005))
            for sym, p in _BASE_PRICES.items()
        }

    # ------------------------------------------------------------------
    # Subscription
    # ------------------------------------------------------------------

    def subscribe(self, callback: Subscriber) -> None:
        self._subscribers.append(callback)

    # ------------------------------------------------------------------
    # Run loop
    # ------------------------------------------------------------------

    async def run(self) -> None:
        self._running = True
        logger.info("MockFeed started (tick_interval=%.3fs)", self.cfg.data.tick_interval_s)
        while self._running:
            snapshots = self._tick()
            for cb in self._subscribers:
                try:
                    await cb(snapshots)
                except Exception:
                    logger.exception("Subscriber error in MockFeed")
            await asyncio.sleep(self.cfg.data.tick_interval_s)

    def stop(self) -> None:
        self._running = False

    # ------------------------------------------------------------------
    # Internal tick logic
    # ------------------------------------------------------------------

    def _tick(self) -> list[MarketSnapshot]:
        self._tick_count += 1
        inject = self._rng.random() < self.cfg.data.misprint_rate
        inject_idx = self._rng.randint(0, len(_TRIANGLES) - 1) if inject else -1

        snapshots: list[MarketSnapshot] = []

        # Update all primary-exchange symbols
        for sym in _BASE_PRICES:
            mid = self._ou_step(sym, self._prices, _BASE_PRICES)
            self._prices[sym] = mid

        # Inject deliberate triangular mispricing
        if inject:
            self._inject_triangle_misprint(inject_idx)

        # Build snapshots for exchange A
        for sym in _BASE_PRICES:
            mid = self._prices[sym]
            spread_frac = _SPREADS.get(sym, 0.0003)
            ob, best_bid, best_ask = _make_order_book(mid, spread_frac, self.cfg.data.order_book_depth)
            base, quote = _asset_from_symbol(sym)
            snapshots.append(MarketSnapshot(
                symbol=sym,
                base_asset=base,
                quote_asset=quote,
                exchange="mock",
                best_bid=round(best_bid, 8),
                best_ask=round(best_ask, 8),
                order_book=ob,
                timestamp=time.time(),
            ))

        # Build snapshots for exchange B (cross-exchange arb)
        for sym in _BASE_PRICES:
            mid_b = self._ou_step(sym, self._prices_b, _BASE_PRICES)
            self._prices_b[sym] = mid_b
            spread_frac = _SPREADS.get(sym, 0.0003) * 1.2  # slightly wider on B
            ob, best_bid, best_ask = _make_order_book(mid_b, spread_frac, self.cfg.data.order_book_depth)
            base, quote = _asset_from_symbol(sym)
            snapshots.append(MarketSnapshot(
                symbol=sym,
                base_asset=base,
                quote_asset=quote,
                exchange=_SECOND_EXCHANGE,
                best_bid=round(best_bid, 8),
                best_ask=round(best_ask, 8),
                order_book=ob,
                timestamp=time.time(),
            ))

        return snapshots

    def _ou_step(
        self,
        sym: str,
        prices: dict[str, float],
        means: dict[str, float],
    ) -> float:
        """One Ornstein-Uhlenbeck step for a given symbol."""
        theta, sigma_frac = _OU_PARAMS.get(sym, (0.05, 0.002))
        current = prices[sym]
        mu = means[sym]
        dt = self.cfg.data.tick_interval_s
        noise = self._rng.gauss(0, 1)
        new_price = current + theta * (mu - current) * dt + sigma_frac * mu * math.sqrt(dt) * noise
        return max(new_price, mu * 0.5)  # prevent negative / collapsed prices

    def _inject_triangle_misprint(self, triangle_idx: int) -> None:
        """Break one leg of a triangle to create a detectable arb opportunity.

        Strategy: artificially lower the ask of one leg so that the forward
        circuit factor exceeds 1 + fees, making the opportunity profitable.
        """
        sym_a, sym_b, sym_c = _TRIANGLES[triangle_idx]
        mag = self.cfg.data.misprint_magnitude

        # For triangle USDT→A→B→USDT:
        #   forward factor = 1 / ask_a * 1 / ask_b * bid_c
        # To inflate it: lower ask_a significantly
        if self._rng.random() < 0.5:
            self._prices[sym_a] *= (1.0 - mag)    # lower price → lower ask → better buy rate
        else:
            self._prices[sym_c] *= (1.0 + mag)    # raise price → higher bid → better sell rate

    @property
    def tick_count(self) -> int:
        return self._tick_count


# ---------------------------------------------------------------------------
# LiveFeed (stub)
# ---------------------------------------------------------------------------


class LiveFeed:
    """Binance WebSocket combined stream feed (stub — requires ``websockets``).

    Connects to::

        wss://stream.binance.com:9443/stream?streams=<sym1>@bookTicker/<sym2>@bookTicker/...

    Subscribe message format (sent after connect)::

        {
            "method": "SUBSCRIBE",
            "params": ["btcusdt@bookTicker", "ethusdt@bookTicker", ...],
            "id": 1
        }

    Each incoming message is a combined stream envelope::

        {
            "stream": "btcusdt@bookticker",
            "data": { "u": ..., "s": "BTCUSDT", "b": "...", "B": "...", "a": "...", "A": "..." }
        }

    References:
        https://binance-docs.github.io/apidocs/spot/en/#individual-symbol-book-ticker-streams
        https://binance-docs.github.io/apidocs/spot/en/#websocket-market-streams
    """

    WS_BASE_URL = "wss://stream.binance.com:9443/stream"
    TESTNET_WS_URL = "wss://testnet.binance.vision/stream"

    def __init__(
        self,
        cfg: BotConfig,
        symbols: list[str],
        testnet: bool = False,
    ) -> None:
        self.cfg = cfg
        self.symbols = [s.upper() for s in symbols]
        self._ws_url = self.TESTNET_WS_URL if testnet else self.WS_BASE_URL
        self._subscribers: list[Subscriber] = []
        self._running = False

    def subscribe(self, callback: Subscriber) -> None:
        self._subscribers.append(callback)

    def _build_stream_url(self) -> str:
        streams = "/".join(f"{s.lower()}@bookTicker" for s in self.symbols)
        return f"{self._ws_url}?streams={streams}"

    def _subscribe_message(self) -> str:
        params = [f"{s.lower()}@bookTicker" for s in self.symbols]
        return json.dumps({"method": "SUBSCRIBE", "params": params, "id": 1})

    async def run(self) -> None:
        """Connect to Binance WebSocket and stream book ticker updates.

        Requires: ``pip install websockets``
        """
        try:
            import websockets  # type: ignore[import]
        except ImportError:
            raise ImportError(
                "LiveFeed requires 'websockets': pip install websockets>=12.0"
            ) from None

        url = self._build_stream_url()
        logger.info("LiveFeed connecting to %s", url)
        self._running = True

        async for ws in websockets.connect(url, ping_interval=20, ping_timeout=10):
            try:
                await ws.send(self._subscribe_message())
                async for raw_msg in ws:
                    if not self._running:
                        return
                    try:
                        envelope = json.loads(raw_msg)
                        snapshot = self._parse_message(envelope)
                        if snapshot is not None:
                            for cb in self._subscribers:
                                await cb([snapshot])
                    except Exception:
                        logger.exception("LiveFeed parse error")
            except Exception:
                if not self._running:
                    return
                logger.warning("LiveFeed connection lost, reconnecting…")
                await asyncio.sleep(1.0)

    def stop(self) -> None:
        self._running = False

    def _parse_message(self, envelope: dict) -> Optional[MarketSnapshot]:
        """Parse combined stream envelope into MarketSnapshot."""
        data = envelope.get("data")
        if data is None:
            return None
        try:
            return normalize_book_ticker(data, exchange="binance")
        except (KeyError, ValueError, TypeError):
            logger.debug("Could not parse message: %s", envelope)
            return None
