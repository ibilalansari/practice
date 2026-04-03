"""
Data feed layer.

Two implementations:
1. MockFeed   — deterministic synthetic data for testing / paper trading
2. LiveFeed   — real WebSocket connection (structure ready, stub for demo)

The MockFeed generates realistic order books with:
- Mean-reverting prices (Ornstein-Uhlenbeck process)
- Stochastic liquidity that clusters at round numbers
- Occasional deliberate mispricing events to exercise the arb detector
"""

from __future__ import annotations

import asyncio
import logging
import math
import random
import time
from typing import AsyncIterator, Callable, Optional

from ..core.models import MarketSnapshot, OrderBook, PriceLevel
from ..core.config import DataConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Market template — defines long-run behaviour of each simulated market
# ---------------------------------------------------------------------------

MOCK_MARKETS = [
    {
        "market_id": "MKT-001",
        "name": "US Presidential Election: Democrat wins",
        "yes_mid": 0.52,
        "mean_reversion": 0.05,
        "vol": 0.008,
        "liquidity_scale": 2000.0,
        "category": "politics",
        "tags": ["election", "US"],
    },
    {
        "market_id": "MKT-002",
        "name": "US Presidential Election: Republican wins",
        "yes_mid": 0.47,          # complement of MKT-001 (should ~sum to 1)
        "mean_reversion": 0.05,
        "vol": 0.008,
        "liquidity_scale": 2000.0,
        "category": "politics",
        "tags": ["election", "US"],
        "complement_of": "MKT-001",   # used by cross-market strategy
    },
    {
        "market_id": "MKT-003",
        "name": "Fed raises rates in Q2",
        "yes_mid": 0.61,
        "mean_reversion": 0.03,
        "vol": 0.006,
        "liquidity_scale": 1500.0,
        "category": "macro",
        "tags": ["fed", "rates"],
    },
    {
        "market_id": "MKT-004",
        "name": "BTC above $100k by year end",
        "yes_mid": 0.38,
        "mean_reversion": 0.02,
        "vol": 0.015,             # higher vol for crypto
        "liquidity_scale": 3000.0,
        "category": "crypto",
        "tags": ["btc", "price"],
    },
    {
        "market_id": "MKT-005",
        "name": "SpaceX Starship reaches orbit",
        "yes_mid": 0.72,
        "mean_reversion": 0.04,
        "vol": 0.005,
        "liquidity_scale": 800.0,   # thinner market
        "category": "tech",
        "tags": ["spacex", "starship"],
    },
    {
        "market_id": "MKT-006",
        "name": "Global recession declared by IMF",
        "yes_mid": 0.29,
        "mean_reversion": 0.03,
        "vol": 0.007,
        "liquidity_scale": 1200.0,
        "category": "macro",
        "tags": ["recession", "macro"],
    },
]

# Probability of a deliberate mispricing event each tick (per market)
MISPRICING_PROBABILITY = 0.04   # ~4% of ticks per market
MISPRICING_MAGNITUDE = 0.03     # up to 3 cents mispricing


# ---------------------------------------------------------------------------
# Synthetic order book builder
# ---------------------------------------------------------------------------

def _build_orderbook(mid: float, liquidity_scale: float, depth: int = 10) -> OrderBook:
    """
    Build a realistic synthetic order book around a mid price.

    Spread widens as we move away from mid. Liquidity clusters at round
    numbers (e.g. 0.50, 0.55, 0.60) reflecting how retail traders anchor.
    """
    mid = max(0.01, min(0.99, mid))
    spread_base = 0.003 + random.gauss(0, 0.001)   # 0.3% typical spread

    asks: list[PriceLevel] = []
    bids: list[PriceLevel] = []

    for i in range(1, depth + 1):
        # Exponentially widening levels
        offset = spread_base * (i ** 1.3)

        ask_price = round(min(0.999, mid + offset), 4)
        bid_price = round(max(0.001, mid - offset), 4)

        # Liquidity: higher at round-number anchors
        base_size = liquidity_scale / (i ** 1.5) * random.uniform(0.7, 1.3)
        anchor_boost = 1.5 if round(ask_price * 20) == ask_price * 20 else 1.0

        asks.append(PriceLevel(
            price=ask_price,
            size=round(base_size * anchor_boost, 2),
            orders=max(1, int(base_size * anchor_boost / 50)),
        ))
        bids.append(PriceLevel(
            price=bid_price,
            size=round(base_size * anchor_boost * 0.9, 2),
            orders=max(1, int(base_size * anchor_boost * 0.9 / 50)),
        ))

    # Sort correctly
    asks.sort(key=lambda x: x.price)
    bids.sort(key=lambda x: x.price, reverse=True)

    return OrderBook(bids=bids, asks=asks, last_updated=time.time())


# ---------------------------------------------------------------------------
# Mock feed — async generator of market snapshots
# ---------------------------------------------------------------------------

class MockFeed:
    """
    Simulates a real-time prediction market data feed.

    Prices follow an Ornstein-Uhlenbeck process (mean-reverting random walk).
    Deliberately injects mispricing events to test the opportunity engine.
    """

    def __init__(self, config: DataConfig, seed: Optional[int] = None):
        self._config = config
        self._rng = random.Random(seed)
        self._prices: dict[str, float] = {}
        self._subscribers: list[Callable[[MarketSnapshot], None]] = []

        # Initialise state from templates
        for m in MOCK_MARKETS:
            self._prices[m["market_id"]] = m["yes_mid"]

    def subscribe(self, handler: Callable[[MarketSnapshot], None]) -> None:
        self._subscribers.append(handler)

    def _ou_step(self, current: float, mean: float, mean_rev: float, vol: float) -> float:
        """One step of Ornstein-Uhlenbeck mean-reverting process."""
        dt = self._config.mock_update_interval_ms / 1000.0
        drift = mean_rev * (mean - current) * dt
        diffusion = vol * math.sqrt(dt) * self._rng.gauss(0, 1)
        return max(0.01, min(0.99, current + drift + diffusion))

    def _build_snapshot(self, template: dict, mispriced: bool = False) -> MarketSnapshot:
        mid = self._prices[template["market_id"]]
        no_mid = 1.0 - mid   # efficient market default

        if mispriced:
            # Inject a mispricing: push YES + NO away from 1.0
            direction = self._rng.choice([-1, 1])
            magnitude = self._rng.uniform(0.01, MISPRICING_MAGNITUDE)
            if direction == -1:
                # Under-priced: both sides cheaper (YES + NO < 1)
                mid -= magnitude * 0.5
                no_mid -= magnitude * 0.5
            else:
                # Over-priced: both sides expensive (YES + NO > 1)
                mid += magnitude * 0.5
                no_mid += magnitude * 0.5

        liq = template["liquidity_scale"]
        return MarketSnapshot(
            market_id=template["market_id"],
            name=template["name"],
            yes_book=_build_orderbook(mid, liq),
            no_book=_build_orderbook(no_mid, liq * 0.85),
            volume_24h=liq * self._rng.uniform(3, 8),
            open_interest=liq * self._rng.uniform(1.5, 4.0),
            category=template["category"],
            tags=template["tags"],
            timestamp=time.time(),
        )

    async def run(self) -> None:
        """Main loop — emit snapshots at configured interval."""
        logger.info("MockFeed started — %d markets", len(MOCK_MARKETS))
        tick = 0

        while True:
            await asyncio.sleep(self._config.mock_update_interval_ms / 1000.0)
            tick += 1

            for template in MOCK_MARKETS:
                mid = self._prices[template["market_id"]]
                new_mid = self._ou_step(
                    mid,
                    template["yes_mid"],
                    template["mean_reversion"],
                    template["vol"],
                )
                self._prices[template["market_id"]] = new_mid

                # Inject mispricing occasionally
                is_mispriced = self._rng.random() < MISPRICING_PROBABILITY
                snapshot = self._build_snapshot(template, mispriced=is_mispriced)

                if is_mispriced:
                    logger.debug(
                        "Injected mispricing in %s: sum=%.4f",
                        template["market_id"],
                        (snapshot.implied_sum or 0),
                    )

                for handler in self._subscribers:
                    try:
                        handler(snapshot)
                    except Exception as exc:
                        logger.error("Handler error: %s", exc)

    async def stream(self) -> AsyncIterator[MarketSnapshot]:
        """Alternative interface: async generator of snapshots."""
        tick = 0
        while True:
            await asyncio.sleep(self._config.mock_update_interval_ms / 1000.0)
            tick += 1
            for template in MOCK_MARKETS:
                mid = self._prices[template["market_id"]]
                self._prices[template["market_id"]] = self._ou_step(
                    mid,
                    template["yes_mid"],
                    template["mean_reversion"],
                    template["vol"],
                )
                is_mispriced = self._rng.random() < MISPRICING_PROBABILITY
                yield self._build_snapshot(template, mispriced=is_mispriced)

    def get_all_snapshots(self) -> list[MarketSnapshot]:
        """Get current snapshot of all markets (non-streaming, for tests)."""
        return [self._build_snapshot(t) for t in MOCK_MARKETS]

    def get_mispriced_snapshots(self) -> list[MarketSnapshot]:
        """Force-generate mispriced snapshots (for testing the detector)."""
        return [self._build_snapshot(t, mispriced=True) for t in MOCK_MARKETS]


# ---------------------------------------------------------------------------
# Live feed stub — real WebSocket connection structure
# ---------------------------------------------------------------------------

class LiveFeed:
    """
    Real Polymarket CLOB WebSocket feed.

    This is structurally complete but requires valid API credentials
    and active market subscriptions. Swap MockFeed → LiveFeed to go live.

    Polymarket CLOB WebSocket docs:
    https://docs.polymarket.com/#websocket-api
    """

    def __init__(self, config: DataConfig, market_ids: list[str]):
        self._config = config
        self._market_ids = market_ids          # token IDs from markets.py (ALL_TOKEN_IDS)
        self._subscribers: list[Callable[[MarketSnapshot], None]] = []
        # Accumulates partial book state (YES or NO) until both sides arrive
        # Structure: { condition_id: {"yes_book": OrderBook, "no_book": OrderBook} }
        self._book_state: dict[str, dict] = {}

    def subscribe(self, handler: Callable[[MarketSnapshot], None]) -> None:
        self._subscribers.append(handler)

    async def run(self) -> None:
        try:
            import websockets  # type: ignore
        except ImportError:
            raise ImportError("Install websockets: pip install websockets")

        url = self._config.polymarket_ws_url
        logger.info("Connecting to live feed: %s", url)

        # Reconnect loop — WebSocket connections drop periodically
        while True:
            try:
                async with websockets.connect(
                    url,
                    ping_interval=20,   # keep-alive ping every 20s
                    ping_timeout=10,
                ) as ws:
                    logger.info("WebSocket connected")
                    await self._subscribe(ws)
                    async for raw_msg in ws:
                        try:
                            snapshot = self._parse_message(raw_msg)
                            if snapshot:
                                for handler in self._subscribers:
                                    try:
                                        handler(snapshot)
                                    except Exception as exc:
                                        logger.error("Handler error: %s", exc)
                        except Exception as exc:
                            logger.error("Parse error: %s | msg: %s", exc, raw_msg[:200])
            except Exception as exc:
                logger.warning("WebSocket disconnected: %s — reconnecting in 5s", exc)
                await asyncio.sleep(5)

    async def _subscribe(self, ws) -> None:
        """Send subscription message for all tracked token IDs."""
        import json
        subscribe_msg = {
            "auth": {},   # no auth needed for public market data
            "type": "subscribe",
            "channel": "price_change",
            # TODO: market_ids here must be the TOKEN IDs from markets.py (ALL_TOKEN_IDS),
            # NOT condition IDs. The WS API filters by token ID.
            "market_slugs": self._market_ids,
        }
        await ws.send(json.dumps(subscribe_msg))
        logger.info("Subscribed to %d token IDs", len(self._market_ids))

    def _parse_message(self, raw: str) -> Optional[MarketSnapshot]:
        """
        Parse a Polymarket CLOB WebSocket message into a MarketSnapshot.

        Polymarket sends two relevant event types:
        ─────────────────────────────────────────────────────────────
        1. "book" — full order book snapshot for one token (asset_id)
           {
             "event_type": "book",
             "asset_id":   "1234...5678",   ← YES or NO token ID
             "market":     "0xConditionId",
             "buys":  [{"price": "0.50", "size": "200"}, ...],  ← bids
             "sells": [{"price": "0.52", "size": "150"}, ...],  ← asks
             "timestamp": "2024-01-01T00:00:00Z"
           }

        2. "price_change" — incremental update for one or more tokens
           {
             "event_type": "price_change",
             "changes": [
               {"asset_id": "...", "price": "0.52", "side": "SELL", "size": "100"},
               ...
             ]
           }

        We accumulate YES and NO books per market_id, then emit a
        MarketSnapshot once BOTH sides are populated.

        NOTE: Polymarket "buys" = bids (someone willing to buy), "sells" = asks.
        """
        import json
        from .markets import TOKEN_TO_MARKET, CONDITION_TO_MARKET

        try:
            msg = json.loads(raw)
        except json.JSONDecodeError as exc:
            logger.warning("JSON decode error: %s | raw=%s", exc, raw[:200])
            return None

        event_type = msg.get("event_type") or msg.get("type")

        # ── Full book snapshot ────────────────────────────────────────────────
        if event_type == "book":
            asset_id = msg.get("asset_id", "")
            market_info = TOKEN_TO_MARKET.get(asset_id)
            if market_info is None:
                return None  # token not in our watch list

            bids = [
                PriceLevel(price=float(lvl["price"]), size=float(lvl["size"]))
                for lvl in msg.get("buys", [])
            ]
            asks = [
                PriceLevel(price=float(lvl["price"]), size=float(lvl["size"]))
                for lvl in msg.get("sells", [])
            ]
            bids.sort(key=lambda x: x.price, reverse=True)
            asks.sort(key=lambda x: x.price)

            book = OrderBook(bids=bids, asks=asks, last_updated=time.time())

            # Store partial book state until the other side arrives
            condition_id = market_info["condition_id"]
            is_yes = (asset_id == market_info["yes_token_id"])
            self._book_state.setdefault(condition_id, {})[
                "yes_book" if is_yes else "no_book"
            ] = book

            return self._try_build_snapshot(condition_id, market_info)

        # ── Incremental price change ──────────────────────────────────────────
        if event_type == "price_change":
            # Apply each change to the stored book, then rebuild snapshot
            last_snapshot = None
            for change in msg.get("changes", []):
                asset_id = change.get("asset_id", "")
                market_info = TOKEN_TO_MARKET.get(asset_id)
                if market_info is None:
                    continue

                condition_id = market_info["condition_id"]
                is_yes = (asset_id == market_info["yes_token_id"])
                side_key = "yes_book" if is_yes else "no_book"

                existing_book: Optional[OrderBook] = (
                    self._book_state.get(condition_id, {}).get(side_key)
                )
                if existing_book is None:
                    continue  # haven't received full book yet — skip delta

                price = float(change["price"])
                size = float(change["size"])
                side = change.get("side", "")  # "BUY" = bid, "SELL" = ask

                # Update the relevant level in the book
                if side == "SELL":   # ask level
                    existing_book.asks = [
                        lvl for lvl in existing_book.asks if lvl.price != price
                    ]
                    if size > 0:
                        existing_book.asks.append(PriceLevel(price=price, size=size))
                    existing_book.asks.sort(key=lambda x: x.price)
                else:                # bid level
                    existing_book.bids = [
                        lvl for lvl in existing_book.bids if lvl.price != price
                    ]
                    if size > 0:
                        existing_book.bids.append(PriceLevel(price=price, size=size))
                    existing_book.bids.sort(key=lambda x: x.price, reverse=True)

                existing_book.last_updated = time.time()
                last_snapshot = self._try_build_snapshot(condition_id, market_info)

            return last_snapshot

        return None

    def _try_build_snapshot(
        self, condition_id: str, market_info: dict
    ) -> Optional["MarketSnapshot"]:
        """
        Build a MarketSnapshot if both YES and NO books are available.
        Returns None if we're still waiting for one side.
        """
        state = self._book_state.get(condition_id, {})
        yes_book = state.get("yes_book")
        no_book = state.get("no_book")

        if yes_book is None or no_book is None:
            return None  # still waiting for the other side

        return MarketSnapshot(
            market_id=condition_id,
            name=market_info["name"],
            yes_book=yes_book,
            no_book=no_book,
            category=market_info.get("category", "general"),
            tags=[market_info.get("category", "")],
            timestamp=time.time(),
        )
