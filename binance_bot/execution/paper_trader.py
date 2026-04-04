"""Realistic paper trading engine.

Simulates order execution with:
- VWAP-based fill prices (walks the order book)
- Random fill latency (Gaussian distribution)
- Race condition simulation (3% probability)
- Partial fill support (configurable threshold)
- Taker fee deduction
- Stale data rejection
"""

from __future__ import annotations

import asyncio
import random
import time
from typing import Optional

from binance_bot.core.config import BotConfig
from binance_bot.core.exceptions import (
    InsufficientLiquidityError,
    OrderRejectedError,
    StaleDataError,
)
from binance_bot.core.models import (
    LegRecord,
    MarketSnapshot,
    OrderBook,
    OrderStatus,
    PriceLevel,
    Side,
)
from binance_bot.data.normalizer import estimate_fill_price


class PaperTrader:
    """Simulates order execution against a live (or mock) order book.

    All methods are async so they can model realistic latency.
    """

    def __init__(self, cfg: BotConfig, rng_seed: Optional[int] = None) -> None:
        self.cfg = cfg
        self._rng = random.Random(rng_seed)
        self._fill_count = 0
        self._rejection_count = 0

    async def execute_leg(
        self,
        leg_index: int,
        symbol: str,
        side: Side,
        size_usd: float,
        snapshot: MarketSnapshot,
        limit_price: Optional[float] = None,
    ) -> LegRecord:
        """Simulate execution of a single order leg.

        Parameters
        ----------
        leg_index: position in the multi-leg trade (0, 1, 2)
        symbol: trading pair, e.g. "BTCUSDT"
        side: BUY or SELL
        size_usd: notional amount in quote asset (USDT)
        snapshot: current market snapshot (used for fill price and book)
        limit_price: if set, reject fills worse than this price
        """
        start_time = time.time()

        # 1. Check staleness
        if snapshot.is_stale(self.cfg.data.max_staleness_s):
            age_ms = (time.time() - snapshot.timestamp) * 1000
            self._rejection_count += 1
            return LegRecord(
                leg_index=leg_index,
                symbol=symbol,
                side=side,
                requested_size_usd=size_usd,
                filled_size_usd=0.0,
                fill_price=0.0,
                fee_usd=0.0,
                status=OrderStatus.REJECTED,
                latency_ms=0.0,
                error=f"Stale data: age={age_ms:.0f}ms",
            )

        # 2. Simulate network latency
        latency_ms = max(
            1.0,
            self._rng.gauss(self.cfg.execution.latency_mean_ms, self.cfg.execution.latency_std_ms),
        )
        await asyncio.sleep(latency_ms / 1000.0)

        # 3. Race condition: price moves against us
        race = self._rng.random() < self.cfg.execution.race_condition_prob
        if race:
            race_magnitude = 0.005  # 0.5 % adverse move
            if side == Side.BUY:
                adjusted_book = _shift_asks(snapshot.order_book, 1.0 + race_magnitude)
            else:
                adjusted_book = _shift_bids(snapshot.order_book, 1.0 - race_magnitude)
        else:
            adjusted_book = snapshot.order_book

        # 4. Walk the order book for VWAP fill price
        if side == Side.BUY:
            levels = adjusted_book.asks
        else:
            levels = adjusted_book.bids

        if not levels:
            self._rejection_count += 1
            return LegRecord(
                leg_index=leg_index,
                symbol=symbol,
                side=side,
                requested_size_usd=size_usd,
                filled_size_usd=0.0,
                fill_price=0.0,
                fee_usd=0.0,
                status=OrderStatus.REJECTED,
                latency_ms=latency_ms,
                error="No liquidity",
            )

        vwap, filled_usd = estimate_fill_price(levels, size_usd, side.value.lower())

        # 5. Limit price check
        if limit_price is not None:
            if side == Side.BUY and vwap > limit_price * 1.001:
                self._rejection_count += 1
                return LegRecord(
                    leg_index=leg_index,
                    symbol=symbol,
                    side=side,
                    requested_size_usd=size_usd,
                    filled_size_usd=0.0,
                    fill_price=vwap,
                    fee_usd=0.0,
                    status=OrderStatus.REJECTED,
                    latency_ms=latency_ms,
                    error=f"Limit price breach: fill={vwap:.6f} limit={limit_price:.6f}",
                )
            if side == Side.SELL and vwap < limit_price * 0.999:
                self._rejection_count += 1
                return LegRecord(
                    leg_index=leg_index,
                    symbol=symbol,
                    side=side,
                    requested_size_usd=size_usd,
                    filled_size_usd=0.0,
                    fill_price=vwap,
                    fee_usd=0.0,
                    status=OrderStatus.REJECTED,
                    latency_ms=latency_ms,
                    error=f"Limit price breach: fill={vwap:.6f} limit={limit_price:.6f}",
                )

        # 6. Determine fill status
        fill_ratio = filled_usd / size_usd if size_usd > 0 else 0.0
        if fill_ratio >= 0.999:
            status = OrderStatus.FILLED
        elif fill_ratio >= self.cfg.execution.max_partial_fill_pct:
            status = OrderStatus.PARTIAL
        else:
            self._rejection_count += 1
            return LegRecord(
                leg_index=leg_index,
                symbol=symbol,
                side=side,
                requested_size_usd=size_usd,
                filled_size_usd=filled_usd,
                fill_price=vwap,
                fee_usd=0.0,
                status=OrderStatus.REJECTED,
                latency_ms=latency_ms,
                error=f"Partial fill below threshold: {fill_ratio:.1%} < {self.cfg.execution.max_partial_fill_pct:.1%}",
            )

        # 7. Fees (taker model)
        fee_usd = filled_usd * self.cfg.fees.taker_pct

        self._fill_count += 1
        elapsed_ms = (time.time() - start_time) * 1000

        return LegRecord(
            leg_index=leg_index,
            symbol=symbol,
            side=side,
            requested_size_usd=size_usd,
            filled_size_usd=filled_usd,
            fill_price=vwap,
            fee_usd=fee_usd,
            status=status,
            latency_ms=elapsed_ms,
        )

    @property
    def fill_count(self) -> int:
        return self._fill_count

    @property
    def rejection_count(self) -> int:
        return self._rejection_count

    @property
    def fill_rate(self) -> float:
        total = self._fill_count + self._rejection_count
        return self._fill_count / total if total > 0 else 0.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _shift_asks(book: OrderBook, factor: float) -> OrderBook:
    """Return a copy of the book with all ask prices multiplied by factor."""
    new_asks = [PriceLevel(lv.price * factor, lv.quantity) for lv in book.asks]
    return OrderBook(bids=list(book.bids), asks=new_asks)


def _shift_bids(book: OrderBook, factor: float) -> OrderBook:
    """Return a copy of the book with all bid prices multiplied by factor."""
    new_bids = [PriceLevel(lv.price * factor, lv.quantity) for lv in book.bids]
    return OrderBook(bids=new_bids, asks=list(book.asks))
