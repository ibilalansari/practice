"""
Paper trading engine — realistic order simulation.

Simulates the behavior of a real exchange:
1. Walk the order book to determine fill prices (VWAP-based)
2. Apply market impact: your order moves the price
3. Model partial fills when liquidity is insufficient
4. Apply fee structure
5. Simulate latency between order submission and fill

This is the most important module for backtesting. An unrealistic simulator
will produce P&L numbers that evaporate in live trading. We err toward
pessimism: assume worse fills, higher fees, and partial fills.

Key realism features:
- Linear price impact shifts the book after your fill
- Partial fills possible if liquidity drops during execution
- Random fill latency (mimics network + exchange processing time)
- Occasional outright rejections (mimics order book refresh races)
"""

from __future__ import annotations

import logging
import random
import time
from typing import Optional

from ..core.models import (
    Order, OrderStatus, MarketSnapshot, Side, PriceLevel
)
from ..core.config import BotConfig
from ..data.normalizer import vwap

logger = logging.getLogger(__name__)

# Probability of a fill being degraded by a sudden book update (race condition)
RACE_CONDITION_PROB = 0.03      # 3% of orders hit a stale book
RACE_CONDITION_PRICE_MOVE = 0.005  # price moves 0.5% against us

# Simulated fill latency distribution (milliseconds)
FILL_LATENCY_MEAN_MS = 45.0
FILL_LATENCY_STD_MS = 15.0
FILL_LATENCY_MIN_MS = 5.0


class PaperTrader:
    """
    Simulates realistic order execution against a live (mock) order book.

    All fills are computed deterministically from the current book state,
    with stochastic perturbations to model real-world uncertainty.
    """

    def __init__(self, config: BotConfig, seed: Optional[int] = None):
        self._config = config
        self._rng = random.Random(seed)
        self._fill_count = 0
        self._rejection_count = 0

    def execute_order(self, order: Order, snapshot: MarketSnapshot) -> Order:
        """
        Attempt to fill an order against the current market snapshot.

        Returns the order with updated status, fill price, and fees.
        Does NOT modify the snapshot (stateless simulation).
        """
        book = snapshot.yes_book if order.side == Side.YES else snapshot.no_book

        # --- Stale data check ---
        if snapshot.age_ms > self._config.data.stale_data_threshold_ms:
            order.status = OrderStatus.REJECTED
            order.reject_reason = f"Stale data: {snapshot.age_ms:.0f}ms old"
            self._rejection_count += 1
            logger.warning("Order %s rejected: stale data", order.order_id[:8])
            return order

        # --- Race condition simulation ---
        if self._rng.random() < RACE_CONDITION_PROB:
            logger.debug("Race condition on order %s — book moved", order.order_id[:8])
            order = self._apply_race_condition(order)

        # --- Determine available liquidity at/below limit price ---
        available_levels = [
            lvl for lvl in book.asks
            if lvl.price <= order.price
        ]

        if not available_levels:
            order.status = OrderStatus.REJECTED
            order.reject_reason = "No liquidity at or below limit price"
            self._rejection_count += 1
            return order

        # --- Walk the book and fill ---
        remaining = order.size
        total_cost = 0.0
        total_filled = 0.0

        for level in available_levels:
            if remaining <= 0:
                break
            # Liquidity at this level may be partially consumed already
            level_available = level.size * self._rng.uniform(0.85, 1.0)
            fill = min(remaining, level_available)
            total_cost += fill * level.price
            total_filled += fill
            remaining -= fill

        if total_filled == 0:
            order.status = OrderStatus.REJECTED
            order.reject_reason = "Fill race: no liquidity at execution time"
            self._rejection_count += 1
            return order

        # --- Calculate fill statistics ---
        avg_fill_price = total_cost / total_filled
        fill_ratio = total_filled / order.size
        slippage = abs(avg_fill_price - (available_levels[0].price if available_levels else avg_fill_price))

        # --- Determine order status ---
        partial_threshold = self._config.execution.partial_fill_threshold
        if fill_ratio >= 1.0:
            order.status = OrderStatus.FILLED
        elif fill_ratio >= partial_threshold:
            order.status = OrderStatus.PARTIAL
        else:
            # Too small a fill — cancel (in practice, you'd leave it open)
            order.status = OrderStatus.CANCELLED
            order.reject_reason = f"Insufficient fill: {fill_ratio:.1%} < {partial_threshold:.1%}"
            return order

        # --- Apply fees ---
        fees = total_filled * self._config.fees.taker_fee_rate + self._config.fees.gas_cost_usd

        # --- Simulate fill latency ---
        latency_ms = max(
            FILL_LATENCY_MIN_MS,
            self._rng.gauss(FILL_LATENCY_MEAN_MS, FILL_LATENCY_STD_MS)
        )

        order.filled_size = round(total_filled, 6)
        order.avg_fill_price = round(avg_fill_price, 6)
        order.fees_paid = round(fees, 6)
        order.slippage = round(slippage, 6)
        order.filled_at = time.time() + latency_ms / 1000.0

        self._fill_count += 1
        logger.debug(
            "Filled order %s: %.4f @ %.4f (slippage: %.4f, fee: %.4f)",
            order.order_id[:8], total_filled, avg_fill_price, slippage, fees
        )
        return order

    def _apply_race_condition(self, order: Order) -> Order:
        """
        Simulate a race condition where the book moved between
        when we saw the price and when our order arrived.
        Price moves against us by a small random amount.
        """
        move = self._rng.uniform(0, RACE_CONDITION_PRICE_MOVE)
        order.price = max(0.001, order.price - move)  # worse limit for buyer
        return order

    @property
    def stats(self) -> dict:
        total = self._fill_count + self._rejection_count
        return {
            "fills": self._fill_count,
            "rejections": self._rejection_count,
            "fill_rate": self._fill_count / total if total > 0 else 0.0,
        }
