"""
Order book normalization.

Prediction markets from different venues use different wire formats.
This module normalizes them into our canonical OrderBook/MarketSnapshot.

Also provides utilities for:
- Aggregating thin order books
- Computing VWAP (volume-weighted average price) for a given order size
- Estimating market impact
"""

from __future__ import annotations

import logging
from typing import Optional

from ..core.models import OrderBook, PriceLevel

logger = logging.getLogger(__name__)


def vwap(book: OrderBook, side: str, size_usd: float) -> tuple[float, float]:
    """
    Calculate the volume-weighted average price and actual fill for an order
    of `size_usd` USDC on the given side ('buy' or 'sell').

    Returns:
        (avg_price, filled_size_usd)
        avg_price will be worse than best price as we walk the book.
        filled_size_usd may be < size_usd if book is thin.

    This is the most honest way to estimate execution cost:
    it literally walks the order book and fills level by level.

    Example:
        ask levels: [(0.52, $200), (0.53, $150), (0.54, $100)]
        order: buy $350 USDC worth
        → fills $200 @ 0.52, $150 @ 0.53 = VWAP of 0.524
    """
    levels = book.asks if side == "buy" else book.bids
    if not levels:
        return 0.0, 0.0

    remaining = size_usd
    total_cost = 0.0
    total_filled = 0.0

    for level in levels:
        if remaining <= 0:
            break
        fill = min(remaining, level.size)
        total_cost += fill * level.price
        total_filled += fill
        remaining -= fill

    if total_filled == 0:
        return 0.0, 0.0

    avg_price = total_cost / total_filled
    return avg_price, total_filled


def estimate_slippage(
    book: OrderBook,
    side: str,
    size_usd: float,
    impact_factor: float = 0.15,
) -> float:
    """
    Estimate slippage as deviation from best price.

    Uses two methods and returns the max (conservative):
    1. Book-walk VWAP vs best price
    2. Linear impact model: impact = size / liquidity * impact_factor

    Why conservative? In live markets, your order itself moves the price
    further before full execution (especially in thin books).
    """
    best = book.best_ask if side == "buy" else book.best_bid
    if best is None or best == 0:
        return 1.0  # No liquidity = infinite slippage

    # Method 1: VWAP walk
    avg_price, filled = vwap(book, side, size_usd)
    if filled < size_usd * 0.5:
        return 1.0  # Can't fill even half — effectively no liquidity
    book_walk_slippage = abs(avg_price - best)

    # Method 2: Linear impact
    total_liquidity = sum(lvl.size for lvl in (book.asks if side == "buy" else book.bids))
    if total_liquidity == 0:
        return 1.0
    linear_impact = (size_usd / total_liquidity) * impact_factor

    return max(book_walk_slippage, linear_impact)


def available_liquidity_within_slippage(
    book: OrderBook,
    side: str,
    max_slippage: float,
) -> float:
    """
    How much USDC can be filled before slippage exceeds max_slippage?

    Returns the maximum order size that respects the slippage limit.
    Used to cap order sizes automatically.
    """
    best = book.best_ask if side == "buy" else book.best_bid
    if best is None:
        return 0.0

    levels = book.asks if side == "buy" else book.bids
    max_price = best + max_slippage if side == "buy" else best - max_slippage
    runnable = 0.0

    for level in levels:
        within = (level.price <= max_price) if side == "buy" else (level.price >= max_price)
        if within:
            runnable += level.size
        else:
            break

    return runnable


def merge_orderbooks(books: list[OrderBook]) -> OrderBook:
    """
    Merge multiple order books (e.g. from different venues) into one.
    Useful if aggregating liquidity across exchanges.
    """
    all_asks: dict[float, float] = {}
    all_bids: dict[float, float] = {}

    for book in books:
        for level in book.asks:
            all_asks[level.price] = all_asks.get(level.price, 0) + level.size
        for level in book.bids:
            all_bids[level.price] = all_bids.get(level.price, 0) + level.size

    asks = sorted(
        [PriceLevel(price=p, size=s) for p, s in all_asks.items()],
        key=lambda x: x.price,
    )
    bids = sorted(
        [PriceLevel(price=p, size=s) for p, s in all_bids.items()],
        key=lambda x: x.price,
        reverse=True,
    )
    return OrderBook(asks=asks, bids=bids)
