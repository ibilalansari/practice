"""Normalize raw Binance API / WebSocket responses into MarketSnapshot objects.

Also provides VWAP and slippage estimation utilities used by strategies
and the paper trader.
"""

from __future__ import annotations

import time
from typing import Any

from binance_bot.core.models import MarketSnapshot, OrderBook, PriceLevel


# ---------------------------------------------------------------------------
# Raw API → MarketSnapshot
# ---------------------------------------------------------------------------


def normalize_book_ticker(raw: dict[str, Any], exchange: str = "binance") -> MarketSnapshot:
    """Parse a Binance bookTicker WebSocket message.

    Expected format::

        {
          "u": 400900217,
          "s": "BNBUSDT",
          "b": "25.35190000",
          "B": "31.21000000",
          "a": "25.36520000",
          "A": "40.66000000"
        }
    """
    symbol = raw["s"]
    best_bid = float(raw["b"])
    best_ask = float(raw["a"])
    bid_qty = float(raw.get("B", 0))
    ask_qty = float(raw.get("A", 0))

    order_book = OrderBook(
        bids=[PriceLevel(best_bid, bid_qty)],
        asks=[PriceLevel(best_ask, ask_qty)],
    )

    base, quote = _split_symbol(symbol)

    return MarketSnapshot(
        symbol=symbol,
        base_asset=base,
        quote_asset=quote,
        exchange=exchange,
        best_bid=best_bid,
        best_ask=best_ask,
        order_book=order_book,
        timestamp=time.time(),
    )


def normalize_depth_snapshot(
    symbol: str,
    raw: dict[str, Any],
    exchange: str = "binance",
) -> MarketSnapshot:
    """Parse a Binance REST /depth or depth@stream WebSocket payload.

    Expected format::

        {
          "bids": [["price", "qty"], ...],
          "asks": [["price", "qty"], ...],
        }
    """
    bids = [PriceLevel(float(p), float(q)) for p, q in raw.get("bids", [])]
    asks = [PriceLevel(float(p), float(q)) for p, q in raw.get("asks", [])]

    # Binance returns already sorted; ensure descending bids / ascending asks
    bids.sort(key=lambda l: l.price, reverse=True)
    asks.sort(key=lambda l: l.price)

    order_book = OrderBook(bids=bids, asks=asks)
    best_bid = bids[0].price if bids else 0.0
    best_ask = asks[0].price if asks else 0.0

    base, quote = _split_symbol(symbol)

    return MarketSnapshot(
        symbol=symbol,
        base_asset=base,
        quote_asset=quote,
        exchange=exchange,
        best_bid=best_bid,
        best_ask=best_ask,
        order_book=order_book,
        timestamp=time.time(),
    )


# ---------------------------------------------------------------------------
# VWAP fill estimation
# ---------------------------------------------------------------------------


def estimate_fill_price(
    order_book_levels: list[PriceLevel],
    order_size_usd: float,
    side: str = "ask",
) -> tuple[float, float]:
    """Walk the order book to get VWAP fill price and filled notional.

    Parameters
    ----------
    order_book_levels:
        Asks (ascending) when buying, bids (descending) when selling.
    order_size_usd:
        Total notional in quote asset (USDT) we want to trade.
    side:
        ``"ask"`` when buying (we walk asks), ``"bid"`` when selling.

    Returns
    -------
    (vwap_price, filled_notional_usd)
    """
    remaining = order_size_usd
    total_cost = 0.0
    total_base = 0.0

    for level in order_book_levels:
        if remaining <= 0:
            break
        available_notional = level.price * level.quantity
        fill_notional = min(remaining, available_notional)
        fill_base = fill_notional / level.price
        total_cost += fill_notional
        total_base += fill_base
        remaining -= fill_notional

    if total_base <= 0:
        # No liquidity at all — return best price with zero fill
        best = order_book_levels[0].price if order_book_levels else 0.0
        return best, 0.0

    vwap = total_cost / total_base
    return vwap, total_cost  # filled notional (may be < order_size_usd if book is thin)


def estimate_slippage(
    snapshot: MarketSnapshot,
    order_size_usd: float,
    impact_factor: float = 0.10,
) -> float:
    """Return estimated slippage as a fraction of mid-price.

    Uses the maximum of two methods:
    1. Linear market-impact:  slippage = impact_factor * (order / liquidity)
    2. Book-walk VWAP deviation from best price.
    """
    mid = snapshot.mid_price
    if mid <= 0:
        return 0.01  # fallback

    # --- Method 1: linear impact ---
    liq = snapshot.order_book.ask_liquidity() + snapshot.order_book.bid_liquidity()
    if liq > 0:
        impact_slippage = impact_factor * (order_size_usd / liq)
    else:
        impact_slippage = impact_factor  # no liquidity info

    # --- Method 2: VWAP deviation ---
    best_ask = snapshot.best_ask
    vwap, filled = estimate_fill_price(snapshot.order_book.asks, order_size_usd, "ask")
    if filled > 0 and best_ask > 0:
        vwap_slippage = abs(vwap - best_ask) / best_ask
    else:
        vwap_slippage = 0.0

    return max(impact_slippage, vwap_slippage)


def available_liquidity(
    snapshot: MarketSnapshot,
    side: str = "ask",
    max_slippage_pct: float = 0.005,
) -> float:
    """Return USD liquidity available within max_slippage_pct of best price."""
    if side == "ask":
        levels = snapshot.order_book.asks
        ref = snapshot.best_ask
        cutoff = ref * (1.0 + max_slippage_pct) if ref else 0.0
        return sum(lv.notional for lv in levels if lv.price <= cutoff)
    else:
        levels = snapshot.order_book.bids
        ref = snapshot.best_bid
        cutoff = ref * (1.0 - max_slippage_pct) if ref else 0.0
        return sum(lv.notional for lv in levels if lv.price >= cutoff)


# ---------------------------------------------------------------------------
# Symbol helpers
# ---------------------------------------------------------------------------

_KNOWN_QUOTES = ("USDT", "BUSD", "USDC", "BTC", "ETH", "BNB")


def _split_symbol(symbol: str) -> tuple[str, str]:
    """Return (base_asset, quote_asset) for a Binance symbol string."""
    for q in _KNOWN_QUOTES:
        if symbol.endswith(q):
            base = symbol[: -len(q)]
            if base:
                return base, q
    # Fallback: last 4 chars as quote
    return symbol[:-4], symbol[-4:]
