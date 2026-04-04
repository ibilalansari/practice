"""Reusable test fixtures for strategy and execution tests.

All snapshots use ``exchange="mock"`` and have a recent timestamp so
they are not considered stale.
"""

from __future__ import annotations

import time

from binance_bot.core.models import MarketSnapshot, OrderBook, PriceLevel


def _book(bids: list[tuple[float, float]], asks: list[tuple[float, float]]) -> OrderBook:
    return OrderBook(
        bids=[PriceLevel(p, q) for p, q in bids],
        asks=[PriceLevel(p, q) for p, q in asks],
    )


def _snap(
    symbol: str,
    base: str,
    quote: str,
    bid: float,
    ask: float,
    exchange: str = "mock",
    stale: bool = False,
    book_depth: int = 3,
) -> MarketSnapshot:
    ts = 0.0 if stale else time.time()
    half_spread = (ask - bid) / 2
    mid = (bid + ask) / 2

    bids = [(bid - half_spread * i * 0.3, 10_000 / bid) for i in range(book_depth)]
    asks = [(ask + half_spread * i * 0.3, 10_000 / ask) for i in range(book_depth)]

    return MarketSnapshot(
        symbol=symbol,
        base_asset=base,
        quote_asset=quote,
        exchange=exchange,
        best_bid=bid,
        best_ask=ask,
        order_book=_book(bids, asks),
        timestamp=ts,
    )


# ---------------------------------------------------------------------------
# Triangular arb scenarios
# ---------------------------------------------------------------------------

# USDT → BTC → ETH → USDT
# Forward factor = ETHUSDT_bid / (BTCUSDT_ask * ETHBTC_ask)
# Neutral: 3100 / (65000 * 0.0477) = 3100 / 3100.5 ≈ 0.9998  (no arb)

def make_neutral_triangle():
    """Triangle where forward and reverse both have sub-threshold returns."""
    btcusdt = _snap("BTCUSDT", "BTC", "USDT", bid=64990.0, ask=65010.0)
    ethbtc  = _snap("ETHBTC",  "ETH", "BTC",  bid=0.04768, ask=0.04772)
    ethusdt = _snap("ETHUSDT", "ETH", "USDT", bid=3099.0,  ask=3101.0)
    return btcusdt, ethbtc, ethusdt


def make_forward_arb_triangle():
    """Triangle with a profitable forward cycle (USDT→BTC→ETH→USDT).

    Forward factor = ETHUSDT_bid / (BTCUSDT_ask * ETHBTC_ask)
                   = 3200 / (65000 * 0.04769)
                   = 3200 / 3099.85
                   ≈ 1.0323  (+3.23% gross, +2.93% net after 3×0.1% fees)
    """
    btcusdt = _snap("BTCUSDT", "BTC", "USDT", bid=64990.0, ask=65000.0)
    ethbtc  = _snap("ETHBTC",  "ETH", "BTC",  bid=0.04760, ask=0.04769)
    # Inflated ETHUSDT bid → makes forward cycle profitable
    ethusdt = _snap("ETHUSDT", "ETH", "USDT", bid=3200.0,  ask=3202.0)
    return btcusdt, ethbtc, ethusdt


def make_reverse_arb_triangle():
    """Triangle with a profitable reverse cycle (USDT→ETH→BTC→USDT).

    Reverse factor = BTCUSDT_bid * ETHBTC_bid / ETHUSDT_ask
                   = 65000 * 0.04900 / 3100
                   = 3185 / 3100
                   ≈ 1.0274  (+2.74% gross, +2.44% net)
    """
    # Inflated ETHBTC bid → makes reverse cycle profitable
    btcusdt = _snap("BTCUSDT", "BTC", "USDT", bid=65000.0, ask=65010.0)
    ethbtc  = _snap("ETHBTC",  "ETH", "BTC",  bid=0.04900, ask=0.04905)
    ethusdt = _snap("ETHUSDT", "ETH", "USDT", bid=3099.0,  ask=3100.0)
    return btcusdt, ethbtc, ethusdt


def make_marginal_triangle():
    """Triangle right at the profitability threshold (net ≈ min_roi)."""
    # Forward factor ≈ 1 + 3*0.001 + 0.0015 = 1.0045 → net ≈ 0.0015
    btcusdt = _snap("BTCUSDT", "BTC", "USDT", bid=64990.0, ask=65000.0)
    ethbtc  = _snap("ETHBTC",  "ETH", "BTC",  bid=0.04769, ask=0.04772)
    # ETHUSDT bid slightly above neutral
    ethusdt = _snap("ETHUSDT", "ETH", "USDT", bid=3104.8,  ask=3105.0)
    return btcusdt, ethbtc, ethusdt


def make_thin_liquidity_triangle():
    """Profitable signal but almost no liquidity at touch."""
    btcusdt = MarketSnapshot(
        symbol="BTCUSDT", base_asset="BTC", quote_asset="USDT",
        exchange="mock", best_bid=64990.0, best_ask=65000.0,
        order_book=_book([(64990, 0.001)], [(65000, 0.001)]),   # only $65 each side
        timestamp=time.time(),
    )
    ethbtc = _snap("ETHBTC", "ETH", "BTC", bid=0.04760, ask=0.04769)
    ethusdt = _snap("ETHUSDT", "ETH", "USDT", bid=3200.0, ask=3202.0)
    return btcusdt, ethbtc, ethusdt


def make_stale_triangle():
    """One leg with a stale timestamp."""
    btcusdt = _snap("BTCUSDT", "BTC", "USDT", bid=64990.0, ask=65000.0, stale=True)
    ethbtc  = _snap("ETHBTC",  "ETH", "BTC",  bid=0.04760, ask=0.04769)
    ethusdt = _snap("ETHUSDT", "ETH", "USDT", bid=3200.0,  ask=3202.0)
    return btcusdt, ethbtc, ethusdt


# ---------------------------------------------------------------------------
# Cross-exchange scenarios
# ---------------------------------------------------------------------------

def make_cross_exchange_arb():
    """Exchange A bid > Exchange B ask (sell on A, buy on B).

    Spread: (65500 - 65000) / 65000 ≈ 0.77%  gross
            0.77% - 2×0.1% fees = 0.57%  net  > 0.15% threshold  ✓
    """
    snap_a = _snap("BTCUSDT", "BTC", "USDT", bid=65500.0, ask=65510.0, exchange="mock")
    snap_b = _snap("BTCUSDT", "BTC", "USDT", bid=64990.0, ask=65000.0, exchange="mock_b")
    return snap_a, snap_b


def make_cross_exchange_neutral():
    """Same price on both exchanges — no spread after fees."""
    snap_a = _snap("BTCUSDT", "BTC", "USDT", bid=65000.0, ask=65005.0, exchange="mock")
    snap_b = _snap("BTCUSDT", "BTC", "USDT", bid=65000.0, ask=65005.0, exchange="mock_b")
    return snap_a, snap_b


# ---------------------------------------------------------------------------
# Portfolio helpers
# ---------------------------------------------------------------------------

def make_portfolio(capital: float = 10_000.0):
    from binance_bot.core.models import PortfolioState
    p = PortfolioState(
        cash_usdt=capital,
        peak_equity=capital,
    )
    return p
