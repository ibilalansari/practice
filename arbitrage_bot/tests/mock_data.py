"""
Test fixtures — deterministic market data for unit tests.

All prices are carefully crafted to create known arbitrage scenarios.
Each fixture documents exactly what opportunity should be detected
and what the expected profit should be.
"""

from __future__ import annotations

from ..core.models import MarketSnapshot, OrderBook, PriceLevel


def make_orderbook(mid: float, total_liquidity: float = 1000.0, depth: int = 5) -> OrderBook:
    """Build a simple symmetric order book around a mid price."""
    asks = []
    bids = []
    spread = 0.003
    for i in range(1, depth + 1):
        offset = spread * i
        size = total_liquidity / (i * 2)
        asks.append(PriceLevel(price=round(mid + offset, 4), size=size))
        bids.append(PriceLevel(price=round(mid - offset, 4), size=size))
    asks.sort(key=lambda x: x.price)
    bids.sort(key=lambda x: x.price, reverse=True)
    return OrderBook(bids=bids, asks=asks)


# ─────────────────────────────────────────────────────────────────────────────
# Scenario 1: Clean under-priced market
# YES_ask=0.45, NO_ask=0.50 → sum=0.95 → raw gap=0.05
# After fees (2x0.2%) and slippage (~0.5%), net ~≈ 4%
# ─────────────────────────────────────────────────────────────────────────────
UNDERPRICED_CLEAN = MarketSnapshot(
    market_id="TEST-001",
    name="Test: Candidate A wins election",
    yes_book=make_orderbook(0.45, total_liquidity=2000.0),
    no_book=make_orderbook(0.50, total_liquidity=2000.0),
    category="politics",
    tags=["test", "election"],
)

# ─────────────────────────────────────────────────────────────────────────────
# Scenario 2: Marginally under-priced (just above fee threshold)
# YES_ask=0.488, NO_ask=0.503 → sum=0.991 → raw gap=0.009
# Should be detected only if fees are very low, rejected at default config
# ─────────────────────────────────────────────────────────────────────────────
UNDERPRICED_MARGINAL = MarketSnapshot(
    market_id="TEST-002",
    name="Test: Marginal under-pricing",
    yes_book=make_orderbook(0.488, total_liquidity=500.0),
    no_book=make_orderbook(0.503, total_liquidity=500.0),
    category="test",
    tags=["test"],
)

# ─────────────────────────────────────────────────────────────────────────────
# Scenario 3: Over-priced market
# YES_bid=0.58, NO_bid=0.48 → sum=1.06 → excess=0.06
# Selling both sides should yield ~5% after fees
# ─────────────────────────────────────────────────────────────────────────────
OVERPRICED_MARKET = MarketSnapshot(
    market_id="TEST-003",
    name="Test: Over-priced market",
    yes_book=make_orderbook(0.58, total_liquidity=1500.0),
    no_book=make_orderbook(0.48, total_liquidity=1500.0),
    category="crypto",
    tags=["test", "crypto"],
)

# ─────────────────────────────────────────────────────────────────────────────
# Scenario 4: Cross-market complement pair
# Market A: "Candidate wins" YES=0.42
# Market B: "Candidate loses" YES=0.52
# Sum = 0.94 → gap of 0.06 (should be 1.0)
# ─────────────────────────────────────────────────────────────────────────────
CROSS_MARKET_A = MarketSnapshot(
    market_id="TEST-CM-A",
    name="Test: Candidate wins",
    yes_book=make_orderbook(0.42, total_liquidity=1800.0),
    no_book=make_orderbook(0.58, total_liquidity=1800.0),
    category="politics",
    tags=["test", "election", "candidate-x"],
)

CROSS_MARKET_B = MarketSnapshot(
    market_id="TEST-CM-B",
    name="Test: Candidate loses",
    yes_book=make_orderbook(0.52, total_liquidity=1800.0),
    no_book=make_orderbook(0.48, total_liquidity=1800.0),
    category="politics",
    tags=["test", "election", "candidate-x"],
)

# ─────────────────────────────────────────────────────────────────────────────
# Scenario 5: Thin liquidity market
# Good signal but insufficient liquidity → should be filtered out
# ─────────────────────────────────────────────────────────────────────────────
THIN_LIQUIDITY = MarketSnapshot(
    market_id="TEST-005",
    name="Test: Thin liquidity",
    yes_book=make_orderbook(0.44, total_liquidity=30.0),   # < min_liquidity_threshold
    no_book=make_orderbook(0.51, total_liquidity=30.0),
    category="test",
    tags=["test"],
)

# ─────────────────────────────────────────────────────────────────────────────
# Scenario 6: Stale data
# Good signal but timestamp is old → should be rejected
# ─────────────────────────────────────────────────────────────────────────────
STALE_MARKET = MarketSnapshot(
    market_id="TEST-006",
    name="Test: Stale data",
    yes_book=make_orderbook(0.44, total_liquidity=2000.0),
    no_book=make_orderbook(0.51, total_liquidity=2000.0),
    category="test",
    tags=["test"],
    timestamp=0.0,   # Unix epoch — very old
)

# ─────────────────────────────────────────────────────────────────────────────
# Scenario 7: Efficient market (no arb)
# YES + NO ≈ 1.0, no opportunity
# ─────────────────────────────────────────────────────────────────────────────
EFFICIENT_MARKET = MarketSnapshot(
    market_id="TEST-007",
    name="Test: Efficient market",
    yes_book=make_orderbook(0.501, total_liquidity=2000.0),
    no_book=make_orderbook(0.499, total_liquidity=2000.0),
    category="test",
    tags=["test"],
)

ALL_SCENARIOS = [
    UNDERPRICED_CLEAN,
    UNDERPRICED_MARGINAL,
    OVERPRICED_MARKET,
    CROSS_MARKET_A,
    CROSS_MARKET_B,
    THIN_LIQUIDITY,
    STALE_MARKET,
    EFFICIENT_MARKET,
]
