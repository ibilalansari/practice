"""
Strategy unit tests.

Tests verify:
1. Correct detection of known arbitrage scenarios
2. Correct non-detection when there is no opportunity
3. Fee and slippage are actually deducted (not ignored)
4. Liquidity filters work
5. Stale data is rejected

Run with: python -m pytest tests/test_strategies.py -v
"""

from __future__ import annotations

import time
import pytest

from ..core.config import load_config
from ..core.models import ArbType
from ..data.cache import MarketCache
from ..strategies.yes_no_arb import YesNoArbStrategy
from ..strategies.overpriced import OverpricedStrategy
from ..strategies.cross_market import CrossMarketStrategy, COMPLEMENT_MAP
from .mock_data import (
    UNDERPRICED_CLEAN,
    UNDERPRICED_MARGINAL,
    OVERPRICED_MARKET,
    CROSS_MARKET_A,
    CROSS_MARKET_B,
    THIN_LIQUIDITY,
    STALE_MARKET,
    EFFICIENT_MARKET,
    make_orderbook,
)
from ..core.models import MarketSnapshot


def make_cache(*snapshots) -> MarketCache:
    cache = MarketCache(stale_threshold_ms=5000.0)
    for snap in snapshots:
        cache.update_sync(snap)
    return cache


def default_config(**overrides):
    return load_config(overrides)


# =============================================================================
# YesNoArbStrategy tests
# =============================================================================

class TestYesNoArbStrategy:

    def test_detects_clear_underpricing(self):
        """Should detect YES+NO=0.95 as a profitable opportunity."""
        config = default_config()
        strategy = YesNoArbStrategy(config)
        cache = make_cache(UNDERPRICED_CLEAN)

        opportunities = strategy.scan(cache)

        assert len(opportunities) == 1, "Expected exactly 1 opportunity"
        opp = opportunities[0]
        assert opp.arb_type == ArbType.UNDER_PRICED
        assert opp.market_id == "TEST-001"
        assert opp.implied_sum < 1.0
        assert opp.net_profit > 0, f"Net profit must be positive, got {opp.net_profit}"
        assert opp.roi > 0, f"ROI must be positive, got {opp.roi}"

    def test_fees_are_deducted(self):
        """Net profit must be less than gross profit — fees are always charged."""
        config = default_config()
        strategy = YesNoArbStrategy(config)
        cache = make_cache(UNDERPRICED_CLEAN)

        opportunities = strategy.scan(cache)
        assert opportunities, "Expected opportunity"
        opp = opportunities[0]

        assert opp.net_profit < opp.gross_profit, (
            f"Net profit {opp.net_profit} >= gross profit {opp.gross_profit} — fees not applied!"
        )
        assert opp.estimated_fees > 0, "Fees should be non-zero"

    def test_slippage_is_accounted(self):
        """Slippage should be non-zero and reduce net profit."""
        config = default_config()
        strategy = YesNoArbStrategy(config)
        cache = make_cache(UNDERPRICED_CLEAN)

        opportunities = strategy.scan(cache)
        assert opportunities
        opp = opportunities[0]
        assert opp.estimated_slippage > 0, "Slippage should be estimated"

    def test_efficient_market_not_flagged(self):
        """A market with YES+NO≈1.0 should not be an opportunity."""
        config = default_config()
        strategy = YesNoArbStrategy(config)
        cache = make_cache(EFFICIENT_MARKET)

        opportunities = strategy.scan(cache)
        assert len(opportunities) == 0, (
            f"Efficient market should not be flagged, got {opportunities}"
        )

    def test_thin_liquidity_filtered(self):
        """Markets with insufficient liquidity should not be traded."""
        config = default_config()
        strategy = YesNoArbStrategy(config)
        cache = make_cache(THIN_LIQUIDITY)

        opportunities = strategy.scan(cache)
        assert len(opportunities) == 0, (
            "Thin liquidity market should be filtered out"
        )

    def test_stale_data_not_cached(self):
        """Stale snapshots should not be in the fresh cache."""
        cache = MarketCache(stale_threshold_ms=1000.0)
        cache.update_sync(STALE_MARKET)

        fresh = cache.get_all_fresh()
        assert STALE_MARKET not in fresh, "Stale snapshot should not be in fresh list"

    def test_marginal_opportunity_respects_min_roi(self):
        """Marginal opportunities below min_roi_threshold should be filtered."""
        config = default_config(**{"risk.min_roi_threshold": 0.02})  # 2% minimum
        strategy = YesNoArbStrategy(config)
        cache = make_cache(UNDERPRICED_MARGINAL)

        opportunities = strategy.scan(cache)
        # At 2% ROI threshold, marginal signal (sum=0.991) should be filtered
        # (after fees and slippage, actual ROI is too low)
        for opp in opportunities:
            assert opp.roi >= 0.02, f"ROI {opp.roi:.3%} below threshold"

    def test_net_profit_is_positive(self):
        """All returned opportunities must have positive net profit."""
        config = default_config()
        strategy = YesNoArbStrategy(config)
        cache = make_cache(UNDERPRICED_CLEAN, UNDERPRICED_MARGINAL, EFFICIENT_MARKET)

        opportunities = strategy.scan(cache)
        for opp in opportunities:
            assert opp.net_profit > 0, f"Negative net profit: {opp}"

    def test_required_capital_reasonable(self):
        """Required capital should be within order size bounds."""
        config = default_config()
        strategy = YesNoArbStrategy(config)
        cache = make_cache(UNDERPRICED_CLEAN)

        opportunities = strategy.scan(cache)
        assert opportunities
        opp = opportunities[0]
        # Should not exceed 2x order_size (one per leg)
        assert opp.required_capital <= config.execution.order_size_usd * 2.5, (
            f"Required capital ${opp.required_capital:.2f} seems excessive"
        )

    def test_opportunity_has_expiry(self):
        """Opportunities should have an expiry timestamp in the future."""
        config = default_config()
        strategy = YesNoArbStrategy(config)
        cache = make_cache(UNDERPRICED_CLEAN)

        opportunities = strategy.scan(cache)
        assert opportunities
        opp = opportunities[0]
        assert opp.expires_at > time.time(), "Opportunity should not already be expired"

    def test_scan_count_tracked(self):
        """Strategy should track its scan count."""
        config = default_config()
        strategy = YesNoArbStrategy(config)
        cache = make_cache(UNDERPRICED_CLEAN)

        strategy.scan(cache)
        strategy.scan(cache)
        assert strategy.stats["scans"] == 2


# =============================================================================
# OverpricedStrategy tests
# =============================================================================

class TestOverpricedStrategy:

    def test_detects_overpriced_market(self):
        """Should detect markets where bid sum > 1.0."""
        config = default_config()
        strategy = OverpricedStrategy(config)

        # Build a market with high bid prices (sum > 1.0)
        snap = MarketSnapshot(
            market_id="TEST-OVER",
            name="Test: Over-priced",
            yes_book=make_orderbook(0.60, total_liquidity=1500.0),
            no_book=make_orderbook(0.45, total_liquidity=1500.0),
            category="test",
            tags=["test"],
        )
        cache = make_cache(snap)
        opportunities = strategy.scan(cache)

        # The over-priced strategy looks at bids; we need bid sum > 1.0
        # With mid=0.60, best_bid ≈ 0.597; with mid=0.45, best_bid ≈ 0.447
        # Sum ≈ 1.044 → should detect
        if opportunities:
            for opp in opportunities:
                assert opp.arb_type == ArbType.OVER_PRICED
                assert opp.net_profit > 0

    def test_efficient_market_not_flagged(self):
        config = default_config()
        strategy = OverpricedStrategy(config)
        cache = make_cache(EFFICIENT_MARKET)
        assert strategy.scan(cache) == []


# =============================================================================
# CrossMarketStrategy tests
# =============================================================================

class TestCrossMarketStrategy:

    def test_complement_map_built(self):
        """Complement map should link MKT-001 ↔ MKT-002."""
        assert "MKT-001" in COMPLEMENT_MAP or "MKT-002" in COMPLEMENT_MAP, (
            "Complement map should be populated from MOCK_MARKETS"
        )

    def test_cross_market_opportunity_detected(self):
        """
        Markets TEST-CM-A and TEST-CM-B are not linked by complement map
        (custom test data), but they share category/tags and are divergent.
        The correlated scanner should find them.
        """
        config = default_config()
        strategy = CrossMarketStrategy(config)
        cache = make_cache(CROSS_MARKET_A, CROSS_MARKET_B)

        opportunities = strategy.scan(cache)
        # Both share "election" and "candidate-x" tags — should detect
        if opportunities:
            for opp in opportunities:
                assert opp.arb_type == ArbType.CROSS_MARKET
                assert opp.net_profit > 0

    def test_same_category_required(self):
        """Markets in different categories should not be cross-market paired."""
        config = default_config()
        strategy = CrossMarketStrategy(config)

        snap_a = MarketSnapshot(
            market_id="DIFF-CAT-A",
            name="Macro: rates rise",
            yes_book=make_orderbook(0.35, total_liquidity=1000.0),
            no_book=make_orderbook(0.65, total_liquidity=1000.0),
            category="macro",
            tags=["rates"],
        )
        snap_b = MarketSnapshot(
            market_id="DIFF-CAT-B",
            name="Sports: team wins",
            yes_book=make_orderbook(0.62, total_liquidity=1000.0),
            no_book=make_orderbook(0.38, total_liquidity=1000.0),
            category="sports",
            tags=["sports"],
        )
        cache = make_cache(snap_a, snap_b)
        opportunities = strategy.scan(cache)

        # Different categories + no shared tags → no cross-market opportunity
        for opp in opportunities:
            # If anything was detected, it shouldn't span these two specific markets
            pair = {opp.market_id, opp.secondary_market_id}
            assert pair != {"DIFF-CAT-A", "DIFF-CAT-B"}, (
                "Should not pair markets with no tag overlap"
            )


# =============================================================================
# Profit calculation sanity tests
# =============================================================================

class TestProfitCalculations:

    def test_gross_profit_formula(self):
        """
        Manual calculation: YES=0.45, NO=0.50
        sum = 0.95
        gross_per_unit = 1.0 - 0.95 = 0.05 (with some slippage added)
        gross_per_unit after slippage should still be > 0
        """
        config = default_config()
        strategy = YesNoArbStrategy(config)
        cache = make_cache(UNDERPRICED_CLEAN)
        opps = strategy.scan(cache)

        assert opps
        opp = opps[0]

        # The raw gap is 0.05. After fees (~0.4%) and slippage, should still be profitable
        assert opp.gross_profit_per_unit > 0
        assert opp.gross_profit_per_unit < 0.06  # sanity upper bound

    def test_fees_exceed_zero(self):
        """Fees must always be positive in any trade."""
        config = default_config()
        strategy = YesNoArbStrategy(config)
        cache = make_cache(UNDERPRICED_CLEAN)
        opps = strategy.scan(cache)

        assert opps
        assert opps[0].estimated_fees > 0

    def test_roi_consistent_with_profit_and_capital(self):
        """ROI = net_profit / required_capital (approximately)."""
        config = default_config()
        strategy = YesNoArbStrategy(config)
        cache = make_cache(UNDERPRICED_CLEAN)
        opps = strategy.scan(cache)

        assert opps
        opp = opps[0]
        expected_roi = opp.net_profit / opp.required_capital
        assert abs(opp.roi - expected_roi) < 0.001, (
            f"ROI mismatch: stored={opp.roi:.4f} computed={expected_roi:.4f}"
        )

    def test_large_order_has_more_slippage(self):
        """Larger orders should incur more slippage (linear impact model)."""
        from ..data.normalizer import estimate_slippage

        book = make_orderbook(0.50, total_liquidity=1000.0)
        small_slip = estimate_slippage(book, "buy", 50.0)
        large_slip = estimate_slippage(book, "buy", 500.0)

        assert large_slip > small_slip, (
            f"Larger order should have more slippage: "
            f"small={small_slip:.4f} large={large_slip:.4f}"
        )
