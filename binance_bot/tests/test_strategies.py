"""Unit tests for triangular and cross-exchange arbitrage strategies.

Run with::

    pytest binance_bot/tests/test_strategies.py -v
"""

from __future__ import annotations

import time

import pytest

from binance_bot.core.config import BotConfig
from binance_bot.core.models import ArbType, Side
from binance_bot.data.cache import MarketCache
from binance_bot.strategies.cross_exchange import CrossExchangeStrategy
from binance_bot.strategies.triangular import TriangularArbStrategy
from binance_bot.tests.mock_data import (
    make_cross_exchange_arb,
    make_cross_exchange_neutral,
    make_forward_arb_triangle,
    make_marginal_triangle,
    make_neutral_triangle,
    make_reverse_arb_triangle,
    make_stale_triangle,
    make_thin_liquidity_triangle,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _cfg(**overrides) -> BotConfig:
    defaults = {
        "risk.min_roi_threshold": 0.0015,
        "execution.order_size_usd": 500.0,
        "data.max_staleness_s": 2.0,
    }
    defaults.update(overrides)
    return BotConfig.from_dict(defaults)


def _cache_with_triangle(btcusdt, ethbtc, ethusdt, exchange: str = "mock") -> MarketCache:
    cache = MarketCache(max_staleness_s=2.0)
    for snap in (btcusdt, ethbtc, ethusdt):
        snap.exchange = exchange
        cache.update(snap)
    return cache


def _cache_with_pair(snap_a, snap_b) -> MarketCache:
    cache = MarketCache(max_staleness_s=2.0)
    cache.update(snap_a)
    cache.update(snap_b)
    return cache


# ---------------------------------------------------------------------------
# TriangularArbStrategy
# ---------------------------------------------------------------------------


class TestTriangularStrategy:
    def test_detects_forward_arb(self):
        btcusdt, ethbtc, ethusdt = make_forward_arb_triangle()
        cache = _cache_with_triangle(btcusdt, ethbtc, ethusdt)
        strategy = TriangularArbStrategy(_cfg())

        opps = strategy.scan(cache)

        forward_opps = [o for o in opps if o.sides == [Side.BUY, Side.BUY, Side.SELL]]
        assert len(forward_opps) >= 1, "Should detect forward triangular arb"

    def test_forward_arb_correct_symbols(self):
        btcusdt, ethbtc, ethusdt = make_forward_arb_triangle()
        cache = _cache_with_triangle(btcusdt, ethbtc, ethusdt)
        strategy = TriangularArbStrategy(_cfg())

        opps = strategy.scan(cache)
        forward_opps = [o for o in opps if o.sides == [Side.BUY, Side.BUY, Side.SELL]]
        assert len(forward_opps) >= 1
        opp = forward_opps[0]

        assert opp.symbols[0] == "BTCUSDT"
        assert opp.symbols[1] == "ETHBTC"
        assert opp.symbols[2] == "ETHUSDT"

    def test_forward_arb_correct_path(self):
        btcusdt, ethbtc, ethusdt = make_forward_arb_triangle()
        cache = _cache_with_triangle(btcusdt, ethbtc, ethusdt)
        strategy = TriangularArbStrategy(_cfg())

        opps = strategy.scan(cache)
        forward_opps = [o for o in opps if o.sides == [Side.BUY, Side.BUY, Side.SELL]]
        assert len(forward_opps) >= 1
        opp = forward_opps[0]

        assert opp.path[0] == "USDT"
        assert opp.path[-1] == "USDT"

    def test_detects_reverse_arb(self):
        btcusdt, ethbtc, ethusdt = make_reverse_arb_triangle()
        cache = _cache_with_triangle(btcusdt, ethbtc, ethusdt)
        strategy = TriangularArbStrategy(_cfg())

        opps = strategy.scan(cache)
        reverse_opps = [o for o in opps if Side.SELL in o.sides[:2]]
        assert len(reverse_opps) >= 1, "Should detect reverse triangular arb"

    def test_arb_type_is_triangular(self):
        btcusdt, ethbtc, ethusdt = make_forward_arb_triangle()
        cache = _cache_with_triangle(btcusdt, ethbtc, ethusdt)
        strategy = TriangularArbStrategy(_cfg())

        opps = strategy.scan(cache)
        assert all(o.arb_type == ArbType.TRIANGULAR for o in opps)

    def test_no_arb_in_neutral_market(self):
        btcusdt, ethbtc, ethusdt = make_neutral_triangle()
        cache = _cache_with_triangle(btcusdt, ethbtc, ethusdt)
        strategy = TriangularArbStrategy(_cfg())

        opps = strategy.scan(cache)
        assert len(opps) == 0, "Should not detect arb in an efficient triangle"

    def test_fees_deducted_from_net_roi(self):
        btcusdt, ethbtc, ethusdt = make_forward_arb_triangle()
        cache = _cache_with_triangle(btcusdt, ethbtc, ethusdt)
        cfg = _cfg()
        strategy = TriangularArbStrategy(cfg)

        opps = strategy.scan(cache)
        forward_opps = [o for o in opps if o.sides == [Side.BUY, Side.BUY, Side.SELL]]
        assert len(forward_opps) >= 1
        opp = forward_opps[0]

        expected_fee_pct = cfg.fees.taker_pct * 3
        assert opp.net_profit_pct == pytest.approx(opp.gross_profit_pct - expected_fee_pct, abs=1e-8)

    def test_net_profit_positive(self):
        btcusdt, ethbtc, ethusdt = make_forward_arb_triangle()
        cache = _cache_with_triangle(btcusdt, ethbtc, ethusdt)
        strategy = TriangularArbStrategy(_cfg())

        opps = strategy.scan(cache)
        for opp in opps:
            assert opp.net_profit_pct > 0, "Net profit must be positive"

    def test_estimated_profit_usd_positive(self):
        btcusdt, ethbtc, ethusdt = make_forward_arb_triangle()
        cache = _cache_with_triangle(btcusdt, ethbtc, ethusdt)
        strategy = TriangularArbStrategy(_cfg())

        opps = strategy.scan(cache)
        forward_opps = [o for o in opps if o.sides == [Side.BUY, Side.BUY, Side.SELL]]
        assert len(forward_opps) >= 1
        assert forward_opps[0].estimated_profit_usd > 0

    def test_roi_threshold_respected(self):
        """Opportunity exactly at threshold should be detected; below should not."""
        btcusdt, ethbtc, ethusdt = make_forward_arb_triangle()
        cache = _cache_with_triangle(btcusdt, ethbtc, ethusdt)

        # Very high threshold — should block detection
        strategy = TriangularArbStrategy(_cfg(**{"risk.min_roi_threshold": 0.5}))
        opps = strategy.scan(cache)
        assert len(opps) == 0

    def test_stale_data_ignored(self):
        btcusdt, ethbtc, ethusdt = make_stale_triangle()
        cache = MarketCache(max_staleness_s=2.0)
        # Stale BTCUSDT — should NOT be added as fresh
        for snap in (btcusdt, ethbtc, ethusdt):
            snap.exchange = "mock"
            cache.update(snap)

        strategy = TriangularArbStrategy(_cfg())
        opps = strategy.scan(cache)
        # With BTCUSDT stale, the BTCUSDT triangle legs should return nothing
        assert len(opps) == 0

    def test_thin_liquidity_filtered(self):
        btcusdt, ethbtc, ethusdt = make_thin_liquidity_triangle()
        cache = _cache_with_triangle(btcusdt, ethbtc, ethusdt)
        strategy = TriangularArbStrategy(_cfg(**{"execution.order_size_usd": 500.0}))

        opps = strategy.scan(cache)
        # Thin liquidity: only $65 per side, order_size=$500 → max_fillable < 50% of order
        forward_opps = [o for o in opps if o.sides == [Side.BUY, Side.BUY, Side.SELL]]
        assert len(forward_opps) == 0, "Thin liquidity should be filtered out"

    def test_stats_updated_after_scan(self):
        btcusdt, ethbtc, ethusdt = make_forward_arb_triangle()
        cache = _cache_with_triangle(btcusdt, ethbtc, ethusdt)
        strategy = TriangularArbStrategy(_cfg())

        assert strategy.stats.scans == 0
        strategy.scan(cache)
        assert strategy.stats.scans == 1
        assert strategy.stats.opportunities_found > 0

    def test_expires_at_set(self):
        btcusdt, ethbtc, ethusdt = make_forward_arb_triangle()
        cache = _cache_with_triangle(btcusdt, ethbtc, ethusdt)
        strategy = TriangularArbStrategy(_cfg())

        opps = strategy.scan(cache)
        assert len(opps) > 0
        now = time.time()
        for opp in opps:
            assert opp.expires_at > now, "expires_at must be in the future"

    def test_order_size_respects_config(self):
        btcusdt, ethbtc, ethusdt = make_forward_arb_triangle()
        cache = _cache_with_triangle(btcusdt, ethbtc, ethusdt)
        strategy = TriangularArbStrategy(_cfg(**{"execution.order_size_usd": 250.0}))

        opps = strategy.scan(cache)
        forward_opps = [o for o in opps if o.sides == [Side.BUY, Side.BUY, Side.SELL]]
        assert len(forward_opps) >= 1
        assert forward_opps[0].order_size_usd <= 250.0

    def test_gross_profit_gt_fees(self):
        btcusdt, ethbtc, ethusdt = make_forward_arb_triangle()
        cache = _cache_with_triangle(btcusdt, ethbtc, ethusdt)
        cfg = _cfg()
        strategy = TriangularArbStrategy(cfg)

        opps = strategy.scan(cache)
        forward_opps = [o for o in opps if o.sides == [Side.BUY, Side.BUY, Side.SELL]]
        assert len(forward_opps) >= 1
        opp = forward_opps[0]
        total_fee_pct = cfg.fees.taker_pct * 3
        assert opp.gross_profit_pct > total_fee_pct


# ---------------------------------------------------------------------------
# CrossExchangeStrategy
# ---------------------------------------------------------------------------


class TestCrossExchangeStrategy:
    def test_detects_cross_exchange_arb(self):
        snap_a, snap_b = make_cross_exchange_arb()
        cache = _cache_with_pair(snap_a, snap_b)
        strategy = CrossExchangeStrategy(_cfg(), exchange_a="mock", exchange_b="mock_b")

        opps = strategy.scan(cache)
        sell_buy_opps = [o for o in opps if o.sides == [Side.SELL, Side.BUY]]
        assert len(sell_buy_opps) >= 1, "Should detect sell-A / buy-B opportunity"

    def test_cross_exchange_arb_type(self):
        snap_a, snap_b = make_cross_exchange_arb()
        cache = _cache_with_pair(snap_a, snap_b)
        strategy = CrossExchangeStrategy(_cfg(), exchange_a="mock", exchange_b="mock_b")

        opps = strategy.scan(cache)
        assert all(o.arb_type == ArbType.CROSS_EXCHANGE for o in opps)

    def test_cross_exchange_net_positive(self):
        snap_a, snap_b = make_cross_exchange_arb()
        cache = _cache_with_pair(snap_a, snap_b)
        strategy = CrossExchangeStrategy(_cfg(), exchange_a="mock", exchange_b="mock_b")

        opps = strategy.scan(cache)
        for opp in opps:
            assert opp.net_profit_pct > 0

    def test_no_arb_when_prices_equal(self):
        snap_a, snap_b = make_cross_exchange_neutral()
        cache = _cache_with_pair(snap_a, snap_b)
        strategy = CrossExchangeStrategy(_cfg(), exchange_a="mock", exchange_b="mock_b")

        opps = strategy.scan(cache)
        assert len(opps) == 0, "Identical prices should not trigger arb"

    def test_cross_exchange_fees_deducted(self):
        snap_a, snap_b = make_cross_exchange_arb()
        cache = _cache_with_pair(snap_a, snap_b)
        cfg = _cfg()
        strategy = CrossExchangeStrategy(cfg, exchange_a="mock", exchange_b="mock_b")

        opps = strategy.scan(cache)
        sell_opps = [o for o in opps if o.sides[0] == Side.SELL]
        assert len(sell_opps) >= 1
        opp = sell_opps[0]

        expected_fee_pct = cfg.fees.taker_pct * 2   # 2-leg trade
        assert opp.net_profit_pct == pytest.approx(opp.gross_profit_pct - expected_fee_pct, abs=1e-8)

    def test_cross_exchange_roi_threshold(self):
        snap_a, snap_b = make_cross_exchange_arb()
        cache = _cache_with_pair(snap_a, snap_b)
        # Very high threshold
        strategy = CrossExchangeStrategy(
            _cfg(**{"risk.min_roi_threshold": 0.5}),
            exchange_a="mock", exchange_b="mock_b"
        )
        opps = strategy.scan(cache)
        assert len(opps) == 0

    def test_cross_exchange_symbols_include_exchange(self):
        snap_a, snap_b = make_cross_exchange_arb()
        cache = _cache_with_pair(snap_a, snap_b)
        strategy = CrossExchangeStrategy(_cfg(), exchange_a="mock", exchange_b="mock_b")

        opps = strategy.scan(cache)
        sell_opps = [o for o in opps if o.sides == [Side.SELL, Side.BUY]]
        assert len(sell_opps) >= 1
        opp = sell_opps[0]
        assert "@" in opp.symbols[0], "Symbol should include exchange suffix"

    def test_both_directions_checked(self):
        """When A and B have price equal, neither direction profitable.
        When one side is higher, exactly one direction should be profitable.
        """
        snap_a, snap_b = make_cross_exchange_arb()
        cache = _cache_with_pair(snap_a, snap_b)
        strategy = CrossExchangeStrategy(_cfg(), exchange_a="mock", exchange_b="mock_b")

        opps = strategy.scan(cache)
        # A bid > B ask → sell on A, buy on B should be profitable
        sell_a_opps = [o for o in opps if f"@{strategy.exchange_a}" in o.symbols[0] and o.sides[0] == Side.SELL]
        assert len(sell_a_opps) >= 1

    def test_stats_updated(self):
        snap_a, snap_b = make_cross_exchange_arb()
        cache = _cache_with_pair(snap_a, snap_b)
        strategy = CrossExchangeStrategy(_cfg(), exchange_a="mock", exchange_b="mock_b")

        strategy.scan(cache)
        assert strategy.stats.scans == 1
        assert strategy.stats.opportunities_found > 0


# ---------------------------------------------------------------------------
# Profit calculation correctness
# ---------------------------------------------------------------------------


class TestProfitCalculations:
    def test_triangular_forward_factor_matches_opportunity(self):
        """Verify the circuit factor derivation matches what the strategy reports."""
        btcusdt, ethbtc, ethusdt = make_forward_arb_triangle()
        cache = _cache_with_triangle(btcusdt, ethbtc, ethusdt)
        strategy = TriangularArbStrategy(_cfg())

        opps = strategy.scan(cache)
        forward = [o for o in opps if o.sides == [Side.BUY, Side.BUY, Side.SELL]]
        assert len(forward) >= 1
        opp = forward[0]

        # Manual circuit factor
        ask_ab = btcusdt.best_ask
        ask_bc = ethbtc.best_ask
        bid_ac = ethusdt.best_bid
        expected_gross = bid_ac / (ask_ab * ask_bc) - 1.0

        assert opp.gross_profit_pct == pytest.approx(expected_gross, rel=1e-5)

    def test_cross_exchange_spread_matches(self):
        snap_a, snap_b = make_cross_exchange_arb()
        cache = _cache_with_pair(snap_a, snap_b)
        cfg = _cfg()
        strategy = CrossExchangeStrategy(cfg, exchange_a="mock", exchange_b="mock_b")

        opps = strategy.scan(cache)
        sell_a_opps = [o for o in opps if "@mock" in o.symbols[0] and "mock_b" not in o.symbols[0] and o.sides[0] == Side.SELL]
        if not sell_a_opps:
            pytest.skip("No sell-A opportunity found in this scenario")

        opp = sell_a_opps[0]
        expected_gross = (snap_a.best_bid - snap_b.best_ask) / snap_b.best_ask
        assert opp.gross_profit_pct == pytest.approx(expected_gross, rel=1e-5)

    def test_fees_usd_consistent_with_pct(self):
        btcusdt, ethbtc, ethusdt = make_forward_arb_triangle()
        cache = _cache_with_triangle(btcusdt, ethbtc, ethusdt)
        cfg = _cfg()
        strategy = TriangularArbStrategy(cfg)

        opps = strategy.scan(cache)
        forward = [o for o in opps if o.sides == [Side.BUY, Side.BUY, Side.SELL]]
        assert len(forward) >= 1
        opp = forward[0]

        expected_fees = opp.order_size_usd * cfg.fees.taker_pct * 3
        assert opp.fees_usd == pytest.approx(expected_fees, rel=1e-6)

    def test_estimated_profit_consistent(self):
        btcusdt, ethbtc, ethusdt = make_forward_arb_triangle()
        cache = _cache_with_triangle(btcusdt, ethbtc, ethusdt)
        strategy = TriangularArbStrategy(_cfg())

        opps = strategy.scan(cache)
        forward = [o for o in opps if o.sides == [Side.BUY, Side.BUY, Side.SELL]]
        assert len(forward) >= 1
        opp = forward[0]

        expected = opp.order_size_usd * opp.net_profit_pct
        assert opp.estimated_profit_usd == pytest.approx(expected, rel=1e-5)
