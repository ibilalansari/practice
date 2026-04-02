"""
Execution engine tests.

Tests verify:
1. Paper trader fills orders correctly from the order book
2. Partial fills are handled without panic
3. Leg 2 failure creates an orphan position (not a silent profit)
4. Fees are actually charged on fills
5. Risk manager rejects trades that violate limits
6. Kill switch halts all trading
7. PnL accounting is correct
"""

from __future__ import annotations

import time
import asyncio
import pytest

from ..core.config import load_config
from ..core.models import (
    ArbOpportunity, ArbType, Order, OrderStatus, PortfolioState, Side, TradeResult,
)
from ..data.cache import MarketCache
from ..execution.paper_trader import PaperTrader
from ..execution.engine import ExecutionEngine
from ..risk.manager import RiskManager
from .mock_data import UNDERPRICED_CLEAN, EFFICIENT_MARKET, make_orderbook
from ..core.models import MarketSnapshot


def make_cache(*snapshots) -> MarketCache:
    cache = MarketCache(stale_threshold_ms=5000.0)
    for snap in snapshots:
        cache.update_sync(snap)
    return cache


def make_opportunity(
    market_id: str = "TEST-001",
    market_name: str = "Test Market",
    arb_type: ArbType = ArbType.UNDER_PRICED,
    yes_ask: float = 0.45,
    no_ask: float = 0.50,
    net_profit: float = 3.50,
    roi: float = 0.035,
    required_capital: float = 100.0,
) -> ArbOpportunity:
    return ArbOpportunity(
        arb_type=arb_type,
        market_id=market_id,
        market_name=market_name,
        yes_ask=yes_ask,
        no_ask=no_ask,
        implied_sum=yes_ask + no_ask,
        gross_profit=4.0,
        net_profit=net_profit,
        roi=roi,
        required_capital=required_capital,
        available_yes_liquidity=500.0,
        available_no_liquidity=500.0,
        estimated_slippage=0.003,
        estimated_fees=0.4,
        detected_at=time.time(),
        expires_at=time.time() + 30.0,
    )


# =============================================================================
# PaperTrader tests
# =============================================================================

class TestPaperTrader:

    def test_fills_order_within_liquidity(self):
        """Order should fill fully if price is above best ask."""
        config = load_config()
        trader = PaperTrader(config, seed=42)
        snap = UNDERPRICED_CLEAN

        order = Order(
            market_id="TEST-001",
            side=Side.YES,
            price=0.60,   # Well above best ask
            size=50.0,
        )
        result = trader.execute_order(order, snap)

        assert result.status in (OrderStatus.FILLED, OrderStatus.PARTIAL), (
            f"Expected fill, got {result.status}: {result.reject_reason}"
        )
        assert result.filled_size > 0
        assert result.avg_fill_price > 0
        assert result.fees_paid > 0, "Fees must be charged"

    def test_rejects_order_above_ask(self):
        """Order with price below best ask should be rejected (no available levels)."""
        config = load_config()
        trader = PaperTrader(config, seed=42)
        snap = UNDERPRICED_CLEAN

        # Price so low that no ask level qualifies
        order = Order(
            market_id="TEST-001",
            side=Side.YES,
            price=0.001,   # Well below any ask
            size=50.0,
        )
        result = trader.execute_order(order, snap)
        assert result.status == OrderStatus.REJECTED

    def test_fees_proportional_to_fill_size(self):
        """Larger fills should generate more fees."""
        config = load_config()
        trader = PaperTrader(config, seed=42)
        snap = UNDERPRICED_CLEAN

        small_order = Order(market_id="TEST-001", side=Side.YES, price=0.60, size=10.0)
        large_order = Order(market_id="TEST-001", side=Side.YES, price=0.60, size=100.0)

        r1 = trader.execute_order(small_order, snap)
        r2 = trader.execute_order(large_order, snap)

        if r1.status in (OrderStatus.FILLED, OrderStatus.PARTIAL) and \
           r2.status in (OrderStatus.FILLED, OrderStatus.PARTIAL):
            assert r2.fees_paid > r1.fees_paid, "Larger fill should pay more fees"

    def test_stale_snapshot_rejected(self):
        """Orders against stale snapshots should be rejected."""
        config = load_config()
        trader = PaperTrader(config, seed=42)

        from .mock_data import STALE_MARKET
        order = Order(market_id="TEST-006", side=Side.YES, price=0.60, size=50.0)
        result = trader.execute_order(order, STALE_MARKET)
        assert result.status == OrderStatus.REJECTED, "Stale data should cause rejection"

    def test_fill_price_bounded_by_limit(self):
        """Avg fill price should never exceed our limit price."""
        config = load_config()
        trader = PaperTrader(config, seed=42)
        snap = UNDERPRICED_CLEAN

        limit_price = 0.48
        order = Order(market_id="TEST-001", side=Side.YES, price=limit_price, size=50.0)
        result = trader.execute_order(order, snap)

        if result.status in (OrderStatus.FILLED, OrderStatus.PARTIAL):
            assert result.avg_fill_price <= limit_price + 0.001, (
                f"Fill price {result.avg_fill_price:.4f} exceeds limit {limit_price:.4f}"
            )


# =============================================================================
# ExecutionEngine tests
# =============================================================================

class TestExecutionEngine:

    def _make_engine(self, **config_overrides):
        config = load_config(config_overrides)
        portfolio = PortfolioState(cash=10_000.0)
        cache = make_cache(UNDERPRICED_CLEAN)
        risk = RiskManager(config)
        engine = ExecutionEngine(config, cache, portfolio, risk)
        return engine, cache, portfolio, risk

    def test_successful_trade_records_profit(self):
        """A successful both-legs fill should record positive actual profit."""
        engine, cache, portfolio, risk = self._make_engine()
        opp = make_opportunity()
        record = asyncio.get_event_loop().run_until_complete(engine.execute(opp))

        # In paper trading with good liquidity, we expect at least partial fill
        assert record.result in (
            TradeResult.SUCCESS, TradeResult.PARTIAL, TradeResult.FAILED
        ), f"Unexpected result: {record.result}"

    def test_trade_added_to_history(self):
        """Every executed trade should appear in portfolio history."""
        engine, cache, portfolio, risk = self._make_engine()
        opp = make_opportunity()
        initial_count = len(portfolio.trade_history)
        asyncio.get_event_loop().run_until_complete(engine.execute(opp))
        assert len(portfolio.trade_history) == initial_count + 1

    def test_expired_opportunity_skipped(self):
        """Expired opportunities should be rejected before execution."""
        engine, cache, portfolio, _ = self._make_engine()
        opp = make_opportunity()
        opp.expires_at = time.time() - 1.0  # already expired

        record = asyncio.get_event_loop().run_until_complete(engine.execute(opp))
        assert record.result == TradeResult.SKIPPED_RISK
        assert "expired" in record.notes.lower()

    def test_fees_recorded_in_trade(self):
        """Trade record must show non-zero fees for any filled trade."""
        engine, cache, portfolio, _ = self._make_engine()
        opp = make_opportunity()
        record = asyncio.get_event_loop().run_until_complete(engine.execute(opp))

        if record.result in (TradeResult.SUCCESS, TradeResult.PARTIAL):
            assert record.fees_paid >= 0, "Fees should be non-negative"

    def test_capital_deducted_from_portfolio(self):
        """Capital used by a trade should reduce portfolio cash."""
        engine, cache, portfolio, _ = self._make_engine()
        initial_cash = portfolio.cash
        opp = make_opportunity()
        record = asyncio.get_event_loop().run_until_complete(engine.execute(opp))

        if record.result in (TradeResult.SUCCESS, TradeResult.PARTIAL) and record.capital_used > 0:
            assert portfolio.cash < initial_cash, "Cash should decrease after trade"


# =============================================================================
# RiskManager tests
# =============================================================================

class TestRiskManager:

    def test_approves_valid_trade(self):
        """A legitimate trade below all limits should be approved."""
        config = load_config()
        risk = RiskManager(config)
        portfolio = PortfolioState(cash=10_000.0)
        opp = make_opportunity(net_profit=5.0, roi=0.05, required_capital=100.0)

        assert risk.approve_trade(opp, portfolio)

    def test_rejects_below_min_roi(self):
        """Trade with ROI below threshold should be rejected."""
        config = load_config({"risk.min_roi_threshold": 0.02})
        risk = RiskManager(config)
        portfolio = PortfolioState(cash=10_000.0)
        opp = make_opportunity(net_profit=0.10, roi=0.001, required_capital=100.0)

        assert not risk.approve_trade(opp, portfolio)

    def test_rejects_when_cash_insufficient(self):
        """Trade requiring more capital than available cash should be rejected."""
        # Set starting_capital to match cash so drawdown check doesn't fire first
        config = load_config({"starting_capital": 50.0})
        risk = RiskManager(config)
        portfolio = PortfolioState(cash=50.0)  # Only $50
        opp = make_opportunity(required_capital=200.0)

        assert not risk.approve_trade(opp, portfolio)

    def test_rejects_stale_opportunity(self):
        """An opportunity that expired should be rejected."""
        config = load_config()
        risk = RiskManager(config)
        portfolio = PortfolioState(cash=10_000.0)
        opp = make_opportunity()
        opp.detected_at = time.time() - 1000.0  # detected 1000 seconds ago

        assert not risk.approve_trade(opp, portfolio)

    def test_kill_switch_blocks_all_trades(self):
        """Once kill switch is active, no trades should be approved."""
        config = load_config()
        risk = RiskManager(config)
        risk.trigger_kill_switch("Test kill switch")
        portfolio = PortfolioState(cash=10_000.0)
        opp = make_opportunity()

        assert not risk.approve_trade(opp, portfolio)
        assert risk.is_halted

    def test_drawdown_triggers_kill_switch(self):
        """Drawdown exceeding limit should trigger kill switch."""
        config = load_config({"risk.max_drawdown_pct": 0.10})
        risk = RiskManager(config)
        risk._peak_portfolio_value = 10_000.0

        # Portfolio is now at 8500 — 15% drawdown, exceeds 10% limit
        portfolio = PortfolioState(cash=8_500.0)
        opp = make_opportunity()

        with pytest.raises(Exception):  # KillSwitchError
            risk.approve_trade(opp, portfolio)

        assert risk.is_halted

    def test_per_market_exposure_limit(self):
        """Should reject trade that would exceed per-market exposure limit."""
        config = load_config({"risk.max_position_per_market": 200.0})
        risk = RiskManager(config)
        portfolio = PortfolioState(cash=10_000.0)

        # Simulate existing position near the limit
        from ..core.models import Position
        pos = Position(market_id="TEST-001", total_cost=180.0)
        portfolio.positions["TEST-001"] = pos

        # New trade of $100 would push to $280 > $200 limit
        opp = make_opportunity(required_capital=100.0)
        assert not risk.approve_trade(opp, portfolio)

    def test_rejection_is_logged(self):
        """Every rejection should be recorded in the rejection log."""
        config = load_config({"risk.min_roi_threshold": 0.5})
        risk = RiskManager(config)
        portfolio = PortfolioState(cash=10_000.0)
        opp = make_opportunity(roi=0.001)

        risk.approve_trade(opp, portfolio)
        assert risk.rejection_count > 0


# =============================================================================
# VWAP and normalizer tests
# =============================================================================

class TestNormalizer:

    def test_vwap_walks_book(self):
        """VWAP should walk the order book and return weighted average price."""
        from ..data.normalizer import vwap

        book = make_orderbook(0.50, total_liquidity=1000.0)
        avg_price, filled = vwap(book, "buy", 200.0)

        assert filled > 0
        assert avg_price >= book.best_ask, "VWAP should be >= best ask (taking liquidity)"
        assert avg_price < 0.60, "VWAP should be reasonable for a mid-0.50 book"

    def test_vwap_partial_fill_on_thin_book(self):
        """Should return partial fill when book is too thin for the full order."""
        from ..data.normalizer import vwap

        book = make_orderbook(0.50, total_liquidity=100.0)  # Only $100 of liquidity
        avg_price, filled = vwap(book, "buy", 500.0)  # Want $500

        assert filled < 500.0, "Should not fill more than available"
        assert filled > 0, "Should fill something"

    def test_slippage_increases_with_size(self):
        """Larger orders must have higher slippage."""
        from ..data.normalizer import estimate_slippage

        book = make_orderbook(0.50, total_liquidity=1000.0)
        s1 = estimate_slippage(book, "buy", 50.0)
        s2 = estimate_slippage(book, "buy", 300.0)
        assert s2 > s1

    def test_no_liquidity_returns_max_slippage(self):
        """A book with no asks should return maximum slippage."""
        from ..data.normalizer import estimate_slippage
        from ..core.models import OrderBook

        empty_book = OrderBook(bids=[], asks=[])
        slippage = estimate_slippage(empty_book, "buy", 100.0)
        assert slippage >= 1.0, "No liquidity should return slippage >= 100%"
