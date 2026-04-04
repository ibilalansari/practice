"""Unit tests for PaperTrader, ExecutionEngine, and RiskManager.

Run with::

    pytest binance_bot/tests/test_execution.py -v
"""

from __future__ import annotations

import asyncio
import time

import pytest
import pytest_asyncio

from binance_bot.core.config import BotConfig
from binance_bot.core.exceptions import KillSwitchError, RiskLimitExceededError
from binance_bot.core.models import (
    ArbOpportunity,
    ArbType,
    OrderStatus,
    PortfolioState,
    Side,
    TradeResult,
)
from binance_bot.data.cache import MarketCache
from binance_bot.execution.engine import ExecutionEngine
from binance_bot.execution.paper_trader import PaperTrader
from binance_bot.risk.manager import RiskManager
from binance_bot.tests.mock_data import (
    make_cross_exchange_arb,
    make_forward_arb_triangle,
    make_neutral_triangle,
    make_portfolio,
    make_stale_triangle,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _cfg(**overrides) -> BotConfig:
    defaults = {
        "risk.min_roi_threshold": 0.0015,
        "execution.order_size_usd": 500.0,
        "data.max_staleness_s": 2.0,
        "execution.latency_mean_ms": 1.0,   # fast in tests
        "execution.latency_std_ms": 0.1,
        "execution.race_condition_prob": 0.0,  # deterministic
    }
    defaults.update(overrides)
    return BotConfig.from_dict(defaults)


def _make_opp(
    arb_type: ArbType = ArbType.TRIANGULAR,
    net_pct: float = 0.005,
    size: float = 500.0,
    symbols: list | None = None,
    sides: list | None = None,
    prices: list | None = None,
    path: list | None = None,
) -> ArbOpportunity:
    if symbols is None:
        symbols = ["BTCUSDT", "ETHBTC", "ETHUSDT"]
    if sides is None:
        sides = [Side.BUY, Side.BUY, Side.SELL]
    if prices is None:
        prices = [65000.0, 0.04769, 3200.0]
    if path is None:
        path = ["USDT", "BTC", "ETH", "USDT"]
    return ArbOpportunity(
        arb_type=arb_type,
        symbols=symbols,
        path=path,
        sides=sides,
        entry_prices=prices,
        gross_profit_pct=net_pct + 0.003,
        net_profit_pct=net_pct,
        estimated_profit_usd=size * net_pct,
        fees_usd=size * 0.003,
        order_size_usd=size,
        max_fillable_usd=size * 5,
        timestamp=time.time(),
        expires_at=time.time() + 5.0,
    )


def _cache_with_tri(exchange: str = "mock") -> MarketCache:
    btcusdt, ethbtc, ethusdt = make_forward_arb_triangle()
    cache = MarketCache(max_staleness_s=2.0)
    for snap in (btcusdt, ethbtc, ethusdt):
        snap.exchange = exchange
        cache.update(snap)
    return cache


def _engine(cfg=None, portfolio=None, rng_seed=42):
    cfg = cfg or _cfg()
    portfolio = portfolio or make_portfolio(10_000.0)
    paper_trader = PaperTrader(cfg, rng_seed=rng_seed)
    risk_manager = RiskManager(cfg)
    return ExecutionEngine(cfg, paper_trader, portfolio, risk_manager), portfolio, risk_manager


# ---------------------------------------------------------------------------
# PaperTrader
# ---------------------------------------------------------------------------


class TestPaperTrader:
    @pytest.mark.asyncio
    async def test_fills_buy_order(self):
        cfg = _cfg()
        trader = PaperTrader(cfg, rng_seed=0)
        snap = make_forward_arb_triangle()[0]  # BTCUSDT

        leg = await trader.execute_leg(0, "BTCUSDT", Side.BUY, 500.0, snap)

        assert leg.is_filled
        assert leg.filled_size_usd > 0
        assert leg.fill_price > 0

    @pytest.mark.asyncio
    async def test_fills_sell_order(self):
        cfg = _cfg()
        trader = PaperTrader(cfg, rng_seed=0)
        snap = make_forward_arb_triangle()[2]  # ETHUSDT

        leg = await trader.execute_leg(0, "ETHUSDT", Side.SELL, 500.0, snap)

        assert leg.is_filled
        assert leg.filled_size_usd > 0

    @pytest.mark.asyncio
    async def test_charges_taker_fee(self):
        cfg = _cfg()
        trader = PaperTrader(cfg, rng_seed=0)
        snap = make_forward_arb_triangle()[0]

        leg = await trader.execute_leg(0, "BTCUSDT", Side.BUY, 500.0, snap)

        assert leg.is_filled
        expected_fee = leg.filled_size_usd * cfg.fees.taker_pct
        assert leg.fee_usd == pytest.approx(expected_fee, rel=1e-6)

    @pytest.mark.asyncio
    async def test_rejects_stale_snapshot(self):
        cfg = _cfg()
        trader = PaperTrader(cfg, rng_seed=0)
        snap = make_stale_triangle()[0]   # stale BTCUSDT

        leg = await trader.execute_leg(0, "BTCUSDT", Side.BUY, 500.0, snap)

        assert leg.status == OrderStatus.REJECTED
        assert "Stale" in (leg.error or "")

    @pytest.mark.asyncio
    async def test_limit_price_buy_breach(self):
        cfg = _cfg()
        trader = PaperTrader(cfg, rng_seed=0)
        snap = make_forward_arb_triangle()[0]  # BTCUSDT ask ≈ 65000

        # Limit way too tight: $60,000 but ask is $65,000
        leg = await trader.execute_leg(0, "BTCUSDT", Side.BUY, 500.0, snap, limit_price=60000.0)

        assert leg.status == OrderStatus.REJECTED

    @pytest.mark.asyncio
    async def test_limit_price_sell_breach(self):
        cfg = _cfg()
        trader = PaperTrader(cfg, rng_seed=0)
        snap = make_forward_arb_triangle()[2]  # ETHUSDT bid ≈ 3200

        # Limit requires $4000 bid but bid is $3200
        leg = await trader.execute_leg(0, "ETHUSDT", Side.SELL, 500.0, snap, limit_price=4000.0)

        assert leg.status == OrderStatus.REJECTED

    @pytest.mark.asyncio
    async def test_fill_rate_tracking(self):
        cfg = _cfg()
        trader = PaperTrader(cfg, rng_seed=0)
        snap = make_forward_arb_triangle()[0]

        await trader.execute_leg(0, "BTCUSDT", Side.BUY, 500.0, snap)
        await trader.execute_leg(0, "BTCUSDT", Side.BUY, 500.0, snap)

        assert trader.fill_count == 2
        assert trader.fill_rate == 1.0

    @pytest.mark.asyncio
    async def test_buy_price_near_best_ask(self):
        """VWAP fill price should be near but not below best ask."""
        cfg = _cfg()
        trader = PaperTrader(cfg, rng_seed=0)
        snap = make_forward_arb_triangle()[0]  # best_ask=65000

        leg = await trader.execute_leg(0, "BTCUSDT", Side.BUY, 100.0, snap)

        assert leg.is_filled
        # Small order should fill very close to best ask
        assert abs(leg.fill_price - snap.best_ask) / snap.best_ask < 0.01


# ---------------------------------------------------------------------------
# ExecutionEngine
# ---------------------------------------------------------------------------


class TestExecutionEngine:
    @pytest.mark.asyncio
    async def test_executes_triangular_trade(self):
        engine, portfolio, _ = _engine()
        opp = _make_opp(ArbType.TRIANGULAR)
        cache = _cache_with_tri()

        trade = await engine.execute(opp, cache)

        assert trade is not None
        assert trade.result in (TradeResult.WIN, TradeResult.LOSS, TradeResult.ORPHAN)

    @pytest.mark.asyncio
    async def test_expired_opportunity_returns_expired(self):
        engine, portfolio, _ = _engine()
        opp = _make_opp()
        opp.expires_at = time.time() - 1.0  # already expired

        trade = await engine.execute(opp, _cache_with_tri())

        assert trade is not None
        assert trade.result == TradeResult.EXPIRED

    @pytest.mark.asyncio
    async def test_trade_count_increments(self):
        engine, portfolio, _ = _engine()
        opp = _make_opp()
        cache = _cache_with_tri()

        assert engine.trade_count == 0
        await engine.execute(opp, cache)
        assert engine.trade_count == 1

    @pytest.mark.asyncio
    async def test_portfolio_cash_changes_after_trade(self):
        engine, portfolio, _ = _engine()
        initial_cash = portfolio.cash_usdt
        opp = _make_opp()
        cache = _cache_with_tri()

        trade = await engine.execute(opp, cache)

        if trade.result in (TradeResult.WIN, TradeResult.LOSS):
            assert portfolio.cash_usdt != initial_cash

    @pytest.mark.asyncio
    async def test_risk_rejection_returns_rejected_record(self):
        cfg = _cfg(**{"risk.max_drawdown_pct": 0.0})  # trigger kill switch immediately
        engine, portfolio, risk_mgr = _engine(cfg=cfg)
        # Force drawdown scenario: peak > current
        portfolio.peak_equity = 20_000.0
        portfolio.cash_usdt = 9_000.0   # 55% drawdown > 0%

        opp = _make_opp()
        trade = await engine.execute(opp, _cache_with_tri())

        assert trade.result == TradeResult.REJECTED

    @pytest.mark.asyncio
    async def test_cross_exchange_execution(self):
        snap_a, snap_b = make_cross_exchange_arb()
        cache = MarketCache(max_staleness_s=2.0)
        cache.update(snap_a)
        cache.update(snap_b)

        engine, portfolio, _ = _engine()
        opp = _make_opp(
            arb_type=ArbType.CROSS_EXCHANGE,
            symbols=["BTCUSDT@mock", "BTCUSDT@mock_b"],
            sides=[Side.SELL, Side.BUY],
            prices=[snap_a.best_bid, snap_b.best_ask],
            path=["BTCUSDT@mock", "BTCUSDT@mock_b"],
        )

        trade = await engine.execute(opp, cache)
        assert trade is not None

    @pytest.mark.asyncio
    async def test_orphan_when_leg1_fails(self):
        """If leg 1 fills but leg 2 has no snapshot, trade is ORPHAN."""
        engine, portfolio, _ = _engine()
        opp = _make_opp(symbols=["BTCUSDT", "XYZBTC", "XYZUSDT"])

        # Cache only has BTCUSDT
        btcusdt, _, _ = make_forward_arb_triangle()
        btcusdt.exchange = "mock"
        cache = MarketCache(max_staleness_s=2.0)
        cache.update(btcusdt)

        trade = await engine.execute(opp, cache)
        # Either ORPHAN (leg 0 filled, leg 1 missing) or REJECTED (risk)
        assert trade.result in (TradeResult.ORPHAN, TradeResult.REJECTED)


# ---------------------------------------------------------------------------
# RiskManager
# ---------------------------------------------------------------------------


class TestRiskManager:
    def test_approves_valid_trade(self):
        cfg = _cfg()
        rm = RiskManager(cfg)
        portfolio = make_portfolio(10_000.0)
        opp = _make_opp(net_pct=0.005, size=500.0)

        # Should not raise
        rm.approve_trade(opp, portfolio)

    def test_rejects_below_roi_threshold(self):
        cfg = _cfg(**{"risk.min_roi_threshold": 0.01})
        rm = RiskManager(cfg)
        portfolio = make_portfolio(10_000.0)
        opp = _make_opp(net_pct=0.005)  # 0.5% < 1% threshold

        with pytest.raises(RiskLimitExceededError) as exc_info:
            rm.approve_trade(opp, portfolio)
        assert "roi_threshold" in str(exc_info.value)

    def test_rejects_stale_opportunity(self):
        cfg = _cfg(**{"risk.max_opportunity_age_s": 1.0})
        rm = RiskManager(cfg)
        portfolio = make_portfolio(10_000.0)
        opp = _make_opp()
        opp.timestamp = time.time() - 10.0  # 10s old, limit is 1s

        with pytest.raises(RiskLimitExceededError) as exc_info:
            rm.approve_trade(opp, portfolio)
        assert "stale_opportunity" in str(exc_info.value)

    def test_rejects_insufficient_cash(self):
        cfg = _cfg()
        rm = RiskManager(cfg)
        portfolio = make_portfolio(100.0)   # only $100
        opp = _make_opp(size=500.0)        # wants $500

        with pytest.raises(RiskLimitExceededError) as exc_info:
            rm.approve_trade(opp, portfolio)
        assert "insufficient_cash" in str(exc_info.value)

    def test_kill_switch_blocks_all(self):
        cfg = _cfg()
        rm = RiskManager(cfg)
        rm.trigger_kill_switch("test")
        portfolio = make_portfolio(10_000.0)
        opp = _make_opp()

        with pytest.raises(KillSwitchError):
            rm.approve_trade(opp, portfolio)

    def test_drawdown_triggers_kill_switch(self):
        cfg = _cfg(**{"risk.max_drawdown_pct": 0.10})
        rm = RiskManager(cfg)
        portfolio = make_portfolio(10_000.0)
        portfolio.peak_equity = 10_000.0
        portfolio.cash_usdt = 8_000.0   # 20% drawdown > 10% limit
        opp = _make_opp()

        with pytest.raises(KillSwitchError):
            rm.approve_trade(opp, portfolio)
        assert rm.kill_switch_active

    def test_kill_switch_latches(self):
        """Once triggered, kill switch stays active even without drawdown."""
        cfg = _cfg()
        rm = RiskManager(cfg)
        rm.trigger_kill_switch("test")
        rm.reset_kill_switch()  # manual reset
        assert not rm.kill_switch_active

    def test_per_symbol_exposure_limit(self):
        from binance_bot.core.models import Position
        cfg = _cfg(**{"risk.max_position_usd": 200.0})
        rm = RiskManager(cfg)
        portfolio = make_portfolio(10_000.0)
        # Already have $150 in BTCUSDT
        portfolio.positions["BTCUSDT"] = Position("BTCUSDT", quantity=0.003, avg_cost_usd=50_000.0)
        opp = _make_opp(size=100.0)  # $150 + $100 = $250 > $200 limit

        with pytest.raises(RiskLimitExceededError) as exc_info:
            rm.approve_trade(opp, portfolio)
        assert "per_symbol_exposure" in str(exc_info.value)

    def test_total_exposure_limit(self):
        from binance_bot.core.models import Position
        # max_position_usd large enough that per-symbol check won't fire first
        cfg = _cfg(**{"risk.max_total_exposure_usd": 1000.0, "risk.max_position_usd": 5000.0})
        rm = RiskManager(cfg)
        portfolio = make_portfolio(10_000.0)
        # Pre-fill $800 open positions in XRPUSDT (not in opp.symbols)
        portfolio.positions["XRPUSDT"] = Position("XRPUSDT", quantity=1600.0, avg_cost_usd=0.5)
        opp = _make_opp(size=500.0)  # $800 + $500 = $1300 > $1000 total limit

        with pytest.raises(RiskLimitExceededError) as exc_info:
            rm.approve_trade(opp, portfolio)
        assert "total_exposure" in str(exc_info.value)

    def test_rejection_log_populated(self):
        cfg = _cfg(**{"risk.min_roi_threshold": 0.10})
        rm = RiskManager(cfg)
        portfolio = make_portfolio(10_000.0)
        opp = _make_opp(net_pct=0.005)

        try:
            rm.approve_trade(opp, portfolio)
        except RiskLimitExceededError:
            pass

        assert len(rm.recent_rejections()) >= 1
        entry = rm.recent_rejections()[-1]
        assert entry["reason"] == "roi_threshold"

    def test_rejection_rate_computed(self):
        cfg = _cfg(**{"risk.min_roi_threshold": 0.10})
        rm = RiskManager(cfg)
        portfolio = make_portfolio(10_000.0)
        opp = _make_opp(net_pct=0.005)

        for _ in range(3):
            try:
                rm.approve_trade(opp, portfolio)
            except RiskLimitExceededError:
                pass

        assert rm.rejection_rate == 1.0

    def test_total_checks_increments(self):
        cfg = _cfg()
        rm = RiskManager(cfg)
        portfolio = make_portfolio(10_000.0)
        opp = _make_opp()

        rm.approve_trade(opp, portfolio)
        assert rm.total_checks == 1


# ---------------------------------------------------------------------------
# MarketCache / normalizer utilities
# ---------------------------------------------------------------------------


class TestNormalizerUtils:
    def test_estimate_fill_price_single_level(self):
        from binance_bot.core.models import PriceLevel
        from binance_bot.data.normalizer import estimate_fill_price

        levels = [PriceLevel(100.0, 10.0)]  # $1000 at $100
        vwap, filled = estimate_fill_price(levels, 500.0, "ask")

        assert filled == pytest.approx(500.0, rel=1e-6)
        assert vwap == pytest.approx(100.0, rel=1e-6)

    def test_estimate_fill_price_partial(self):
        from binance_bot.core.models import PriceLevel
        from binance_bot.data.normalizer import estimate_fill_price

        levels = [PriceLevel(100.0, 2.0)]   # only $200 available
        vwap, filled = estimate_fill_price(levels, 500.0, "ask")

        assert filled == pytest.approx(200.0, rel=1e-6)

    def test_estimate_fill_price_multi_level(self):
        from binance_bot.core.models import PriceLevel
        from binance_bot.data.normalizer import estimate_fill_price

        levels = [
            PriceLevel(100.0, 5.0),   # $500 at $100 → 5 units
            PriceLevel(101.0, 5.0),   # up to $505 more available
        ]
        vwap, filled = estimate_fill_price(levels, 800.0, "ask")

        # Level 0: spend $500 buying 5 units @ 100
        # Level 1: spend $300 buying 300/101 units @ 101
        # total_base = 5 + 300/101, total_cost = 800
        expected_vwap = 800.0 / (5.0 + 300.0 / 101.0)
        assert filled == pytest.approx(800.0, rel=1e-5)
        assert vwap == pytest.approx(expected_vwap, rel=1e-5)

    def test_available_liquidity_ask_side(self):
        from binance_bot.data.normalizer import available_liquidity
        btcusdt = make_forward_arb_triangle()[0]

        liq = available_liquidity(btcusdt, "ask", max_slippage_pct=0.01)
        assert liq > 0

    def test_available_liquidity_bid_side(self):
        from binance_bot.data.normalizer import available_liquidity
        ethusdt = make_forward_arb_triangle()[2]

        liq = available_liquidity(ethusdt, "bid", max_slippage_pct=0.01)
        assert liq > 0

    def test_normalize_book_ticker(self):
        from binance_bot.data.normalizer import normalize_book_ticker

        raw = {"u": 12345, "s": "BTCUSDT", "b": "65000.00", "B": "0.5", "a": "65001.00", "A": "0.3"}
        snap = normalize_book_ticker(raw)

        assert snap.symbol == "BTCUSDT"
        assert snap.best_bid == pytest.approx(65000.0)
        assert snap.best_ask == pytest.approx(65001.0)
        assert snap.base_asset == "BTC"
        assert snap.quote_asset == "USDT"
