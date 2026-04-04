"""Execution engine — routes opportunities to paper or live trader.

Two-leg / three-leg execution flow
------------------------------------
1. Check opportunity freshness.
2. Pass to RiskManager for pre-trade approval.
3. Execute legs sequentially (leg 1 → leg 2 → leg 3).
4. If a downstream leg fails after leg 1 fills, track as orphan position.
5. Record TradeRecord regardless of outcome.

Orphan tracking
---------------
When leg 1 fills but a subsequent leg is rejected/fails, the bot has an
unhedged position.  The engine records this as TradeResult.ORPHAN and stores
the symbol + quantity in the portfolio's open positions for manual review or
automated unwind (future work).
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Optional

from binance_bot.core.config import BotConfig
from binance_bot.core.exceptions import KillSwitchError, RiskLimitExceededError
from binance_bot.core.models import (
    ArbOpportunity,
    ArbType,
    LegRecord,
    OrderStatus,
    PortfolioState,
    Position,
    Side,
    TradeRecord,
    TradeResult,
)
from binance_bot.data.cache import MarketCache
from binance_bot.execution.paper_trader import PaperTrader

logger = logging.getLogger(__name__)


class ExecutionEngine:
    """Route an ArbOpportunity to the appropriate execution path."""

    def __init__(
        self,
        cfg: BotConfig,
        paper_trader: PaperTrader,
        portfolio: PortfolioState,
        risk_manager,          # RiskManager — imported lazily to avoid circular deps
    ) -> None:
        self.cfg = cfg
        self.paper_trader = paper_trader
        self.portfolio = portfolio
        self.risk_manager = risk_manager
        self._trade_count = 0
        self._orphan_count = 0

    async def execute(
        self,
        opportunity: ArbOpportunity,
        cache: MarketCache,
    ) -> Optional[TradeRecord]:
        """Attempt to execute a detected arbitrage opportunity.

        Returns a TradeRecord (always), or None if the opportunity was
        immediately discarded (expired, insufficient snapshots).
        """
        if opportunity.is_expired:
            logger.debug("Opportunity %s expired, skipping", opportunity.id)
            return self._make_expired_record(opportunity)

        # Risk approval
        try:
            self.risk_manager.approve_trade(opportunity, self.portfolio)
        except (KillSwitchError, RiskLimitExceededError) as exc:
            logger.info("Trade rejected by risk manager: %s", exc)
            return self._make_rejected_record(opportunity, str(exc))

        # Route to correct execution path
        if opportunity.arb_type == ArbType.TRIANGULAR:
            return await self._execute_triangular(opportunity, cache)
        elif opportunity.arb_type == ArbType.CROSS_EXCHANGE:
            return await self._execute_cross_exchange(opportunity, cache)
        else:
            logger.warning("Unknown arb type: %s", opportunity.arb_type)
            return None

    # ------------------------------------------------------------------
    # Triangular execution (3 legs, single exchange)
    # ------------------------------------------------------------------

    async def _execute_triangular(
        self,
        opp: ArbOpportunity,
        cache: MarketCache,
    ) -> TradeRecord:
        """Execute a 3-leg triangular trade with proper inter-leg unit conversion.

        Each leg's size is denominated in its own quote asset.  After leg N
        fills, the received base-asset quantity is converted to the quote
        currency of leg N+1 before submitting it.

        Forward (BUY, BUY, SELL) — USDT → B → C → USDT:
            leg0: spend USDT, receive B  (size = USDT)
            leg1: spend B,    receive C  (size = B qty from leg0)
            leg2: sell C,     receive USDT (size = C qty × bid2)

        Reverse (BUY, SELL, SELL) — USDT → C → B → USDT:
            leg0: spend USDT, receive C  (size = USDT)
            leg1: sell C,     receive B  (size = C qty × bid1)
            leg2: sell B,     receive USDT (size = B qty × bid2)
        """
        start_time = time.time()
        record = TradeRecord(
            opportunity_id=opp.id,
            arb_type=opp.arb_type,
            timestamp=start_time,
        )

        exchange = self._infer_exchange(opp.symbols[0], cache)

        # ---- LEG 0 ----
        snap0 = cache.get_fresh(exchange, opp.symbols[0])
        if snap0 is None:
            return self._finalize(record, [], TradeResult.REJECTED, "No snapshot for leg 0")

        leg0 = await self.paper_trader.execute_leg(
            leg_index=0,
            symbol=opp.symbols[0],
            side=opp.sides[0],
            size_usd=opp.order_size_usd,
            snapshot=snap0,
            limit_price=opp.entry_prices[0] * (1.02 if opp.sides[0] == Side.BUY else 0.98),
        )
        record.legs.append(leg0)

        if not leg0.is_filled:
            return self._finalize(record, [leg0], TradeResult.REJECTED, leg0.error)

        # qty of base asset received from leg 0 (B for forward, C for reverse)
        base0_qty = leg0.filled_size_usd / leg0.fill_price

        # ---- LEG 1 ----
        snap1 = cache.get_fresh(exchange, opp.symbols[1])
        if snap1 is None:
            self._register_orphan(record, opp.symbols[0], base0_qty, leg0)
            return self._finalize(record, [leg0], TradeResult.ORPHAN, "No snapshot for leg 1")

        # Size leg 1 in its own quote currency:
        #   BUY  sym1: spend base0_qty of quote1  (e.g. BTC for ETHBTC)
        #   SELL sym1: sell base0_qty, size = base0_qty × best_bid (in quote1)
        if opp.sides[1] == Side.BUY:
            leg1_size = base0_qty
        else:
            leg1_size = base0_qty * snap1.best_bid

        leg1 = await self.paper_trader.execute_leg(
            leg_index=1,
            symbol=opp.symbols[1],
            side=opp.sides[1],
            size_usd=leg1_size,
            snapshot=snap1,
            limit_price=opp.entry_prices[1] * (1.02 if opp.sides[1] == Side.BUY else 0.98),
        )
        record.legs.append(leg1)

        if not leg1.is_filled:
            self._register_orphan(record, opp.symbols[0], base0_qty, leg0)
            return self._finalize(record, [leg0, leg1], TradeResult.ORPHAN, leg1.error)

        # Qty of asset RECEIVED from leg 1:
        #   BUY  X/Y: received X  = filled_size_usd / fill_price
        #   SELL X/Y: received Y  = filled_size_usd   (quote asset, NOT divided again)
        if opp.sides[1] == Side.BUY:
            base1_qty = leg1.filled_size_usd / leg1.fill_price   # base received
        else:
            base1_qty = leg1.filled_size_usd                      # quote received

        # ---- LEG 2 ----
        snap2 = cache.get_fresh(exchange, opp.symbols[2])
        if snap2 is None:
            self._register_orphan(record, opp.symbols[1], base1_qty, leg1)
            return self._finalize(record, [leg0, leg1], TradeResult.ORPHAN, "No snapshot for leg 2")

        # Leg 2 is always SELL (final asset → USDT):
        # size = asset_qty × best_bid  (express in USDT notional)
        if opp.sides[2] == Side.SELL:
            leg2_size = base1_qty * snap2.best_bid
        else:
            leg2_size = base1_qty

        leg2 = await self.paper_trader.execute_leg(
            leg_index=2,
            symbol=opp.symbols[2],
            side=opp.sides[2],
            size_usd=leg2_size,
            snapshot=snap2,
            limit_price=opp.entry_prices[2] * (0.98 if opp.sides[2] == Side.SELL else 1.02),
        )
        record.legs.append(leg2)

        if not leg2.is_filled:
            self._register_orphan(record, opp.symbols[1], base1_qty, leg1)
            return self._finalize(record, [leg0, leg1, leg2], TradeResult.ORPHAN, leg2.error)

        # ---- PnL ----
        # leg2.filled_size_usd = USDT received (SELL into USDT pair)
        # leg0.filled_size_usd = USDT spent
        total_fees = sum(l.fee_usd for l in [leg0, leg1, leg2])
        gross_pnl = leg2.filled_size_usd - leg0.filled_size_usd
        net_pnl = gross_pnl - total_fees

        record.gross_profit_usd = gross_pnl
        record.net_profit_usd = net_pnl
        record.fees_paid_usd = total_fees
        record.result = TradeResult.WIN if net_pnl > 0 else TradeResult.LOSS

        self._update_portfolio(record)
        return self._finalize(record, [leg0, leg1, leg2], record.result)

    # ------------------------------------------------------------------
    # Cross-exchange execution (2 legs, two exchanges)
    # ------------------------------------------------------------------

    async def _execute_cross_exchange(
        self,
        opp: ArbOpportunity,
        cache: MarketCache,
    ) -> TradeRecord:
        """Execute a 2-leg cross-exchange trade.

        Leg symbols are formatted as ``SYMBOL@exchange``.
        """
        start_time = time.time()
        record = TradeRecord(
            opportunity_id=opp.id,
            arb_type=opp.arb_type,
            timestamp=start_time,
        )

        sym0, exch0 = _parse_exchange_symbol(opp.symbols[0])
        sym1, exch1 = _parse_exchange_symbol(opp.symbols[1])

        snap0 = cache.get_fresh(exch0, sym0)
        snap1 = cache.get_fresh(exch1, sym1)

        if snap0 is None:
            return self._finalize(record, [], TradeResult.REJECTED, f"No snapshot for {opp.symbols[0]}")
        if snap1 is None:
            return self._finalize(record, [], TradeResult.REJECTED, f"No snapshot for {opp.symbols[1]}")

        # Cross-exchange arb: SELL on exchange 0, BUY on exchange 1.
        #
        # Profit comes from buying back the *same quantity* of base asset at a
        # lower price on exchange 1 than we received on exchange 0.
        #
        #   leg0 SELL: spend  base_qty BTC on exch0 → receive  USDT_A
        #   leg1 BUY : spend  base_qty × ask_B USDT on exch1  (< USDT_A)
        #   PnL = USDT_A − USDT_B  (both in USDT)

        # ---- LEG 0: SELL on exchange 0 ----
        leg0 = await self.paper_trader.execute_leg(
            leg_index=0,
            symbol=sym0,
            side=opp.sides[0],   # SELL
            size_usd=opp.order_size_usd,
            snapshot=snap0,
            limit_price=opp.entry_prices[0] * 0.99,
        )
        record.legs.append(leg0)

        if not leg0.is_filled:
            return self._finalize(record, [leg0], TradeResult.REJECTED, leg0.error)

        # Base asset quantity sold on exchange 0
        base_qty_sold = leg0.filled_size_usd / leg0.fill_price

        # ---- LEG 1: BUY same base qty on exchange 1 ----
        # Size = base_qty_sold × best_ask on exch1 = USDT needed to buy it back
        leg1_size = base_qty_sold * snap1.best_ask

        leg1 = await self.paper_trader.execute_leg(
            leg_index=1,
            symbol=sym1,
            side=opp.sides[1],   # BUY
            size_usd=leg1_size,
            snapshot=snap1,
            limit_price=opp.entry_prices[1] * 1.01,
        )
        record.legs.append(leg1)

        if not leg1.is_filled:
            # Orphan: we sold on exchange 0 but did not buy on exchange 1
            self._register_orphan(record, sym0, leg0.filled_size_usd / leg0.fill_price, leg0)
            return self._finalize(record, [leg0, leg1], TradeResult.ORPHAN, leg1.error)

        # PnL
        total_fees = leg0.fee_usd + leg1.fee_usd
        gross_pnl = leg0.filled_size_usd - leg1.filled_size_usd
        net_pnl = gross_pnl - total_fees

        record.gross_profit_usd = gross_pnl
        record.net_profit_usd = net_pnl
        record.fees_paid_usd = total_fees
        record.result = TradeResult.WIN if net_pnl > 0 else TradeResult.LOSS

        self._update_portfolio(record)
        return self._finalize(record, [leg0, leg1], record.result)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _finalize(
        self,
        record: TradeRecord,
        legs: list[LegRecord],
        result: TradeResult,
        error: Optional[str] = None,
    ) -> TradeRecord:
        record.legs = legs
        record.result = result
        record.duration_ms = (time.time() - record.timestamp) * 1000
        self._trade_count += 1
        logger.debug(
            "Trade %s (%s) result=%s pnl=%.4f",
            record.id, record.arb_type.value, result.value, record.net_profit_usd
        )
        return record

    def _make_rejected_record(self, opp: ArbOpportunity, reason: str) -> TradeRecord:
        return TradeRecord(
            opportunity_id=opp.id,
            arb_type=opp.arb_type,
            result=TradeResult.REJECTED,
            timestamp=time.time(),
        )

    def _make_expired_record(self, opp: ArbOpportunity) -> TradeRecord:
        return TradeRecord(
            opportunity_id=opp.id,
            arb_type=opp.arb_type,
            result=TradeResult.EXPIRED,
            timestamp=time.time(),
        )

    def _register_orphan(
        self,
        record: TradeRecord,
        symbol: str,
        qty: float,
        last_leg: LegRecord,
    ) -> None:
        record.orphan_symbol = symbol
        self._orphan_count += 1
        logger.warning(
            "Orphan position: symbol=%s qty=%.6f from trade=%s",
            symbol, qty, record.id
        )
        # Record in portfolio for tracking
        if symbol not in self.portfolio.positions:
            self.portfolio.positions[symbol] = Position(
                asset=symbol,
                quantity=qty,
                avg_cost_usd=last_leg.fill_price,
                source_trade_id=record.id,
            )
        else:
            pos = self.portfolio.positions[symbol]
            total_qty = pos.quantity + qty
            pos.avg_cost_usd = (
                (pos.quantity * pos.avg_cost_usd + qty * last_leg.fill_price) / total_qty
            )
            pos.quantity = total_qty

    def _update_portfolio(self, record: TradeRecord) -> None:
        """Update portfolio PnL after a completed trade."""
        self.portfolio.total_trades += 1
        self.portfolio.realized_pnl += record.net_profit_usd
        self.portfolio.cash_usdt += record.net_profit_usd
        self.portfolio.total_fees_paid += record.fees_paid_usd

        if record.result == TradeResult.WIN:
            self.portfolio.winning_trades += 1
        elif record.result == TradeResult.LOSS:
            self.portfolio.losing_trades += 1
        elif record.result == TradeResult.ORPHAN:
            self.portfolio.orphan_trades += 1

        equity = self.portfolio.total_equity
        if equity > self.portfolio.peak_equity:
            self.portfolio.peak_equity = equity

    def _infer_exchange(self, symbol: str, cache: MarketCache) -> str:
        """Detect which exchange has fresh data for a symbol."""
        for exchange in ("binance", "mock", "mock_b"):
            if cache.get_fresh(exchange, symbol) is not None:
                return exchange
        return "mock"

    @property
    def trade_count(self) -> int:
        return self._trade_count

    @property
    def orphan_count(self) -> int:
        return self._orphan_count


def _parse_exchange_symbol(combined: str) -> tuple[str, str]:
    """Parse 'BTCUSDT@mock' into ('BTCUSDT', 'mock')."""
    if "@" in combined:
        sym, exch = combined.rsplit("@", 1)
        return sym, exch
    return combined, "binance"
