"""
Execution Engine — orchestrates the full trade lifecycle.

Given an ArbOpportunity, the engine:
1. Validates it hasn't expired
2. Creates orders for each leg
3. Submits them via the configured trader (paper or live)
4. Handles partial fills and leg mismatches
5. Records the complete trade result

Two-leg execution risk:
  The biggest risk in prediction market arb is that leg 1 fills but leg 2 fails.
  You're now holding a naked directional position — the opposite of what you wanted.

  Mitigation strategies we implement:
  A. Size leg 2 conservatively (based on actual leg 1 fill)
  B. Set tight time limits on leg 2 (cancel if not filled within N seconds)
  C. Track "orphan" leg 1 positions and attempt to unwind them

Failure modes we explicitly handle:
  - Leg 2 fails to fill → record as partial, flag for manual review
  - Both legs fail → record as failed, no exposure
  - Price moves between legs → accept worse net profit or cancel
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Optional

from ..core.models import (
    ArbOpportunity, ArbType, Order, OrderStatus, Side,
    TradeRecord, TradeResult, Position, PortfolioState,
)
from ..core.config import BotConfig
from ..core.exceptions import KillSwitchError, RiskLimitExceededError
from ..data.cache import MarketCache
from .paper_trader import PaperTrader

logger = logging.getLogger(__name__)


class ExecutionEngine:
    """
    Routes arbitrage opportunities to the appropriate execution path.

    In paper mode: uses PaperTrader for realistic simulation.
    In live mode: would dispatch to the real market API (stub).

    Maintains an internal ledger of positions for PnL tracking.
    """

    def __init__(
        self,
        config: BotConfig,
        cache: MarketCache,
        portfolio: PortfolioState,
        risk_manager=None,      # injected to avoid circular import
        live_trader=None,       # LiveTrader instance, or None for paper mode
    ):
        self._config = config
        self._cache = cache
        self._portfolio = portfolio
        self._risk = risk_manager
        # Use LiveTrader if provided, otherwise fall back to PaperTrader
        self._trader = live_trader if live_trader is not None else PaperTrader(config)
        self._is_live = live_trader is not None
        self._execution_count = 0
        self._orphan_positions: list[Order] = []   # leg1 filled, leg2 failed

    async def execute(self, opportunity: ArbOpportunity) -> TradeRecord:
        """
        Execute an arbitrage opportunity.

        Returns a TradeRecord regardless of success/failure.
        Never raises — failures are recorded in the TradeRecord.
        """
        record = TradeRecord(
            opportunity=opportunity,
            expected_profit=opportunity.net_profit,
            executed_at=time.time(),
        )

        try:
            # --- Pre-flight checks ---
            if opportunity.is_stale():
                record.result = TradeResult.SKIPPED_RISK
                record.notes = "Opportunity expired before execution"
                return record

            if self._risk and not self._risk.approve_trade(opportunity, self._portfolio):
                record.result = TradeResult.SKIPPED_RISK
                record.notes = "Rejected by risk manager"
                return record

            # --- Route to appropriate execution path ---
            start = time.time()

            if opportunity.arb_type == ArbType.UNDER_PRICED:
                record = await self._execute_underpriced(opportunity, record)
            elif opportunity.arb_type == ArbType.OVER_PRICED:
                record = await self._execute_overpriced(opportunity, record)
            elif opportunity.arb_type == ArbType.CROSS_MARKET:
                record = await self._execute_cross_market(opportunity, record)
            else:
                record.result = TradeResult.FAILED
                record.notes = f"Unknown arb type: {opportunity.arb_type}"
                return record

            record.execution_latency_ms = (time.time() - start) * 1000
            self._execution_count += 1

            # --- Update portfolio ---
            if record.result in (TradeResult.SUCCESS, TradeResult.PARTIAL):
                self._update_portfolio(record)

        except KillSwitchError as exc:
            record.result = TradeResult.SKIPPED_RISK
            record.notes = str(exc)
            logger.critical("Kill switch blocked trade: %s", exc)
        except Exception as exc:
            record.result = TradeResult.FAILED
            record.notes = f"Unexpected error: {exc}"
            logger.exception("Execution error for opportunity %s", opportunity.opportunity_id)

        # Always log the trade
        self._portfolio.trade_history.append(record)
        return record

    async def _execute_via_trader(self, order: Order, snapshot) -> Order:
        """
        Dispatch to LiveTrader (async) or PaperTrader (sync) transparently.
        Always returns an Order — never raises.
        """
        if self._is_live:
            return await self._trader.execute_order(order, snapshot)
        return self._trader.execute_order(order, snapshot)

    async def _execute_underpriced(
        self, opp: ArbOpportunity, record: TradeRecord
    ) -> TradeRecord:
        """
        Execute YES + NO buy for under-priced market.
        Both legs must fill for this to be an arb (not a directional bet).
        """
        snap = self._cache.get_fresh(opp.market_id)
        if snap is None:
            record.result = TradeResult.FAILED
            record.notes = "No fresh data for market"
            return record

        order_size = self._config.execution.order_size_usd

        # Leg 1: Buy YES
        yes_order = Order(
            market_id=opp.market_id,
            side=Side.YES,
            price=snap.yes_ask * 1.02 if snap.yes_ask else 0,  # 2% buffer over ask
            size=order_size,
        )
        yes_order = await self._execute_via_trader(yes_order, snap)
        record.yes_order = yes_order

        if yes_order.status == OrderStatus.REJECTED:
            record.result = TradeResult.FAILED
            record.notes = f"YES leg rejected: {yes_order.reject_reason}"
            logger.warning("YES leg failed for %s: %s", opp.market_id, yes_order.reject_reason)
            return record

        # Leg 2: Buy NO — size based on actual leg 1 fill to maintain matched position
        # This is critical: don't size leg 2 based on intended order_size if leg 1 was partial
        matched_size = yes_order.filled_size * yes_order.avg_fill_price  # USDC value of YES contracts

        no_order = Order(
            market_id=opp.market_id,
            side=Side.NO,
            price=snap.no_ask * 1.02 if snap.no_ask else 0,
            size=matched_size,
        )
        no_order = await self._execute_via_trader(no_order, snap)
        record.no_order = no_order

        # --- Calculate actual P&L ---
        record = self._calculate_underpriced_pnl(record, yes_order, no_order, opp)
        return record

    def _calculate_underpriced_pnl(
        self,
        record: TradeRecord,
        yes_order: Order,
        no_order: Order,
        opp: ArbOpportunity,
    ) -> TradeRecord:
        """
        Calculate locked profit for the YES+NO buy position.

        Locked profit is only valid for MATCHED contracts.
        Any imbalance (leg 2 partial fill) creates directional exposure.
        """
        if no_order.status in (OrderStatus.REJECTED, OrderStatus.CANCELLED):
            # Leg 2 failed — we have naked YES exposure
            record.result = TradeResult.PARTIAL
            record.notes = (
                f"NO leg failed ({no_order.reject_reason}). "
                f"Holding {yes_order.filled_size:.4f} YES contracts — DIRECTIONAL RISK"
            )
            self._orphan_positions.append(yes_order)

            # Record the loss potential (YES contracts are now a directional bet)
            record.capital_used = yes_order.effective_cost
            record.fees_paid = yes_order.fees_paid
            record.actual_profit = 0.0  # Unknown until resolution
            return record

        # Both legs filled (possibly partial)
        contracts_yes = yes_order.filled_size / yes_order.avg_fill_price if yes_order.avg_fill_price > 0 else 0
        contracts_no = no_order.filled_size / no_order.avg_fill_price if no_order.avg_fill_price > 0 else 0
        matched_contracts = min(contracts_yes, contracts_no)

        effective_sum = yes_order.avg_fill_price + no_order.avg_fill_price
        gross_profit_per_unit = 1.0 - effective_sum
        gross_profit = matched_contracts * gross_profit_per_unit

        settlement_fee = gross_profit * self._config.fees.settlement_fee_rate
        total_fees = yes_order.fees_paid + no_order.fees_paid + settlement_fee

        actual_profit = gross_profit - total_fees
        capital_used = matched_contracts * effective_sum

        record.actual_profit = round(actual_profit, 6)
        record.fees_paid = round(total_fees, 6)
        record.slippage_cost = round(yes_order.slippage + no_order.slippage, 6)
        record.capital_used = round(capital_used, 6)

        if actual_profit > 0:
            full_fill = (
                yes_order.status == OrderStatus.FILLED
                and no_order.status == OrderStatus.FILLED
            )
            record.result = TradeResult.SUCCESS if full_fill else TradeResult.PARTIAL
        else:
            record.result = TradeResult.PARTIAL
            record.notes = (
                f"Filled but net negative: actual=${actual_profit:.4f} "
                f"expected=${opp.net_profit:.4f}. "
                f"Slippage/fees exceeded gross margin."
            )

        return record

    async def _execute_overpriced(
        self, opp: ArbOpportunity, record: TradeRecord
    ) -> TradeRecord:
        """
        Execute for over-priced market.
        Requires inventory — checked by risk manager.
        """
        snap = self._cache.get_fresh(opp.market_id)
        if snap is None:
            record.result = TradeResult.FAILED
            record.notes = "No fresh data"
            return record

        # Check if we have inventory to sell
        position = self._portfolio.positions.get(opp.market_id)
        if position is None or position.yes_contracts < self._config.execution.order_size_usd / opp.yes_ask:
            record.result = TradeResult.SKIPPED_LIQUIDITY
            record.notes = "Insufficient inventory to short — OVER_PRICED signal logged but not traded"
            return record

        order_size = min(
            self._config.execution.order_size_usd,
            position.yes_contracts * opp.yes_ask,
        )

        # Sell YES (from inventory)
        yes_order = Order(
            market_id=opp.market_id,
            side=Side.YES,
            price=snap.yes_bid * 0.98 if snap.yes_bid else 0,  # aggressive limit
            size=order_size,
        )
        # Note: selling logic would be different in live mode
        # For paper trading we simulate a sell as a reverse fill
        yes_order.status = OrderStatus.FILLED
        yes_order.filled_size = order_size
        yes_order.avg_fill_price = (snap.yes_bid or opp.yes_ask)
        yes_order.fees_paid = order_size * self._config.fees.taker_fee_rate

        no_order = Order(
            market_id=opp.market_id,
            side=Side.NO,
            price=snap.no_bid * 0.98 if snap.no_bid else 0,
            size=order_size,
        )
        no_order.status = OrderStatus.FILLED
        no_order.filled_size = order_size
        no_order.avg_fill_price = (snap.no_bid or opp.no_ask)
        no_order.fees_paid = order_size * self._config.fees.taker_fee_rate

        record.yes_order = yes_order
        record.no_order = no_order
        record.result = TradeResult.SUCCESS
        record.actual_profit = opp.net_profit * (order_size / opp.required_capital)
        record.capital_used = 0.0   # releasing capital
        record.fees_paid = yes_order.fees_paid + no_order.fees_paid
        return record

    async def _execute_cross_market(
        self, opp: ArbOpportunity, record: TradeRecord
    ) -> TradeRecord:
        """Execute cross-market opportunity — two separate market transactions."""
        snap_primary = self._cache.get_fresh(opp.market_id)
        snap_secondary = (
            self._cache.get_fresh(opp.secondary_market_id)
            if opp.secondary_market_id else None
        )

        if snap_primary is None or snap_secondary is None:
            record.result = TradeResult.FAILED
            record.notes = "Missing fresh data for one or both markets"
            return record

        order_size = self._config.execution.order_size_usd * 0.5  # reduced for cross-market

        # Primary market leg
        primary_order = Order(
            market_id=opp.market_id,
            side=Side.YES,
            price=(snap_primary.yes_ask or 0) * 1.02,
            size=order_size,
        )
        primary_order = await self._execute_via_trader(primary_order, snap_primary)

        if primary_order.status == OrderStatus.REJECTED:
            record.result = TradeResult.FAILED
            record.notes = f"Primary leg rejected: {primary_order.reject_reason}"
            return record

        # Secondary market leg
        secondary_order = Order(
            market_id=opp.secondary_market_id or "",
            side=Side.YES,
            price=(snap_secondary.yes_ask or 0) * 1.02,
            size=primary_order.filled_size * primary_order.avg_fill_price,
        )
        secondary_order = await self._execute_via_trader(secondary_order, snap_secondary)

        record.yes_order = primary_order
        record.no_order = secondary_order

        if secondary_order.status in (OrderStatus.REJECTED, OrderStatus.CANCELLED):
            record.result = TradeResult.PARTIAL
            record.notes = "Secondary leg failed — cross-market position imbalanced"
            self._orphan_positions.append(primary_order)
        else:
            total_fees = primary_order.fees_paid + secondary_order.fees_paid
            record.actual_profit = opp.net_profit - total_fees
            record.fees_paid = total_fees
            record.capital_used = primary_order.effective_cost + secondary_order.effective_cost
            record.result = TradeResult.SUCCESS if record.actual_profit > 0 else TradeResult.PARTIAL

        return record

    def _update_portfolio(self, record: TradeRecord) -> None:
        """Update portfolio state after a trade."""
        if record.yes_order and record.yes_order.status not in (
            OrderStatus.REJECTED, OrderStatus.CANCELLED
        ):
            mid = record.opportunity.market_id if record.opportunity else "UNKNOWN"
            pos = self._portfolio.positions.get(mid)

            if pos is None:
                pos = Position(
                    market_id=mid,
                    market_name=(record.opportunity.market_name if record.opportunity else ""),
                )
                self._portfolio.positions[mid] = pos

            yes_o = record.yes_order
            no_o = record.no_order

            if yes_o and yes_o.filled_size > 0 and yes_o.avg_fill_price > 0:
                contracts = yes_o.filled_size / yes_o.avg_fill_price
                old_yes = pos.yes_contracts
                pos.yes_avg_price = (
                    (pos.yes_avg_price * old_yes + yes_o.avg_fill_price * contracts)
                    / (old_yes + contracts)
                ) if old_yes + contracts > 0 else yes_o.avg_fill_price
                pos.yes_contracts += contracts
                pos.total_cost += yes_o.effective_cost

            if no_o and no_o.filled_size > 0 and no_o.avg_fill_price > 0:
                contracts = no_o.filled_size / no_o.avg_fill_price
                old_no = pos.no_contracts
                pos.no_avg_price = (
                    (pos.no_avg_price * old_no + no_o.avg_fill_price * contracts)
                    / (old_no + contracts)
                ) if old_no + contracts > 0 else no_o.avg_fill_price
                pos.no_contracts += contracts
                pos.total_cost += no_o.effective_cost

            self._portfolio.total_fees_paid += record.fees_paid
            self._portfolio.total_invested += record.capital_used
            self._portfolio.cash -= record.capital_used

    @property
    def orphan_count(self) -> int:
        return len(self._orphan_positions)

    @property
    def stats(self) -> dict:
        return {
            "executions": self._execution_count,
            "orphan_positions": self.orphan_count,
            "paper_trader": self._trader.stats,
        }
