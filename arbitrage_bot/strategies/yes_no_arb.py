"""
Strategy 1: Basic YES/NO Under-Priced Arbitrage

Signal: YES_ask + NO_ask < 1.0

Mechanism:
- Buy YES contracts at price P_yes
- Buy NO contracts at price P_no
- Hold until resolution
- One side pays 1.0, total cost is P_yes + P_no
- Locked profit = 1.0 - P_yes - P_no - fees - slippage

This is the safest arb: profit is locked in at entry, regardless of outcome.
It's risk-free IF:
  1. You can fill both legs (liquidity risk)
  2. The market resolves fairly (smart contract risk)
  3. Prices don't move between leg 1 and leg 2 (execution risk)

Key failure modes:
  - Only one leg fills: you now have directional exposure
  - Fees exceed the gross profit margin
  - The market never resolves (liquidity tied up indefinitely)
  - Thin books mean actual fill prices are worse than quoted
"""

from __future__ import annotations

import logging
import time

from ..core.models import ArbOpportunity, ArbType, MarketSnapshot
from ..core.config import BotConfig
from ..data.cache import MarketCache
from ..data.normalizer import estimate_slippage, available_liquidity_within_slippage
from .base import BaseStrategy

logger = logging.getLogger(__name__)


class YesNoArbStrategy(BaseStrategy):
    """
    Detect markets where YES + NO < 1 (under-priced total).

    Capital efficiency: 100% — every dollar earns a risk-free return.
    Max position: limited by available liquidity.
    """

    def scan(self, cache: MarketCache) -> list[ArbOpportunity]:
        opportunities: list[ArbOpportunity] = []
        snapshots = cache.get_all_fresh()

        for snap in snapshots:
            opp = self._evaluate(snap)
            if opp is not None:
                opportunities.append(opp)
                logger.debug("YesNoArb opportunity: %s", opp)

        self.record_scan(len(opportunities))
        return opportunities

    def _evaluate(self, snap: MarketSnapshot) -> ArbOpportunity | None:
        """
        Evaluate a single market snapshot for YES+NO under-pricing.

        Steps:
        1. Check data freshness
        2. Check raw signal (implied_sum < 1)
        3. Estimate fill prices (VWAP-aware)
        4. Calculate fees and slippage
        5. Check if net profit exceeds minimum threshold
        """
        cfg = self._config

        # --- Basic sanity checks ---
        if snap.yes_ask is None or snap.no_ask is None:
            return None

        implied_sum = snap.yes_ask + snap.no_ask

        # Quick filter: only proceed if raw gap is meaningful
        # We need at least: 2x taker_fee + slippage tolerance + min ROI
        raw_gap = 1.0 - implied_sum
        min_raw_gap = (
            2 * cfg.fees.taker_fee_rate
            + cfg.slippage.max_slippage_tolerance
            + cfg.risk.min_roi_threshold
        )
        if raw_gap <= min_raw_gap:
            return None

        # --- Determine max fillable size (constrained by liquidity) ---
        yes_liq = available_liquidity_within_slippage(
            snap.yes_book, "buy",
            max_slippage=cfg.slippage.max_slippage_tolerance,
        )
        no_liq = available_liquidity_within_slippage(
            snap.no_book, "buy",
            max_slippage=cfg.slippage.max_slippage_tolerance,
        )

        # Both legs must have adequate liquidity
        if yes_liq < cfg.slippage.min_liquidity_threshold:
            return None
        if no_liq < cfg.slippage.min_liquidity_threshold:
            return None

        # Constrain order size to available liquidity and config max
        max_size = min(yes_liq, no_liq, cfg.risk.max_position_per_market)
        order_size = min(max_size, cfg.execution.order_size_usd)

        # --- Estimate actual fill prices with slippage ---
        yes_slippage = estimate_slippage(
            snap.yes_book, "buy", order_size, cfg.slippage.impact_factor
        )
        no_slippage = estimate_slippage(
            snap.no_book, "buy", order_size, cfg.slippage.impact_factor
        )
        total_slippage = yes_slippage + no_slippage

        effective_yes_ask = snap.yes_ask + yes_slippage
        effective_no_ask = snap.no_ask + no_slippage
        effective_sum = effective_yes_ask + effective_no_ask

        # --- Calculate fees ---
        # Taker fee on each leg
        yes_fee = self._calc_fee_cost(order_size)
        no_fee = self._calc_fee_cost(order_size)

        # Settlement fee on payout: we'll collect 1.0 per unit at resolution
        # One leg pays 1.0, the other pays 0.0. Total payout = 1.0 per unit.
        # Settlement fee applies to net profit (above cost basis).
        # Cost basis per unit = effective_yes_ask + effective_no_ask
        gross_profit_per_unit = 1.0 - effective_sum
        if gross_profit_per_unit <= 0:
            return None

        settlement_fee_per_unit = self._calc_settlement_cost(gross_profit_per_unit)
        net_profit_per_unit = gross_profit_per_unit - settlement_fee_per_unit

        # Scale to actual order size
        # "units" = order_size / (effective_yes_ask + effective_no_ask) * ...
        # Actually: we spend order_size on YES + order_size on NO
        # Total capital = 2 * order_size (one per leg)
        # Each $1 in YES buys 1/effective_yes_ask contracts
        # Each $1 in NO buys 1/effective_no_ask contracts
        # We need matched contracts: min(contracts_yes, contracts_no)
        contracts_yes = order_size / effective_yes_ask
        contracts_no = order_size / effective_no_ask
        matched_contracts = min(contracts_yes, contracts_no)

        # Actual capital deployed
        capital_yes = matched_contracts * effective_yes_ask
        capital_no = matched_contracts * effective_no_ask
        total_capital = capital_yes + capital_no

        # Gross and net profit
        gross_profit = matched_contracts * gross_profit_per_unit
        fee_total = yes_fee + no_fee + matched_contracts * settlement_fee_per_unit
        net_profit = gross_profit - fee_total

        if net_profit <= 0:
            return None

        roi = net_profit / total_capital
        if roi < cfg.risk.min_roi_threshold:
            return None

        return ArbOpportunity(
            arb_type=ArbType.UNDER_PRICED,
            market_id=snap.market_id,
            market_name=snap.name,
            yes_ask=snap.yes_ask,
            no_ask=snap.no_ask,
            implied_sum=implied_sum,
            gross_profit_per_unit=gross_profit_per_unit,
            net_profit_per_unit=net_profit_per_unit,
            required_capital=total_capital,
            gross_profit=gross_profit,
            net_profit=net_profit,
            roi=roi,
            available_yes_liquidity=yes_liq,
            available_no_liquidity=no_liq,
            estimated_slippage=total_slippage,
            estimated_fees=fee_total,
            detected_at=time.time(),
            expires_at=time.time() + cfg.risk.max_age_seconds,
        )
