"""
Strategy 2: Over-Priced Market (YES + NO > 1)

Signal: YES_ask + NO_ask > 1.0

Mechanism:
- Short YES at price P_yes (sell YES you don't own — borrow or use a short instrument)
- Short NO at price P_no
- If both sides fall toward their "true" sum of 1.0, you profit from mean reversion

⚠️ IMPORTANT CAVEATS about prediction market shorting:

In most binary prediction markets (Polymarket, Manifold, etc.):
- "Shorting YES" = buying NO (they are complements)
- There is no traditional short-selling mechanism
- True shorting requires the market to support limit sells on shares you hold

Alternative interpretation implemented here:
If YES + NO > 1, we can exploit it by:
  Option A: Selling YES and selling NO (if we hold inventory) → rebalancing
  Option B: Buying the "cheaper complement":
    Instead of YES at 0.62 and NO at 0.45 (sum=1.07),
    buy NO at 0.45 and wait for YES to fall back to ~0.55
    This is NOT risk-free — it's a mean reversion bet

The profitable RISK-FREE version only exists if you can actually short:
  Some platforms allow selling contracts short. In that case:
  - Sell YES at P_yes, sell NO at P_no
  - At resolution: pay out 1.0 on the winner, collect 0 on loser
  - Net: collected (P_yes + P_no), paid 1.0 → profit = P_yes + P_no - 1.0

We implement Option A (rebalancing from inventory) as it's the most
practical strategy on platforms without true short-selling.

Failure modes:
  - Prices diverge further before mean-reverting (directional risk)
  - Market resolves before reversion (timing risk)
  - You don't have inventory to sell (inventory constraint)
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


class OverpricedStrategy(BaseStrategy):
    """
    Detect markets where YES + NO > 1 (over-priced total).

    This is harder to exploit than the under-priced case because
    true risk-free shorting requires specific platform support.

    We detect the signal but mark it as OVER_PRICED type.
    Execution layer decides if it's tradeable given current inventory.
    """

    def scan(self, cache: MarketCache) -> list[ArbOpportunity]:
        opportunities: list[ArbOpportunity] = []

        for snap in cache.get_all_fresh():
            opp = self._evaluate(snap)
            if opp is not None:
                opportunities.append(opp)
                logger.debug("OverpricedArb opportunity: %s", opp)

        self.record_scan(len(opportunities))
        return opportunities

    def _evaluate(self, snap: MarketSnapshot) -> ArbOpportunity | None:
        cfg = self._config

        if snap.yes_bid is None or snap.no_bid is None:
            return None

        # For selling, we look at BID prices (what we'd receive)
        # If we can sell YES at yes_bid and sell NO at no_bid,
        # and yes_bid + no_bid > 1.0, we profit
        # Note: selling requires holding inventory

        implied_sum_bids = snap.yes_bid + snap.no_bid

        # Raw excess above 1.0 using bid prices
        raw_excess = implied_sum_bids - 1.0
        min_required = (
            2 * cfg.fees.taker_fee_rate
            + cfg.slippage.max_slippage_tolerance
            + cfg.risk.min_roi_threshold
        )

        if raw_excess <= min_required:
            return None

        # Liquidity check: we need buyers for our YES and NO sells
        yes_liq = snap.yes_book.available_liquidity_at_or_above(snap.yes_bid)
        no_liq = snap.no_book.available_liquidity_at_or_above(snap.no_bid)

        if yes_liq < cfg.slippage.min_liquidity_threshold:
            return None
        if no_liq < cfg.slippage.min_liquidity_threshold:
            return None

        order_size = min(yes_liq, no_liq, cfg.execution.order_size_usd, cfg.risk.max_position_per_market)

        # Slippage on sells (price impact going through bids)
        yes_slippage = estimate_slippage(snap.yes_book, "sell", order_size, cfg.slippage.impact_factor)
        no_slippage = estimate_slippage(snap.no_book, "sell", order_size, cfg.slippage.impact_factor)

        effective_yes_bid = snap.yes_bid - yes_slippage
        effective_no_bid = snap.no_bid - no_slippage
        effective_sum = effective_yes_bid + effective_no_bid

        gross_profit_per_unit = effective_sum - 1.0
        if gross_profit_per_unit <= 0:
            return None

        # Fees on selling both sides
        yes_fee = self._calc_fee_cost(order_size)
        no_fee = self._calc_fee_cost(order_size)
        fee_total = yes_fee + no_fee

        contracts_yes = order_size / effective_yes_bid if effective_yes_bid > 0 else 0
        contracts_no = order_size / effective_no_bid if effective_no_bid > 0 else 0
        matched_contracts = min(contracts_yes, contracts_no)

        if matched_contracts <= 0:
            return None

        gross_profit = matched_contracts * gross_profit_per_unit
        net_profit = gross_profit - fee_total
        total_capital = matched_contracts * (effective_yes_bid + effective_no_bid)

        if net_profit <= 0:
            return None

        roi = net_profit / total_capital if total_capital > 0 else 0
        if roi < cfg.risk.min_roi_threshold:
            return None

        return ArbOpportunity(
            arb_type=ArbType.OVER_PRICED,
            market_id=snap.market_id,
            market_name=snap.name,
            yes_ask=snap.yes_bid,   # using bid for sell-side
            no_ask=snap.no_bid,
            implied_sum=implied_sum_bids,
            gross_profit_per_unit=gross_profit_per_unit,
            net_profit_per_unit=gross_profit_per_unit - (fee_total / max(matched_contracts, 1e-9)),
            required_capital=total_capital,
            gross_profit=gross_profit,
            net_profit=net_profit,
            roi=roi,
            available_yes_liquidity=yes_liq,
            available_no_liquidity=no_liq,
            estimated_slippage=yes_slippage + no_slippage,
            estimated_fees=fee_total,
            detected_at=time.time(),
            expires_at=time.time() + cfg.risk.max_age_seconds,
        )
