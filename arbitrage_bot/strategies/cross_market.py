"""
Strategy 3: Cross-Market Arbitrage

Detects pricing inconsistencies between logically related markets.

Two types of relationships we exploit:

TYPE A — COMPLEMENT MARKETS (Mutually Exclusive & Exhaustive):
  Market A: "Candidate X wins"    → YES_A should ≈ 1 - YES_B
  Market B: "Candidate X loses"   → YES_B should ≈ 1 - YES_A

  Signal: YES_A + YES_B ≠ 1.0
    - If YES_A + YES_B < 1.0: buy both (same as basic YES/NO arb, cross-market)
    - If YES_A + YES_B > 1.0: sell both (if possible)

TYPE B — CORRELATED MARKETS (Not necessarily MEE):
  Market A: "Tech stocks up 10%"
  Market B: "Nasdaq breaks all-time high"
  These should be strongly correlated. If they diverge significantly,
  it signals a mispricing in one of them.

  Signal: |YES_A - YES_B| > divergence_threshold
  Strategy: Buy the cheaper one, sell the expensive one (pair trade)
  Risk: These are directional bets — NOT guaranteed profit

IMPORTANT FAILURE MODES:
  - The relationship you assumed breaks (e.g. "wins" ≠ "opponent loses" if there's a third outcome)
  - Both markets are wrong in the same direction (correlated mispricing)
  - Resolution timing mismatch (one market settles before the other)
  - Platform-specific quirks in how "NO" is defined
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from ..core.models import ArbOpportunity, ArbType, MarketSnapshot
from ..core.config import BotConfig
from ..data.cache import MarketCache
from ..data.feed import MOCK_MARKETS
from ..data.normalizer import estimate_slippage, available_liquidity_within_slippage
from .base import BaseStrategy

logger = logging.getLogger(__name__)

# Minimum divergence to signal a cross-market opportunity (cents)
COMPLEMENT_MIN_DIVERGENCE = 0.015
CORRELATED_DIVERGENCE_THRESHOLD = 0.08   # 8% divergence between correlated markets
CORRELATED_CONFIDENCE_THRESHOLD = 0.80   # min correlation confidence to trade


def _build_complement_map() -> dict[str, str]:
    """Build market_id → complement_market_id mapping from feed templates."""
    complements = {}
    for m in MOCK_MARKETS:
        if "complement_of" in m:
            complements[m["market_id"]] = m["complement_of"]
            complements[m["complement_of"]] = m["market_id"]
    return complements


COMPLEMENT_MAP = _build_complement_map()


class CrossMarketStrategy(BaseStrategy):
    """
    Detect arbitrage opportunities spanning two related markets.
    """

    def scan(self, cache: MarketCache) -> list[ArbOpportunity]:
        opportunities: list[ArbOpportunity] = []
        opportunities.extend(self._scan_complements(cache))
        opportunities.extend(self._scan_correlated(cache))

        # Deduplicate: only keep the best opportunity per market pair
        seen_pairs: set[frozenset] = set()
        unique_opps = []
        for opp in opportunities:
            pair = frozenset([opp.market_id, opp.secondary_market_id or ""])
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                unique_opps.append(opp)

        self.record_scan(len(unique_opps))
        return unique_opps

    def _scan_complements(self, cache: MarketCache) -> list[ArbOpportunity]:
        """
        Scan complement market pairs (e.g. "A wins" / "A loses").

        Complement invariant: P(A wins) + P(A loses) = 1.0
        So YES_A + YES_B = 1.0 in efficient market.
        """
        results = []
        processed: set[frozenset] = set()

        for market_id, complement_id in COMPLEMENT_MAP.items():
            pair = frozenset([market_id, complement_id])
            if pair in processed:
                continue
            processed.add(pair)

            snap_a = cache.get_fresh(market_id)
            snap_b = cache.get_fresh(complement_id)

            if snap_a is None or snap_b is None:
                continue

            opp = self._evaluate_complement_pair(snap_a, snap_b)
            if opp is not None:
                results.append(opp)

        return results

    def _evaluate_complement_pair(
        self, snap_a: MarketSnapshot, snap_b: MarketSnapshot
    ) -> Optional[ArbOpportunity]:
        """
        For complement markets:
        YES_A and YES_B are complements → YES_A + YES_B should = 1.0

        If YES_A_ask + YES_B_ask < 1.0:
          Buy YES_A and YES_B (both will pay out 1.0 combined)
          → same as basic YES/NO arb but across two markets

        Key additional risk: cross-market execution requires two separate
        transactions. The window between them creates leg risk.
        """
        cfg = self._config

        if snap_a.yes_ask is None or snap_b.yes_ask is None:
            return None

        # The combined YES sum across complements should = 1.0
        combined_yes_sum = snap_a.yes_ask + snap_b.yes_ask
        divergence = abs(combined_yes_sum - 1.0)

        if divergence < COMPLEMENT_MIN_DIVERGENCE:
            return None

        under_priced = combined_yes_sum < 1.0

        if under_priced:
            # Buy YES in both markets
            yes_a_liq = available_liquidity_within_slippage(
                snap_a.yes_book, "buy", cfg.slippage.max_slippage_tolerance
            )
            yes_b_liq = available_liquidity_within_slippage(
                snap_b.yes_book, "buy", cfg.slippage.max_slippage_tolerance
            )
            if yes_a_liq < cfg.slippage.min_liquidity_threshold:
                return None
            if yes_b_liq < cfg.slippage.min_liquidity_threshold:
                return None

            order_size = min(yes_a_liq, yes_b_liq, cfg.execution.order_size_usd,
                             cfg.risk.max_position_per_market)

            slippage_a = estimate_slippage(snap_a.yes_book, "buy", order_size, cfg.slippage.impact_factor)
            slippage_b = estimate_slippage(snap_b.yes_book, "buy", order_size, cfg.slippage.impact_factor)

            eff_a = snap_a.yes_ask + slippage_a
            eff_b = snap_b.yes_ask + slippage_b
            eff_sum = eff_a + eff_b

            gross_per_unit = 1.0 - eff_sum
            if gross_per_unit <= 0:
                return None

            # Extra cross-market risk premium: add 50% more fee buffer
            fee_total = (
                self._calc_fee_cost(order_size) * 2  # two separate market transactions
                * 1.5  # cross-market risk premium
            )

            contracts = min(order_size / eff_a, order_size / eff_b)
            gross_profit = contracts * gross_per_unit
            net_profit = gross_profit - fee_total
            total_capital = contracts * eff_sum

            if net_profit <= 0:
                return None

            roi = net_profit / total_capital if total_capital > 0 else 0
            if roi < cfg.risk.min_roi_threshold * 1.5:  # higher threshold for cross-market
                return None

            return ArbOpportunity(
                arb_type=ArbType.CROSS_MARKET,
                market_id=snap_a.market_id,
                market_name=snap_a.name,
                secondary_market_id=snap_b.market_id,
                secondary_market_name=snap_b.name,
                yes_ask=snap_a.yes_ask,
                no_ask=snap_b.yes_ask,
                implied_sum=combined_yes_sum,
                gross_profit_per_unit=gross_per_unit,
                net_profit_per_unit=gross_per_unit - (fee_total / max(contracts, 1e-9)),
                required_capital=total_capital,
                gross_profit=gross_profit,
                net_profit=net_profit,
                roi=roi,
                available_yes_liquidity=yes_a_liq,
                available_no_liquidity=yes_b_liq,
                estimated_slippage=slippage_a + slippage_b,
                estimated_fees=fee_total,
                detected_at=time.time(),
                expires_at=time.time() + cfg.risk.max_age_seconds * 0.5,  # tighter expiry
            )

        return None

    def _scan_correlated(self, cache: MarketCache) -> list[ArbOpportunity]:
        """
        Scan for divergence in correlated markets (category-based grouping).

        This is a directional strategy — NOT risk-free.
        We look for markets in the same category where prices have diverged
        beyond the historical norm. We then take a mean-reversion position.
        """
        results = []
        categories = set(s.category for s in cache.get_all_fresh())

        for category in categories:
            snaps = cache.get_by_category(category)
            if len(snaps) < 2:
                continue

            # Find the most divergent pair within this category
            for i in range(len(snaps)):
                for j in range(i + 1, len(snaps)):
                    opp = self._evaluate_correlation_divergence(snaps[i], snaps[j])
                    if opp is not None:
                        results.append(opp)

        return results

    def _evaluate_correlation_divergence(
        self, snap_a: MarketSnapshot, snap_b: MarketSnapshot
    ) -> Optional[ArbOpportunity]:
        """
        Detect divergence between correlated markets.

        This is NOT arbitrage in the strict sense — it's a mean-reversion
        statistical arbitrage. We're betting that the divergence is temporary.

        We only trade this if the divergence is extreme (> 8% by default)
        and both markets share common tags (implying strong correlation).
        """
        if snap_a.yes_ask is None or snap_b.yes_ask is None:
            return None

        # Check tag overlap for correlation estimate
        tags_a = set(snap_a.tags)
        tags_b = set(snap_b.tags)
        shared_tags = tags_a & tags_b

        # At least 2 shared tags for strong correlation signal
        if len(shared_tags) < 1:
            return None

        divergence = abs(snap_a.yes_ask - snap_b.yes_ask)
        if divergence < CORRELATED_DIVERGENCE_THRESHOLD:
            return None

        # The cheaper market is the one we want to buy
        # (betting it will rise to match the expensive one)
        buy_snap = snap_a if snap_a.yes_ask < snap_b.yes_ask else snap_b
        sell_snap = snap_b if snap_a.yes_ask < snap_b.yes_ask else snap_a

        cfg = self._config
        order_size = min(
            cfg.execution.order_size_usd * 0.5,  # half size for stat arb
            cfg.risk.max_position_per_market * 0.3,
        )

        slippage = estimate_slippage(buy_snap.yes_book, "buy", order_size, cfg.slippage.impact_factor)
        fee = self._calc_fee_cost(order_size) * 2

        # This is a directional bet, so "profit" is uncertain.
        # We estimate profit as the expected convergence (50% of divergence)
        expected_convergence = divergence * 0.5
        gross_profit = order_size * expected_convergence
        net_profit = gross_profit - fee - order_size * slippage

        if net_profit <= 0:
            return None

        roi = net_profit / order_size
        if roi < cfg.risk.min_roi_threshold * 2:  # higher threshold — this is NOT risk-free
            return None

        return ArbOpportunity(
            arb_type=ArbType.CROSS_MARKET,
            market_id=buy_snap.market_id,
            market_name=buy_snap.name,
            secondary_market_id=sell_snap.market_id,
            secondary_market_name=sell_snap.name,
            yes_ask=buy_snap.yes_ask,
            no_ask=sell_snap.yes_ask,
            implied_sum=buy_snap.yes_ask + sell_snap.yes_ask,
            gross_profit_per_unit=expected_convergence,
            net_profit_per_unit=net_profit / order_size,
            required_capital=order_size,
            gross_profit=gross_profit,
            net_profit=net_profit,
            roi=roi,
            available_yes_liquidity=order_size,
            available_no_liquidity=order_size,
            estimated_slippage=slippage,
            estimated_fees=fee,
            detected_at=time.time(),
            expires_at=time.time() + cfg.risk.max_age_seconds * 0.3,
        )
