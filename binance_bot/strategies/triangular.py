"""Triangular arbitrage strategy for Binance spot.

A triangular arb exploits the relationship between three currency pairs.
Given assets A, B, C and an initial amount of A, we check whether cycling
A → B → C → A returns more A than we started with after fees.

Supported cycles (forward + reverse for each):
    USDT → BTC  → ETH  → USDT  (using BTCUSDT, ETHBTC, ETHUSDT)
    USDT → BTC  → BNB  → USDT  (using BTCUSDT, BNBBTC, BNBUSDT)
    USDT → ETH  → BNB  → USDT  (using ETHUSDT, BNBETH, BNBUSDT)
    USDT → BTC  → SOL  → USDT  (using BTCUSDT, SOLBTC, SOLUSDT)
    USDT → ETH  → SOL  → USDT  (using ETHUSDT, SOLETH, SOLUSDT)

For a forward cycle USDT → A → B → USDT:
    step 1: Buy A/USDT  → we spend USDT, receive A  (use ask)
    step 2: Buy B/A     → we spend A,    receive B  (use ask)
    step 3: Sell B/USDT → we spend B,    receive USDT (use bid)

    circuit_factor = bid_{B/USDT} / (ask_{A/USDT} × ask_{B/A})

Profitable when:   circuit_factor > 1 + total_fees

For the reverse cycle USDT → B → A → USDT:
    step 1: Buy B/USDT  → use ask_{B/USDT}
    step 2: Sell B/A    → receive A  (use bid_{B/A})
    step 3: Sell A/USDT → receive USDT (use bid_{A/USDT})

    circuit_factor = bid_{A/USDT} × bid_{B/A} / ask_{B/USDT}
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Optional

from binance_bot.core.config import BotConfig
from binance_bot.core.models import ArbOpportunity, ArbType, Side
from binance_bot.data.cache import MarketCache
from binance_bot.data.normalizer import available_liquidity
from binance_bot.strategies.base import BaseStrategy


@dataclass
class _TriangleDef:
    """Definition of one triangular cycle."""
    # (sym_ab, sym_bc, sym_ac) where _ab means "pair of A quoted in B"
    sym_ab: str      # e.g. "BTCUSDT"  (price of A in USDT)
    sym_bc: str      # e.g. "ETHBTC"   (price of B in BTC)
    sym_ac: str      # e.g. "ETHUSDT"  (price of B in USDT)
    asset_a: str     # "USDT"
    asset_b: str     # "BTC"
    asset_c: str     # "ETH"


# Pre-defined triangles (forward direction defined as USDT→mid→alt→USDT)
_TRIANGLES: list[_TriangleDef] = [
    _TriangleDef("BTCUSDT", "ETHBTC",  "ETHUSDT",  "USDT", "BTC", "ETH"),
    _TriangleDef("BTCUSDT", "BNBBTC",  "BNBUSDT",  "USDT", "BTC", "BNB"),
    _TriangleDef("ETHUSDT", "BNBETH",  "BNBUSDT",  "USDT", "ETH", "BNB"),
    _TriangleDef("BTCUSDT", "SOLBTC",  "SOLUSDT",  "USDT", "BTC", "SOL"),
    _TriangleDef("ETHUSDT", "SOLETH",  "SOLUSDT",  "USDT", "ETH", "SOL"),
]


class TriangularArbStrategy(BaseStrategy):
    """Detect triangular arbitrage opportunities on a single exchange.

    Both forward (A→B→C→A) and reverse (A→C→B→A) cycles are checked.
    """

    def __init__(self, cfg: BotConfig, exchange: str = "mock") -> None:
        super().__init__(cfg)
        self.exchange = exchange

    def scan(self, cache: MarketCache) -> list[ArbOpportunity]:
        opportunities: list[ArbOpportunity] = []

        for tri in _TRIANGLES:
            # Fetch snapshots
            snap_ab = cache.get_fresh(self.exchange, tri.sym_ab)
            snap_bc = cache.get_fresh(self.exchange, tri.sym_bc)
            snap_ac = cache.get_fresh(self.exchange, tri.sym_ac)

            if snap_ab is None or snap_bc is None or snap_ac is None:
                continue

            opp = self._check_forward(tri, snap_ab, snap_bc, snap_ac)
            if opp:
                opportunities.append(opp)

            opp = self._check_reverse(tri, snap_ab, snap_bc, snap_ac)
            if opp:
                opportunities.append(opp)

        self._record_scan(opportunities)
        return opportunities

    # ------------------------------------------------------------------
    # Forward: USDT → B → C → USDT
    # ------------------------------------------------------------------

    def _check_forward(self, tri: _TriangleDef, snap_ab, snap_bc, snap_ac) -> Optional[ArbOpportunity]:
        """USDT → BTC → ETH → USDT.

        step1: Buy BTCUSDT  (spend USDT, get BTC)  use ask
        step2: Buy ETHBTC   (spend BTC,  get ETH)  use ask
        step3: Sell ETHUSDT (spend ETH,  get USDT) use bid
        """
        ask_ab = snap_ab.best_ask   # e.g. BTCUSDT ask
        ask_bc = snap_bc.best_ask   # e.g. ETHBTC  ask
        bid_ac = snap_ac.best_bid   # e.g. ETHUSDT bid

        if ask_ab <= 0 or ask_bc <= 0 or bid_ac <= 0:
            return None

        # Raw circuit factor (no fees)
        gross_factor = bid_ac / (ask_ab * ask_bc)
        gross_pct = gross_factor - 1.0

        # Fee cost: 3 taker legs
        fee_pct = self.cfg.fees.taker_pct * 3
        net_pct = gross_pct - fee_pct

        if net_pct < self.cfg.risk.min_roi_threshold:
            return None

        order_size = self.cfg.execution.order_size_usd

        # Liquidity: each leg must support the order size
        liq_ab = available_liquidity(snap_ab, "ask")        # USDT available in BTCUSDT asks
        liq_bc = available_liquidity(snap_bc, "ask") * ask_ab  # convert BTC→USDT
        liq_ac = available_liquidity(snap_ac, "bid")        # USDT available in ETHUSDT bids
        max_fillable = min(liq_ab, liq_bc, liq_ac, order_size * 10)

        if max_fillable < order_size * 0.5:
            return None  # too thin

        actual_size = min(order_size, max_fillable)
        fees_usd = self._fee_cost(actual_size, legs=3)
        estimated_profit = actual_size * net_pct

        return ArbOpportunity(
            id=str(uuid.uuid4())[:8],
            arb_type=ArbType.TRIANGULAR,
            symbols=[tri.sym_ab, tri.sym_bc, tri.sym_ac],
            path=[tri.asset_a, tri.asset_b, tri.asset_c, tri.asset_a],
            sides=[Side.BUY, Side.BUY, Side.SELL],
            entry_prices=[ask_ab, ask_bc, bid_ac],
            gross_profit_pct=gross_pct,
            net_profit_pct=net_pct,
            estimated_profit_usd=estimated_profit,
            fees_usd=fees_usd,
            order_size_usd=actual_size,
            max_fillable_usd=max_fillable,
            timestamp=time.time(),
            expires_at=time.time() + self.cfg.risk.max_opportunity_age_s,
        )

    # ------------------------------------------------------------------
    # Reverse: USDT → C → B → USDT
    # ------------------------------------------------------------------

    def _check_reverse(self, tri: _TriangleDef, snap_ab, snap_bc, snap_ac) -> Optional[ArbOpportunity]:
        """USDT → ETH → BTC → USDT.

        step1: Buy ETHUSDT  (spend USDT, get ETH)  use ask
        step2: Sell ETHBTC  (spend ETH,  get BTC)  use bid
        step3: Sell BTCUSDT (spend BTC,  get USDT) use bid
        """
        ask_ac = snap_ac.best_ask   # e.g. ETHUSDT ask
        bid_bc = snap_bc.best_bid   # e.g. ETHBTC  bid
        bid_ab = snap_ab.best_bid   # e.g. BTCUSDT bid

        if ask_ac <= 0 or bid_bc <= 0 or bid_ab <= 0:
            return None

        gross_factor = (bid_bc * bid_ab) / ask_ac
        gross_pct = gross_factor - 1.0

        fee_pct = self.cfg.fees.taker_pct * 3
        net_pct = gross_pct - fee_pct

        if net_pct < self.cfg.risk.min_roi_threshold:
            return None

        order_size = self.cfg.execution.order_size_usd

        liq_ac = available_liquidity(snap_ac, "ask")
        liq_bc = available_liquidity(snap_bc, "bid") * bid_ab  # ETH value in USDT
        liq_ab = available_liquidity(snap_ab, "bid")
        max_fillable = min(liq_ac, liq_bc, liq_ab, order_size * 10)

        if max_fillable < order_size * 0.5:
            return None

        actual_size = min(order_size, max_fillable)
        fees_usd = self._fee_cost(actual_size, legs=3)
        estimated_profit = actual_size * net_pct

        return ArbOpportunity(
            id=str(uuid.uuid4())[:8],
            arb_type=ArbType.TRIANGULAR,
            symbols=[tri.sym_ac, tri.sym_bc, tri.sym_ab],
            path=[tri.asset_a, tri.asset_c, tri.asset_b, tri.asset_a],
            sides=[Side.BUY, Side.SELL, Side.SELL],
            entry_prices=[ask_ac, bid_bc, bid_ab],
            gross_profit_pct=gross_pct,
            net_profit_pct=net_pct,
            estimated_profit_usd=estimated_profit,
            fees_usd=fees_usd,
            order_size_usd=actual_size,
            max_fillable_usd=max_fillable,
            timestamp=time.time(),
            expires_at=time.time() + self.cfg.risk.max_opportunity_age_s,
        )
