"""
Core data models for the prediction market arbitrage bot.

All financial values are in USDC (6 decimal precision internally,
displayed as floats for readability).

Design notes:
- Prices are always in [0, 1] representing probability
- YES + NO should sum to 1.0 in an efficient market
- Deviation from 1.0 is the raw arbitrage signal (before fees)
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class Side(str, Enum):
    YES = "YES"
    NO = "NO"


class OrderStatus(str, Enum):
    PENDING = "PENDING"
    PARTIAL = "PARTIAL"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


class ArbType(str, Enum):
    UNDER_PRICED = "UNDER_PRICED"      # YES + NO < 1  → buy both
    OVER_PRICED = "OVER_PRICED"        # YES + NO > 1  → short both
    CROSS_MARKET = "CROSS_MARKET"      # correlated markets mispriced


class TradeResult(str, Enum):
    SUCCESS = "SUCCESS"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    SKIPPED_RISK = "SKIPPED_RISK"
    SKIPPED_LIQUIDITY = "SKIPPED_LIQUIDITY"


# ---------------------------------------------------------------------------
# Order book primitives
# ---------------------------------------------------------------------------

@dataclass
class PriceLevel:
    """Single price level in an order book."""
    price: float          # 0..1
    size: float           # USDC worth of contracts available
    orders: int = 1       # number of distinct orders at this level


@dataclass
class OrderBook:
    """
    Simplified order book for one side (YES or NO) of a prediction market.

    bids: people willing to BUY at price (sorted descending)
    asks: people willing to SELL at price (sorted ascending)

    best_ask is the cheapest price you can BUY at right now.
    best_bid is the highest price you can SELL at right now.
    """
    bids: list[PriceLevel] = field(default_factory=list)
    asks: list[PriceLevel] = field(default_factory=list)
    last_updated: float = field(default_factory=time.time)

    @property
    def best_bid(self) -> Optional[float]:
        return self.bids[0].price if self.bids else None

    @property
    def best_ask(self) -> Optional[float]:
        return self.asks[0].price if self.asks else None

    @property
    def mid(self) -> Optional[float]:
        if self.best_bid and self.best_ask:
            return (self.best_bid + self.best_ask) / 2
        return self.best_bid or self.best_ask

    @property
    def spread(self) -> Optional[float]:
        if self.best_bid and self.best_ask:
            return self.best_ask - self.best_bid
        return None

    def available_liquidity_at_or_below(self, max_price: float) -> float:
        """Total USDC available to buy at ask <= max_price."""
        return sum(lvl.size for lvl in self.asks if lvl.price <= max_price)

    def available_liquidity_at_or_above(self, min_price: float) -> float:
        """Total USDC available to sell at bid >= min_price."""
        return sum(lvl.size for lvl in self.bids if lvl.price >= min_price)


@dataclass
class MarketSnapshot:
    """
    Complete real-time state of one prediction market.

    The key invariant we exploit: in an efficient market,
        yes_book.best_ask + no_book.best_ask ≈ 1.0

    Deviations are our signal.
    """
    market_id: str
    name: str
    yes_book: OrderBook
    no_book: OrderBook
    volume_24h: float = 0.0
    open_interest: float = 0.0
    resolution_time: Optional[float] = None   # unix timestamp
    category: str = "general"
    tags: list[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)

    @property
    def yes_ask(self) -> Optional[float]:
        return self.yes_book.best_ask

    @property
    def no_ask(self) -> Optional[float]:
        return self.no_book.best_ask

    @property
    def yes_bid(self) -> Optional[float]:
        return self.yes_book.best_bid

    @property
    def no_bid(self) -> Optional[float]:
        return self.no_book.best_bid

    @property
    def implied_sum(self) -> Optional[float]:
        """YES_ask + NO_ask — deviation from 1.0 is raw arb signal."""
        if self.yes_ask is not None and self.no_ask is not None:
            return self.yes_ask + self.no_ask
        return None

    @property
    def age_ms(self) -> float:
        return (time.time() - self.timestamp) * 1000


# ---------------------------------------------------------------------------
# Opportunity
# ---------------------------------------------------------------------------

@dataclass
class ArbOpportunity:
    """
    A detected arbitrage opportunity.

    gross_profit: profit before any fees or slippage
    net_profit:   profit after fees and estimated slippage
    required_capital: USDC needed to execute
    roi:          net_profit / required_capital
    """
    opportunity_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    arb_type: ArbType = ArbType.UNDER_PRICED
    market_id: str = ""
    market_name: str = ""
    # For cross-market arb
    secondary_market_id: Optional[str] = None
    secondary_market_name: Optional[str] = None

    yes_ask: float = 0.0
    no_ask: float = 0.0
    implied_sum: float = 0.0
    gross_profit_per_unit: float = 0.0   # per 1 USDC of exposure
    net_profit_per_unit: float = 0.0
    required_capital: float = 0.0
    gross_profit: float = 0.0
    net_profit: float = 0.0
    roi: float = 0.0

    # Constraints
    available_yes_liquidity: float = 0.0
    available_no_liquidity: float = 0.0
    estimated_slippage: float = 0.0
    estimated_fees: float = 0.0

    detected_at: float = field(default_factory=time.time)
    expires_at: float = 0.0   # stale after this timestamp

    def is_stale(self) -> bool:
        return time.time() > self.expires_at

    def __str__(self) -> str:
        return (
            f"[{self.arb_type.value}] {self.market_name} | "
            f"YES={self.yes_ask:.4f} NO={self.no_ask:.4f} "
            f"sum={self.implied_sum:.4f} | "
            f"net_profit=${self.net_profit:.4f} "
            f"ROI={self.roi*100:.2f}%"
        )


# ---------------------------------------------------------------------------
# Orders and fills
# ---------------------------------------------------------------------------

@dataclass
class Order:
    """A single order sent to a market."""
    order_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    market_id: str = ""
    side: Side = Side.YES
    price: float = 0.0          # limit price
    size: float = 0.0           # USDC size
    status: OrderStatus = OrderStatus.PENDING
    filled_size: float = 0.0
    avg_fill_price: float = 0.0
    fees_paid: float = 0.0
    slippage: float = 0.0
    created_at: float = field(default_factory=time.time)
    filled_at: Optional[float] = None
    reject_reason: Optional[str] = None

    @property
    def is_complete(self) -> bool:
        return self.status in (OrderStatus.FILLED, OrderStatus.CANCELLED, OrderStatus.REJECTED)

    @property
    def fill_ratio(self) -> float:
        return self.filled_size / self.size if self.size > 0 else 0.0

    @property
    def effective_cost(self) -> float:
        """Total cost including fees."""
        return self.filled_size * self.avg_fill_price + self.fees_paid


@dataclass
class TradeRecord:
    """
    Complete record of an attempted arbitrage execution.
    Includes both legs (YES and NO orders).
    """
    trade_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    opportunity: Optional[ArbOpportunity] = None
    yes_order: Optional[Order] = None
    no_order: Optional[Order] = None
    result: TradeResult = TradeResult.FAILED

    expected_profit: float = 0.0
    actual_profit: float = 0.0
    fees_paid: float = 0.0
    slippage_cost: float = 0.0
    capital_used: float = 0.0

    execution_latency_ms: float = 0.0
    executed_at: float = field(default_factory=time.time)
    notes: str = ""

    @property
    def profit_vs_expected(self) -> float:
        return self.actual_profit - self.expected_profit

    @property
    def is_profitable(self) -> bool:
        return self.actual_profit > 0


# ---------------------------------------------------------------------------
# Position tracking
# ---------------------------------------------------------------------------

@dataclass
class Position:
    """
    Open position in a market.
    We hold YES and/or NO contracts until resolution.
    """
    position_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    market_id: str = ""
    market_name: str = ""
    yes_contracts: float = 0.0    # number of YES contracts held
    no_contracts: float = 0.0
    yes_avg_price: float = 0.0
    no_avg_price: float = 0.0
    total_cost: float = 0.0
    opened_at: float = field(default_factory=time.time)
    closed_at: Optional[float] = None
    realized_pnl: float = 0.0

    @property
    def locked_profit(self) -> float:
        """
        Guaranteed profit if we hold both sides to resolution.
        Assumes market pays out 1.0 per winning contract.
        Each contract costs yes_avg_price or no_avg_price.
        One side will pay 1.0, the other 0.0.
        Locked profit = 1.0 - (yes_avg_price + no_avg_price) per unit.
        """
        if self.yes_contracts > 0 and self.no_contracts > 0:
            units = min(self.yes_contracts, self.no_contracts)
            cost_per_unit = self.yes_avg_price + self.no_avg_price
            return units * (1.0 - cost_per_unit)
        return 0.0

    @property
    def gross_exposure(self) -> float:
        return self.total_cost


# ---------------------------------------------------------------------------
# Portfolio state
# ---------------------------------------------------------------------------

@dataclass
class PortfolioState:
    """Aggregated view of all positions and PnL."""
    cash: float = 10_000.0         # starting USDC
    total_invested: float = 0.0
    positions: dict[str, Position] = field(default_factory=dict)
    trade_history: list[TradeRecord] = field(default_factory=list)
    total_fees_paid: float = 0.0
    total_slippage: float = 0.0

    @property
    def unrealized_locked_profit(self) -> float:
        return sum(p.locked_profit for p in self.positions.values())

    @property
    def realized_pnl(self) -> float:
        return sum(t.actual_profit for t in self.trade_history if t.is_profitable)

    @property
    def realized_losses(self) -> float:
        return sum(t.actual_profit for t in self.trade_history if not t.is_profitable)

    @property
    def net_pnl(self) -> float:
        return self.realized_pnl + self.realized_losses + self.unrealized_locked_profit

    @property
    def win_rate(self) -> float:
        completed = [t for t in self.trade_history if t.result != TradeResult.FAILED]
        if not completed:
            return 0.0
        wins = sum(1 for t in completed if t.is_profitable)
        return wins / len(completed)

    @property
    def total_trades(self) -> int:
        return len(self.trade_history)
