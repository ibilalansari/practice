"""Core data models for the Binance arbitrage bot.

All models are plain dataclasses (stdlib only) so that paper mode works
with zero external dependencies.  Pydantic validation is an opt-in layer
that can be added on top for live mode.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class ArbType(str, Enum):
    TRIANGULAR = "TRIANGULAR"
    CROSS_EXCHANGE = "CROSS_EXCHANGE"


class OrderStatus(str, Enum):
    PENDING = "PENDING"
    FILLED = "FILLED"
    PARTIAL = "PARTIAL"
    REJECTED = "REJECTED"
    CANCELLED = "CANCELLED"


class TradeResult(str, Enum):
    WIN = "WIN"
    LOSS = "LOSS"
    ORPHAN = "ORPHAN"       # leg-1 filled, leg-2/3 failed
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


# ---------------------------------------------------------------------------
# Order book primitives
# ---------------------------------------------------------------------------


@dataclass
class PriceLevel:
    price: float
    quantity: float

    @property
    def notional(self) -> float:
        return self.price * self.quantity


@dataclass
class OrderBook:
    bids: list[PriceLevel] = field(default_factory=list)  # descending price
    asks: list[PriceLevel] = field(default_factory=list)  # ascending price

    @property
    def best_bid(self) -> Optional[float]:
        return self.bids[0].price if self.bids else None

    @property
    def best_ask(self) -> Optional[float]:
        return self.asks[0].price if self.asks else None

    @property
    def mid_price(self) -> Optional[float]:
        if self.best_bid and self.best_ask:
            return (self.best_bid + self.best_ask) / 2.0
        return None

    @property
    def spread(self) -> Optional[float]:
        if self.best_bid and self.best_ask:
            return self.best_ask - self.best_bid
        return None

    @property
    def spread_pct(self) -> Optional[float]:
        mid = self.mid_price
        if mid and mid > 0 and self.spread is not None:
            return self.spread / mid
        return None

    def bid_liquidity(self, depth_pct: float = 0.01) -> float:
        """Total quote-asset liquidity within depth_pct of best bid."""
        if not self.bids:
            return 0.0
        ref = self.bids[0].price
        cutoff = ref * (1.0 - depth_pct)
        return sum(lvl.notional for lvl in self.bids if lvl.price >= cutoff)

    def ask_liquidity(self, depth_pct: float = 0.01) -> float:
        """Total quote-asset liquidity within depth_pct of best ask."""
        if not self.asks:
            return 0.0
        ref = self.asks[0].price
        cutoff = ref * (1.0 + depth_pct)
        return sum(lvl.notional for lvl in self.asks if lvl.price <= cutoff)


# ---------------------------------------------------------------------------
# Market snapshot
# ---------------------------------------------------------------------------


@dataclass
class MarketSnapshot:
    """Complete state of one trading pair at a point in time."""

    symbol: str           # e.g. "BTCUSDT"
    base_asset: str       # e.g. "BTC"
    quote_asset: str      # e.g. "USDT"
    exchange: str         # "binance" | "mock" | "mock_b"
    best_bid: float
    best_ask: float
    order_book: OrderBook
    timestamp: float      # Unix epoch seconds (float)
    volume_24h: float = 0.0
    price_change_pct_24h: float = 0.0

    @property
    def mid_price(self) -> float:
        return (self.best_bid + self.best_ask) / 2.0

    @property
    def spread(self) -> float:
        return self.best_ask - self.best_bid

    @property
    def spread_pct(self) -> float:
        return self.spread / self.mid_price if self.mid_price > 0 else 0.0

    def is_stale(self, max_age_s: float = 2.0, now: Optional[float] = None) -> bool:
        import time
        ref = now if now is not None else time.time()
        return (ref - self.timestamp) > max_age_s


# ---------------------------------------------------------------------------
# Arbitrage opportunity
# ---------------------------------------------------------------------------


@dataclass
class ArbOpportunity:
    """A detected arbitrage opportunity across 2–3 legs."""

    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    arb_type: ArbType = ArbType.TRIANGULAR

    # Leg descriptors
    symbols: list[str] = field(default_factory=list)       # e.g. ["BTCUSDT","ETHBTC","ETHUSDT"]
    path: list[str] = field(default_factory=list)          # e.g. ["USDT","BTC","ETH","USDT"]
    sides: list[Side] = field(default_factory=list)        # BUY/SELL per leg
    entry_prices: list[float] = field(default_factory=list)

    # Profitability
    gross_profit_pct: float = 0.0    # before fees / slippage
    net_profit_pct: float = 0.0      # after fees + slippage
    estimated_profit_usd: float = 0.0
    fees_usd: float = 0.0

    # Sizing
    order_size_usd: float = 0.0
    max_fillable_usd: float = 0.0    # min liquidity across all legs

    # Timing
    timestamp: float = 0.0
    expires_at: float = 0.0          # discard after this time

    @property
    def is_expired(self) -> bool:
        import time
        return time.time() > self.expires_at

    @property
    def roi(self) -> float:
        return self.net_profit_pct

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "arb_type": self.arb_type.value,
            "symbols": self.symbols,
            "path": self.path,
            "sides": [s.value for s in self.sides],
            "entry_prices": self.entry_prices,
            "gross_profit_pct": round(self.gross_profit_pct, 6),
            "net_profit_pct": round(self.net_profit_pct, 6),
            "estimated_profit_usd": round(self.estimated_profit_usd, 4),
            "fees_usd": round(self.fees_usd, 4),
            "order_size_usd": round(self.order_size_usd, 2),
            "max_fillable_usd": round(self.max_fillable_usd, 2),
            "timestamp": self.timestamp,
            "expires_at": self.expires_at,
        }


# ---------------------------------------------------------------------------
# Order and leg records
# ---------------------------------------------------------------------------


@dataclass
class LegRecord:
    """Result of a single order leg."""

    leg_index: int
    symbol: str
    side: Side
    requested_size_usd: float
    filled_size_usd: float
    fill_price: float
    fee_usd: float
    status: OrderStatus
    latency_ms: float = 0.0
    error: Optional[str] = None

    @property
    def is_filled(self) -> bool:
        return self.status in (OrderStatus.FILLED, OrderStatus.PARTIAL)

    def to_dict(self) -> dict:
        return {
            "leg_index": self.leg_index,
            "symbol": self.symbol,
            "side": self.side.value,
            "requested_size_usd": round(self.requested_size_usd, 4),
            "filled_size_usd": round(self.filled_size_usd, 4),
            "fill_price": round(self.fill_price, 8),
            "fee_usd": round(self.fee_usd, 6),
            "status": self.status.value,
            "latency_ms": round(self.latency_ms, 1),
            "error": self.error,
        }


@dataclass
class TradeRecord:
    """Complete record of an attempted multi-leg arbitrage trade."""

    id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    opportunity_id: str = ""
    arb_type: ArbType = ArbType.TRIANGULAR
    legs: list[LegRecord] = field(default_factory=list)

    gross_profit_usd: float = 0.0
    net_profit_usd: float = 0.0
    fees_paid_usd: float = 0.0
    slippage_usd: float = 0.0

    result: TradeResult = TradeResult.REJECTED
    timestamp: float = 0.0
    duration_ms: float = 0.0
    orphan_symbol: Optional[str] = None   # set if one leg is stuck open

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "opportunity_id": self.opportunity_id,
            "arb_type": self.arb_type.value,
            "legs": [l.to_dict() for l in self.legs],
            "gross_profit_usd": round(self.gross_profit_usd, 6),
            "net_profit_usd": round(self.net_profit_usd, 6),
            "fees_paid_usd": round(self.fees_paid_usd, 6),
            "slippage_usd": round(self.slippage_usd, 6),
            "result": self.result.value,
            "timestamp": self.timestamp,
            "duration_ms": round(self.duration_ms, 1),
            "orphan_symbol": self.orphan_symbol,
        }


# ---------------------------------------------------------------------------
# Portfolio / position state
# ---------------------------------------------------------------------------


@dataclass
class Position:
    """Open position in a base asset."""

    asset: str
    quantity: float = 0.0
    avg_cost_usd: float = 0.0   # cost basis per unit
    source_trade_id: str = ""

    @property
    def notional_usd(self) -> float:
        return self.quantity * self.avg_cost_usd


@dataclass
class PortfolioState:
    """Snapshot of the bot's complete portfolio."""

    cash_usdt: float = 0.0
    positions: dict[str, Position] = field(default_factory=dict)

    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    orphan_trades: int = 0

    realized_pnl: float = 0.0
    peak_equity: float = 0.0
    total_fees_paid: float = 0.0

    @property
    def position_value_usd(self) -> float:
        return sum(p.notional_usd for p in self.positions.values())

    @property
    def total_equity(self) -> float:
        return self.cash_usdt + self.position_value_usd

    @property
    def drawdown(self) -> float:
        if self.peak_equity <= 0:
            return 0.0
        return (self.peak_equity - self.total_equity) / self.peak_equity

    @property
    def win_rate(self) -> float:
        denom = self.winning_trades + self.losing_trades
        return self.winning_trades / denom if denom > 0 else 0.0

    @property
    def roi(self) -> float:
        if self.peak_equity <= 0:
            return 0.0
        return self.realized_pnl / self.peak_equity
