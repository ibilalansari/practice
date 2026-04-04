"""Cross-exchange spread arbitrage strategy.

Detects when the same asset pair has a profitable spread across two exchanges:

    exchange_A.best_bid > exchange_B.best_ask  →  sell on A, buy on B

This is the simplest form of spatial arbitrage.  The bot monitors the same
symbol on two exchanges (``exchange_a`` and ``exchange_b``) and fires when the
spread exceeds combined taker fees plus a minimum ROI threshold.

For the mock feed, ``exchange_b = "mock_b"`` provides a simulated second
exchange with independent OU pricing.

For live mode the second exchange could be another Binance sub-account,
Binance vs Kraken, etc.  Only the snapshot format matters — the strategy is
exchange-agnostic.
"""

from __future__ import annotations

import time
import uuid

from binance_bot.core.config import BotConfig
from binance_bot.core.models import ArbOpportunity, ArbType, Side
from binance_bot.data.cache import MarketCache
from binance_bot.data.normalizer import available_liquidity
from binance_bot.strategies.base import BaseStrategy

# Symbols to monitor for cross-exchange spread
_MONITORED_SYMBOLS = [
    "BTCUSDT",
    "ETHUSDT",
    "BNBUSDT",
    "SOLUSDT",
]


class CrossExchangeStrategy(BaseStrategy):
    """Detect cross-exchange spread arb between two exchanges.

    Requires snapshots from both *exchange_a* and *exchange_b* to be present
    in the cache for the same symbol.
    """

    def __init__(
        self,
        cfg: BotConfig,
        exchange_a: str = "mock",
        exchange_b: str = "mock_b",
    ) -> None:
        super().__init__(cfg)
        self.exchange_a = exchange_a
        self.exchange_b = exchange_b

    def scan(self, cache: MarketCache) -> list[ArbOpportunity]:
        opportunities: list[ArbOpportunity] = []

        for symbol in _MONITORED_SYMBOLS:
            snap_a = cache.get_fresh(self.exchange_a, symbol)
            snap_b = cache.get_fresh(self.exchange_b, symbol)

            if snap_a is None or snap_b is None:
                continue

            # Direction 1: sell on A, buy on B
            opp = self._check_spread(
                symbol=symbol,
                sell_snap=snap_a,
                buy_snap=snap_b,
                sell_exchange=self.exchange_a,
                buy_exchange=self.exchange_b,
            )
            if opp:
                opportunities.append(opp)

            # Direction 2: sell on B, buy on A
            opp = self._check_spread(
                symbol=symbol,
                sell_snap=snap_b,
                buy_snap=snap_a,
                sell_exchange=self.exchange_b,
                buy_exchange=self.exchange_a,
            )
            if opp:
                opportunities.append(opp)

        self._record_scan(opportunities)
        return opportunities

    def _check_spread(
        self,
        symbol: str,
        sell_snap,
        buy_snap,
        sell_exchange: str,
        buy_exchange: str,
    ):
        """Check whether selling on sell_exchange / buying on buy_exchange is profitable."""
        sell_bid = sell_snap.best_bid   # we will sell at this price
        buy_ask = buy_snap.best_ask     # we will buy  at this price

        if sell_bid <= 0 or buy_ask <= 0:
            return None

        # Gross spread as a fraction of the buy price
        gross_pct = (sell_bid - buy_ask) / buy_ask

        # Fees: 2 legs (one on each exchange)
        fee_pct = self.cfg.fees.taker_pct * 2
        net_pct = gross_pct - fee_pct

        if net_pct < self.cfg.risk.min_roi_threshold:
            return None

        order_size = self.cfg.execution.order_size_usd

        # Liquidity
        liq_sell = available_liquidity(sell_snap, "bid")    # bids on sell exchange
        liq_buy = available_liquidity(buy_snap, "ask")      # asks on buy  exchange
        max_fillable = min(liq_sell, liq_buy, order_size * 10)

        if max_fillable < order_size * 0.5:
            return None

        actual_size = min(order_size, max_fillable)
        fees_usd = self._fee_cost(actual_size, legs=2)
        estimated_profit = actual_size * net_pct

        return ArbOpportunity(
            id=str(uuid.uuid4())[:8],
            arb_type=ArbType.CROSS_EXCHANGE,
            symbols=[f"{symbol}@{sell_exchange}", f"{symbol}@{buy_exchange}"],
            path=[f"{symbol}@{sell_exchange}", f"{symbol}@{buy_exchange}"],
            sides=[Side.SELL, Side.BUY],
            entry_prices=[sell_bid, buy_ask],
            gross_profit_pct=gross_pct,
            net_profit_pct=net_pct,
            estimated_profit_usd=estimated_profit,
            fees_usd=fees_usd,
            order_size_usd=actual_size,
            max_fillable_usd=max_fillable,
            timestamp=time.time(),
            expires_at=time.time() + self.cfg.risk.max_opportunity_age_s,
        )
