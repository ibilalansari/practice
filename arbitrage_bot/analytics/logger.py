"""
Structured trade logger.

Every opportunity detection, trade decision, and execution result
is logged in structured format for post-hoc analysis.

Log levels:
  OPPORTUNITY — every signal detected (high volume)
  DECISION    — every trade approved/rejected with reason
  EXECUTION   — every order submitted and its result
  PNL         — periodic PnL snapshots

Output: structured JSON lines for easy grep/jq/pandas analysis.
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from ..core.models import ArbOpportunity, TradeRecord, PortfolioState

logger = logging.getLogger(__name__)


class TradeLogger:
    """
    Writes structured JSON log entries for every system event.

    Log files are rotated daily. Each line is a valid JSON object.
    Load with: pd.read_json("trades.log", lines=True)
    """

    def __init__(self, log_dir: str = "logs", session_id: Optional[str] = None):
        self._log_dir = Path(log_dir)
        self._log_dir.mkdir(parents=True, exist_ok=True)
        self._session_id = session_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

        self._opportunity_log = self._log_dir / f"opportunities_{self._session_id}.jsonl"
        self._trade_log = self._log_dir / f"trades_{self._session_id}.jsonl"
        self._pnl_log = self._log_dir / f"pnl_{self._session_id}.jsonl"

        self._opp_count = 0
        self._trade_count = 0

        logger.info(
            "TradeLogger initialized | session=%s | dir=%s",
            self._session_id, self._log_dir
        )

    def log_opportunity(self, opp: ArbOpportunity) -> None:
        """Log a detected opportunity."""
        self._opp_count += 1
        entry = {
            "type": "OPPORTUNITY",
            "ts": time.time(),
            "session": self._session_id,
            "opp_id": opp.opportunity_id,
            "arb_type": opp.arb_type.value,
            "market_id": opp.market_id,
            "market_name": opp.market_name,
            "secondary_market_id": opp.secondary_market_id,
            "yes_ask": round(opp.yes_ask, 6),
            "no_ask": round(opp.no_ask, 6),
            "implied_sum": round(opp.implied_sum, 6),
            "gross_profit": round(opp.gross_profit, 6),
            "net_profit": round(opp.net_profit, 6),
            "roi_pct": round(opp.roi * 100, 4),
            "required_capital": round(opp.required_capital, 2),
            "est_slippage": round(opp.estimated_slippage, 6),
            "est_fees": round(opp.estimated_fees, 6),
            "yes_liquidity": round(opp.available_yes_liquidity, 2),
            "no_liquidity": round(opp.available_no_liquidity, 2),
        }
        self._write(self._opportunity_log, entry)

    def log_trade(self, record: TradeRecord) -> None:
        """Log a trade execution result."""
        self._trade_count += 1

        yes_fill = {}
        if record.yes_order:
            yes_fill = {
                "yes_order_id": record.yes_order.order_id[:8],
                "yes_status": record.yes_order.status.value,
                "yes_fill_price": round(record.yes_order.avg_fill_price, 6),
                "yes_fill_size": round(record.yes_order.filled_size, 6),
                "yes_slippage": round(record.yes_order.slippage, 6),
                "yes_fees": round(record.yes_order.fees_paid, 6),
            }

        no_fill = {}
        if record.no_order:
            no_fill = {
                "no_order_id": record.no_order.order_id[:8],
                "no_status": record.no_order.status.value,
                "no_fill_price": round(record.no_order.avg_fill_price, 6),
                "no_fill_size": round(record.no_order.filled_size, 6),
                "no_slippage": round(record.no_order.slippage, 6),
                "no_fees": round(record.no_order.fees_paid, 6),
            }

        entry = {
            "type": "TRADE",
            "ts": time.time(),
            "session": self._session_id,
            "trade_id": record.trade_id,
            "result": record.result.value,
            "market_id": record.opportunity.market_id if record.opportunity else "",
            "arb_type": record.opportunity.arb_type.value if record.opportunity else "",
            "expected_profit": round(record.expected_profit, 6),
            "actual_profit": round(record.actual_profit, 6),
            "profit_vs_expected": round(record.profit_vs_expected, 6),
            "fees_paid": round(record.fees_paid, 6),
            "slippage_cost": round(record.slippage_cost, 6),
            "capital_used": round(record.capital_used, 6),
            "latency_ms": round(record.execution_latency_ms, 2),
            "notes": record.notes,
            **yes_fill,
            **no_fill,
        }
        self._write(self._trade_log, entry)

    def log_pnl_snapshot(self, portfolio: PortfolioState) -> None:
        """Log a periodic PnL snapshot."""
        entry = {
            "type": "PNL_SNAPSHOT",
            "ts": time.time(),
            "session": self._session_id,
            "cash": round(portfolio.cash, 2),
            "total_invested": round(portfolio.total_invested, 2),
            "realized_pnl": round(portfolio.realized_pnl, 4),
            "unrealized_locked_profit": round(portfolio.unrealized_locked_profit, 4),
            "net_pnl": round(portfolio.net_pnl, 4),
            "win_rate": round(portfolio.win_rate, 4),
            "total_trades": portfolio.total_trades,
            "total_fees_paid": round(portfolio.total_fees_paid, 4),
            "total_slippage": round(portfolio.total_slippage, 4),
            "open_positions": len(portfolio.positions),
        }
        self._write(self._pnl_log, entry)

    def _write(self, path: Path, entry: dict) -> None:
        try:
            with open(path, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except IOError as exc:
            logger.error("Log write failed: %s", exc)

    @property
    def stats(self) -> dict:
        return {
            "session_id": self._session_id,
            "opportunities_logged": self._opp_count,
            "trades_logged": self._trade_count,
            "log_dir": str(self._log_dir),
        }
