"""Trade logging (JSONL) and real-time terminal dashboard.

TradeLogger
-----------
- Writes every opportunity to ``opportunities_<session>.jsonl``
- Writes every trade to ``trades_<session>.jsonl``
- Writes periodic PnL snapshots to ``pnl_<session>.jsonl``
- Prints a summary table at exit

Dashboard
---------
Rich ANSI terminal dashboard rendered every 2 seconds.
Falls back to plain-text if the terminal doesn't support ANSI.
Uses only stdlib (no curses, no rich) for zero-dependency operation.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Optional

from binance_bot.core.models import ArbOpportunity, PortfolioState, TradeRecord, TradeResult

logger = logging.getLogger(__name__)

# ANSI escape codes
_RESET = "\033[0m"
_BOLD = "\033[1m"
_GREEN = "\033[32m"
_RED = "\033[31m"
_YELLOW = "\033[33m"
_CYAN = "\033[36m"
_GREY = "\033[90m"
_CLEAR_SCREEN = "\033[2J\033[H"


def _supports_ansi() -> bool:
    return sys.stdout.isatty() and os.name != "nt"


def _color(text: str, code: str) -> str:
    if _supports_ansi():
        return f"{code}{text}{_RESET}"
    return text


class TradeLogger:
    """Append-only JSONL logger for opportunities, trades, and PnL snapshots."""

    def __init__(self, log_dir: str = "logs", session_id: Optional[str] = None) -> None:
        self.log_dir = log_dir
        self.session_id = session_id or time.strftime("%Y%m%dT%H%M%S")
        os.makedirs(log_dir, exist_ok=True)

        self._opps_path = os.path.join(log_dir, f"opportunities_{self.session_id}.jsonl")
        self._trades_path = os.path.join(log_dir, f"trades_{self.session_id}.jsonl")
        self._pnl_path = os.path.join(log_dir, f"pnl_{self.session_id}.jsonl")

        self._opps_file = open(self._opps_path, "a", buffering=1)
        self._trades_file = open(self._trades_path, "a", buffering=1)
        self._pnl_file = open(self._pnl_path, "a", buffering=1)

        logger.info("TradeLogger session=%s dir=%s", self.session_id, log_dir)

    def log_opportunity(self, opp: ArbOpportunity) -> None:
        self._opps_file.write(json.dumps(opp.to_dict()) + "\n")

    def log_trade(self, trade: TradeRecord) -> None:
        self._trades_file.write(json.dumps(trade.to_dict()) + "\n")

    def log_pnl_snapshot(self, portfolio: PortfolioState) -> None:
        snapshot = {
            "ts": time.time(),
            "cash_usdt": round(portfolio.cash_usdt, 4),
            "position_value_usd": round(portfolio.position_value_usd, 4),
            "total_equity": round(portfolio.total_equity, 4),
            "realized_pnl": round(portfolio.realized_pnl, 4),
            "peak_equity": round(portfolio.peak_equity, 4),
            "drawdown": round(portfolio.drawdown, 6),
            "total_trades": portfolio.total_trades,
            "win_rate": round(portfolio.win_rate, 4),
        }
        self._pnl_file.write(json.dumps(snapshot) + "\n")

    def close(self) -> None:
        for f in (self._opps_file, self._trades_file, self._pnl_file):
            try:
                f.close()
            except Exception:
                pass

    def print_summary(
        self,
        portfolio: PortfolioState,
        strategy_stats: dict,
        execution_stats: dict,
        risk_stats: dict,
        duration_s: float,
    ) -> None:
        """Print a structured summary to stdout."""
        hr = "─" * 60
        print(f"\n{_color(hr, _CYAN)}")
        print(_color("  BINANCE ARBITRAGE BOT — SESSION SUMMARY", _BOLD))
        print(_color(hr, _CYAN))

        # Duration
        mins, secs = divmod(int(duration_s), 60)
        print(f"  Duration          : {mins}m {secs}s")

        # Portfolio
        pnl_color = _GREEN if portfolio.realized_pnl >= 0 else _RED
        print(f"  Starting capital  : ${portfolio.peak_equity:,.2f}")
        print(f"  Final equity      : ${portfolio.total_equity:,.2f}")
        print(f"  Realized PnL      : {_color(f'${portfolio.realized_pnl:+.4f}', pnl_color)}")
        print(f"  Total ROI         : {_color(f'{portfolio.roi:.4%}', pnl_color)}")
        print(f"  Peak drawdown     : {portfolio.drawdown:.4%}")
        print(f"  Total fees paid   : ${portfolio.total_fees_paid:.4f}")

        # Trades
        print(f"\n  Total trades      : {portfolio.total_trades}")
        print(f"  Wins / Losses     : {portfolio.winning_trades} / {portfolio.losing_trades}")
        print(f"  Orphan trades     : {portfolio.orphan_trades}")
        print(f"  Win rate          : {portfolio.win_rate:.2%}")

        # Strategies
        if strategy_stats:
            print(f"\n  Strategy hit rates:")
            for name, stats in strategy_stats.items():
                print(f"    {name:<30} {stats.get('hit_rate', 0):.4%}  ({stats.get('opportunities', 0)} opps)")

        # Execution
        if execution_stats:
            print(f"\n  Fill rate         : {execution_stats.get('fill_rate', 0):.2%}")
            print(f"  Orphan positions  : {execution_stats.get('orphan_count', 0)}")

        # Risk
        if risk_stats:
            print(f"\n  Risk checks       : {risk_stats.get('total_checks', 0)}")
            print(f"  Rejections        : {risk_stats.get('total_rejections', 0)}")
            print(f"  Rejection rate    : {risk_stats.get('rejection_rate', 0):.2%}")
            if risk_stats.get("kill_switch_active"):
                print(f"  {_color('KILL SWITCH ACTIVE', _RED)}")

        # Log paths
        print(f"\n  Log files:")
        print(f"    {self._opps_path}")
        print(f"    {self._trades_path}")
        print(f"    {self._pnl_path}")
        print(_color(hr, _CYAN))


class Dashboard:
    """Live terminal dashboard — renders every ~2 seconds."""

    def __init__(self, portfolio: PortfolioState, start_time: float) -> None:
        self.portfolio = portfolio
        self.start_time = start_time
        self._recent_opps: list[ArbOpportunity] = []
        self._recent_trades: list[TradeRecord] = []
        self._scan_count = 0
        self._opp_count = 0
        self._kill_switch = False
        self._tick = 0

    def record_opportunity(self, opp: ArbOpportunity) -> None:
        self._recent_opps.append(opp)
        if len(self._recent_opps) > 12:
            self._recent_opps = self._recent_opps[-12:]
        self._opp_count += 1

    def record_trade(self, trade: TradeRecord) -> None:
        self._recent_trades.append(trade)
        if len(self._recent_trades) > 8:
            self._recent_trades = self._recent_trades[-8:]

    def increment_scans(self, n: int = 1) -> None:
        self._scan_count += n

    def set_kill_switch(self, active: bool) -> None:
        self._kill_switch = active

    def render(self) -> None:
        """Print dashboard to stdout."""
        if not _supports_ansi():
            self._render_plain()
            return
        self._render_ansi()

    def _render_ansi(self) -> None:
        self._tick += 1
        uptime = int(time.time() - self.start_time)
        mins, secs = divmod(uptime, 60)

        lines = []
        lines.append(_CLEAR_SCREEN)
        lines.append(_color("╔══ BINANCE ARBITRAGE BOT (PAPER MODE) ══╗", _CYAN))

        status = _color("● HALTED", _RED) if self._kill_switch else _color("● LIVE", _GREEN)
        lines.append(f"  Status: {status}  Uptime: {mins:02d}:{secs:02d}  Scans: {self._scan_count}")

        # Portfolio
        p = self.portfolio
        pnl_str = _color(f"${p.realized_pnl:+.4f}", _GREEN if p.realized_pnl >= 0 else _RED)
        lines.append(f"\n  Portfolio  Cash: ${p.cash_usdt:,.2f}  PnL: {pnl_str}  "
                     f"Equity: ${p.total_equity:,.2f}  DD: {p.drawdown:.3%}")
        lines.append(f"  Trades: {p.total_trades}  Wins: {p.winning_trades}  "
                     f"Losses: {p.losing_trades}  WinRate: {p.win_rate:.1%}  "
                     f"Orphans: {p.orphan_trades}")

        # Recent opportunities
        lines.append(_color(f"\n  ── Recent Opportunities ({self._opp_count} total) ──", _YELLOW))
        if not self._recent_opps:
            lines.append(_color("  (none yet)", _GREY))
        for opp in self._recent_opps[-6:]:
            roi_str = _color(f"{opp.net_profit_pct:+.4%}", _GREEN if opp.net_profit_pct > 0 else _RED)
            lines.append(
                f"  [{opp.arb_type.value[:4]}] {' → '.join(opp.path):<30} "
                f"ROI={roi_str}  est=${opp.estimated_profit_usd:.4f}"
            )

        # Recent trades
        lines.append(_color("\n  ── Recent Trades ──", _YELLOW))
        if not self._recent_trades:
            lines.append(_color("  (none yet)", _GREY))
        for tr in self._recent_trades[-5:]:
            result_str = {
                TradeResult.WIN: _color("WIN ", _GREEN),
                TradeResult.LOSS: _color("LOSS", _RED),
                TradeResult.ORPHAN: _color("ORPH", _YELLOW),
                TradeResult.REJECTED: _color("REJT", _GREY),
                TradeResult.EXPIRED: _color("EXPD", _GREY),
            }.get(tr.result, str(tr.result))
            pnl_str2 = _color(f"${tr.net_profit_usd:+.4f}", _GREEN if tr.net_profit_usd > 0 else _RED)
            lines.append(
                f"  [{result_str}] {tr.arb_type.value:<14} pnl={pnl_str2}  "
                f"fees=${tr.fees_paid_usd:.4f}  legs={len(tr.legs)}"
            )

        lines.append(_color("\n  Press Ctrl+C to stop", _GREY))
        print("\n".join(lines), flush=True)

    def _render_plain(self) -> None:
        uptime = int(time.time() - self.start_time)
        p = self.portfolio
        print(
            f"[{uptime:5d}s] scans={self._scan_count} opps={self._opp_count} "
            f"trades={p.total_trades} pnl={p.realized_pnl:+.4f} "
            f"equity={p.total_equity:.2f} dd={p.drawdown:.3%}",
            flush=True,
        )
