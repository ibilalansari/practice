"""
CLI Performance Dashboard.

Renders real-time bot status to the terminal using ANSI escape codes.
No external dependencies required — pure Python.

Output sections:
  1. Bot status (running / halted, uptime)
  2. Live market prices with deviation from 1.0
  3. Recent opportunities detected
  4. Recent trade executions
  5. Portfolio summary (PnL, positions)
  6. Risk manager status
  7. Strategy hit rates
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Optional

from ..core.models import ArbOpportunity, ArbType, PortfolioState, TradeResult
from ..data.cache import MarketCache
from ..risk.manager import RiskManager


# ANSI color codes
class C:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    CYAN = "\033[36m"
    WHITE = "\033[37m"
    BRIGHT_RED = "\033[91m"
    BRIGHT_GREEN = "\033[92m"
    BRIGHT_YELLOW = "\033[93m"
    BRIGHT_CYAN = "\033[96m"
    BG_RED = "\033[41m"
    BG_GREEN = "\033[42m"
    DIM = "\033[2m"


def _col(text: str, color: str) -> str:
    return f"{color}{text}{C.RESET}"


def _pnl_color(value: float) -> str:
    if value > 0:
        return C.BRIGHT_GREEN
    elif value < 0:
        return C.BRIGHT_RED
    return C.WHITE


def _pct(value: float, decimals: int = 2) -> str:
    return f"{value * 100:.{decimals}f}%"


class Dashboard:
    """
    Stateful dashboard renderer.
    Call `render()` periodically to update the display.
    """

    def __init__(self):
        self._start_time = time.time()
        self._recent_opportunities: list[ArbOpportunity] = []
        self._max_recent = 8
        self._render_count = 0

    def add_opportunity(self, opp: ArbOpportunity) -> None:
        self._recent_opportunities.append(opp)
        if len(self._recent_opportunities) > self._max_recent:
            self._recent_opportunities.pop(0)

    def render(
        self,
        cache: MarketCache,
        portfolio: PortfolioState,
        risk: RiskManager,
        strategy_stats: list[dict],
        execution_stats: dict,
    ) -> str:
        """Render the full dashboard to a string."""
        self._render_count += 1
        lines = []
        width = 78

        # --- Header ---
        uptime = time.time() - self._start_time
        uptime_str = f"{int(uptime // 3600):02d}:{int((uptime % 3600) // 60):02d}:{int(uptime % 60):02d}"
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        status_color = C.BG_RED if risk.is_halted else C.BG_GREEN
        status_text = " HALTED " if risk.is_halted else " LIVE   "

        lines.append(_col("═" * width, C.CYAN))
        lines.append(
            _col("  PREDICTION MARKET ARBITRAGE BOT", C.BOLD + C.CYAN)
            + f"  {_col(status_text, status_color + C.BOLD)}"
            + f"  uptime: {uptime_str}  {_col(now, C.DIM)}"
        )
        lines.append(_col("═" * width, C.CYAN))

        if risk.is_halted:
            lines.append(_col(f"  ⚠  KILL SWITCH: {risk._kill_switch_reason}", C.BRIGHT_RED + C.BOLD))
            lines.append("")

        # --- Market Prices ---
        lines.append(_col("  MARKET PRICES" + "─" * (width - 16), C.BLUE))
        lines.append(
            f"  {'Market':<42} {'YES Ask':>8} {'NO Ask':>8} {'Sum':>7} {'Signal':>10}"
        )
        lines.append(_col("  " + "─" * (width - 2), C.DIM))

        for snap in sorted(cache.get_all(), key=lambda s: s.market_id):
            yes = snap.yes_ask or 0
            no = snap.no_ask or 0
            s = yes + no
            deviation = s - 1.0
            age_ok = snap.age_ms <= 2000

            name_trunc = snap.name[:40] if len(snap.name) > 40 else snap.name
            age_indicator = "" if age_ok else _col(" ⚠", C.YELLOW)

            if abs(deviation) > 0.015:
                sig = _col(f"{'UNDER' if deviation < 0 else 'OVER ':>6} {deviation:+.3f}", C.BRIGHT_YELLOW + C.BOLD)
            else:
                sig = _col(f"{'~1.0':>10}", C.DIM)

            lines.append(
                f"  {name_trunc:<42}{age_indicator} "
                f"{yes:>8.4f} {no:>8.4f} {s:>7.4f} {sig}"
            )

        # --- Recent Opportunities ---
        lines.append("")
        lines.append(_col("  RECENT OPPORTUNITIES" + "─" * (width - 22), C.BLUE))
        if not self._recent_opportunities:
            lines.append(_col("  (scanning...)", C.DIM))
        else:
            lines.append(
                f"  {'ID':>8} {'Type':<14} {'Market':<30} {'Net $':>8} {'ROI':>7} {'Capital':>8}"
            )
            for opp in reversed(self._recent_opportunities[-6:]):
                type_str = {
                    ArbType.UNDER_PRICED: _col("UNDER", C.BRIGHT_GREEN),
                    ArbType.OVER_PRICED: _col("OVER ", C.BRIGHT_YELLOW),
                    ArbType.CROSS_MARKET: _col("CROSS", C.BRIGHT_CYAN),
                }[opp.arb_type]
                name = opp.market_name[:28] if len(opp.market_name) > 28 else opp.market_name
                lines.append(
                    f"  {opp.opportunity_id:>8} {type_str:<14} {name:<30} "
                    f"{_col(f'${opp.net_profit:.4f}', _pnl_color(opp.net_profit)):>8} "
                    f"{_col(_pct(opp.roi), _pnl_color(opp.roi)):>7} "
                    f"${opp.required_capital:>7.2f}"
                )

        # --- Recent Trades ---
        lines.append("")
        lines.append(_col("  RECENT TRADES" + "─" * (width - 16), C.BLUE))
        recent_trades = portfolio.trade_history[-6:]
        if not recent_trades:
            lines.append(_col("  (no trades yet)", C.DIM))
        else:
            lines.append(
                f"  {'ID':>12} {'Result':<12} {'Expected':>10} {'Actual':>10} {'Fees':>8} {'Slippage':>9}"
            )
            for t in reversed(recent_trades):
                res_color = {
                    TradeResult.SUCCESS: C.BRIGHT_GREEN,
                    TradeResult.PARTIAL: C.YELLOW,
                    TradeResult.FAILED: C.RED,
                    TradeResult.SKIPPED_RISK: C.DIM,
                    TradeResult.SKIPPED_LIQUIDITY: C.DIM,
                }.get(t.result, C.WHITE)
                lines.append(
                    f"  {t.trade_id:>12} "
                    f"{_col(t.result.value, res_color):<12} "
                    f"${t.expected_profit:>9.4f} "
                    f"{_col(f'${t.actual_profit:.4f}', _pnl_color(t.actual_profit)):>10} "
                    f"${t.fees_paid:>7.4f} "
                    f"${t.slippage_cost:>8.4f}"
                )

        # --- Portfolio Summary ---
        lines.append("")
        lines.append(_col("  PORTFOLIO" + "─" * (width - 11), C.BLUE))

        net_pnl = portfolio.net_pnl
        net_color = _pnl_color(net_pnl)
        roi_overall = net_pnl / portfolio.cash if portfolio.cash > 0 else 0

        lines.append(
            f"  Cash: ${portfolio.cash:>10.2f}  "
            f"Invested: ${portfolio.total_invested:>10.2f}  "
            f"Net PnL: {_col(f'${net_pnl:.4f}', net_color)}  "
            f"ROI: {_col(_pct(roi_overall), net_color)}"
        )
        lines.append(
            f"  Trades: {portfolio.total_trades:>4}  "
            f"Win Rate: {_col(_pct(portfolio.win_rate), C.CYAN)}  "
            f"Total Fees: ${portfolio.total_fees_paid:.4f}  "
            f"Open Positions: {len(portfolio.positions)}"
        )

        if portfolio.positions:
            lines.append(f"  {'Market':<36} {'YES Contracts':>14} {'NO Contracts':>14} {'Locked $':>10}")
            for pos in list(portfolio.positions.values())[:4]:
                name = pos.market_name[:34] if len(pos.market_name) > 34 else pos.market_name
                lines.append(
                    f"  {name:<36} "
                    f"{pos.yes_contracts:>14.4f} "
                    f"{pos.no_contracts:>14.4f} "
                    f"{_col(f'${pos.locked_profit:.4f}', _pnl_color(pos.locked_profit)):>10}"
                )

        # --- Risk & Strategy Stats ---
        lines.append("")
        lines.append(_col("  RISK & STRATEGY" + "─" * (width - 18), C.BLUE))
        r = risk.stats
        lines.append(
            f"  Risk checks: {r['checks_run']:>5}  "
            f"Rejections: {r['rejections']:>4} ({_pct(r['rejection_rate'])})  "
            f"Peak portfolio: ${r['peak_portfolio_value']:.2f}"
        )

        strat_parts = []
        for s in strategy_stats:
            strat_parts.append(
                f"{s['strategy'].replace('Strategy','')}: "
                f"{s['opportunities_found']}/{s['scans']} opps"
            )
        if strat_parts:
            lines.append("  Strategies: " + "  |  ".join(strat_parts))

        exec_pt = execution_stats.get("paper_trader", {})
        lines.append(
            f"  Executions: {execution_stats.get('executions', 0)}  "
            f"Fill rate: {_pct(exec_pt.get('fill_rate', 0))}  "
            f"Orphan positions: {execution_stats.get('orphan_positions', 0)}"
        )

        lines.append(_col("═" * width, C.CYAN))

        return "\n".join(lines)

    def render_to_terminal(self, *args, **kwargs) -> None:
        """Clear terminal and render dashboard."""
        output = self.render(*args, **kwargs)
        # Move cursor to top-left and clear
        print("\033[H\033[J", end="")
        print(output)

    def print_opportunity_alert(self, opp: ArbOpportunity) -> None:
        """Print an immediate alert for a new opportunity (doesn't clear screen)."""
        type_labels = {
            ArbType.UNDER_PRICED: _col("[UNDERPRICED]", C.BRIGHT_GREEN + C.BOLD),
            ArbType.OVER_PRICED: _col("[OVERPRICED]", C.BRIGHT_YELLOW + C.BOLD),
            ArbType.CROSS_MARKET: _col("[CROSS-MKT]", C.BRIGHT_CYAN + C.BOLD),
        }
        label = type_labels[opp.arb_type]
        print(
            f"{label} {opp.market_name[:35]:<35} | "
            f"YES={opp.yes_ask:.4f} NO={opp.no_ask:.4f} "
            f"sum={opp.implied_sum:.4f} | "
            f"net={_col(f'${opp.net_profit:.4f}', _pnl_color(opp.net_profit))} "
            f"ROI={_col(_pct(opp.roi), _pnl_color(opp.roi))}"
        )

    def print_trade_result(self, record) -> None:
        """Print an immediate alert for a completed trade."""
        from ..core.models import TradeResult
        colors = {
            TradeResult.SUCCESS: C.BRIGHT_GREEN,
            TradeResult.PARTIAL: C.YELLOW,
            TradeResult.FAILED: C.RED,
            TradeResult.SKIPPED_RISK: C.DIM,
            TradeResult.SKIPPED_LIQUIDITY: C.DIM,
        }
        c = colors.get(record.result, C.WHITE)
        market = record.opportunity.market_name[:30] if record.opportunity else "?"
        print(
            f"  → {_col(record.result.value, c + C.BOLD):<10} "
            f"{market:<32} "
            f"expected={_col(f'${record.expected_profit:.4f}', C.CYAN)} "
            f"actual={_col(f'${record.actual_profit:.4f}', _pnl_color(record.actual_profit))} "
            f"fees=${record.fees_paid:.4f}"
        )
        if record.notes:
            print(f"    note: {_col(record.notes, C.DIM)}")
