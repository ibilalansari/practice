"""
Prediction Market Arbitrage Bot — Main Entry Point

Usage:
    python -m arbitrage_bot.main                  # run with defaults (paper mode)
    python -m arbitrage_bot.main --demo           # quick 30-second demo
    python -m arbitrage_bot.main --duration 300   # run for 5 minutes
    python -m arbitrage_bot.main --no-dashboard   # log-only mode

Architecture:
    ┌─────────────────────────────────────────────────────┐
    │                    MAIN EVENT LOOP                   │
    │                                                      │
    │  MockFeed ──► Cache ──► OpportunityEngine            │
    │                              │                       │
    │                              ▼                       │
    │                         RiskManager                  │
    │                              │                       │
    │                         approved?                    │
    │                         /        \                   │
    │                        NO        YES                 │
    │                       log      ExecutionEngine       │
    │                                     │                │
    │                               TradeRecord            │
    │                                     │                │
    │                               TradeLogger            │
    │                               Dashboard              │
    └─────────────────────────────────────────────────────┘
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import sys
import time
from typing import Optional

from .core.config import load_config
from .core.models import ArbOpportunity, PortfolioState
from .data.feed import MockFeed, LiveFeed
from .data.cache import MarketCache
from .strategies.yes_no_arb import YesNoArbStrategy
from .strategies.overpriced import OverpricedStrategy
from .strategies.cross_market import CrossMarketStrategy
from .execution.engine import ExecutionEngine
from .execution.live_trader import LiveTrader
from .risk.manager import RiskManager
from .analytics.logger import TradeLogger
from .analytics.dashboard import Dashboard

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stderr)],
)
logger = logging.getLogger("arbitrage_bot.main")


class ArbBot:
    """
    Top-level bot coordinator.

    Wires together all modules and runs the main event loop.
    """

    def __init__(self, config=None, duration: Optional[float] = None, live: bool = False):
        self._config = config or load_config()
        self._duration = duration
        self._running = False
        self._live = live
        self._live_trader: Optional[LiveTrader] = None

        # Core components
        self._portfolio = PortfolioState(cash=self._config.starting_capital)
        self._cache = MarketCache(
            stale_threshold_ms=self._config.data.stale_data_threshold_ms
        )
        self._risk = RiskManager(self._config)

        if live:
            # ── Live mode: real Polymarket data + real order execution ────────
            # TODO: Ensure markets.py is populated with real market IDs before
            # running in live mode (see arbitrage_bot/data/markets.py).
            from .data.markets import ALL_TOKEN_IDS
            if not ALL_TOKEN_IDS or "TODO" in ALL_TOKEN_IDS[0]:
                raise RuntimeError(
                    "Live mode requires real market IDs.\n"
                    "Edit arbitrage_bot/data/markets.py and replace the TODO placeholders."
                )
            self._feed = LiveFeed(self._config.data, market_ids=ALL_TOKEN_IDS)
            self._live_trader = LiveTrader(self._config)
        else:
            # ── Paper mode: mock data feed ─────────────────────────────────
            self._feed = MockFeed(self._config.data, seed=42)
            self._live_trader = None

        self._execution = ExecutionEngine(
            self._config, self._cache, self._portfolio, self._risk,
            live_trader=self._live_trader,
        )

        # Strategies
        self._strategies = [
            YesNoArbStrategy(self._config),
            OverpricedStrategy(self._config),
            CrossMarketStrategy(self._config),
        ]

        # Analytics
        self._trade_logger = TradeLogger()
        self._dashboard = Dashboard()

        # Stats
        self._scan_count = 0
        self._start_time: float = 0.0
        self._last_pnl_snapshot = 0.0
        self._last_dashboard_render = 0.0

    # -------------------------------------------------------------------------
    # Main event loop
    # -------------------------------------------------------------------------

    async def run(self, show_dashboard: bool = True) -> None:
        """Start the bot. Runs until duration expires or Ctrl+C."""
        self._running = True
        self._start_time = time.time()

        mode = "LIVE" if self._live else f"paper ({self._config.execution.mode})"
        market_count = (
            len(self._feed._prices)
            if not self._live
            else len(getattr(self._feed, "_market_ids", []))
        )
        logger.info(
            "ArbBot starting | mode=%s | capital=$%.2f | markets=%d",
            mode,
            self._config.starting_capital,
            market_count,
        )

        if self._live and self._live_trader:
            await self._live_trader.start()

        # Register feed handler
        self._feed.subscribe(self._on_market_update)

        # Spin up concurrent tasks
        tasks = [
            asyncio.create_task(self._feed.run(), name="feed"),
            asyncio.create_task(self._scan_loop(), name="scanner"),
        ]
        if show_dashboard:
            tasks.append(asyncio.create_task(self._dashboard_loop(), name="dashboard"))

        if self._duration:
            tasks.append(asyncio.create_task(self._timeout(self._duration), name="timeout"))

        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            pass
        finally:
            self._running = False
            if self._live_trader:
                await self._live_trader.stop()
            self._print_final_report()

    def _on_market_update(self, snapshot) -> None:
        """Called by feed on every price update."""
        self._cache.update_sync(snapshot)

    async def _scan_loop(self) -> None:
        """Periodically scan for opportunities and execute."""
        scan_interval = self._config.scan_interval_ms / 1000.0

        while self._running:
            await asyncio.sleep(scan_interval)
            await self._scan_and_execute()

    async def _scan_and_execute(self) -> None:
        """One full scan-decide-execute cycle."""
        self._scan_count += 1

        all_opportunities: list[ArbOpportunity] = []
        for strategy in self._strategies:
            opps = strategy.scan(self._cache)
            all_opportunities.extend(opps)

        # Sort by ROI descending — execute best opportunities first
        all_opportunities.sort(key=lambda o: o.roi, reverse=True)

        for opp in all_opportunities:
            # Log the opportunity regardless of whether we trade it
            self._trade_logger.log_opportunity(opp)
            self._dashboard.add_opportunity(opp)

            if self._risk.is_halted:
                break

            # Pre-check: don't even attempt if risk will reject
            if not self._risk.approve_trade(opp, self._portfolio):
                continue

            record = await self._execution.execute(opp)
            self._trade_logger.log_trade(record)
            self._dashboard.print_trade_result(record)

    async def _dashboard_loop(self) -> None:
        """Refresh the dashboard every 2 seconds."""
        await asyncio.sleep(2.0)  # Initial delay for data to populate

        while self._running:
            await asyncio.sleep(2.0)
            try:
                self._dashboard.render_to_terminal(
                    cache=self._cache,
                    portfolio=self._portfolio,
                    risk=self._risk,
                    strategy_stats=[s.stats for s in self._strategies],
                    execution_stats=self._execution.stats,
                )
            except Exception as exc:
                logger.debug("Dashboard render error: %s", exc)

            # Periodic PnL snapshot every 30 seconds
            if time.time() - self._last_pnl_snapshot > 30.0:
                self._trade_logger.log_pnl_snapshot(self._portfolio)
                self._last_pnl_snapshot = time.time()

    async def _timeout(self, seconds: float) -> None:
        """Cancel all tasks after `seconds`."""
        await asyncio.sleep(seconds)
        logger.info("Duration limit reached — stopping bot.")
        self._running = False
        for task in asyncio.all_tasks():
            if task.get_name() not in ("timeout", asyncio.current_task().get_name()):
                task.cancel()

    # -------------------------------------------------------------------------
    # Final report
    # -------------------------------------------------------------------------

    def _print_final_report(self) -> None:
        """Print a summary report to stdout."""
        elapsed = time.time() - self._start_time
        p = self._portfolio

        print("\n" + "═" * 70)
        print(" FINAL SESSION REPORT")
        print("═" * 70)
        print(f" Duration:          {elapsed:.1f}s")
        print(f" Total scans:       {self._scan_count}")
        print(f" Starting capital:  ${self._config.starting_capital:,.2f}")
        print(f" Final cash:        ${p.cash:,.4f}")
        print(f" Total invested:    ${p.total_invested:,.4f}")
        print(f" Realized PnL:      ${p.realized_pnl:,.4f}")
        print(f" Unrealized locked: ${p.unrealized_locked_profit:,.4f}")
        print(f" Net PnL:           ${p.net_pnl:,.4f}")
        if p.total_trades > 0:
            print(f" Total trades:      {p.total_trades}")
            print(f" Win rate:          {p.win_rate:.1%}")
            print(f" Total fees paid:   ${p.total_fees_paid:,.4f}")

        print("\n STRATEGY PERFORMANCE")
        for s in self._strategies:
            stats = s.stats
            print(
                f"  {stats['strategy']:<30} "
                f"scans={stats['scans']:>5}  "
                f"opps={stats['opportunities_found']:>4}  "
                f"hit_rate={stats['hit_rate']:.2%}"
            )

        risk_stats = self._risk.stats
        print("\n RISK SUMMARY")
        print(f"  Kill switch active: {risk_stats['kill_switch_active']}")
        print(f"  Total checks:       {risk_stats['checks_run']}")
        print(f"  Rejection rate:     {risk_stats['rejection_rate']:.1%}")
        print(f"  Peak portfolio:     ${risk_stats['peak_portfolio_value']:,.2f}")

        print("\n EXECUTION STATS")
        exec_stats = self._execution.stats
        pt = exec_stats.get("paper_trader", {})
        print(f"  Total executions:  {exec_stats.get('executions', 0)}")
        print(f"  Fill rate:         {pt.get('fill_rate', 0):.1%}")
        print(f"  Orphan positions:  {exec_stats.get('orphan_positions', 0)}")

        print("\n OPEN POSITIONS")
        if p.positions:
            for pos in p.positions.values():
                print(
                    f"  {pos.market_name[:40]:<40} "
                    f"YES={pos.yes_contracts:.4f}  "
                    f"NO={pos.no_contracts:.4f}  "
                    f"locked=${pos.locked_profit:.4f}"
                )
        else:
            print("  (none)")

        print("═" * 70)
        print(f" Logs saved to: {self._trade_logger._log_dir}")
        print("═" * 70 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Prediction Market Arbitrage Bot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--demo", action="store_true", help="Quick 30-second demo")
    parser.add_argument("--duration", type=float, default=None, help="Run duration in seconds")
    parser.add_argument("--no-dashboard", action="store_true", help="Disable live dashboard")
    parser.add_argument("--capital", type=float, default=10_000.0, help="Starting capital in USDC")
    parser.add_argument("--order-size", type=float, default=100.0, help="Order size per trade in USDC")
    parser.add_argument("--min-roi", type=float, default=0.005, help="Minimum ROI threshold (e.g. 0.005 = 0.5%)")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    parser.add_argument(
        "--live", action="store_true",
        help=(
            "Connect to live Polymarket feed and submit real orders. "
            "Requires POLYMARKET_* env vars and populated markets.py. "
            "Use --execution-mode=paper with --live to test the feed without placing orders."
        ),
    )
    parser.add_argument(
        "--execution-mode", choices=["paper", "live"], default=None,
        help="Override execution mode (paper=simulate orders, live=real orders). "
             "Defaults to 'paper' unless --live is set.",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    duration = 30.0 if args.demo else args.duration

    # Execution mode: --live implies live orders unless --execution-mode=paper overrides
    exec_mode = args.execution_mode or ("live" if args.live else "paper")

    config = load_config({
        "starting_capital": args.capital,
        "execution.order_size_usd": args.order_size,
        "risk.min_roi_threshold": args.min_roi,
        "execution.mode": exec_mode,
        "data.use_mock_feed": not args.live,
    })

    if args.live:
        print(
            "\n"
            "  ⚠  LIVE MODE ACTIVE\n"
            f"  Feed:      Polymarket WebSocket (real data)\n"
            f"  Execution: {exec_mode.upper()} orders\n"
            f"  Capital:   ${args.capital:,.2f} USDC\n"
            f"  Order size: ${args.order_size:.2f} USDC\n"
            "\n"
            "  Press Ctrl+C to stop.\n"
        )

    bot = ArbBot(config=config, duration=duration, live=args.live)

    # Graceful shutdown on Ctrl+C
    def _handle_sigint(sig, frame):
        print("\n\nShutting down gracefully...")
        bot._running = False
        sys.exit(0)

    signal.signal(signal.SIGINT, _handle_sigint)

    try:
        asyncio.run(bot.run(show_dashboard=not args.no_dashboard))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
