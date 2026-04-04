#!/usr/bin/env python3
"""Binance Spot Arbitrage Bot — CLI entry point.

Usage examples
--------------
    # 30-second demo with live dashboard
    python -m binance_bot.main --demo

    # Run for 2 minutes without dashboard
    python -m binance_bot.main --duration 120 --no-dashboard

    # Override order size and ROI threshold
    python -m binance_bot.main --duration 60 --order-size 1000 --min-roi 0.002

    # Dry-run (detect opportunities but do not execute)
    python -m binance_bot.main --dry-run --duration 30

Environment variable overrides
-------------------------------
    BINBOT_CAPITAL=20000
    BINBOT_RISK_MAX_DRAWDOWN_PCT=0.05
    BINBOT_EXECUTION_ORDER_SIZE_USD=250
    (see binance_bot/core/config.py for all keys)
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time

from binance_bot.analytics.logger import Dashboard, TradeLogger
from binance_bot.core.config import BotConfig
from binance_bot.core.exceptions import KillSwitchError
from binance_bot.core.models import PortfolioState
from binance_bot.data.cache import MarketCache
from binance_bot.data.feed import MockFeed
from binance_bot.execution.engine import ExecutionEngine
from binance_bot.execution.paper_trader import PaperTrader
from binance_bot.risk.manager import RiskManager
from binance_bot.strategies.cross_exchange import CrossExchangeStrategy
from binance_bot.strategies.triangular import TriangularArbStrategy


def _parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="binance_bot",
        description="Binance spot arbitrage bot (paper trading mode)",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--demo",
        action="store_true",
        help="Run a 30-second demo and exit",
    )
    group.add_argument(
        "--duration",
        type=float,
        metavar="SECONDS",
        help="Run for N seconds then exit",
    )
    parser.add_argument(
        "--no-dashboard",
        action="store_true",
        help="Disable the live terminal dashboard (log-only mode)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Detect opportunities but do not execute trades",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=None,
        metavar="USD",
        help="Starting capital in USDT (default: 10000)",
    )
    parser.add_argument(
        "--order-size",
        type=float,
        default=None,
        metavar="USD",
        help="Per-trade order size in USDT (default: 500)",
    )
    parser.add_argument(
        "--min-roi",
        type=float,
        default=None,
        metavar="FRACTION",
        help="Minimum net ROI threshold, e.g. 0.002 for 0.2%% (default: 0.0015)",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default=None,
        metavar="PATH",
        help="Directory for JSONL log files (default: logs/)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser.parse_args(argv)


def _build_config(args: argparse.Namespace) -> BotConfig:
    cfg = BotConfig.from_env()

    if args.capital is not None:
        cfg.capital = args.capital
    if args.order_size is not None:
        cfg.execution.order_size_usd = args.order_size
    if args.min_roi is not None:
        cfg.risk.min_roi_threshold = args.min_roi
    if args.log_dir is not None:
        cfg.log_dir = args.log_dir
    if args.no_dashboard:
        cfg.dashboard = False
    if args.verbose:
        cfg.verbose = True

    return cfg


class ArbBot:
    """Top-level coordinator: feeds → cache → strategies → risk → execution → logging."""

    def __init__(self, cfg: BotConfig, duration_s: float | None, dry_run: bool) -> None:
        self.cfg = cfg
        self.duration_s = duration_s
        self.dry_run = dry_run

        # Portfolio
        self.portfolio = PortfolioState(
            cash_usdt=cfg.capital,
            peak_equity=cfg.capital,
        )

        # Infrastructure
        self.cache = MarketCache(max_staleness_s=cfg.data.max_staleness_s)
        self.feed = MockFeed(cfg)
        self.paper_trader = PaperTrader(cfg)
        self.risk_manager = RiskManager(cfg)
        self.engine = ExecutionEngine(cfg, self.paper_trader, self.portfolio, self.risk_manager)

        # Strategies
        self.strategies = [
            TriangularArbStrategy(cfg, exchange="mock"),
            CrossExchangeStrategy(cfg, exchange_a="mock", exchange_b="mock_b"),
        ]

        # Analytics
        self.trade_logger = TradeLogger(log_dir=cfg.log_dir)
        self.dashboard = Dashboard(self.portfolio, time.time()) if cfg.dashboard else None

        self._start_time = time.time()
        self._scan_count = 0
        self._last_pnl_snapshot = time.time()
        self._running = True

    async def run(self) -> None:
        """Start all concurrent tasks and run until stopped."""
        self.feed.subscribe(self._on_snapshots)

        tasks = [
            asyncio.create_task(self.feed.run(), name="feed"),
            asyncio.create_task(self._scanner_loop(), name="scanner"),
        ]
        if self.cfg.dashboard and self.dashboard:
            tasks.append(asyncio.create_task(self._dashboard_loop(), name="dashboard"))
        if self.duration_s is not None:
            tasks.append(asyncio.create_task(self._timeout_task(), name="timeout"))

        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            pass
        finally:
            await self._shutdown()

    async def stop(self) -> None:
        self._running = False
        self.feed.stop()

    # ------------------------------------------------------------------
    # Callbacks / loops
    # ------------------------------------------------------------------

    async def _on_snapshots(self, snapshots) -> None:
        self.cache.update_many(snapshots)

    async def _scanner_loop(self) -> None:
        """Periodically run strategies and execute detected opportunities."""
        while self._running:
            await asyncio.sleep(0.1)   # 10 scans/s
            if self.risk_manager.kill_switch_active:
                if self.dashboard:
                    self.dashboard.set_kill_switch(True)
                continue

            all_opps = []
            for strategy in self.strategies:
                try:
                    opps = strategy.scan(self.cache)
                    all_opps.extend(opps)
                except Exception:
                    logging.exception("Strategy %s error", strategy.name)

            self._scan_count += 1
            if self.dashboard:
                self.dashboard.increment_scans()

            for opp in all_opps:
                self.trade_logger.log_opportunity(opp)
                if self.dashboard:
                    self.dashboard.record_opportunity(opp)

                if not self.dry_run:
                    try:
                        trade = await self.engine.execute(opp, self.cache)
                        if trade:
                            self.trade_logger.log_trade(trade)
                            if self.dashboard:
                                self.dashboard.record_trade(trade)
                    except KillSwitchError as exc:
                        logging.warning("Kill switch: %s", exc)
                        if self.dashboard:
                            self.dashboard.set_kill_switch(True)
                    except Exception:
                        logging.exception("Execution error")

            # Periodic PnL snapshot (every 30s)
            if time.time() - self._last_pnl_snapshot >= 30.0:
                self.trade_logger.log_pnl_snapshot(self.portfolio)
                self._last_pnl_snapshot = time.time()

    async def _dashboard_loop(self) -> None:
        while self._running:
            await asyncio.sleep(2.0)
            if self.dashboard:
                self.dashboard.render()

    async def _timeout_task(self) -> None:
        await asyncio.sleep(self.duration_s)
        logging.info("Duration reached (%.1fs), stopping.", self.duration_s)
        await self.stop()

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    async def _shutdown(self) -> None:
        self._running = False
        self.feed.stop()
        duration = time.time() - self._start_time

        # Final PnL snapshot
        self.trade_logger.log_pnl_snapshot(self.portfolio)

        # Summary
        strategy_stats = {
            s.name: {"hit_rate": s.stats.hit_rate, "opportunities": s.stats.opportunities_found}
            for s in self.strategies
        }
        execution_stats = {
            "fill_rate": self.paper_trader.fill_rate,
            "orphan_count": self.engine.orphan_count,
        }
        risk_stats = {
            "total_checks": self.risk_manager.total_checks,
            "total_rejections": self.risk_manager.total_rejections,
            "rejection_rate": self.risk_manager.rejection_rate,
            "kill_switch_active": self.risk_manager.kill_switch_active,
        }

        self.trade_logger.print_summary(
            portfolio=self.portfolio,
            strategy_stats=strategy_stats,
            execution_stats=execution_stats,
            risk_stats=risk_stats,
            duration_s=duration,
        )
        self.trade_logger.close()


def main(argv=None) -> None:
    args = _parse_args(argv)

    log_level = logging.DEBUG if args.verbose else logging.WARNING
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )

    duration = 30.0 if args.demo else args.duration
    cfg = _build_config(args)

    if args.demo:
        print("Running 30-second demo (paper mode, MockFeed)…")

    bot = ArbBot(cfg=cfg, duration_s=duration, dry_run=args.dry_run)

    try:
        asyncio.run(bot.run())
    except KeyboardInterrupt:
        print("\nInterrupted by user.")


if __name__ == "__main__":
    main()
