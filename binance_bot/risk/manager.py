"""Risk management — pre-trade approval gate.

RiskManager.approve_trade() raises KillSwitchError or RiskLimitExceededError
when a trade would violate configured limits.  It is called synchronously in
the hot path before any execution.

Risk checks (in order):
1.  Kill switch active             → KillSwitchError (blocks everything)
2.  Portfolio drawdown > limit     → triggers kill switch, then raises
3.  Opportunity too old            → RiskLimitExceededError("stale_opportunity")
4.  Net ROI below threshold        → RiskLimitExceededError("roi_threshold")
5.  Per-symbol position limit      → RiskLimitExceededError("per_symbol_exposure")
6.  Total portfolio exposure       → RiskLimitExceededError("total_exposure")
7.  Correlated (quote-asset) exp.  → RiskLimitExceededError("correlated_exposure")
8.  Insufficient cash              → RiskLimitExceededError("insufficient_cash")
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from binance_bot.core.config import BotConfig
from binance_bot.core.exceptions import KillSwitchError, RiskLimitExceededError
from binance_bot.core.models import ArbOpportunity, PortfolioState

logger = logging.getLogger(__name__)


class RiskManager:
    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self._kill_switch_active = False
        self._kill_switch_reason: Optional[str] = None
        self._total_checks = 0
        self._total_rejections = 0
        self._rejection_log: list[dict] = []   # last 100 rejections

    # ------------------------------------------------------------------
    # Main approval gate
    # ------------------------------------------------------------------

    def approve_trade(
        self,
        opportunity: ArbOpportunity,
        portfolio: PortfolioState,
    ) -> None:
        """Raise if the trade should be blocked; return None if approved."""
        self._total_checks += 1

        # 1. Kill switch
        if self._kill_switch_active:
            raise KillSwitchError(self._kill_switch_reason or "Kill switch active")

        # 2. Drawdown check → may trigger kill switch
        self._check_drawdown(portfolio)

        # 3. Opportunity freshness
        age = time.time() - opportunity.timestamp
        if age > self.cfg.risk.max_opportunity_age_s:
            self._reject(
                "stale_opportunity",
                current=age,
                limit=self.cfg.risk.max_opportunity_age_s,
                opp_id=opportunity.id,
            )

        # 4. ROI threshold
        if opportunity.net_profit_pct < self.cfg.risk.min_roi_threshold:
            self._reject(
                "roi_threshold",
                current=opportunity.net_profit_pct,
                limit=self.cfg.risk.min_roi_threshold,
                opp_id=opportunity.id,
            )

        # 5. Per-symbol exposure
        for sym in opportunity.symbols:
            base_sym = sym.split("@")[0]  # strip exchange suffix
            current_pos = portfolio.positions.get(base_sym)
            current_exposure = current_pos.notional_usd if current_pos else 0.0
            projected = current_exposure + opportunity.order_size_usd
            if projected > self.cfg.risk.max_position_usd:
                self._reject(
                    "per_symbol_exposure",
                    current=projected,
                    limit=self.cfg.risk.max_position_usd,
                    opp_id=opportunity.id,
                )

        # 6. Total exposure
        total_open = portfolio.position_value_usd + opportunity.order_size_usd
        if total_open > self.cfg.risk.max_total_exposure_usd:
            self._reject(
                "total_exposure",
                current=total_open,
                limit=self.cfg.risk.max_total_exposure_usd,
                opp_id=opportunity.id,
            )

        # 7. Correlated (same quote asset) exposure
        quote_asset = self._dominant_quote(opportunity)
        correlated = self._correlated_exposure(portfolio, quote_asset) + opportunity.order_size_usd
        if correlated > self.cfg.risk.max_correlated_exposure_usd:
            self._reject(
                "correlated_exposure",
                current=correlated,
                limit=self.cfg.risk.max_correlated_exposure_usd,
                opp_id=opportunity.id,
            )

        # 8. Cash
        if portfolio.cash_usdt < opportunity.order_size_usd:
            self._reject(
                "insufficient_cash",
                current=portfolio.cash_usdt,
                limit=opportunity.order_size_usd,
                opp_id=opportunity.id,
            )

    # ------------------------------------------------------------------
    # Kill switch management
    # ------------------------------------------------------------------

    def trigger_kill_switch(self, reason: str) -> None:
        self._kill_switch_active = True
        self._kill_switch_reason = reason
        logger.critical("KILL SWITCH ACTIVATED: %s", reason)

    def reset_kill_switch(self) -> None:
        """Manual reset — production would require a signed authorization."""
        self._kill_switch_active = False
        self._kill_switch_reason = None
        logger.warning("Kill switch reset")

    @property
    def kill_switch_active(self) -> bool:
        return self._kill_switch_active

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    @property
    def total_checks(self) -> int:
        return self._total_checks

    @property
    def total_rejections(self) -> int:
        return self._total_rejections

    @property
    def rejection_rate(self) -> float:
        return self._total_rejections / self._total_checks if self._total_checks > 0 else 0.0

    def recent_rejections(self, n: int = 10) -> list[dict]:
        return self._rejection_log[-n:]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _check_drawdown(self, portfolio: PortfolioState) -> None:
        drawdown = portfolio.drawdown
        if drawdown > self.cfg.risk.max_drawdown_pct:
            self.trigger_kill_switch(
                f"Drawdown {drawdown:.2%} exceeded limit {self.cfg.risk.max_drawdown_pct:.2%}"
            )
            raise KillSwitchError(self._kill_switch_reason)

    def _reject(self, limit_type: str, current: float, limit: float, opp_id: str) -> None:
        self._total_rejections += 1
        entry = {
            "ts": time.time(),
            "opp_id": opp_id,
            "reason": limit_type,
            "current": current,
            "limit": limit,
        }
        self._rejection_log.append(entry)
        if len(self._rejection_log) > 200:
            self._rejection_log = self._rejection_log[-100:]
        logger.debug("Trade rejected: %s current=%.4f limit=%.4f", limit_type, current, limit)
        raise RiskLimitExceededError(limit_type, current, limit)

    def _dominant_quote(self, opp: ArbOpportunity) -> str:
        """Return the most common quote asset in an opportunity."""
        from binance_bot.data.normalizer import _split_symbol
        quotes: dict[str, int] = {}
        for sym in opp.symbols:
            base_sym = sym.split("@")[0]
            try:
                _, q = _split_symbol(base_sym)
                quotes[q] = quotes.get(q, 0) + 1
            except Exception:
                pass
        if not quotes:
            return "USDT"
        return max(quotes, key=lambda k: quotes[k])

    def _correlated_exposure(self, portfolio: PortfolioState, quote_asset: str) -> float:
        """Sum notional of all open positions whose asset ends with quote_asset."""
        total = 0.0
        for asset, pos in portfolio.positions.items():
            if asset.endswith(quote_asset) or quote_asset in asset:
                total += pos.notional_usd
        return total
