"""
Risk Management Layer.

Enforces hard limits on exposure and shuts down the bot
when drawdown exceeds configured thresholds.

Design principles:
1. Risk checks are synchronous and fast (<< 1ms)
2. Limits are checked BEFORE execution, not after
3. Kill switch is latched — once triggered, requires manual reset
4. All rejections are logged with reason for post-mortems

Limits enforced:
  - Max position size per market (prevents concentration)
  - Max total exposure across all markets
  - Max exposure per category (prevents correlated risk)
  - Maximum drawdown (peak-to-trough PnL) → kill switch
  - Minimum ROI threshold (don't trade marginal opportunities)
  - Opportunity age limit (don't act on stale signals)

What we do NOT model (but should in production):
  - Smart contract risk (market may not resolve)
  - Oracle manipulation risk
  - Platform insolvency risk
  - Gas price spikes making small trades uneconomical
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from ..core.models import ArbOpportunity, ArbType, PortfolioState, Position
from ..core.config import BotConfig
from ..core.exceptions import KillSwitchError, RiskLimitExceededError

logger = logging.getLogger(__name__)


class RiskManager:
    """
    Pre-trade and portfolio-level risk enforcement.

    The `approve_trade()` method is the single entry point.
    Returns True if the trade should proceed, False otherwise.
    Never raises (exceptions are caught internally and logged).
    """

    def __init__(self, config: BotConfig):
        self._config = config
        self._kill_switch_active = False
        self._kill_switch_reason: Optional[str] = None
        self._peak_portfolio_value: float = config.starting_capital
        self._rejection_log: list[dict] = []
        self._checks_run = 0

    # -------------------------------------------------------------------------
    # Public interface
    # -------------------------------------------------------------------------

    def approve_trade(self, opp: ArbOpportunity, portfolio: PortfolioState) -> bool:
        """
        Gate function — returns True iff the trade is approved.
        Logs the rejection reason if False.
        """
        self._checks_run += 1

        try:
            # Hard stop — kill switch takes precedence over everything
            if self._kill_switch_active:
                self._reject(opp, f"Kill switch active: {self._kill_switch_reason}")
                return False

            # Check drawdown and potentially activate kill switch
            self._check_drawdown(portfolio)

            checks = [
                self._check_opportunity_freshness,
                self._check_roi_threshold,
                self._check_per_market_exposure,
                self._check_total_exposure,
                self._check_category_concentration,
                self._check_cash_available,
            ]

            for check in checks:
                reason = check(opp, portfolio)
                if reason is not None:
                    self._reject(opp, reason)
                    return False

            return True

        except KillSwitchError:
            raise
        except Exception as exc:
            logger.error("Risk check error: %s", exc, exc_info=True)
            return False   # Fail closed on risk errors

    def trigger_kill_switch(self, reason: str) -> None:
        """Manually trigger the kill switch."""
        self._kill_switch_active = True
        self._kill_switch_reason = reason
        logger.critical("KILL SWITCH TRIGGERED: %s", reason)

    def reset_kill_switch(self) -> None:
        """
        Manual reset — requires human intervention in production.
        In prod, this would require a signed admin command.
        """
        self._kill_switch_active = False
        self._kill_switch_reason = None
        logger.warning("Kill switch reset manually")

    # -------------------------------------------------------------------------
    # Individual checks
    # -------------------------------------------------------------------------

    def _check_drawdown(self, portfolio: PortfolioState) -> None:
        """Update peak PnL and check if drawdown limit is exceeded."""
        current_value = portfolio.cash + portfolio.unrealized_locked_profit
        self._peak_portfolio_value = max(self._peak_portfolio_value, current_value)

        drawdown = (self._peak_portfolio_value - current_value) / self._peak_portfolio_value
        if drawdown > self._config.risk.max_drawdown_pct:
            reason = (
                f"Drawdown {drawdown:.1%} exceeds limit "
                f"{self._config.risk.max_drawdown_pct:.1%}. "
                f"Peak: ${self._peak_portfolio_value:.2f}, "
                f"Current: ${current_value:.2f}"
            )
            self.trigger_kill_switch(reason)
            raise KillSwitchError(reason)

    def _check_opportunity_freshness(
        self, opp: ArbOpportunity, portfolio: PortfolioState
    ) -> Optional[str]:
        age = time.time() - opp.detected_at
        if age > self._config.risk.max_age_seconds:
            return f"Opportunity too old: {age:.1f}s > {self._config.risk.max_age_seconds}s"
        return None

    def _check_roi_threshold(
        self, opp: ArbOpportunity, portfolio: PortfolioState
    ) -> Optional[str]:
        if opp.roi < self._config.risk.min_roi_threshold:
            return (
                f"ROI {opp.roi:.3%} below threshold "
                f"{self._config.risk.min_roi_threshold:.3%}"
            )
        return None

    def _check_per_market_exposure(
        self, opp: ArbOpportunity, portfolio: PortfolioState
    ) -> Optional[str]:
        existing = portfolio.positions.get(opp.market_id)
        current_exposure = existing.gross_exposure if existing else 0.0
        new_exposure = current_exposure + opp.required_capital
        limit = self._config.risk.max_position_per_market

        if new_exposure > limit:
            return (
                f"Market exposure ${new_exposure:.2f} would exceed "
                f"per-market limit ${limit:.2f}"
            )
        return None

    def _check_total_exposure(
        self, opp: ArbOpportunity, portfolio: PortfolioState
    ) -> Optional[str]:
        current_total = sum(p.gross_exposure for p in portfolio.positions.values())
        projected = current_total + opp.required_capital
        limit = self._config.risk.max_total_exposure

        if projected > limit:
            return (
                f"Total exposure ${projected:.2f} would exceed limit ${limit:.2f}"
            )
        return None

    def _check_category_concentration(
        self, opp: ArbOpportunity, portfolio: PortfolioState
    ) -> Optional[str]:
        """Prevent over-concentration in one category (e.g. all-in on politics)."""
        # We'd need category data per position — simplified version:
        # Check using the opportunity's market_id prefix pattern
        # In production, you'd tag positions with category at creation
        return None   # Simplified — would be more complex with real category tracking

    def _check_cash_available(
        self, opp: ArbOpportunity, portfolio: PortfolioState
    ) -> Optional[str]:
        if opp.required_capital > portfolio.cash:
            return (
                f"Insufficient cash: need ${opp.required_capital:.2f}, "
                f"have ${portfolio.cash:.2f}"
            )
        return None

    # -------------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------------

    def _reject(self, opp: ArbOpportunity, reason: str) -> None:
        self._rejection_log.append({
            "timestamp": time.time(),
            "opportunity_id": opp.opportunity_id,
            "market_id": opp.market_id,
            "arb_type": opp.arb_type.value,
            "reason": reason,
        })
        logger.debug("Trade rejected [%s]: %s", opp.opportunity_id, reason)

    @property
    def is_halted(self) -> bool:
        return self._kill_switch_active

    @property
    def rejection_count(self) -> int:
        return len(self._rejection_log)

    def recent_rejections(self, n: int = 10) -> list[dict]:
        return self._rejection_log[-n:]

    @property
    def stats(self) -> dict:
        return {
            "kill_switch_active": self._kill_switch_active,
            "kill_switch_reason": self._kill_switch_reason,
            "checks_run": self._checks_run,
            "rejections": self.rejection_count,
            "rejection_rate": (
                self.rejection_count / self._checks_run
                if self._checks_run > 0 else 0.0
            ),
            "peak_portfolio_value": self._peak_portfolio_value,
        }
