"""Custom exception hierarchy for the Binance arbitrage bot."""


class BinbotError(Exception):
    """Base exception for all bot errors."""


class KillSwitchError(BinbotError):
    """Raised when the kill switch is active and no trades can proceed."""

    def __init__(self, reason: str = "Kill switch is active") -> None:
        self.reason = reason
        super().__init__(reason)


class RiskLimitExceededError(BinbotError):
    """Raised when a trade would exceed configured risk limits."""

    def __init__(self, limit_type: str, current: float, limit: float) -> None:
        self.limit_type = limit_type
        self.current = current
        self.limit = limit
        super().__init__(
            f"Risk limit exceeded: {limit_type} current={current:.4f} limit={limit:.4f}"
        )


class InsufficientLiquidityError(BinbotError):
    """Raised when there is not enough liquidity to fill an order."""

    def __init__(self, symbol: str, required: float, available: float) -> None:
        self.symbol = symbol
        self.required = required
        self.available = available
        super().__init__(
            f"Insufficient liquidity for {symbol}: required={required:.2f} available={available:.2f}"
        )


class StaleDataError(BinbotError):
    """Raised when market data is too old to be trusted."""

    def __init__(self, symbol: str, age_ms: float, max_age_ms: float) -> None:
        self.symbol = symbol
        self.age_ms = age_ms
        self.max_age_ms = max_age_ms
        super().__init__(
            f"Stale data for {symbol}: age={age_ms:.0f}ms max={max_age_ms:.0f}ms"
        )


class OrderRejectedError(BinbotError):
    """Raised when an order is rejected by the exchange or paper trader."""

    def __init__(self, symbol: str, reason: str) -> None:
        self.symbol = symbol
        self.reason = reason
        super().__init__(f"Order rejected for {symbol}: {reason}")


class ExecutionError(BinbotError):
    """Raised when a multi-leg execution partially fails."""

    def __init__(self, message: str, filled_legs: int, total_legs: int) -> None:
        self.filled_legs = filled_legs
        self.total_legs = total_legs
        super().__init__(f"Execution error ({filled_legs}/{total_legs} legs): {message}")


class ConfigurationError(BinbotError):
    """Raised for invalid or missing configuration values."""
