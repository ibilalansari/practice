"""Custom exceptions for the arbitrage bot."""


class ArbBotError(Exception):
    """Base exception."""


class InsufficientLiquidityError(ArbBotError):
    """Order size exceeds available liquidity at acceptable slippage."""
    def __init__(self, market_id: str, side: str, required: float, available: float):
        self.market_id = market_id
        self.side = side
        self.required = required
        self.available = available
        super().__init__(
            f"Insufficient liquidity in {market_id} {side}: "
            f"need ${required:.2f}, available ${available:.2f}"
        )


class StaleDataError(ArbBotError):
    """Market data is too old to act on."""
    def __init__(self, market_id: str, age_ms: float, threshold_ms: float):
        super().__init__(
            f"Stale data for {market_id}: {age_ms:.0f}ms old "
            f"(threshold {threshold_ms:.0f}ms)"
        )


class RiskLimitExceededError(ArbBotError):
    """Trade would violate risk limits."""
    def __init__(self, reason: str):
        super().__init__(f"Risk limit exceeded: {reason}")


class KillSwitchError(ArbBotError):
    """Kill switch has been triggered — bot is halted."""
    def __init__(self, reason: str):
        super().__init__(f"KILL SWITCH ACTIVE: {reason}")


class OrderRejectedError(ArbBotError):
    """Order was rejected by the market."""
    def __init__(self, order_id: str, reason: str):
        super().__init__(f"Order {order_id} rejected: {reason}")


class ExecutionError(ArbBotError):
    """General execution failure."""


class ConfigurationError(ArbBotError):
    """Invalid configuration."""
