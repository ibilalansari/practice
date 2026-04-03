"""
Live order execution via the Polymarket CLOB REST API.

Dependencies (install before going live):
    pip install aiohttp py-clob-client

Polymarket CLOB API docs:
    https://docs.polymarket.com/#clob-api

Authentication:
    Every API request uses HMAC-SHA256 (key/secret/passphrase).
    Every order payload is additionally signed with your wallet private key
    using EIP-712 (handled by py_clob_client internally).

Order lifecycle:
    PLACED → MATCHED → FILLED
             └──────→ CANCELLED (timeout or manual)

Two-leg risk:
    Polymarket has no atomic two-leg order type.
    Leg 1 (YES) and Leg 2 (NO) are separate REST calls.
    If Leg 2 fails, the ExecutionEngine records an orphan position.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import Optional

from ..core.models import Order, OrderStatus, MarketSnapshot, Side
from ..core.config import BotConfig

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Polymarket CLOB endpoints
# ─────────────────────────────────────────────────────────────────────────────

CLOB_REST_URL = "https://clob.polymarket.com"   # do not change

# Order sides as Polymarket expects them
_SIDE_MAP = {Side.YES: "BUY", Side.NO: "BUY"}   # buying YES or NO contracts

# Order type — always GTC limit for arb
ORDER_TYPE = "GTC"


class LiveTrader:
    """
    Submits real orders to the Polymarket CLOB.

    Usage:
        trader = LiveTrader(config)
        await trader.start()          # initialises aiohttp session + CLOB client
        order = await trader.execute_order(order, snapshot)
        await trader.stop()           # closes session

    All methods are async. ExecutionEngine calls await trader.execute_order(...)
    which blocks until the order is placed (not until it fills).
    Fill confirmation is polled separately via poll_order_status().
    """

    def __init__(self, config: BotConfig):
        self._config = config

        # ── Credentials ──────────────────────────────────────────────────────
        # TODO: Set these in your .env file (see .env.example)
        # They are read from environment variables here.
        self._api_key = os.environ.get("POLYMARKET_API_KEY", "")
        self._api_secret = os.environ.get("POLYMARKET_API_SECRET", "")
        self._api_passphrase = os.environ.get("POLYMARKET_API_PASSPHRASE", "")
        self._private_key = os.environ.get("POLYMARKET_PRIVATE_KEY", "")

        if not all([self._api_key, self._api_secret, self._api_passphrase, self._private_key]):
            raise EnvironmentError(
                "Missing Polymarket credentials. "
                "Set POLYMARKET_API_KEY, POLYMARKET_API_SECRET, "
                "POLYMARKET_API_PASSPHRASE, POLYMARKET_PRIVATE_KEY in your environment."
            )

        self._session = None   # aiohttp.ClientSession — initialised in start()
        self._clob_client = None  # py_clob_client.ClobClient
        self._order_cache: dict[str, str] = {}   # order_id → polymarket_order_id

    # ─────────────────────────────────────────────────────────────────────────
    # Lifecycle
    # ─────────────────────────────────────────────────────────────────────────

    async def start(self) -> None:
        """Initialise HTTP session and CLOB client. Call before execute_order."""
        try:
            import aiohttp
            from py_clob_client.client import ClobClient
            from py_clob_client.clob_types import ApiCreds
        except ImportError:
            raise ImportError(
                "Missing dependencies. Install with:\n"
                "  pip install aiohttp py-clob-client"
            )

        self._session = aiohttp.ClientSession(
            base_url=CLOB_REST_URL,
            timeout=aiohttp.ClientTimeout(total=15),
        )

        # TODO: chain_id=137 is Polygon mainnet. Use 80002 for Amoy testnet.
        self._clob_client = ClobClient(
            host=CLOB_REST_URL,
            chain_id=137,   # TODO: change to 80002 for testnet
            key=self._private_key,
            creds=ApiCreds(
                api_key=self._api_key,
                api_secret=self._api_secret,
                api_passphrase=self._api_passphrase,
            ),
        )
        logger.info("LiveTrader started — connected to %s", CLOB_REST_URL)

    async def stop(self) -> None:
        """Close HTTP session."""
        if self._session and not self._session.closed:
            await self._session.close()
        logger.info("LiveTrader stopped")

    # ─────────────────────────────────────────────────────────────────────────
    # Order execution (called by ExecutionEngine)
    # ─────────────────────────────────────────────────────────────────────────

    async def execute_order(self, order: Order, snapshot: MarketSnapshot) -> Order:
        """
        Place a limit order on Polymarket and poll until filled/timeout.

        Returns the order with updated status and fill data.
        Never raises — failures are recorded in order.status.
        """
        if self._clob_client is None:
            order.status = OrderStatus.REJECTED
            order.reject_reason = "LiveTrader not started — call await trader.start() first"
            return order

        try:
            polymarket_order_id = await self._place_order(order, snapshot)
            if polymarket_order_id is None:
                return order   # already marked REJECTED inside _place_order

            self._order_cache[order.order_id] = polymarket_order_id

            # Poll for fill
            order = await self._poll_until_filled(
                order=order,
                polymarket_order_id=polymarket_order_id,
                timeout_seconds=self._config.execution.order_timeout_seconds,
            )

        except Exception as exc:
            order.status = OrderStatus.REJECTED
            order.reject_reason = f"Unexpected error: {exc}"
            logger.exception("LiveTrader.execute_order failed for order %s", order.order_id[:8])

        return order

    async def _place_order(self, order: Order, snapshot: MarketSnapshot) -> Optional[str]:
        """
        Build and sign a limit order, then POST it to /order.
        Returns the Polymarket order_id on success, None on failure.
        """
        from py_clob_client.clob_types import OrderArgs, OrderType

        # ── Map our Order to Polymarket fields ───────────────────────────────
        # Each market has a YES token_id and a NO token_id (see markets.py).
        # We always BUY — buying YES or buying NO.
        #
        # TODO: The token_id must match the market's YES or NO token from markets.py.
        # The ExecutionEngine passes the market_id (condition_id), but Polymarket
        # orders need the token_id. You need to look this up from markets.py.

        from ..data.markets import CONDITION_TO_MARKET
        market_info = CONDITION_TO_MARKET.get(order.market_id)

        if market_info is None:
            order.status = OrderStatus.REJECTED
            order.reject_reason = (
                f"Market {order.market_id} not found in markets.py. "
                "Add it to arbitrage_bot/data/markets.py first."
            )
            return None

        token_id = (
            market_info["yes_token_id"]
            if order.side == Side.YES
            else market_info["no_token_id"]
        )

        # ── Build signed order ───────────────────────────────────────────────
        # size here is number of contracts, not USDC.
        # Polymarket contracts are $1.00 each at resolution.
        # If price=0.52, buying $100 USDC worth = ~192 contracts.
        contracts = order.size / order.price if order.price > 0 else 0
        if contracts <= 0:
            order.status = OrderStatus.REJECTED
            order.reject_reason = "Invalid order size or price"
            return None

        order_args = OrderArgs(
            token_id=token_id,
            price=round(order.price, 4),
            size=round(contracts, 2),
            side="BUY",       # always buying YES or NO contracts
            fee_rate_bps=0,   # Polymarket: no fee for market orders (fee on profit at settlement)
            # TODO: If Polymarket charges fees in bps, update this.
            # See https://docs.polymarket.com/#fees
        )

        signed_order = self._clob_client.create_order(order_args)

        # ── POST to /order ───────────────────────────────────────────────────
        try:
            response = await asyncio.wait_for(
                self._post_order(signed_order),
                timeout=10.0,
            )
        except asyncio.TimeoutError:
            order.status = OrderStatus.REJECTED
            order.reject_reason = "Order POST timed out after 10s"
            logger.warning("Order POST timeout for %s", order.order_id[:8])
            return None

        if response is None or "orderID" not in response:
            order.status = OrderStatus.REJECTED
            order.reject_reason = f"Order rejected by CLOB: {response}"
            logger.warning("Order %s rejected: %s", order.order_id[:8], response)
            return None

        polymarket_order_id = response["orderID"]
        logger.info(
            "Order placed: local=%s poly=%s side=%s price=%.4f contracts=%.2f",
            order.order_id[:8], polymarket_order_id[:8],
            order.side.value, order.price, contracts,
        )
        return polymarket_order_id

    async def _post_order(self, signed_order) -> Optional[dict]:
        """POST a signed order to the CLOB /order endpoint."""
        # py_clob_client serialises the signed order for us
        resp = self._clob_client.post_order(signed_order, OrderType.GTC)
        # py_clob_client is sync — wrap in executor if needed
        return resp

    async def _poll_until_filled(
        self,
        order: Order,
        polymarket_order_id: str,
        timeout_seconds: float,
    ) -> Order:
        """
        Poll /order/{id} until the order is FILLED, CANCELLED, or timeout.

        Polymarket fills are asynchronous — the order enters the matching engine
        and may fill immediately or sit in the book for seconds.
        """
        deadline = time.time() + timeout_seconds
        poll_interval = 0.5  # seconds between polls

        while time.time() < deadline:
            await asyncio.sleep(poll_interval)

            try:
                status_resp = self._clob_client.get_order(polymarket_order_id)
            except Exception as exc:
                logger.warning("Poll error for order %s: %s", polymarket_order_id[:8], exc)
                continue

            if status_resp is None:
                continue

            poly_status = status_resp.get("status", "")
            size_matched = float(status_resp.get("size_matched", 0))
            avg_price = float(status_resp.get("average_price", order.price))

            if poly_status == "MATCHED" and size_matched > 0:
                order.status = OrderStatus.FILLED
                order.filled_size = size_matched * avg_price   # back to USDC
                order.avg_fill_price = avg_price
                order.fees_paid = order.filled_size * self._config.fees.taker_fee_rate
                order.filled_at = time.time()
                logger.info(
                    "Order %s filled: %.4f contracts @ %.4f",
                    polymarket_order_id[:8], size_matched, avg_price,
                )
                return order

            if poly_status in ("CANCELLED", "EXPIRED"):
                order.status = OrderStatus.CANCELLED
                order.reject_reason = f"Order {poly_status} by exchange"
                return order

        # Timeout — cancel the order
        logger.warning(
            "Order %s timed out after %.0fs — cancelling",
            polymarket_order_id[:8], timeout_seconds,
        )
        await self._cancel_order(polymarket_order_id)
        order.status = OrderStatus.CANCELLED
        order.reject_reason = f"Timed out after {timeout_seconds:.0f}s"
        return order

    async def _cancel_order(self, polymarket_order_id: str) -> None:
        """Cancel an open order via DELETE /order/{id}."""
        try:
            self._clob_client.cancel_order(polymarket_order_id)
            logger.info("Cancelled order %s", polymarket_order_id[:8])
        except Exception as exc:
            logger.error("Failed to cancel order %s: %s", polymarket_order_id[:8], exc)

    # ─────────────────────────────────────────────────────────────────────────
    # Stats
    # ─────────────────────────────────────────────────────────────────────────

    @property
    def stats(self) -> dict:
        return {
            "mode": "live",
            "open_orders": len(self._order_cache),
        }
