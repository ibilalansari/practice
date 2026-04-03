"""
Live market configuration for Polymarket.

Each Polymarket market has:
- condition_id: the top-level market identifier (hex string)
- yes_token_id: asset ID for YES contracts (used in WebSocket subscriptions)
- no_token_id:  asset ID for NO contracts

How to find these:
1. Go to https://polymarket.com and open a market
2. The URL contains the slug, e.g. /event/will-x-happen
3. Use the Polymarket CLOB REST API to look up IDs:
   GET https://clob.polymarket.com/markets?slug=will-x-happen
   The response contains condition_id, tokens[0].token_id (YES), tokens[1].token_id (NO)

Or use the gamma API (easier for browsing):
   GET https://gamma-api.polymarket.com/markets?slug=will-x-happen

────────────────────────────────────────────────────────────────────────────────
TODO: Replace ALL entries below with real markets you want to trade.

Format for each market:
    {
        "condition_id": "0x...",         # from CLOB API response
        "yes_token_id": "1234...5678",   # tokens[0].token_id
        "no_token_id":  "8765...4321",   # tokens[1].token_id
        "name": "Human-readable name",
        "category": "politics|crypto|macro|tech|sports",
        "complement_of": "condition_id of complement market or None",
    }

complement_of is used by CrossMarketStrategy — set it when two markets are
complements (e.g. "Democrat wins" and "Republican wins" for the same election).
────────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

# ─────────────────────────────────────────────────────────────────────────────
# TODO: Replace these with real Polymarket market IDs
# The entries below are EXAMPLES — they will not work until you fill them in.
# ─────────────────────────────────────────────────────────────────────────────

LIVE_MARKETS: list[dict] = [
    {
        # TODO: Replace with a real market
        # Example: "Will X happen by date?"
        "condition_id": "0xTODO_CONDITION_ID_1",
        "yes_token_id": "TODO_YES_TOKEN_ID_1",
        "no_token_id":  "TODO_NO_TOKEN_ID_1",
        "name": "TODO: Market name 1",
        "category": "TODO: politics|crypto|macro|tech|sports",
        "complement_of": None,
    },
    {
        # TODO: Replace with a real market (complement of market 1 if applicable)
        "condition_id": "0xTODO_CONDITION_ID_2",
        "yes_token_id": "TODO_YES_TOKEN_ID_2",
        "no_token_id":  "TODO_NO_TOKEN_ID_2",
        "name": "TODO: Market name 2",
        "category": "TODO: politics|crypto|macro|tech|sports",
        "complement_of": "0xTODO_CONDITION_ID_1",  # set to None if not a complement
    },
    # Add more markets here...
]

# ─────────────────────────────────────────────────────────────────────────────
# Derived lookups — do not edit below this line
# ─────────────────────────────────────────────────────────────────────────────

# Map from yes_token_id or no_token_id → market dict
# Used by LiveFeed to route WebSocket messages to the right market
TOKEN_TO_MARKET: dict[str, dict] = {}
for _m in LIVE_MARKETS:
    TOKEN_TO_MARKET[_m["yes_token_id"]] = _m
    TOKEN_TO_MARKET[_m["no_token_id"]] = _m

# Map from condition_id → market dict
CONDITION_TO_MARKET: dict[str, dict] = {
    m["condition_id"]: m for m in LIVE_MARKETS
}

# All token IDs to subscribe to (passed to WebSocket subscribe message)
ALL_TOKEN_IDS: list[str] = [
    token_id
    for m in LIVE_MARKETS
    for token_id in (m["yes_token_id"], m["no_token_id"])
]
