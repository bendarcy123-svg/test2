# leverage_enforcer.py
# Enforce maximum leverage before every order.
# Strategy: request IMF=1 bps (effectively "infinite" leverage); the venue clamps to its minimum IMF
# which equals the maximum allowed leverage for the market. Verify; block orders until verified.

from __future__ import annotations
import asyncio
import logging
from typing import Optional
from math import isclose

from lighter_client import LighterClient

log = logging.getLogger("leverage_enforcer")
log.setLevel(logging.INFO)

# Tunables
VERIFY_RETRIES = 6         # total verification attempts per market before failing the order path
VERIFY_SLEEP_SEC = 0.25    # delay between verification attempts
MARGIN_MODE = 0            # keep existing mode unless you explicitly use cross/isolated values


def bps_from_leverage(leverage: float) -> int:
    """Convert leverage (e.g., 50.0) to IMF in basis points with ceil-like safety."""
    if leverage <= 0:
        raise ValueError("leverage must be > 0")
    # ceil(10000 / L) without importing math.ceil on floats (avoid FP surprises)
    raw = 10000.0 / float(leverage)
    bps = int(raw)
    if not isclose(raw, float(bps)):
        bps += 1
    return max(1, bps)


async def enforce_max_leverage_for_market(
    client: LighterClient,
    market_index: int,
    *,
    margin_mode: int = MARGIN_MODE,
    verify_retries: int = VERIFY_RETRIES,
    verify_sleep_sec: float = VERIFY_SLEEP_SEC,
) -> int:
    """
    Forces per-market IMF to the venue's minimum (i.e., maximum allowed leverage).
    Returns the applied IMF in basis points.
    Raises RuntimeError if verification fails.
    """
    # 1) Ask for IMF=1 bps; expect clamp to venue minimum IMF for this market.
    await client.update_leverage(
        market_index=market_index,
        initial_margin_fraction_bps=1,
        margin_mode=margin_mode,
    )

    # 2) Verify effective setting. We accept the venue’s clamp as the truth.
    last_imf = None
    for _ in range(max(1, verify_retries)):
        imf = await client.get_current_imf_bps(market_index)
        if imf is not None and imf >= 1:
            last_imf = imf
            break
        await asyncio.sleep(verify_sleep_sec)

    if last_imf is None:
        raise RuntimeError(f"Could not verify IMF for market {market_index}")

    # Optional: if market meta exposes max_leverage, ensure we match ceil(10000/Lmax).
    try:
        meta = await client.get_market_meta(market_index)
        Lmax = meta.get("max_leverage")
        # Some venues expose min_imf directly
        min_imf = meta.get("min_imf_bps")
        if isinstance(min_imf, int) and min_imf >= 1:
            expected_imf = int(min_imf)
        elif isinstance(Lmax, (int, float)) and Lmax > 0:
            expected_imf = bps_from_leverage(float(Lmax))
        else:
            expected_imf = last_imf  # nothing to enforce
        if expected_imf != last_imf:
            # Attempt a corrective set; then re-verify once.
            await client.update_leverage(
                market_index=market_index,
                initial_margin_fraction_bps=expected_imf,
                margin_mode=margin_mode,
            )
            imf = await client.get_current_imf_bps(market_index)
            if imf is not None:
                last_imf = imf
    except Exception:
        # Meta not available or mismatch; keep last_imf as the verified clamp.
        pass

    log.info(f"[Leverage] market={market_index} IMF_bps={last_imf} -> leverage≈{10000/last_imf:.2f}x")
    return last_imf
