# lighterbot/risk.py
# Safe pricing/sizing + risk decisions with hardened int-scaling.

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, getcontext, InvalidOperation, Overflow
from typing import Any, Dict, Optional

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def _safe_pow10(scale: Any) -> int:
    """Return 10**scale with hard clamps (0..12)."""
    try:
        k = int(scale or 0)
    except Exception:
        k = 0
    if k < 0:
        k = 0
    if k > 12:
        k = 12
    return 10 ** k


def _to_int_scaled(value: Any, scale: Any) -> int:
    """
    Convert a decimal value to an integer using 10**scale with protection against
    Decimal overflow and Python's giant-int-to-string limits.
    """
    s = _safe_pow10(scale)
    try:
        getcontext().prec = 50
        d = (Decimal(str(value)) * Decimal(s)).to_integral_value()  # bankers rounding not required here
        # Keep a sane bound in the extreme tail
        if d.adjusted() > 50:  # ~ > 1e50
            return int(Decimal(10) ** 50)
        return int(d)
    except (InvalidOperation, Overflow):
        # Fallback to float path; clamp if inf/nan
        try:
            f = float(value) * float(s)
        except Exception:
            return 0
        if f == float("inf") or f != f:  # inf or nan
            return 2**63 - 1
        return int(round(f))


# -----------------------------------------------------------------------------
# Risk structures
# -----------------------------------------------------------------------------

@dataclass
class RiskDecision:
    side: Any  # lighterbot.exchange.OrderSide
    base_amount_int: int
    price_int: int
    leverage: float
    reduce_only: bool
    trigger_reason: Optional[str] = None
    entry_price_reference: Optional[float] = None
    exit_price: Optional[float] = None
    pnl_pct: Optional[float] = None
    stop_loss_pct: Optional[float] = None
    take_profit_pct: Optional[float] = None
    risk_tier: Optional[str] = None
    entry_price: Optional[float] = None


@dataclass
class RiskConfig:
    use_max_leverage: bool = True
    margin_per_trade_usd: float = 200.0
    min_trade_notional: float = 0.0
    max_trade_notional: float = 0.0
    fallback_imf_bps: int = 200  # ~50x


def _coerce_config(obj: Any) -> RiskConfig:
    if isinstance(obj, RiskConfig):
        return obj
    if isinstance(obj, dict):
        return RiskConfig(
            use_max_leverage=bool(obj.get("use_max_leverage", obj.get("use_max_leverage", True))),
            margin_per_trade_usd=float(obj.get("margin_per_trade_usd", obj.get("margin_per_trade", 200.0))),
            min_trade_notional=float(obj.get("min_trade_notional", 0.0)),
            max_trade_notional=float(obj.get("max_trade_notional", 0.0)),
            fallback_imf_bps=int(obj.get("fallback_imf_bps", 200)),
        )
    # generic object with attributes
    return RiskConfig(
        use_max_leverage=bool(getattr(obj, "use_max_leverage", True)),
        margin_per_trade_usd=float(getattr(obj, "margin_per_trade_usd", 200.0)),
        min_trade_notional=float(getattr(obj, "min_trade_notional", 0.0)),
        max_trade_notional=float(getattr(obj, "max_trade_notional", 0.0)),
        fallback_imf_bps=int(getattr(obj, "fallback_imf_bps", 200)),
    )


# -----------------------------------------------------------------------------
# Risk manager
# -----------------------------------------------------------------------------

class RiskManager:
    """
    Computes entry/exit orders and converts to exchange integers safely.

    Assumptions:
      - spec.price_scale/base_scale are powers (e.g., 2 => cents; 4 => 1e-4 base).
      - All scaling uses hard clamps and avoids giant int string conversions.
    """

    def __init__(
        self,
        risk_config: Any,
        *,
        quick_take_profit_pct: float = 0.0,
        quick_take_profit_min_hold_sec: float = 0.0,
        scalping_trial_margin: Optional[float] = None,
        scalping_max_hold_sec: float = 0.0,
        scalping_bracket_enabled: bool = False,
        max_leverage_overrides: Optional[Dict[int, float]] = None,
    ) -> None:
        self.cfg = _coerce_config(risk_config)
        self.quick_tp_pct = float(quick_take_profit_pct or 0.0)
        self.quick_tp_min_hold = float(quick_take_profit_min_hold_sec or 0.0)
        self.scalping_trial_margin = float(scalping_trial_margin) if scalping_trial_margin else None
        self.scalping_max_hold_sec = float(scalping_max_hold_sec or 0.0)
        self.scalping_bracket_enabled = bool(scalping_bracket_enabled)
        self.max_leverage_overrides = dict(max_leverage_overrides or {})

    # -------- scaling --------

    def _price_to_int(self, price: float, spec: Any) -> int:
        return _to_int_scaled(price, getattr(spec, "price_scale", 0))

    def _base_to_int(self, base: float, spec: Any) -> int:
        return _to_int_scaled(base, getattr(spec, "base_scale", 0))

    # -------- leverage + sizing --------

    def _target_leverage_for_market(self, market_index: Optional[int], leverage_supported: bool) -> float:
        if market_index is not None and market_index in self.max_leverage_overrides:
            return max(1.0, float(self.max_leverage_overrides[market_index]))
        if not leverage_supported:
            return 1.0
        if self.cfg.use_max_leverage:
            # Use a high sentinel; exchange layer should clamp/update IMF to max allowed.
            return 100.0  # "request high"; exchange will set to allowable
        return 1.0

    def _implied_max_leverage(self) -> float:
        # If we don't know market min IMF, assume ~50× (200 bps)
        bps = max(1, int(self.cfg.fallback_imf_bps))
        return 10000.0 / float(bps)

    def _target_notional(self, leverage: float) -> float:
        # Size off margin budget × intended leverage
        lev = max(1.0, float(leverage))
        return float(self.cfg.margin_per_trade_usd) * lev

    def _apply_notional_clamps(self, notional: float) -> float:
        if self.cfg.min_trade_notional and notional < self.cfg.min_trade_notional:
            notional = self.cfg.min_trade_notional
        if self.cfg.max_trade_notional and notional > self.cfg.max_trade_notional:
            notional = self.cfg.max_trade_notional
        return notional

    # -------- public API --------

    def assess(
        self,
        signal: Any,  # StrategySignal
        spec: Any,
        *,
        last_price: float,
        leverage_supported: bool,
        open_positions: Dict[str, float],
        position_details: Dict[str, Dict[str, Any]],
        account_balance: Optional[float],
    ) -> Optional[RiskDecision]:
        """
        Build an entry order (or reduce-only if signal is marked so).
        """
        if last_price is None or last_price <= 0:
            return None

        # Determine leverage and notional target
        market_index = getattr(signal, "market_index", None)
        lev = self._target_leverage_for_market(market_index, leverage_supported)
        # If we don't know the real max lev, assume the implied default to size base
        lev_for_sizing = lev if lev > 1.0 else self._implied_max_leverage()
        target_notional = self._apply_notional_clamps(self._target_notional(lev_for_sizing))

        # Convert to base amount (float), then to base_int
        base_f = target_notional / float(last_price)
        base_int = self._base_to_int(base_f, spec)
        if base_int <= 0:
            return None

        price_int = self._price_to_int(last_price, spec)

        # Stop/TP passthrough from signal
        sl = getattr(signal, "stop_loss_pct", None)
        tp = getattr(signal, "take_profit_pct", None)
        tier = getattr(signal, "risk_tier", None)

        return RiskDecision(
            side=getattr(signal, "side"),
            base_amount_int=int(base_int),
            price_int=int(price_int),
            leverage=float(lev),
            reduce_only=bool(getattr(signal, "reduce_only", False)),
            stop_loss_pct=float(sl) if sl is not None else None,
            take_profit_pct=float(tp) if tp is not None else None,
            risk_tier=str(tier) if tier else None,
            entry_price=float(last_price),
            entry_price_reference=float(last_price),
        )

    def evaluate_existing_position(
        self,
        *,
        market_id: str,
        current_pos: float,
        spec: Any,
        last_price: float,
        position_details: Dict[str, Dict[str, Any]],
    ) -> Optional[RiskDecision]:
        """
        Simple placeholder: no forced exits here; exits are handled elsewhere
        (e.g., scalping brackets or engine force-flatten).
        """
        return None
