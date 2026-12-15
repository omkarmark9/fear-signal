"""Human-readable order tickets (text + JSON) from a decision dict.

Research only. This module never contacts a broker: it imports no network or
broker library, has no function that sends anything, and every ticket is
marked DRAFT - NOT SENT. A human reads the ticket and places the order.

Scope (a long-only, options-level-2 account, no margin):
* side is 'buy_to_open' or 'sell_to_close' of a LONG position, nothing else;
* vehicles: 'stock', 'etf', 'letf' (a leveraged or inverse fund is bought,
  never shorted), 'call', 'put' (long options);
* refused: short sales, sell-to-open legs (so covered calls and cash-secured
  puts are not ticketed here), spreads and any multi-leg order, a sell
  without a confirmed long position of at least that size, orders that would
  need margin.

Sizing: quantity = floor(capital x fraction / (limit price x multiplier)),
multiplier 100 for options. ``capital`` and the caps come from a private JSON
config whose path is an argument (nothing is hard-coded here):

    {"capital": <number>,
     "caps": {"max_fraction": 0.20,                    # required, (0, 1]
              "max_fraction_by_vehicle": {"call": 0.05, "letf": 0.10},
              "max_order_usd": <number>, "max_contracts": <int>,
              "max_adv_fraction": 0.01,                # needs decision['adv_usd']
              "max_fund_assets_fraction": 0.01},       # needs decision['fund_assets_usd']
     "allowed_symbols": ["..."]}                       # optional whitelist

Decision dict (keys):
    symbol, vehicle, side, fraction (buy), limit {rule: 'marketable' with
    ref_price and buffer_bps | 'mid' with bid, ask, frac | 'fixed' with price},
    target {price | return} (GTC limit sell), stop {price | return}
    (close-based level), horizon_sessions, option {expiry, strike, right}
    (calls / puts), position_qty and optional quantity (sell_to_close),
    adv_usd, fund_assets_usd, rationale, rule_id, model_version, forecast_id,
    tick (optional override of the price increment).
Neither the capital nor the held position size is copied into the ticket.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal

__all__ = ["TicketRefused", "Ticket", "load_config", "make_ticket", "round_to_tick", "tick_size",
           "occ_symbol", "ALLOWED_SIDES", "ALLOWED_VEHICLES"]

TICKET_VERSION = "single-ticket/1"
ALLOWED_SIDES = ("buy_to_open", "sell_to_close")
ALLOWED_VEHICLES = ("stock", "etf", "letf", "call", "put")
_SHORT_SIDES = ("sell_short", "short", "short_sell", "sell_to_open", "buy_to_cover", "sell", "buy_to_close")
_SPREAD_WORDS = ("spread", "vertical", "calendar", "diagonal", "straddle", "strangle", "condor", "butterfly",
                 "collar", "ratio", "combo", "risk_reversal", "multi", "leg")
_SELL_TO_OPEN_VEHICLES = ("covered_call", "csp", "cash_secured_put", "naked_call", "naked_put", "short_call",
                          "short_put")
STATUS = "DRAFT - research only - NOT SENT to any broker; a human must review and place it"


class TicketRefused(ValueError):
    """The decision is outside what this account and this module allow."""


@dataclass
class Ticket:
    data: dict
    text: str

    @property
    def json(self) -> str:
        return json.dumps(self.data, indent=2, default=str)

    def write(self, out_dir: str) -> tuple[str, str]:
        """Write <ticket_id>.txt and .json into out_dir (created if needed)."""
        os.makedirs(out_dir, exist_ok=True)
        stem = os.path.join(out_dir, f"ticket_{self.data['ticket_id']}")
        with open(stem + ".txt", "w") as f:
            f.write(self.text)
        with open(stem + ".json", "w") as f:
            f.write(self.json + "\n")
        return stem + ".txt", stem + ".json"


# ------------------------------------------------------------------ config
def load_config(path: str) -> dict:
    """Read and validate the private sizing config (capital and caps)."""
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"config not found: {path!r}")
    with open(path) as f:
        cfg = json.load(f)
    cap = cfg.get("capital")
    if not isinstance(cap, (int, float)) or isinstance(cap, bool) or not math.isfinite(cap) or cap <= 0:
        raise ValueError("config 'capital' must be a positive number")
    caps = cfg.get("caps")
    if not isinstance(caps, dict):
        raise ValueError("config 'caps' must be an object")
    mf = caps.get("max_fraction")
    if not isinstance(mf, (int, float)) or not 0 < mf <= 1:
        raise ValueError("config caps.max_fraction must be in (0, 1]")
    for k in ("max_order_usd", "max_contracts", "max_adv_fraction", "max_fund_assets_fraction"):
        v = caps.get(k)
        if v is not None and (not isinstance(v, (int, float)) or v <= 0):
            raise ValueError(f"config caps.{k} must be a positive number when given")
    for k, v in (caps.get("max_fraction_by_vehicle") or {}).items():
        if not isinstance(v, (int, float)) or not 0 < v <= 1:
            raise ValueError(f"config caps.max_fraction_by_vehicle[{k!r}] must be in (0, 1]")
    return cfg


# ------------------------------------------------------------------ prices
def tick_size(price: float, vehicle: str) -> Decimal:
    """Minimum increment: equities 0.01 (0.0001 below $1); options 0.01 below
    $3 and 0.05 from $3 (penny-program classes; pass decision['tick'] for others)."""
    if vehicle in ("call", "put"):
        return Decimal("0.01") if price < 3 else Decimal("0.05")
    return Decimal("0.01") if price >= 1 else Decimal("0.0001")


def round_to_tick(price: float, tick, mode: str) -> float:
    """Round to a multiple of ``tick``: 'down' (buy limits), 'up' (sell limits) or 'nearest'.

    The quotient is first snapped to 1e-6 of a tick (review R-M2), so float
    noise from the caller's arithmetic (10 x 1.005 = 10.049999999999999)
    cannot move a price that sits on a tick a whole tick the wrong way."""
    t = Decimal(str(tick))
    q = Decimal(repr(float(price))) / t
    if q.is_finite() and q.adjusted() < 18:  # within the 28-digit context; absurd prices fail later as before
        q = q.quantize(Decimal("1e-6"))
    r = {"down": ROUND_FLOOR, "up": ROUND_CEILING, "nearest": ROUND_HALF_UP}[mode]
    return float(q.to_integral_value(rounding=r) * t)


def occ_symbol(root: str, expiry: _dt.date, right: str, strike: float) -> str:
    """OCC option symbol, e.g. 'ANT   270115C00350000'."""
    k = int((Decimal(str(strike)) * 1000).to_integral_value(rounding=ROUND_HALF_UP))
    return f"{root.upper():<6}{expiry:%y%m%d}{'C' if right == 'call' else 'P'}{k:08d}"


def _num(x, name: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise TicketRefused(f"{name} must be a finite number")
    return float(x)


def _limit(rule: dict, side: str, tick) -> tuple[float, str]:
    if not isinstance(rule, dict) or "rule" not in rule:
        raise TicketRefused("limit must be a dict with a 'rule'")
    buy = side == "buy_to_open"
    mode = "down" if buy else "up"
    kind = rule["rule"]
    if kind == "marketable":
        ref = _num(rule.get("ref_price"), "limit.ref_price")
        bps = _num(rule.get("buffer_bps", 0.0), "limit.buffer_bps")
        if ref <= 0 or bps < 0:
            raise TicketRefused("marketable limit needs ref_price > 0 and buffer_bps >= 0")
        raw = ref * (1 + bps / 1e4) if buy else ref * (1 - bps / 1e4)
        desc = f"marketable limit: ref {ref:g} {'+' if buy else '-'} {bps:g} bps"
    elif kind == "mid":
        bid, ask = _num(rule.get("bid"), "limit.bid"), _num(rule.get("ask"), "limit.ask")
        frac = _num(rule.get("frac", 0.5), "limit.frac")
        if not (0 <= bid <= ask and ask > 0 and 0 <= frac <= 1):
            raise TicketRefused("mid limit needs 0 <= bid <= ask, ask > 0 and 0 <= frac <= 1")
        raw = bid + frac * (ask - bid) if buy else ask - frac * (ask - bid)
        desc = f"bid {bid:g} / ask {ask:g}, {frac:.0%} of the spread from the {'bid' if buy else 'ask'}"
    elif kind == "fixed":
        raw = _num(rule.get("price"), "limit.price")
        desc = "fixed limit"
    else:
        raise TicketRefused(f"unknown limit rule {kind!r} (marketable, mid or fixed)")
    px = round_to_tick(raw, tick, mode)
    if px <= 0:
        raise TicketRefused("limit price rounds to zero or below")
    return px, f"{desc}, rounded {mode} to {tick}"


def _level(spec, entry: float, name: str, above: bool) -> tuple[float, float] | None:
    if spec is None:
        return None
    if not isinstance(spec, dict) or not ({"price", "return"} & set(spec)):
        raise TicketRefused(f"{name} must be a dict with 'price' or 'return'")
    if "price" in spec:
        lvl = _num(spec["price"], f"{name}.price")
    else:
        r = _num(spec["return"], f"{name}.return")
        lvl = entry * (1 + r) if above else entry * (1 - abs(r))
    if above and lvl <= entry:
        raise TicketRefused(f"{name} {lvl:g} must be above the entry limit {entry:g}")
    if not above and not 0 < lvl < entry:
        raise TicketRefused(f"{name} {lvl:g} must be between 0 and the entry limit {entry:g}")
    return lvl, lvl / entry - 1


# ------------------------------------------------------------------ ticket
def _refuse_shape(decision: dict) -> None:
    if not isinstance(decision, dict):
        raise TicketRefused("decision must be a dict")
    side = str(decision.get("side", "")).strip().lower()
    veh = str(decision.get("vehicle", "")).strip().lower()
    if side in _SHORT_SIDES or "short" in side:
        raise TicketRefused(f"side {side!r} refused: no short sales or sell-to-open orders in this account")
    if side not in ALLOWED_SIDES:
        raise TicketRefused(f"side {side!r} refused: only {ALLOWED_SIDES}")
    legs = decision.get("legs")
    if legs is not None and (not isinstance(legs, (list, tuple)) or len(legs) != 1):
        raise TicketRefused("multi-leg orders (spreads) are refused")
    if any(w in veh for w in _SPREAD_WORDS):
        raise TicketRefused(f"vehicle {veh!r} refused: spreads and multi-leg orders are not allowed")
    if veh in _SELL_TO_OPEN_VEHICLES or "short" in veh:
        raise TicketRefused(f"vehicle {veh!r} refused: it needs a sell-to-open leg; this module tickets only "
                            "buy-to-open and sell-to-close of long positions")
    if veh not in ALLOWED_VEHICLES:
        raise TicketRefused(f"vehicle {veh!r} refused: only {ALLOWED_VEHICLES}")


def make_ticket(decision: dict, config_path: str, *, asof: _dt.datetime | None = None) -> Ticket:
    """Build a DRAFT ticket. Raises TicketRefused for anything not allowed."""
    _refuse_shape(decision)
    cfg = load_config(config_path)
    capital = float(cfg["capital"])
    caps = cfg["caps"]
    side = decision["side"].strip().lower()
    veh = decision["vehicle"].strip().lower()
    sym = str(decision.get("symbol", "")).strip().upper()
    if not sym or not sym.replace(".", "").replace("-", "").isalnum():
        raise TicketRefused(f"bad symbol {sym!r}")
    allowed = cfg.get("allowed_symbols")
    if allowed is not None and sym not in {str(s).upper() for s in allowed}:
        raise TicketRefused(f"symbol {sym} is not in the config's allowed_symbols")
    asof = asof or _dt.datetime.now(_dt.timezone.utc)
    is_opt = veh in ("call", "put")
    mult = 100 if is_opt else 1
    unit = "contracts" if is_opt else "shares"
    warnings_: list[str] = []
    option = None
    if is_opt:
        o = decision.get("option")
        if not isinstance(o, dict):
            raise TicketRefused("calls and puts need option {expiry, strike, right}")
        right = str(o.get("right", veh)).lower()
        if right != veh:
            raise TicketRefused(f"option right {right!r} does not match vehicle {veh!r}")
        try:
            exp = _dt.date.fromisoformat(str(o.get("expiry")))
        except ValueError as exc:
            raise TicketRefused("option.expiry must be YYYY-MM-DD") from exc
        if exp < asof.date():
            raise TicketRefused(f"option expiry {exp} is in the past")
        if exp.weekday() >= 5:
            raise TicketRefused(f"option expiry {exp} is a weekend day")
        strike = _num(o.get("strike"), "option.strike")
        if strike <= 0:
            raise TicketRefused("option.strike must be > 0")
        option = {"expiry": exp.isoformat(), "strike": strike, "right": right,
                  "occ_symbol": occ_symbol(sym, exp, right, strike)}
    lim_rule = decision.get("limit")
    ref = None
    if isinstance(lim_rule, dict):
        ref = lim_rule.get("ref_price", lim_rule.get("price", lim_rule.get("ask")))
    tick = Decimal(str(decision["tick"])) if decision.get("tick") else tick_size(float(ref or 1.0), veh)
    limit_px, limit_desc = _limit(lim_rule, side, tick)
    if not decision.get("tick"):  # the tick can change across the $3 / $1 boundary
        t2 = tick_size(limit_px, veh)
        if t2 != tick:
            tick = t2
            limit_px, limit_desc = _limit(lim_rule, side, tick)
    unit_cost = Decimal(repr(limit_px)) * mult
    caps_applied: list[str] = []
    if side == "buy_to_open":
        frac = _num(decision.get("fraction"), "fraction")
        if not frac > 0:
            raise TicketRefused("fraction must be > 0")
        f_used = frac
        for name, cap_v in (("max_fraction", caps["max_fraction"]),
                            (f"max_fraction_by_vehicle[{veh}]",
                             (caps.get("max_fraction_by_vehicle") or {}).get(veh))):
            if cap_v is not None and f_used > cap_v:
                f_used = float(cap_v)
                caps_applied.append(f"fraction capped from {frac:.4f} to {f_used:.4f} by {name}")
        budget = Decimal(repr(capital)) * Decimal(repr(f_used))
        qty = int((budget / unit_cost).to_integral_value(rounding=ROUND_FLOOR))
        limits = []
        if caps.get("max_order_usd"):
            limits.append(("max_order_usd", Decimal(repr(float(caps["max_order_usd"])))))
        if caps.get("max_adv_fraction"):
            adv = decision.get("adv_usd")
            if adv is None:
                warnings_.append("adv_usd not supplied: the ADV cap was not checked")
            else:
                limits.append(("max_adv_fraction", Decimal(repr(float(caps["max_adv_fraction"]) *
                                                                _num(adv, "adv_usd")))))
        if caps.get("max_fund_assets_fraction") and veh in ("etf", "letf"):
            fa = decision.get("fund_assets_usd")
            if fa is None:
                warnings_.append("fund_assets_usd not supplied: the fund-assets cap was not checked")
            else:
                limits.append(("max_fund_assets_fraction", Decimal(repr(float(caps["max_fund_assets_fraction"]) *
                                                                        _num(fa, "fund_assets_usd")))))
        for name, usd in limits:
            q2 = int((usd / unit_cost).to_integral_value(rounding=ROUND_FLOOR))
            if q2 < qty:
                caps_applied.append(f"quantity cut from {qty} to {q2} by {name}")
                qty = q2
        if is_opt and caps.get("max_contracts") and qty > int(caps["max_contracts"]):
            caps_applied.append(f"quantity cut from {qty} to {int(caps['max_contracts'])} by max_contracts")
            qty = int(caps["max_contracts"])
        if qty < 1:
            raise TicketRefused(f"quantity rounds to 0 at limit {limit_px:g} x {mult} with fraction {f_used:g}")
        notional = float(qty * unit_cost)
        if notional > capital + 1e-9:
            raise TicketRefused("order would need margin")
    else:  # sell_to_close of a long position
        pos = decision.get("position_qty")
        if pos is None or isinstance(pos, bool) or not isinstance(pos, (int, float)) or pos <= 0:
            raise TicketRefused("sell_to_close needs a confirmed long position_qty > 0; "
                                "a sell without one would be a short sale")
        if int(pos) != pos:
            raise TicketRefused("position_qty must be a whole number")
        qty = decision.get("quantity", int(pos))
        if isinstance(qty, bool) or not isinstance(qty, (int, float)) or int(qty) != qty or qty < 1:
            raise TicketRefused("quantity must be a whole number >= 1")
        qty = int(qty)
        if qty > int(pos):
            raise TicketRefused("sell quantity exceeds the long position: the excess would be a short sale")
        f_used = frac = None
        notional = float(qty * unit_cost)
        for k in ("target", "stop", "horizon_sessions"):
            if decision.get(k) is not None:
                warnings_.append(f"{k} ignored on a sell_to_close ticket")
    exits = {}
    if side == "buy_to_open":
        t = _level(decision.get("target"), limit_px, "target", above=True)
        if t:
            exits["target"] = {"order": "GTC LIMIT SELL TO CLOSE", "quantity": qty,
                               "price": round_to_tick(t[0], tick_size(t[0], veh) if not decision.get("tick")
                                                      else tick, "nearest"),
                               "return_vs_limit": round(t[1], 6)}
        s = _level(decision.get("stop"), limit_px, "stop", above=False)
        if s:
            exits["stop"] = {"type": "close-based level (not a resting stop order)",
                             "level": round_to_tick(s[0], Decimal("0.01"), "nearest"),
                             "return_vs_limit": round(s[1], 6),
                             "action": "near the close (about 15:45-15:55 ET), if the price is at or below the "
                                       "level, sell to close (stock/ETF: market-on-close; option: marketable "
                                       "limit at the bid)"}
        h = decision.get("horizon_sessions")
        if h is not None:
            if isinstance(h, bool) or not isinstance(h, int) or h < 1:
                raise TicketRefused("horizon_sessions must be an integer >= 1")
            exits["time"] = {"sessions": h, "action": f"sell to close at the close of session {h} after the "
                                                      "entry session if still open"}
        if exits.get("target") and (exits.get("stop") or exits.get("time")):
            warnings_.append("cancel the resting GTC target BEFORE any stop or time exit; two live sells "
                             "could exceed the position (a short sale)")
    body = {"symbol": sym, "vehicle": veh, "side": side, "quantity": qty, "option": option,
            "limit_price": limit_px, "rule_id": decision.get("rule_id"), "forecast_id": decision.get("forecast_id"),
            "asof": asof.isoformat()}
    tid = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:12]
    data = {
        "ticket_version": TICKET_VERSION, "status": STATUS, "broker_api_called": False, "ticket_id": tid,
        "created_at": asof.isoformat(), "symbol": sym, "vehicle": veh, "side": side, "quantity": qty,
        "unit": unit, "multiplier": mult, "option": option, "order_type": "LIMIT", "time_in_force": "DAY",
        "limit_price": limit_px, "limit_rule": limit_desc, "est_notional_usd": round(notional, 2),
        "fraction_requested": frac, "fraction_used": f_used, "caps_applied": caps_applied, "exits": exits,
        "rationale": decision.get("rationale"), "rule_id": decision.get("rule_id"),
        "model_version": decision.get("model_version"), "forecast_id": decision.get("forecast_id"),
        "warnings": warnings_,
    }
    return Ticket(data=data, text=_text(data))


def _text(d: dict) -> str:
    action = d["side"].replace("_", " ").upper()
    if d["option"]:
        o = d["option"]
        what = (f"{d['quantity']} {d['unit']} {d['symbol']} {o['expiry']} {o['strike']:g} {o['right'].upper()} "
                f"[{o['occ_symbol']}]")
    else:
        what = f"{d['quantity']} {d['unit']} of {d['symbol']} ({d['vehicle']})"
    lines = ["=" * 72, "ORDER TICKET  -  " + d["status"], "=" * 72,
             f"Ticket {d['ticket_id']}   created {d['created_at']}",
             f"Rule {d['rule_id']} | model {d['model_version']} | forecast {d['forecast_id']}", "",
             f"ENTRY   {action} {what}",
             f"        LIMIT {d['limit_price']:g} x {d['multiplier']}, {d['time_in_force']}  ({d['limit_rule']})",
             f"        est. notional ${d['est_notional_usd']:,.2f}"
             + (f" = {d['fraction_used']:.2%} of capital" if d["fraction_used"] is not None else "")]
    for c in d["caps_applied"]:
        lines.append(f"        cap: {c}")
    ex = d["exits"]
    if ex:
        lines.append("EXITS   (after the entry fills)")
        if "target" in ex:
            t = ex["target"]
            lines.append(f"  TARGET  {t['order']} {t['quantity']} @ {t['price']:g} ({t['return_vs_limit']:+.1%} "
                         "vs the entry limit)")
        if "stop" in ex:
            s = ex["stop"]
            lines.append(f"  STOP    {s['type']}: level {s['level']:g} ({s['return_vs_limit']:+.1%}); {s['action']}")
        if "time" in ex:
            lines.append(f"  TIME    {ex['time']['action']}")
    lines += ["", f"RATIONALE  {d['rationale']}"]
    for w in d["warnings"]:
        lines.append(f"WARNING    {w}")
    lines += ["=" * 72, ""]
    return "\n".join(lines)
