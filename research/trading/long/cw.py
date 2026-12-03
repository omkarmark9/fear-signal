"""CW: continuous residual winners, long equity. The rule (research/trading/long/CW.md, section 3).

The dev evaluation (cw_dev.py), the paper tracker (cw_paper.py) and the read (cw_read.py) all call
this one module. Every quantity on a schedule day t is known at the close of t:

- u*_i,s = (r_i,s - beta_i,s rB_s) / sigma_i,s is signals.residual_sigma(prices, rf.sigma)
  (never rule_features.u, which starts on 2023-11-28);
- the formation window W_t is sessions t-125..t-21 (105 sessions; t-20..t are skipped);
  n = finite u* in W_t, n >= 84;
- MOM = mean of the finite u*; ID = sign(MOM) x (share of u* < 0 - share of u* > 0), over n;
- U_t = families._names (eligible, raw close >= $5, dv_med20 >= $20M) with finite MOM and ID;
- winners: rank U_t by MOM descending (ties by column order), keep rank <= ceil(|U_t|/3) with MOM > 0;
- CW set: rank winners by ID ascending (same ties), keep rank <= ceil(|winners|/2); DW is the rest;
- ND1 block: drop a name with an ND1 entry (registry.entries) at any session t-20..t;
- signals.suppress_reentry(mask, H, priority=ID, cap=20), run continuously from the 2024-01-02 anchor;
- the schedule is every 21st session counted from 2024-01-02 (session 0), on the sessions held.

Execution is model 2's engine (engine.run_cohorts, beta = rf.beta, 10 bps per side, delay 1).
``calendar_time`` re-implements the engine's calendar-time gate series for books with positions still
open (the tracker's interim look); on closed books it equals engine.run_cohorts' ct_excess_net
(tests/test_long_cw.py).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fearsignal.trading import engine, families as F, registry, signals

ROOT = Path(__file__).resolve().parents[3]
DECLARATION = ROOT / "research" / "trading" / "long" / "CW.md"
CONFIG = ROOT / "config" / "trading_long_cw.json"
LOCK = ROOT / "config" / "trading_long_cw_lock.json"

ANCHOR = pd.Timestamp("2024-01-02")
STEP = 21                  # a schedule day every 21 sessions
WIN = 105                  # formation window length: sessions t-125..t-21
SKIP = 21                  # the window ends at t-21 (t-20..t are skipped)
NMIN = 84                  # finite residuals needed in the window
CAP = 20                   # new names per day, ID ascending
ND_BLOCK = 21              # an ND1 entry at any session t-20..t blocks t
VARIANTS = {"CW1": 63, "CW2": 126}
ORDER = ("CW1", "CW2")     # 1-SE order
PRIMARY = "CW1"
BASE_BPS, STRESS_BPS, REPORTED_BPS = 10.0, 25.0, (10.0, 25.0, 50.0)
DELAY, DELAY_CHECK = 1, 2


def sha256(path) -> str | None:
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def code_sha256() -> str:
    """SHA-256 of this file: the rule code a result records (CW.md 4.1)."""
    return sha256(Path(__file__))


def variant(name: str) -> registry.Variant:
    """The variant as a model-2 Variant (its select is never called: CW passes its own signals)."""
    def _no_select(rf, v):
        raise RuntimeError("CW's entries come from cw.Rule, not Variant.select")
    return registry.Variant("CW", name, H=VARIANTS[name], select=_no_select, side="long", beta_benchmark=True,
                            series="ct_excess_net", cap=CAP, priority=None)


# ------------------------------------------------------------------------------------------ schedule

def schedule(dates, anchor=ANCHOR, step: int = STEP, shift: int = 0) -> pd.Series:
    """True on every ``step``-th session counted from ``anchor`` (session 0), moved ``shift`` sessions
    later (the reported phase shifts). ``dates`` are the sessions held (the price cache's dates)."""
    dates = pd.DatetimeIndex(dates)
    i0 = int(np.searchsorted(dates, pd.Timestamp(anchor)))
    if i0 >= len(dates) or dates[i0] != pd.Timestamp(anchor):
        raise ValueError(f"the anchor {pd.Timestamp(anchor).date()} is not a session of the data")
    m = np.zeros(len(dates), bool)
    m[i0 + shift::step] = True
    return pd.Series(m, index=dates)


def schedule_days(dates, shift: int = 0) -> pd.DatetimeIndex:
    s = schedule(dates, shift=shift)
    return s.index[s.to_numpy()]


# ------------------------------------------------------------------------------------------ scores

def residual(rf: signals.RuleFeatures, prices: engine.Prices) -> pd.DataFrame:
    """u*: signals.residual_sigma with non-finite values set to NaN (n counts finite u* only)."""
    u = signals.residual_sigma(prices, rf.sigma)
    return u.where(np.isfinite(u.to_numpy(float)))


def formation(ut: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(MOM, ID, n) at every row t over rows t-125..t-21. MOM and ID are NaN where n < 84."""
    sh = ut.shift(SKIP)                                   # row t holds u*_{t-21}
    fin = sh.notna()
    n = fin.astype(float).rolling(WIN, min_periods=1).sum()
    s = sh.rolling(WIN, min_periods=1).sum()
    pos = (sh > 0).astype(float).where(fin).rolling(WIN, min_periods=1).sum()
    neg = (sh < 0).astype(float).where(fin).rolling(WIN, min_periods=1).sum()
    ok = n >= NMIN
    mom = (s / n).where(ok)
    ID = (np.sign(mom) * (neg - pos) / n).where(ok)
    return mom, ID, n


@dataclass
class Sets:
    U: pd.DataFrame          # ranking universe U_t
    W: pd.DataFrame          # winners
    CW: pd.DataFrame         # continuous winners (before the ND1 block)
    DW: pd.DataFrame         # discrete winners (the contrast)
    mom_rank: pd.DataFrame   # rank by MOM, descending, within U_t
    id_rank: pd.DataFrame    # rank by ID, ascending, within the winners
    nU: pd.Series
    nW: pd.Series
    nCW: pd.Series


def sets(rf: signals.RuleFeatures, mom: pd.DataFrame, ID: pd.DataFrame) -> Sets:
    U = F._names(rf) & mom.notna() & ID.notna()
    m = mom.where(U)
    nU = U.sum(axis=1)
    r_m = m.rank(axis=1, ascending=False, method="first")
    W = r_m.le(np.ceil(nU / 3.0), axis=0) & (m > 0)
    nW = W.sum(axis=1)
    r_i = ID.where(W).rank(axis=1, ascending=True, method="first")
    CW = r_i.le(np.ceil(nW / 2.0), axis=0) & W
    return Sets(U, W, CW, W & ~CW, r_m, r_i, nU, nW, CW.sum(axis=1))


# ------------------------------------------------------------------------------------------ ND1

def nd1_entries(rf: signals.RuleFeatures) -> pd.DataFrame:
    """ND1's entries exactly as model 2 makes them (registry.entries: nd_select, suppress_reentry
    H 20, cap 5 by v), whatever ND's tier."""
    v = next(v for v in F.ND.variants if v.name == "ND1")
    return registry.entries(v, rf)


def nd1_block(rf: signals.RuleFeatures, nd: pd.DataFrame | None = None) -> pd.DataFrame:
    """True at (t, name) when the name has an ND1 entry at any session t-20..t."""
    nd = nd1_entries(rf) if nd is None else nd
    idx, cols = rf.x.index, rf.x.columns
    hit = np.zeros((len(idx), len(cols)))
    pos = {d: i for i, d in enumerate(idx)}
    cix = {c: j for j, c in enumerate(cols)}
    for d, tk in zip(pd.to_datetime(nd["date"]), nd["ticker"]):
        hit[pos[d], cix[tk]] = 1.0
    return pd.DataFrame(hit, index=idx, columns=cols).rolling(ND_BLOCK, min_periods=1).max() > 0


# ------------------------------------------------------------------------------------------ the rule

class Rule:
    """Every frame of the rule on one dataset, computed once.

    ``entries(name)`` gives a variant's signals (date, ticker, weight) on the schedule, after the ND1
    block, no re-entry and the cap, run continuously from the anchor."""

    def __init__(self, rf: signals.RuleFeatures, prices: engine.Prices, shift: int = 0):
        if not prices.dates.equals(rf.x.index):
            raise ValueError("rule features and prices must share one date index")
        self.rf, self.prices, self.shift = rf, prices, shift
        self.ut = residual(rf, prices)
        self.mom, self.ID, self.n = formation(self.ut)
        self.s = sets(rf, self.mom, self.ID)
        self.sched = schedule(prices.dates, shift=shift)
        self.on_sched = F._days(self.sched, self.mom)
        self.nd = nd1_entries(rf)
        self.block = nd1_block(rf, self.nd)
        self._sel: dict = {}

    def mask(self, which: str = "CW", block: bool = True) -> pd.DataFrame:
        m = getattr(self.s, which) & self.on_sched
        return m & ~self.block if block else m

    def selected(self, name: str) -> pd.DataFrame:
        """The variant's boolean entry mask after no re-entry and the cap."""
        if name not in self._sel:
            self._sel[name] = signals.suppress_reentry(self.mask("CW"), VARIANTS[name], priority=self.ID, cap=CAP)
        return self._sel[name]

    def entries(self, name: str) -> pd.DataFrame:
        return signals.to_signals(self.selected(name))

    def contrast(self, which: str, H: int, block: bool = True) -> pd.DataFrame:
        """Reported contrasts, never candidates: W (all winners), DW (discrete winners), or CW without
        the ND1 block. Same schedule, no re-entry and cap as CW (the cap never binds on dev)."""
        prio = {"W": -self.mom, "DW": -self.ID, "CW": self.ID}[which]
        return signals.to_signals(signals.suppress_reentry(self.mask(which, block), H, priority=prio, cap=CAP))

    def all_winners(self, block: bool = True) -> pd.DataFrame:
        """C2's sample: every winner on every schedule day (ND1 block applied; no re-entry; no cap)."""
        return signals.to_signals(self.mask("W", block))

    def inputs_at(self, t: pd.Timestamp, tickers) -> pd.DataFrame:
        """The ticket inputs at signal day t (CW.md section 8)."""
        rf, i = self.rf, self.prices.dates.get_loc(pd.Timestamp(t))
        seg = signals.segments(self.prices.adj_close.columns)
        rows = []
        for tk in tickers:
            j = self.prices.adj_close.columns.get_loc(tk)
            beta = rf.beta.iat[i, j]
            rows.append({"ticker": tk, "MOM": self.mom.iat[i, j], "ID": self.ID.iat[i, j], "n": self.n.iat[i, j],
                         "MOM_rank": self.s.mom_rank.iat[i, j], "ID_rank": self.s.id_rank.iat[i, j],
                         "n_U": int(self.s.nU.iat[i]), "n_winners": int(self.s.nW.iat[i]),
                         "n_CW": int(self.s.nCW.iat[i]),
                         "beta": float(beta) if np.isfinite(beta) else 1.0, "beta_missing": not np.isfinite(beta),
                         "sigma": rf.sigma.iat[i, j], "segment": seg[tk],
                         "raw_close": (self.prices.close.iat[i, j] if self.prices.close is not None else np.nan),
                         "dv_med20": rf.dv_med20.iat[i, j], "nd1_block": bool(self.block.iat[i, j]),
                         "M_pct": rf.M_pct.iat[i] if rf.M_pct is not None else np.nan})
        return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------ accounting

def run(sig: pd.DataFrame, rf, prices: engine.Prices, H: int, start, end, cost_bps: float = BASE_BPS,
        delay: int = DELAY, beta: bool = True, cache: dict | None = None):
    """engine.run_cohorts on signals in [start, last date whose cohort exits by ``end``]."""
    from fearsignal.trading import gates
    last = gates.last_signal_date(prices.dates, H, delay, end)
    return engine.run_cohorts(sig, prices, H=H, cost_bps=cost_bps, delay=delay, side="long", start=start,
                              end=last, cache=cache, beta=rf.beta if beta else None)


def _seq(ao, ac, e: int, x: int, D: int, J: np.ndarray) -> np.ndarray:
    """Values of $1 bought at the open of e, at O_e, C_e, ..., ending at the open of x (closed: x <= D,
    as engine._half_paths) or at the close of D (still open). Missing prices carry forward."""
    if x <= D:
        return engine._half_paths(ao, ac, e, x, J)
    k = D - e + 1
    seq = np.empty((len(J), 2 * k))
    seq[:, 0::2] = ao[e:D + 1][:, J].T
    seq[:, 1::2] = ac[e:D + 1][:, J].T
    filled = pd.DataFrame(seq.T).ffill().to_numpy().T
    return filled / filled[:, :1]


def calendar_time(sig: pd.DataFrame, prices: engine.Prices, H: int, cost_bps: float = BASE_BPS,
                  delay: int = DELAY, beta: pd.DataFrame | None = None, through=None) -> pd.DataFrame:
    """The engine's calendar-time series (ct_excess_net) on the sessions through ``through`` (the last
    date by default), with positions still open at ``through`` included through its close (their exit
    cost not yet charged). Entry rules, baskets, betas and costs are engine.run_cohorts'."""
    dates = prices.dates
    D = len(dates) - 1 if through is None else int(dates.get_loc(pd.Timestamp(through)))
    ao = prices.adj_open.to_numpy(float)
    ac = prices.adj_close.to_numpy(float)
    ok_t = engine.tradable(prices)
    cols = prices.adj_close.columns
    tick_ix = {t: j for j, t in enumerate(cols)}
    pos = {d: i for i, d in enumerate(dates)}
    BETA = beta.reindex(index=dates, columns=cols).to_numpy(float) if beta is not None else None
    c = cost_bps / 1e4
    T = D + 1
    on_sum, on_n, id_sum, id_n = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
    s = sig.copy()
    s["date"] = pd.to_datetime(s["date"])
    if "weight" not in s:
        s = s.assign(weight=1.0)
    for d, grp in s.groupby("date"):
        t = pos.get(d)
        if t is None:
            continue
        e, x = t + delay, t + delay + H
        if e > D:
            continue                                              # not entered by ``through``
        can = ok_t[t] & np.isfinite(ao[e])
        univ = np.flatnonzero(can)
        names = [tick_ix[tk] for tk, wt in zip(grp["ticker"], grp["weight"])
                 if tk in tick_ix and can[tick_ix[tk]] and wt > 0]
        if not names or univ.size == 0:
            continue
        J = np.asarray(names)
        bj = np.ones(len(J)) if BETA is None else np.nan_to_num(BETA[t, J], nan=1.0)
        vp = _seq(ao, ac, e, x, D, J)
        vb = _seq(ao, ac, e, x, D, univ).mean(axis=0)
        lp = vp[:, 1:] / vp[:, :-1] - 1
        lb = vb[1:] / vb[:-1] - 1
        lex = lp - bj[:, None] * lb[None, :]
        lex[:, 0] -= c * (1 + lp[:, 0])
        if x <= D:
            lex[:, -1] -= c * (1 + lp[:, -1])
        L = lex.shape[1]
        id_legs, on_legs = np.arange(0, L, 2), np.arange(1, L, 2)
        id_sum[e + id_legs // 2] += lex[:, id_legs].sum(axis=0)
        id_n[e + id_legs // 2] += len(J)
        on_sum[e + 1 + on_legs // 2] += lex[:, on_legs].sum(axis=0)
        on_n[e + 1 + on_legs // 2] += len(J)
    on_leg = np.where(on_n > 0, on_sum / np.maximum(on_n, 1), 0.0)
    id_leg = np.where(id_n > 0, id_sum / np.maximum(id_n, 1), 0.0)
    return pd.DataFrame({"ct_excess_net": (1 + on_leg) * (1 + id_leg) - 1, "ct_n_open": np.maximum(on_n, id_n)},
                        index=dates[:T])


def ceil_div(a: int, b: int) -> int:
    return int(math.ceil(a / b))
