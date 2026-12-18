"""Synthetic-data helpers of the fy tests (leveraged funds; no options, no real data)."""
import numpy as np
import pandas as pd


def bdays(start, n: int) -> pd.DatetimeIndex:
    """n business days from start (the synthetic session calendar)."""
    return pd.bdate_range(start, periods=n)


def make_bars(dates, close, open_=None, high=None, low=None, adj_close=None) -> pd.DataFrame:
    """Bars in the data-set contract (date, open, high, low, close, adj_close, volume, dividend, split); a missing
    open is the close, a missing high/low the max/min of open and close."""
    n = len(dates)
    close = np.asarray(close, float)
    open_ = close.copy() if open_ is None else np.asarray(open_, float)
    high = np.maximum(open_, close) if high is None else np.asarray(high, float)
    low = np.minimum(open_, close) if low is None else np.asarray(low, float)
    return pd.DataFrame({"date": pd.DatetimeIndex(dates), "open": open_, "high": high, "low": low, "close": close,
                         "adj_close": close if adj_close is None else np.asarray(adj_close, float),
                         "volume": 1e6, "dividend": np.zeros(n), "split": np.ones(n)})


def bars_market(E, closes: dict, rate=0.0, opens=None, highs=None, lows=None, cost_bps=None, lev=None, start="2001-01-02",
                under=None):
    """A synthetic Market whose funds are given bars (FundSpec.bars): name -> closes; optional opens/highs/lows
    dicts; cost_bps / lev dicts per fund (default 0 bps, leverage 1). `under` adds an underlying frame."""
    n = len(next(iter(closes.values())))
    dates = bdays(start, n)
    opens, highs, lows = opens or {}, highs or {}, lows or {}
    funds = {}
    for f, c in closes.items():
        b = make_bars(dates, c, opens.get(f), highs.get(f), lows.get(f))
        funds[f] = E.FundSpec(lev=(lev or {}).get(f, 1.0), bars=b, cost_bps=(cost_bps or {}).get(f, 0.0))
    u = {"U": make_bars(dates, under)} if under is not None else {}
    return E.Market(dates, rate, under=u, funds=funds, synthetic=True)
