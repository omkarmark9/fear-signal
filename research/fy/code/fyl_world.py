"""A synthetic world for dry-runs and tests (section 18.2): a raw data tree, a universe, Robinhood-shaped results
written into transcripts in the real JSONL record shapes, and a fake yfinance. Every number here is synthetic (seeded
random walks); nothing reads market data.

    w = World(root)                         # truth series 2019-06-03 .. 2027-06-30
    w.write_tree(stored_through)            # data/raw/letf as Yahoo would have left it, plus the committed inputs
    ctx = w.ctx(now)                        # a context whose every path is under root
    w.answer_plan(ctx, run_id, now)         # the agent's calls: tool_use / tool_result records in a transcript
    yf = w.fake_yf(through)                 # yfinance stand-in: download() and Ticker().get_earnings_dates()

Research only: no network, no Robinhood, no Yahoo, no git.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import types
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

import fyl_common as C

BAR_COLS = ["date", "open", "high", "low", "close", "adj_close", "volume", "dividend", "split"]

# ticker, issuer, group, fund_name, underlying_key, proxy text, leverage, inception, status, expense, aum, adv_scale
FUNDS = [
    ("SSO", "ProShares", "a_broad", "ProShares Ultra S&P500", "SPX", "SPY (total-return proxy)", 2, "2006-06-19",
     "trading", 0.0089, 5.0e9, 1.0),
    ("SDS", "ProShares", "a_broad", "ProShares UltraShort S&P500", "SPX", "SPY (total-return proxy)", -2,
     "2006-07-11", "trading", 0.0089, 1.0e9, 0.5),
    ("UPRO", "ProShares", "a_broad", "ProShares UltraPro S&P500", "SPX", "SPY (total-return proxy)", 3, "2009-06-25",
     "trading", 0.0091, 3.0e9, 1.0),
    ("SPXL", "Direxion", "a_broad", "Direxion Daily S&P 500 Bull 3X", "SPX", "SPY (total-return proxy)", 3,
     "2008-11-05", "trading", 0.0087, 4.0e9, 1.2),
    ("SPXU", "ProShares", "a_broad", "ProShares UltraPro Short S&P500", "SPX", "SPY (total-return proxy)", -3,
     "2009-06-25", "trading", 0.0090, 6.0e8, 0.6),
    ("QLD", "ProShares", "a_broad", "ProShares Ultra QQQ", "NDX", "QQQ (total-return proxy)", 2, "2006-06-19",
     "trading", 0.0095, 6.0e9, 0.8),
    ("TQQQ", "ProShares", "a_broad", "ProShares UltraPro QQQ", "NDX", "QQQ (total-return proxy)", 3, "2010-02-09",
     "trading", 0.0084, 2.0e10, 3.0),
    ("SQQQ", "ProShares", "a_broad", "ProShares UltraPro Short QQQ", "NDX", "QQQ (total-return proxy)", -3,
     "2010-02-09", "trading", 0.0095, 3.0e9, 2.0),
    ("SOXL", "Direxion", "b_sector", "Direxion Daily Semiconductor Bull 3X", "SOX", "SOXX (total-return proxy)", 3,
     "2010-03-11", "trading", 0.0075, 1.2e10, 2.5),
    ("SOXS", "Direxion", "b_sector", "Direxion Daily Semiconductor Bear 3X", "SOX", "SOXX (total-return proxy)", -3,
     "2010-03-11", "trading", 0.0097, 8.0e8, 1.0),
    ("FNGU", "MicroSectors (BMO)", "b_sector", "MicroSectors FANG+ 3X Leveraged ETN", "FANG",
     "FNGS (total-return proxy)", 3, "2018-01-22", "trading", 0.0095, 5.0e9, 0.7),
    ("NVDL", "GraniteShares", "c_single", "GraniteShares 2x Long NVDA Daily ETF", "NVDA", "NVDA (adj_close)", 2,
     "2022-12-13", "trading", 0.0115, 4.0e9, 1.5),
    ("NVDU", "Direxion", "c_single", "Direxion Daily NVDA Bull 2X", "NVDA", "NVDA (adj_close)", 2, "2023-09-07",
     "trading", 0.0097, 6.0e8, 0.5),
    ("NVDQ", "T-Rex", "c_single", "T-Rex 2X Inverse NVIDIA Daily Target ETF", "NVDA", "NVDA (adj_close)", -2,
     "2023-10-19", "trading", 0.0105, 5.0e7, 0.2),
    ("COHX", "Leverage Shares", "c_single", "Leverage Shares 2X Long COHR Daily ETF", "COHR", "COHR (adj_close)", 2,
     "2023-01-10", "trading", 0.0099, 4.0e7, 0.15),
    ("MUU", "Direxion", "c_single", "Direxion Daily MU Bull 2X", "MU", "MU (adj_close)", 2, "2023-01-10",
     "trading", 0.0099, 3.0e8, 0.4),
    ("UGL", "ProShares", "d_gold", "ProShares Ultra Gold", "GOLD", "GLD (gold)", 2, "2008-12-01", "trading", 0.0095,
     2.0e8, 0.3),
    ("OLDF", "ProShares", "a_broad", "Closed fund", "SPX", "SPY (total-return proxy)", 2, "2015-01-05", "closed",
     0.0095, 1.0e7, 0.1),
    ("AIBU", "Direxion", "b_sector", "Direxion AI Basket Bull 2X", None, "", 2, "2023-01-10", "trading", 0.0095,
     3.0e7, 0.1),
    ("THNF", "ProShares", "a_broad", "Thin fund", "NDX", "QQQ (total-return proxy)", 2, "2019-06-03", "trading",
     0.0095, 1.0e6, 0.0002),
    ("PNYF", "Direxion", "b_sector", "Penny fund", "SOX", "SOXX (total-return proxy)", 2, "2019-06-03", "trading",
     0.0095, 5.0e8, 5.0),
    ("NEWF", "Tradr", "c_single", "New fund", "MU", "MU (adj_close)", -2, "2026-11-02", "trading", 0.0095, 5.0e7,
     0.2),
    ("HLTF", "Tradr", "c_single", "Halted fund", "COHR", "COHR (adj_close)", -2, "2023-01-10", "trading", 0.0095,
     5.0e7, 0.2),
]
PROXIES = {"SPY": 0.011, "QQQ": 0.014, "SOXX": 0.022, "FNGS": 0.018, "NVDA": 0.028, "COHR": 0.03, "MU": 0.027,
           "GLD": 0.009}
KEY_PROXY = {"SPX": "SPY", "NDX": "QQQ", "SOX": "SOXX", "FANG": "FNGS", "NVDA": "NVDA", "COHR": "COHR", "MU": "MU",
             "GOLD": "GLD"}
DIVIDEND_PAYERS = {"SPY": 0.0035, "QQQ": 0.0015, "SOXX": 0.002}
# Fund distributions (A1, P8), in a world made with fund_dists=FUND_DISTS (the default world has none):
# (ex-date, share of the previous close). SPXL is TECL-like (a large year-end distribution, in Yahoo's dividend
# column); SOXS is HIBL-like (Yahoo's dividend column lacks it). Robinhood's "all" bars apply every distribution
# additively; its "split" bars are the raw prices.
FUND_DISTS = {"SPXL": [("2026-12-10", 0.16)], "SOXS": [("2026-12-16", 0.12)]}
YAHOO_LACKS_DIST = {("SOXS", "2026-12-16")}
SINGLES = ("NVDA", "COHR", "MU")
MEMBERS = [("NVDA", "accelerators", "GPU"), ("COHR", "optics", "transceivers"), ("MU", "memory", "HBM")]
SPLITS = {"SQQQ": ("2026-11-05", 0.1)}           # a reverse split inside the live window
HALTED_FROM = {"HLTF": 5}                         # no bars in the last n sessions of the tree
CANARY = {"QQQ": ("2026-12-01", 0.0731234), "SOXL": ("2026-11-20", -0.0912345)}
CHARS_SAVED = 100_000


def _sessions(start: str, end: str) -> list[pd.Timestamp]:
    days = pd.bdate_range(start, end)
    old = days[days < "2023-01-01"]
    old = old[~((old.month == 1) & (old.day == 1)) & ~((old.month == 12) & (old.day == 25))
              & ~((old.month == 7) & (old.day == 4))]
    new = days[days >= "2023-01-01"]
    new = new[C.livecal().is_session(new)] if len(new) else new
    return list(old) + list(new)


class World:
    def __init__(self, root, start: str = "2019-06-03", end: str = "2027-06-30", seed: int = 7,
                 fund_dists: dict | None = None):
        self.root = Path(root)
        self.seed = seed
        self.fund_dists = dict(fund_dists or {})
        self.rng = np.random.default_rng([20261218, seed])
        self.dates = pd.DatetimeIndex(_sessions(start, end))
        self.truth: dict[str, pd.DataFrame] = {}
        self._make()

    # ------------------------------------------------------------------ truth
    def _proxy(self, sym: str, vol: float) -> pd.DataFrame:
        n = len(self.dates)
        r = self.rng.normal(0.0002, vol, n)
        if sym in CANARY:
            d, x = CANARY[sym]
            i = self.dates.get_loc(pd.Timestamp(d))
            r[i] = math.log1p(x)
        g = self.rng.normal(0, 0.3 * vol, n)
        tr = np.exp(r)
        div = np.zeros(n)
        if sym in DIVIDEND_PAYERS:
            q = (self.dates.month % 3 == 0) & (self.dates.day >= 15) & (self.dates.day <= 21) & (self.dates.day_of_week == 4)
            div_mask = np.asarray(q)
        else:
            div_mask = np.zeros(n, bool)
        close = np.empty(n)
        close[0] = 100.0
        for i in range(1, n):
            if div_mask[i]:
                div[i] = round(DIVIDEND_PAYERS[sym] * close[i - 1], 4)
            close[i] = close[i - 1] * tr[i] - div[i]
        prev = np.r_[close[0], close[:-1]]
        opn = prev * np.exp(g)
        hi = np.maximum(opn, close) * np.exp(np.abs(self.rng.normal(0, 0.4 * vol, n)))
        lo = np.minimum(opn, close) * np.exp(-np.abs(self.rng.normal(0, 0.4 * vol, n)))
        vol_sh = np.round(self.rng.uniform(2e6, 6e6, n))
        return pd.DataFrame({"date": self.dates, "open": opn, "high": hi, "low": lo, "close": close,
                             "volume": vol_sh, "dividend": div, "split": 1.0})

    def _fund(self, u: pd.DataFrame, L: int, c: float, scale: float, ticker: str) -> pd.DataFrame:
        n = len(u)
        uc = u["close"].to_numpy()
        prev = np.r_[uc[0], uc[:-1]]
        r = (uc + u["dividend"].to_numpy()) / prev - 1.0
        if ticker in CANARY:
            d, x = CANARY[ticker]
            i = self.dates.get_loc(pd.Timestamp(d))
            r[i] = x / L
        d_ = np.r_[np.diff(self.dates.values).astype("timedelta64[D]").astype(float), 1.0] / 360.0
        d_prev = np.r_[1.0 / 360, d_[:-1]]
        k = ((L - 1) * 0.04 + c) * d_prev
        O, H, Lo = (u[x].to_numpy() / prev for x in ("open", "high", "low"))
        F = np.empty(n)
        F[0] = 50.0
        fo, fh, fl = np.empty(n), np.empty(n), np.empty(n)
        fo[0] = fh[0] = fl[0] = 50.0
        for i in range(1, n):
            F[i] = F[i - 1] * max(0.0, 1 + L * r[i] - k[i])
            xp, xm = (H[i], Lo[i]) if L > 0 else (Lo[i], H[i])
            fo[i] = F[i - 1] * max(0.0, 1 + L * (O[i] - 1) - k[i])
            fh[i] = max(F[i - 1] * (1 + L * (xp - 1) - k[i]), fo[i], F[i])
            fl[i] = min(F[i - 1] * max(0.0, 1 + L * (xm - 1) - k[i]), fo[i], F[i])
        vol_sh = np.round(self.rng.uniform(0.5, 1.5, n) * 4e6 * scale + 1)
        ref = F[self.dates <= pd.Timestamp("2026-12-17")]
        lvl = 40.0 / ref[-1] if len(ref) and ref[-1] > 0 else 1.0       # levels near $40 in Dec 2026
        fo, fh, fl, F = fo * lvl, fh * lvl, fl * lvl, F * lvl
        df = pd.DataFrame({"date": self.dates, "open": fo, "high": fh, "low": fl, "close": F, "volume": vol_sh,
                           "dividend": 0.0, "split": 1.0})
        if ticker in SPLITS:
            sd, ratio = SPLITS[ticker]
            j = self.dates.get_loc(pd.Timestamp(sd))
            for col in ("open", "high", "low", "close"):
                df.loc[j:, col] = df.loc[j:, col] / ratio
            df.loc[j:, "volume"] = np.round(df.loc[j:, "volume"] * ratio)
            df.loc[j, "split"] = ratio
        if ticker == "PNYF":
            for col in ("open", "high", "low", "close"):
                df[col] = df[col] / 40.0
        for day, share in self.fund_dists.get(ticker, []):
            j = self.dates.get_loc(pd.Timestamp(day))
            D = round(share * float(df.loc[j - 1, "close"]), 4)
            g = (float(df.loc[j, "close"]) - D) / float(df.loc[j, "close"])
            for col in ("open", "high", "low", "close"):          # the price drops by D at the ex-date's open;
                df.loc[j:, col] = df.loc[j:, col] * g              # (close + D) / previous close is the NAV return
            df.loc[j, "dividend"] = D
        return df

    def _make(self) -> None:
        for sym, vol in PROXIES.items():
            self.truth[sym] = self._proxy(sym, vol)
        for f in FUNDS:
            tk, key, L = f[0], f[4], f[6]
            if key is None:
                base = self.truth["SOXX"]
            else:
                base = self.truth[KEY_PROXY[key]]
            df = self._fund(base, L, 0.01, f[11], tk)
            inc = pd.Timestamp(f[7])
            self.truth[tk] = df[df["date"] >= inc].reset_index(drop=True)
        n = len(self.dates)
        vix = np.empty(n)
        vix[0] = 16.0
        shocks = self.rng.normal(0, 0.06, n)
        spikes = self.rng.random(n) < 0.012
        for i in range(1, n):
            vix[i] = max(9.0, vix[i - 1] * math.exp(0.04 * math.log(16.0 / vix[i - 1]) + shocks[i]
                                                   + (0.45 if spikes[i] else 0.0)))
        for sym, base, mult in (("^VIX", vix, 1.0), ("^VIX3M", vix, 1.08), ("^VXN", vix, 1.2)):
            self.truth[sym] = pd.DataFrame({"date": self.dates, "open": base * mult, "high": base * mult * 1.03,
                                            "low": base * mult * 0.97, "close": base * mult, "volume": 0.0,
                                            "dividend": 0.0, "split": 1.0})
        irx = 4.2 + np.cumsum(self.rng.normal(0, 0.01, n))
        self.truth["^IRX"] = pd.DataFrame({"date": self.dates, "open": irx, "high": irx, "low": irx, "close": irx,
                                           "volume": 0.0, "dividend": 0.0, "split": 1.0})
        self.earnings = {}
        for j, s in enumerate(SINGLES):
            ds_ = []
            d = pd.Timestamp("2019-08-20") + pd.Timedelta(days=7 * j)
            while d < pd.Timestamp("2027-06-30"):
                ds_.append((C.ds(d), "pm" if (len(ds_) + j) % 2 == 0 else "am"))
                d += pd.Timedelta(days=91)
            self.earnings[s] = ds_

    # ------------------------------------------------------------------ views
    def yahoo_view(self, sym: str, asof) -> pd.DataFrame:
        """Yahoo's bars as downloaded at ``asof``: rows through asof, prices split-adjusted as of asof (a distribution
        in YAHOO_LACKS_DIST is missing from the dividend column, as HIBL's 2026-12-10 one was)."""
        x = self._split_view(sym, asof)
        if len(x):
            lack = [pd.Timestamp(d) for s_, d in YAHOO_LACKS_DIST if s_ == sym]
            if lack:
                x.loc[x["date"].isin(lack), "dividend"] = 0.0
            close = x["close"].to_numpy()
            prev = np.r_[close[0], close[:-1]]
            tr = (close + x["dividend"].to_numpy()) / prev
            tr[0] = 1.0
            lvl = np.cumprod(tr)
            x["adj_close"] = lvl / lvl[-1] * close[-1]
        return x

    def _split_view(self, sym: str, asof) -> pd.DataFrame:
        """The true bars through ``asof``, prices split-adjusted as of asof, every distribution in `dividend`."""
        t = self.truth[sym]
        asof = pd.Timestamp(asof)
        x = t[t["date"] <= asof].copy()
        if sym in HALTED_FROM:
            x = x.iloc[:len(x) - HALTED_FROM[sym]] if len(x) > HALTED_FROM[sym] else x.iloc[:0]
        sp = x["split"].to_numpy()
        cum = np.ones(len(x))
        acc = 1.0
        for i in range(len(x) - 1, -1, -1):
            cum[i] = acc
            acc *= sp[i]
        for col in ("open", "high", "low", "close"):
            x[col] = x[col].to_numpy() / cum * 1.0
        x["volume"] = np.round(x["volume"].to_numpy() * cum)
        close = x["close"].to_numpy()
        prev = np.r_[close[0], close[:-1]]
        tr = (close + x["dividend"].to_numpy()) / prev
        tr[0] = 1.0
        lvl = np.cumprod(tr)
        x["adj_close"] = lvl / lvl[-1] * close[-1] if len(x) else []
        x["date"] = pd.to_datetime(x["date"]).astype("datetime64[ns]")
        for col in BAR_COLS[1:]:
            x[col] = x[col].astype("float64")
        return x[BAR_COLS].reset_index(drop=True)

    def rh_view(self, sym: str, asof, start, end, adjustment: str = "all") -> pd.DataFrame:
        """Robinhood's day bars as of ``asof``, dates in [start, end): adjustment 'split' = the raw prices
        split-adjusted as of asof; 'all' = the same minus every later distribution (additive, as Robinhood applies
        them: TECL before its 2026-12-10 distribution reads Yahoo's close minus 19.56)."""
        y = self._split_view(sym, asof)
        if y.empty:
            return y
        out = y.copy()
        if adjustment == "all":
            div = y["dividend"].to_numpy(float)
            later = np.r_[np.cumsum(div[::-1])[::-1][1:], 0.0]          # sum of D_k over k > t
            for col in ("open", "high", "low", "close"):
                out[col] = y[col].to_numpy(float) - later
        elif adjustment != "split":
            raise ValueError(f"the world serves adjustment 'all' or 'split', not {adjustment!r}")
        m = (out["date"] >= pd.Timestamp(start)) & (out["date"] < pd.Timestamp(end))
        return out[m].reset_index(drop=True)

    # ------------------------------------------------------------------ the tree
    def ctx(self, now, **kw) -> C.Ctx:
        import fyl_fake_model as F                       # tests/ on sys.path (conftest or the dry-run)
        r = self.root
        res = r / "research" / "fy" / "results"
        c = C.Ctx(repo=r, raw=r / "data" / "raw" / "letf", live=r / "data" / "raw" / "letf" / "live",
                  out=r / "outputs" / "fy", state_log=res / "live_state_reads.jsonl",
                  resolution_log=res / "live_resolution_reads.jsonl", universe_csv=res / "letf_universe.csv",
                  costs_csv=res / "letf_costs.csv", members_csv=res / "thesis_flows_members.csv",
                  finalists=res / "FINALISTS.json",
                  params_paths=(res / "fy_forecast_params_v1.json", res / "fy_forecast_pools_v1.npz",
                                res / "fy_forecast_params_v1.sha256"),
                  mode="test", git=False, yahoo=True, yahoo_apply=True,
                  now=now if callable(now) else C.Clock(fn=lambda: C.utc(now)),
                  sleep=lambda s: None, model=F.model, scoring=F.scoring, workers=1)
        c.yf = self.fake_yf(None, clock=c.now)
        for k, v in kw.items():
            setattr(c, k, v)
        c.live.mkdir(parents=True, exist_ok=True)
        return c

    def write_tree(self, stored_through, params=True) -> None:
        r = self.root
        bars = r / "data" / "raw" / "letf" / "bars"
        bars.mkdir(parents=True, exist_ok=True)
        files = {}
        for sym in self.truth:
            y = self.yahoo_view(sym, stored_through)
            if y.empty:
                continue
            p = bars / f"{sym}.parquet"
            C.atomic_write_bytes(p, _parquet_bytes(y))
            files[f"bars/{sym}.parquet"] = _man_rec(p, y)
        raw = r / "data" / "raw" / "letf"
        irx = self.yahoo_view("^IRX", stored_through)
        rates = pd.DataFrame({"date": irx["date"], "rf": irx["close"] / 100.0, "source": "yahoo:^IRX"})
        C.atomic_write_bytes(raw / "rates.parquet", _parquet_bytes(rates))
        files["rates.parquet"] = _man_rec(raw / "rates.parquet", rates)
        v, v3, vn = (self.yahoo_view(s, stored_through) for s in ("^VIX", "^VIX3M", "^VXN"))
        vix = pd.DataFrame({"date": v["date"], "vix": v["close"], "vix_src": "yahoo:^VIX", "vix3m": v3["close"],
                            "vix3m_src": "yahoo:^VIX3M", "vxn": vn["close"], "vxn_src": "yahoo:^VXN"})
        C.atomic_write_bytes(raw / "vix.parquet", _parquet_bytes(vix))
        files["vix.parquet"] = _man_rec(raw / "vix.parquet", vix)
        C.atomic_write_json(raw / "manifest.json", {"created_utc": "2026-12-18T00:00:00Z", "root": "data/raw/letf",
                                                    "n_files": len(files), "files": files})
        res = r / "research" / "fy" / "results"
        res.mkdir(parents=True, exist_ok=True)
        self.universe_frame().to_csv(res / "letf_universe.csv", index=False)
        self.costs_frame().to_csv(res / "letf_costs.csv", index=False)
        pd.DataFrame([{"ticker": t, "leg": leg, "sub_leg": sub, "ccy": "USD", "in_repo_universe": True,
                       "repo_segment": "", "note": ""} for t, leg, sub in MEMBERS]).to_csv(
            res / "thesis_flows_members.csv", index=False)
        if params:
            write_test_params(res)

    def universe_frame(self) -> pd.DataFrame:
        rows = []
        for i, f in enumerate(FUNDS):
            tk, issuer, group, name, key, proxy, L, inc, status, er, aum, _ = f
            rows.append({"fund_id": f"W{i:03d}", "ticker": tk, "issuer": issuer, "group": group, "fund_name": name,
                         "underlying": key or "basket", "underlying_proxy": proxy, "underlying_key": key,
                         "leverage": float(L), "inception_date": inc, "closed_date": "" if status != "closed"
                         else "2026-01-02", "status": status, "expense_ratio": er, "current_aum_usd": aum,
                         "adv_usd_60d": np.nan, "yahoo_has_data": True, "first_yahoo_date": inc,
                         "last_yahoo_date": "", "notes": "synthetic", "source_url": "", "source_read_date":
                         "2026-12-18"})
        return pd.DataFrame(rows)

    def costs_frame(self) -> pd.DataFrame:
        rows = {}
        for f in FUNDS:
            if f[4] is None:
                continue
            key = f"{f[4]}_L{int(f[6]):+d}"
            rows[key] = {"file": key, "underlying": f[4], "L": float(f[6]), "group": f[2], "family": "synthetic",
                         "cost": 0.01 + 0.001 * abs(f[6]), "cost_rule": "synthetic", "c_own": np.nan,
                         "se_own": np.nan, "n_own_funds": 1, "own_basis": "c_fit_dev" if f[4] == "SPX" else "",
                         "c_prior": 0.01}
        return pd.DataFrame(list(rows.values()))

    # ------------------------------------------------------------------ fake yfinance
    def fake_yf(self, through, clock=None, fail=None, fail_batch_over=None, earnings_fail=False):
        world = self
        log: list = []

        def download(tickers, start=None, end=None, auto_adjust=False, actions=True, group_by="ticker",
                     threads=True, timeout=30, progress=False, period=None, **kw):
            syms = [tickers] if isinstance(tickers, str) else list(tickers)
            now = clock() if clock else None
            log.append({"symbols": syms, "start": start, "now": now})
            if fail_batch_over and len(syms) > fail_batch_over:
                raise RuntimeError("fake batch failure")
            asof = pd.Timestamp(mod.through) if mod.through is not None else (
                C.ny(now).normalize().tz_localize(None) - pd.Timedelta(days=1) if now is not None else world.dates[-1])
            frames = {}
            for s in syms:
                if (fail and s in fail) or s not in world.truth:
                    continue
                y = world.yahoo_view(s, asof)
                if start is not None:
                    y = y[y["date"] >= pd.Timestamp(start)]
                if y.empty:
                    continue
                frames[s] = pd.DataFrame({"Open": y["open"].to_numpy(), "High": y["high"].to_numpy(),
                                          "Low": y["low"].to_numpy(), "Close": y["close"].to_numpy(),
                                          "Adj Close": y["adj_close"].to_numpy(), "Volume": y["volume"].to_numpy(),
                                          "Dividends": y["dividend"].to_numpy(),
                                          "Stock Splits": np.where(y["split"].to_numpy() == 1.0, 0.0,
                                                                   y["split"].to_numpy())},
                                         index=pd.DatetimeIndex(y["date"]))
            if not frames:
                return pd.DataFrame()
            return pd.concat(frames, axis=1)

        class _Ticker:
            def __init__(self, sym):
                self.sym = sym

            def get_earnings_dates(self, limit=12):
                if earnings_fail:
                    raise RuntimeError("fake earnings failure")
                rows = world.earnings.get(self.sym, [])
                idx = [pd.Timestamp(d + (" 07:00" if t == "am" else " 16:05")).tz_localize("America/New_York")
                       for d, t in rows]
                return pd.DataFrame({"EPS Estimate": 1.0, "Reported EPS": 1.1, "Surprise(%)": 2.0},
                                    index=pd.DatetimeIndex(idx, name="Earnings Date")).sort_index(ascending=False)

        mod = types.SimpleNamespace(download=download, Ticker=_Ticker, log=log, through=through, __version__="fake")
        return mod

    # ------------------------------------------------------------------ fake Robinhood
    def rh_payload(self, tool: str, inp: dict, T: str, now) -> dict:
        """A payload in the shapes of the committed fixtures, from the world's truth as Robinhood would serve it."""
        guide = "synthetic guide"
        now = C.utc(now)
        if tool == "get_equity_historicals":
            res = []
            asof = pd.Timestamp(T) - pd.Timedelta(days=1)
            for s in inp["symbols"]:
                if s not in self.truth:
                    continue
                v = self.rh_view(s, asof, inp["start_time"], inp["end_time"], inp.get("adjustment_type", "all"))
                bars = []
                for row in v.itertuples(index=False):
                    bars.append({"begins_at": f"{C.ds(row.date)}T00:00:00Z", "open_price": f"{row.open:.6f}",
                                 "close_price": f"{row.close:.6f}", "high_price": f"{row.high:.6f}",
                                 "low_price": f"{row.low:.6f}", "volume": int(row.volume), "session": "reg"})
                if self.rh_interpolated_last and bars and bars[-1]["begins_at"][:10] == C.session_before(T):
                    last = bars[-1]
                    prevc = bars[-2]["close_price"] if len(bars) > 1 else last["open_price"]
                    bars[-1] = {"begins_at": last["begins_at"], "open_price": prevc, "close_price": prevc,
                                "high_price": prevc, "low_price": prevc, "volume": 0, "session": "reg",
                                "interpolated": True}
                res.append({"symbol": s, "interval": "day", "bounds": "regular", "bars": bars})
            return {"data": {"results": res}, "guide": guide}
        if tool == "get_index_historicals":
            v = self.truth["^VIX"]
            m = (v["date"] >= pd.Timestamp(inp["start_time"])) & (v["date"] < pd.Timestamp(inp["end_time"]))
            bars = [{"begins_at": f"{C.ds(r.date)}T00:00:00Z", "open_value": f"{r.open:.2f}",
                     "high_value": f"{r.high:.2f}", "low_value": f"{r.low:.2f}", "close_value": f"{r.close:.2f}"}
                    for r in v[m].itertuples(index=False)]
            return {"data": {"results": [{"instrument_id": inp["instrument_ids"][0], "symbol": "VIX",
                                          "interval": "day", "bars": bars}]}, "guide": guide}
        if tool == "get_earnings_calendar":
            a = pd.Timestamp(inp["start_date"])
            b = a + pd.Timedelta(days=int(inp["days"]))
            res = []
            for s in inp["symbols"]:
                for d, t in self.earnings.get(s, []):
                    if a <= pd.Timestamp(d) < b:
                        res.append({"symbol": s, "year": pd.Timestamp(d).year, "quarter": 1,
                                    "eps": {"estimate": "1.000000", "actual": None},
                                    "report": {"date": d, "timing": t, "verified": True}})
            res.sort(key=lambda r: r["report"]["date"])
            return {"data": {"results": res}, "guide": guide}
        if tool == "get_equity_quotes":
            res, nf = [], []
            prev_s = C.session_before(T)
            frac = self._session_frac(T, now)
            for s in inp["symbols"]:
                t = self.truth.get(s)
                if t is None or s in HALTED_FROM:
                    nf.append(s)
                    continue
                y = self.yahoo_view(s, T)
                if y.empty or C.ds(y["date"].iloc[-1]) != T:
                    nf.append(s)
                    continue
                today, prev = y.iloc[-1], y.iloc[-2]
                px = today["open"] + (today["close"] - today["open"]) * frac
                raw_prev = prev["close"] * (today["split"] if today["split"] != 1.0 else 1.0)
                q = {"symbol": s, "last_trade_price": f"{px:.6f}",
                     "venue_last_trade_time": C.iso(now - pd.Timedelta(seconds=20)).replace("Z", ".1234567Z"),
                     "last_non_reg_trade_price": None, "venue_last_non_reg_trade_time": None,
                     "adjusted_previous_close": f"{prev['close']:.6f}", "previous_close": f"{raw_prev:.6f}",
                     "previous_close_date": prev_s, "bid_price": f"{px * 0.9998:.6f}",
                     "venue_bid_time": C.iso(now), "ask_price": f"{px * 1.0002:.6f}", "venue_ask_time": C.iso(now),
                     "has_traded": True, "state": "active"}
                item = {"symbol": s, "quote": q}
                if len(inp["symbols"]) <= 20:
                    item["close"] = {"symbol": s, "date": prev_s, "price": f"{raw_prev:.2f}", "interpolated": False,
                                     "source": "sip-list-exchange-close"}
                res.append(item)
            data = {"results": res}
            if nf:
                data["not_found"] = nf
            if len(inp["symbols"]) > 20:
                data["closes_error"] = "closes omitted: synthetic"
            return {"data": data, "guide": guide}
        if tool == "get_index_quotes":
            ids = C.cfg()["rh"]["index_ids"]
            inv = {v: k for k, v in ids.items()}
            frac = self._session_frac(T, now)
            out = []
            for iid in inp.get("instrument_ids", []):
                sym = inv.get(iid, "?")
                if sym == "VIX":
                    v = self.truth["^VIX"]
                    i = v.index[v["date"] == pd.Timestamp(T)][0]
                    val = v["close"].iloc[i - 1] + (v["close"].iloc[i] - v["close"].iloc[i - 1]) * frac
                else:
                    val = 5000.0 if sym == "SPX" else 20000.0
                out.append({"instrument_id": iid, "symbol": sym, "value": f"{val:.2f}", "state": "",
                            "venue_timestamp": C.ny(now).isoformat(), "updated_at": C.ny(now).isoformat()})
            return {"data": {"quotes": out}, "guide": guide}
        if tool == "get_equity_fundamentals":
            res = []
            aum = {f[0]: f[10] for f in FUNDS}
            for s in inp["symbols"]:
                if s not in self.truth:
                    continue
                res.append({"symbol": s, "market_cap": f"{aum.get(s, 1e8):.6f}", "volume": "1000.000000",
                            "market_date": C.session_before(T) if C.is_session(T) else C.ds(T),
                            "description": "synthetic description"})
            return {"data": {"results": res}, "guide": guide}
        if tool == "get_indexes":
            ids = C.cfg()["rh"]["index_ids"]
            return {"data": {"indexes": [{"id": ids[s], "symbol": s, "name": s, "description": "", "state": "active"}
                                         for s in ids], "restricted": []}, "guide": guide}
        raise ValueError(tool)

    rh_interpolated_last = False

    def _session_frac(self, T, now) -> float:
        o, c = C.open_utc(T), C.close_utc(T)
        return float(min(1.0, max(0.0, (C.utc(now) - o) / (c - o))))

    # ------------------------------------------------------------------ transcripts
    def project(self) -> Path:
        p = self.root / "claude" / "projects" / "proj"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def transcript(self) -> Path:
        return self.project() / "sess-0000.jsonl"

    def answer_plan(self, ctx: C.Ctx, run_id: str, now=None, transcript: Path | None = None, drop=(), error=(),
                    reorder=(), extra_tools=(), subagent=False, inputs_override=None, retry=False) -> Path:
        """Write the plan's calls (or its retry list) into the transcript as the agent would make them."""
        plan = C.read_json(ctx.run_dir(run_id) / "plan.json")
        calls = plan["calls"]
        if retry:
            calls = C.read_json(ctx.run_dir(run_id) / "retry.json", {"calls": []})["calls"]
        t0 = C.utc(now if now is not None else ctx.now()) + pd.Timedelta(seconds=5)
        items = []
        for i, c in enumerate(calls):
            if c["k"] in drop:
                continue
            inp = json.loads(json.dumps(c["input"]))
            if inputs_override and c["k"] in inputs_override:
                inp = inputs_override[c["k"]]
            if c["k"] in reorder and isinstance(inp.get("symbols"), list):
                inp["symbols"] = list(reversed(inp["symbols"]))
            tool = c["tool"].split("__")[-1]
            if c["k"] in error:
                items.append((c["tool"], inp, None, "synthetic tool error"))
                continue
            pay = self.rh_payload(tool, inp, plan["T"], t0)
            items.append((c["tool"], inp, pay, None))
        for name, inp in extra_tools:
            items.append((name, inp, {"data": {"results": []}}, None))
        path = transcript or self.transcript()
        if subagent:
            path = self.project() / "sess-0000" / "subagents" / "agent-sub.jsonl"
        write_records(path, items, t0, self.project() / "sess-0000" / "tool-results")
        return path


def write_test_params(res: Path, synthetic: bool | None = None) -> None:
    """The fake model's parameter files at the frozen names (tests and dry-runs only)."""
    import fyl_fake_model as F
    res.mkdir(parents=True, exist_ok=True)
    F.write_params(str(res / "fy_forecast_tmp"), F.make_test_params(0), synthetic=synthetic)
    for ext_from, name in (("json", "fy_forecast_params_v1.json"), ("npz", "fy_forecast_pools_v1.npz"),
                           ("sha256", "fy_forecast_params_v1.sha256")):
        (res / f"fy_forecast_tmp.{ext_from}").replace(res / name)


def bare_ctx(root, now, **kw) -> C.Ctx:
    """A context on an empty tree under ``root`` (no truth series): for unit tests of single modules."""
    import fyl_fake_model as F
    r = Path(root)
    res = r / "research" / "fy" / "results"
    c = C.Ctx(repo=r, raw=r / "data" / "raw" / "letf", live=r / "data" / "raw" / "letf" / "live",
              out=r / "outputs" / "fy", state_log=res / "live_state_reads.jsonl",
              resolution_log=res / "live_resolution_reads.jsonl", universe_csv=res / "letf_universe.csv",
              costs_csv=res / "letf_costs.csv", members_csv=res / "thesis_flows_members.csv",
              finalists=res / "FINALISTS.json",
              params_paths=(res / "fy_forecast_params_v1.json", res / "fy_forecast_pools_v1.npz",
                            res / "fy_forecast_params_v1.sha256"),
              mode="test", git=False, yahoo=False, yahoo_apply=True,
              now=now if callable(now) else C.Clock(fn=lambda: C.utc(now)), sleep=lambda s: None,
              model=F.model, scoring=F.scoring, workers=1)
    for k, v in kw.items():
        setattr(c, k, v)
    c.live.mkdir(parents=True, exist_ok=True)
    return c


def _parquet_bytes(df: pd.DataFrame) -> bytes:
    import io
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


def _man_rec(p: Path, df: pd.DataFrame) -> dict:
    d = df["date"]
    return {"bytes": p.stat().st_size, "sha256": C.sha256_file(p), "rows": int(len(df)),
            "first": C.ds(d.min()) if len(d) else None, "last": C.ds(d.max()) if len(d) else None}


def _uid(*parts) -> str:
    return str(uuid.UUID(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()))


def write_records(path: Path, items, t0, saved_dir: Path, session_id: str = "00000000-0000-4000-8000-000000000000"
                  ) -> list[str]:
    """Append tool_use / tool_result records in the real JSONL shapes (synthetic ids and values). Large results go
    through the harness's saved-file notice. Returns the tool_use ids."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = []
    t = C.utc(t0)
    with open(path, "a") as fh:
        for j, (name, inp, pay, err) in enumerate(items):
            tid = "toolu_" + hashlib.sha1(f"{path}|{t}|{j}|{name}".encode()).hexdigest()[:24]
            ids.append(tid)
            use = {"parentUuid": _uid(tid, "p"), "isSidechain": False, "type": "assistant", "uuid": _uid(tid, "a"),
                   "timestamp": t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z", "sessionId": session_id,
                   "cwd": "/synthetic", "version": "0.0.0",
                   "message": {"role": "assistant", "type": "message", "model": "synthetic",
                               "content": [{"type": "tool_use", "id": tid, "name": name, "input": inp,
                                            "caller": {"type": "direct"}}]}}
            fh.write(json.dumps(use) + "\n")
            t = t + pd.Timedelta(milliseconds=400)
            block = {"tool_use_id": tid, "type": "tool_result"}
            if err is not None:
                block["content"] = err
                block["is_error"] = True
            elif isinstance(pay, dict) and "__raw__" in pay:      # a verbatim content (fixture envelopes)
                block["content"] = pay["__raw__"]
            else:
                text = json.dumps(pay, separators=(",", ":"))
                if len(text) > CHARS_SAVED:
                    saved_dir.mkdir(parents=True, exist_ok=True)
                    sp = saved_dir / f"mcp-Robinhood-{name.split('__')[-1]}-{tid[-8:]}.txt"
                    sp.write_text(text)
                    block["content"] = (f"Error: result ({len(text):,} characters) exceeds maximum allowed tokens. "
                                        f"Output has been saved to {sp}.\nFormat: JSON with schema: "
                                        "{data: {results: [{...}]}, guide: string}\n")
                else:
                    block["content"] = text
            res = {"parentUuid": use["uuid"], "isSidechain": False, "type": "user", "uuid": _uid(tid, "u"),
                   "timestamp": t.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z", "sessionId": session_id,
                   "cwd": "/synthetic", "version": "0.0.0", "sourceToolAssistantUUID": use["uuid"],
                   "message": {"role": "user", "content": [block]}}
            fh.write(json.dumps(res) + "\n")
            t = t + pd.Timedelta(milliseconds=600)
    touch(path, t)                                   # a synthetic transcript carries synthetic times
    return ids


def touch(path, t) -> None:
    ts = C.utc(t).timestamp()
    os.utime(path, (ts, ts))


# --------------------------------------------------------------------------- the dry-run (fyl_ctl.py dry-run)

def write_real_params(res: Path) -> None:
    """The real model's synthetic parameter file (fy_model.make_test_params) at the frozen names (dry-run only)."""
    import fy_model as M
    p = M.make_test_params(0)
    res.mkdir(parents=True, exist_ok=True)
    M.write_params(p.doc, p.pools, str(res / "fy_forecast_params_v1.json"), str(res / "fy_forecast_pools_v1.npz"),
                   str(res / "fy_forecast_params_v1.sha256"))


def make_ctx_factory(w: World, model: str = "fake", n_paths: int | None = None, workers: int = 1,
                     mode: str = "dryrun"):
    """mk(now) -> a context on the world's tree (fake or real model, path counts, workers)."""
    def mk(now):
        c = w.ctx(now)
        c.mode = mode
        if model == "real":
            import fy_model
            import fy_scoring
            c.model, c.scoring = fy_model, fy_scoring
        if n_paths:
            c.extra["n_paths"] = int(n_paths)
            c.extra["n_degrade"] = max(1, int(n_paths) // 2)
        c.workers = workers
        return c
    return mk


def prepare(root, T: str = "2026-12-18", model: str = "fake", n_paths: int | None = None, workers: int = 1,
            mode: str = "dryrun", seed: int = 7, fund_dists: dict | None = None):
    """A world under ``root`` ready for runs on T: the tree as of the Friday before T's week, the weekly universe
    built on the Saturday, then the tree through T-1. Returns (world, mk)."""
    import fyl_universe as UV
    root = Path(root)
    T = C.ds(T)
    w = World(root, seed=seed, fund_dists=fund_dists)
    sat = pd.Timestamp(T) - pd.Timedelta(days=(pd.Timestamp(T).day_of_week + 2) % 7 or 7)
    fri = C.session_before(C.ds(sat + pd.Timedelta(days=1)))
    w.write_tree(fri, params=False)
    res = root / "research" / "fy" / "results"
    if model == "real":
        write_real_params(res)
    else:
        write_test_params(res)
    mk = make_ctx_factory(w, model, n_paths, workers, mode)
    ctx = mk(C.at_ny(C.ds(sat), "12:45"))
    UV.build(ctx, C.make_run_id(C.ds(sat), "weekly"), C.ds(sat))
    w.write_tree(C.session_before(T), params=False)
    return w, mk


def clone(w: World, root) -> World:
    """The same world (shared truth) on a copy of its tree under ``root``."""
    import copy
    import shutil
    root = Path(root)
    shutil.copytree(w.root, root, dirs_exist_ok=True)
    w2 = copy.copy(w)
    w2.root = root
    return w2


def am(w: World, mk, T: str, start=None, answer=None, finish=None, **answer_kw) -> dict:
    """start, answer and finish an am run (default times 07:31, 07:33, 07:36 ET; ``finish`` starts a running
    clock). Returns {"start": ..., "finish": ..., "ctx": ctx}."""
    out = {}
    ctx = mk(start if start is not None else C.at_ny(T, "07:31"))
    out["start"] = RUN_start(ctx, "am", T)
    out["ctx"] = ctx
    if out["start"]["exit"] == C.DONE and out["start"]["status"] == "go":
        tr = w.answer_plan(ctx, out["start"]["run_id"], now=answer if answer is not None else C.at_ny(T, "07:33"),
                           **answer_kw)
        ctx.now = C.Clock(start=finish if finish is not None else C.at_ny(T, "07:36"))
        out["finish"] = RUN_finish(ctx, "am", T, tr)
    return out


def pm(w: World, mk, T: str, start=None, answer=None, finish=None, **answer_kw) -> dict:
    """start, answer and finish a pm run (default times close-67, close-65 and close-64 minutes)."""
    t0 = C.close_utc(T) - pd.Timedelta(minutes=67)
    out = {}
    ctx = mk(start if start is not None else t0)
    out["start"] = RUN_start(ctx, "pm", T)
    out["ctx"] = ctx
    if out["start"]["exit"] == C.DONE and out["start"]["status"] == "go":
        tr = w.answer_plan(ctx, out["start"]["run_id"],
                           now=answer if answer is not None else t0 + pd.Timedelta(minutes=2), **answer_kw)
        ctx.now = C.Clock(start=finish if finish is not None else t0 + pd.Timedelta(minutes=3))
        out["finish"] = RUN_finish(ctx, "pm", T, tr)
    return out


def RUN_start(ctx, kind, T, rerun=None):
    import fyl_run as RUN
    return RUN.start(ctx, kind, T, rerun=rerun)


def RUN_finish(ctx, kind, T, tr):
    import fyl_run as RUN
    return RUN.finish(ctx, kind, T, tr)


def dry_run(root, kind: str = "pm", T: str = "2026-12-18", model: str = "fake", n_paths: int | None = None,
            workers: int = 1) -> dict:
    """A whole am (and, for kind pm, the pm after it) on a synthetic world under ``root``: no network, no Robinhood,
    no Yahoo, no git. Returns {"world": root, "am_start", "am", "pm_start"?, "pm"?}."""
    T = C.ds(T)
    if not C.is_session(T):
        raise C.FylStop(C.QUIET, f"{T} is not a session")
    w, mk = prepare(root, T, model=model, n_paths=n_paths, workers=workers)
    out = {"world": str(Path(root))}
    a = am(w, mk, T)
    out["am_start"] = a["start"]
    if "finish" in a:
        out["am"] = a["finish"]
    if kind == "pm":
        p = pm(w, mk, T)
        out["pm_start"] = p["start"]
        if "finish" in p:
            out["pm"] = p["finish"]
    return out
