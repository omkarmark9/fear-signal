"""Checks for the supply-chain nowcasts (run: python -m research.edge.tests_supply). Synthetic inputs except the
checks that use the static tables in supply.py and (if present) the git-ignored cache and the validation file.

1. Interval rule: tq() switches from t-scaled to empirical quantiles at MIN_EMPIRICAL; err_draws() reproduces
   tq(); rolling_coverage() of iid normal errors is close to nominal.
2. TrendForce mixture: zero mass follows the Beta(z+1/2, nz+1/2) mean (p0 'hist'), 1/2 under 'jeffreys', none under
   'forced', with common random numbers across modes; non-zero draws are sign-symmetric; tf_history() next/real
   deltas; tf_eval() drops quarters whose outcome is not yet public; tf_regular_firsts() keeps the regular-table
   first prints (all within 10 days of the quarter start) and drops the early 1Q27 releases.
3. Korea ratio estimators are exact on a panel where full/partial ratios and YoY growth are constant (with and
   without the working-day variant when working days are equal); korea_panel(asof) drops MOTIE months released later.
4. TSMC FX (FRED only): quarter average with every business day after the last observation carried at the last
   rate, including days between the last FRED date and the origin. ODM S1/S2 exact on an exactly
   seasonal series with constant growth. Capex run-rate exact on a geometric series; guide-procedure errors; the
   company-specific location (own mean, pooled within-company spread) and the pooled fallback.
5. Ornn: q floor = cross-GPU median and it is applied; month average follows the Polymarket rule (mean of the
   month's daily values, rounded to the cent); Kalman level+AR(1) likelihood prefers the true parameters.
6. Silicon Data: sd_var() uses only intervals <= SD_MAX_GAP days and removes each series' own mean drift;
   drift_rule() carries mult x the trailing slope; sd_series(before) is point in time; c10_events() reads the card
   as both readings at or above the thresholds on the same day and settles it from published readings.
7. Market rule (decision 2): book_mid() gives the midpoint only with both sides, spread <= 0.10 and liquidity
   >= $500, else NaN with the reason (no_book, one_sided, crossed, wide_spread, thin_liq); a last trade or displayed
   price is never used. pm_quote() also blanks quotes fetched after the run or the origin's NY date, stale quotes
   (> 6 h) and back-dated replays, and keeps bid/ask/last/liquidity in detail; kalshi_quote() follows the same rule.
   Silicon Data page table. Meta files: a failed fetch attempt does not move fetched_utc. KCS release schedule.
8. Rows: schema; horizon = sessions after the base session (t0: the session before the origin for am, the origin
   for pm), 0 when exit_day = base; forecasts whose exit_day is before the information date are not written, those
   resolving on it are exit_day_reached;no_score unless released after the US close; exit_est; gap = model - market;
   probabilities clipped to [0.02, 0.98] unless decided; decided and benchmark rows are no_score; a back-dated run
   has no market values and is no_score. C2 rows: first prints are observed records (no_score), the table and
   kill-test events are forecasts with the p0 sensitivity (never decided before their exit); NAND rows are not
   tagged c2.
9. Validation file (if present): built by this exact supply.py, and the production drift multipliers are the
   argmins of its per-family CRPS check.
10. CLI smoke run from the cache (skipped if the cache is absent): schema, probabilities in [0.02, 0.98] unless
   decided, monotone quantiles, every probability row names its event, no do_not_trade / decided / benchmark row
   without no_score, every market value from a midpoint quote, horizons counted from the am base session, Ornn B200
   flagged undercovered, manifest written, runtime < 180 s; a second run at origin 2026-12-15 (after ORCL's 12-14
   report) has no ORCL capex rows and no forecast past its exit.
"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import supply as S


def test_interval_rule():
    rng = np.random.default_rng(1)
    e = rng.normal(0.1, 0.2, 12)
    q = S.tq(e)
    m, s = e.mean(), e.std(ddof=1) * np.sqrt(1 + 1 / 12)
    from scipy import stats
    assert np.allclose(q, m + stats.t.ppf(S.QS, 11) * s), q
    big = rng.normal(0, 1, 400)
    assert np.allclose(S.tq(big), np.quantile(big, S.QS))
    d = S.err_draws(e, 200_000, np.random.default_rng(2))
    assert np.allclose(np.quantile(d, S.QS), q, atol=0.01), (np.quantile(d, S.QS), q)
    d2 = S.err_draws(big, 200_000, np.random.default_rng(3))
    assert np.allclose(np.quantile(d2, [0.05, 0.5, 0.95]), np.quantile(big, [0.05, 0.5, 0.95]), atol=0.12)
    cov = S.rolling_coverage(rng.normal(0, 1, 600), 30)
    assert abs(cov["cov50"] - 0.5) < 0.07 and abs(cov["cov90"] - 0.9) < 0.04, cov
    return {"tq_n12": np.round(q, 3).tolist(), "cov50": round(cov["cov50"], 3), "cov90": round(cov["cov90"], 3)}


def test_tf_mixture():
    same = [0, 0, 0, 5, -10]
    pool = same + [20, 0, 35]
    d = S.tf_mixture_draws(same, pool, 200_000, np.random.default_rng(4))
    p0 = np.mean(d == 0)
    assert abs(p0 - 3.5 / 6) < 0.01, p0                   # Beta(3.5, 2.5) mean
    nz = d[d != 0]
    assert abs(np.mean(nz > 0) - 0.5) < 0.01 and abs(np.mean(nz)) < 0.03 * np.mean(np.abs(nz))
    assert np.all(S.tf_mixture_draws([0, 0], [0, 0], 1000) == 0)
    dj = S.tf_mixture_draws(same, pool, 200_000, np.random.default_rng(4), p0="jeffreys")
    dfc = S.tf_mixture_draws(same, pool, 200_000, np.random.default_rng(4), p0="forced")
    assert abs(np.mean(dj == 0) - 0.5) < 0.01 and np.mean(dfc == 0) == 0.0
    nzj = dj != 0
    assert np.allclose(dj[nzj], dfc[nzj]) and np.allclose(d[d != 0], dfc[d != 0])     # common random numbers
    t = pd.DataFrame([("DRAM", "1Q30", "2030-01-01", 0, 10, "first", ""), ("DRAM", "1Q30", "2030-02-01", 10, 20, "rev", ""),
                      ("DRAM", "1Q30", "2030-03-30", 20, 30, "real", ""), ("DRAM", "2Q30", "2030-03-30", 5, 10, "first", "")],
                     columns=["product", "quarter", "pub", "lo", "hi", "kind", "url"])
    t["pub"] = pd.to_datetime(t["pub"])
    t["mid"] = (t["lo"] + t["hi"]) / 2
    h = S.tf_history(t)
    r = h.set_index("quarter")
    assert r.loc["1Q30", "next_delta"] == 10 and r.loc["1Q30", "real_delta"] == 20
    assert r.loc["2Q30", "next_delta"] == 0 and np.isnan(r.loc["2Q30", "real_delta"])
    # the real C2 history: the unresolved 1Q27 rows must not enter the evaluation
    hist = S.tf_history(S.tf_table())
    ev = S.tf_eval(hist, "next", pd.Timestamp("2026-12-11"))
    assert all(rec["quarter"] != "1Q27" for rec in ev.get("records", []))
    tt = S.tf_table()
    regs = {pr: S.tf_regular_firsts(tt, pr, upto=pd.Timestamp("2026-12-31")) for pr in ("DRAM", "NAND")}
    firsts = tt[tt["kind"] == "first"]
    for pr, r in regs.items():
        assert "1Q27" not in set(r["quarter"]) and r["offset_days"].abs().max() <= 10
        assert len(r) == len(firsts[(firsts["product"] == pr) & (firsts["quarter"] != "1Q27")])
    return {"p0": round(float(p0), 4), "p0_jeffreys": round(float(np.mean(dj == 0)), 4), "tf_eval_next_n": ev.get("n"),
            "regular_first_offsets": {pr: r["offset_days"].tolist() for pr, r in regs.items()}}


def test_korea_ratio():
    months = [str(p) for p in pd.period_range("2024-01", "2026-12", freq="M")]
    rows = []
    for i, m in enumerate(months):
        F = 10000 * 1.02 ** i               # full month grows 2%/month -> YoY = 1.02**12 - 1
        rows.append(dict(month=m, p10=F * 0.30, g10=(1.02 ** 12 - 1) * 100, F=F, gF=(1.02 ** 12 - 1) * 100,
                         relF=str((pd.Period(m, freq="M") + 1).to_timestamp().date())))
    pan = pd.DataFrame(rows).set_index("month")
    f = S.korea_forecast(pan, "2026-06", 10)
    true = np.log(1.02 ** 12)
    assert abs(f["k1"] - true) < 1e-9 and abs(f["k2"] - true) < 1e-9 and abs(f["k"] - true) < 1e-9, f
    e = S.korea_errors(pan, 10)
    assert len(e) > 20 and np.nanmax(np.abs(e["e"])) < 1e-9
    pan_w = pan.assign(wc10=8.0, wl10=8.0, wF=22.0, wFl=22.0)
    fw = S.korea_forecast(pan_w, "2026-06", 10, wd=True)
    assert abs(fw["k"] - true) < 1e-9, fw                       # equal working days: the variant changes nothing
    pan_w.loc["2026-06", "wc10"] = 9.0                            # one more working day this year in the window
    fw2 = S.korea_forecast(pan_w, "2026-06", 10, wd=True)
    assert abs(fw2["k1"] - (true - np.log(9.0 / 8.0))) < 1e-9
    empty = {k: pd.DataFrame() for k in ("partial", "prelim", "final", "final_yoy")}
    p_early = S.korea_panel(empty, asof=pd.Timestamp("2026-11-30"))
    p_late = S.korea_panel(empty, asof=pd.Timestamp("2026-12-01"))
    assert "2026-11" not in p_early.index and "2026-11" in p_late.index and "2026-10" in p_early.index
    return {"k": round(f["k"], 6), "n_err": int(e["e"].notna().sum()), "wd_k1_shift": round(fw2["k1"] - true, 6)}


def test_tsmc_odm_capex():
    fx = pd.Series(30.0, index=pd.bdate_range("2030-10-01", "2030-11-15"))
    fx.iloc[-5:] = 32.0
    q = pd.Period("2030Q4", freq="Q")
    est = S.fx_quarter_estimate(fx, q, pd.Timestamp("2030-11-16"))
    days = pd.bdate_range(q.start_time, q.end_time)
    rest = len(days[days >= pd.Timestamp("2030-11-16")])
    want = (fx.sum() + rest * 32.0) / (len(fx) + rest)
    assert abs(est - want) < 1e-12
    assert np.isnan(S.fx_quarter_estimate(pd.Series(dtype=float), q, pd.Timestamp("2030-11-16")))
    fx2 = fx[fx.index <= pd.Timestamp("2030-11-12")]                 # FRED lags: last value 11-12, origin 11-16
    est2 = S.fx_quarter_estimate(fx2, q, pd.Timestamp("2030-11-16"))
    rest2 = len(days[days > pd.Timestamp("2030-11-12")])
    assert abs(est2 - (fx2.sum() + rest2 * fx2.iloc[-1]) / (len(fx2) + rest2)) < 1e-12
    # ODM: exact seasonality x constant growth -> S1 and S2 equal the truth
    idx = pd.period_range("2015-01", "2026-11", freq="M")
    seas = np.array([1.0, 0.9, 1.1, 1.0, 1.05, 1.2, 1.0, 1.0, 1.15, 1.05, 1.1, 1.3])
    x = pd.Series([100 * 1.01 ** i * seas[p.month - 1] for i, p in enumerate(idx)], index=idx)
    f = S.odm_forecast(x, pd.Period("2026-12", freq="M"))
    truth = np.log(100 * 1.01 ** len(idx) * seas[11])
    assert abs(f["S1"] - truth) < 1e-9 and abs(f["S2"] - truth) < 1e-9
    # capex run-rate on a geometric series
    ends = pd.date_range("2023-03-31", periods=12, freq="QE")
    c = pd.DataFrame({"end": ends, "val": 10 * 1.1 ** np.arange(12), "filed": ends + pd.Timedelta(days=30)})
    f2 = S.capex_forecast(c, pd.Timestamp("2026-03-31"))
    assert abs(f2["point"] - 10 * 1.1 ** 12) < 1e-9
    ge = S.capex_guide_errors(upto=S.FIT_END)
    assert len(ge) == len(S.CAPEX_GUIDE_HIST) and (pd.to_datetime(ge["pub"]) <= S.FIT_END).all()
    r = ge.iloc[0]
    assert abs(r["e"] - np.log(r["actual_q4"] / (r["guide_mid"] - r["nine"]))) < 1e-12
    # company-specific location: own mean; spread = within-company residuals pooled (df = n - companies)
    from scipy import stats
    syn = pd.DataFrame({"tkr": ["A"] * 4 + ["B"] * 2, "e": [0.0, 0.1, -0.1, 0.0, 0.2, 0.3],
                        "pub": pd.date_range("2020-01-31", periods=6, freq="YE").astype(str)})
    loc, sc, dfree, n_own, sw = S._guide_own(syn, "B")
    want_sw = np.sqrt((0.02 + 0.005) / 4)
    assert abs(loc - 0.25) < 1e-12 and dfree == 4 and n_own == 2 and abs(sw - want_sw) < 1e-12
    assert abs(sc - want_sw * np.sqrt(1.5)) < 1e-12 and S._guide_own(syn, "C") is None
    dB, iB = S.capex_guide_draws(syn, "B", 200_000, np.random.default_rng(9))
    assert iB["method"] == "own_location"
    assert abs(np.quantile(dB, 0.95) - (0.25 + stats.t.ppf(0.95, 4) * sc)) < 0.01
    dC, iC = S.capex_guide_draws(syn, "C", 200_000, np.random.default_rng(9))
    assert iC["method"] == "pooled" and np.allclose(np.quantile(dC, S.QS), S.tq(syn["e"]), atol=0.01)
    cc = S.capex_guide_coverage(syn, 3)
    assert cc["n_checked"] == 3 and cc["n_own_rule_used"] == 1      # only the 4th A error has >= 2 own predecessors
    gA = S._guide_own(ge, "AMZN")
    return {"fx_q": round(est, 4), "capex_guide_n": int(len(ge)), "capex_guide_rmse": round(float(np.sqrt(np.mean(ge["e"] ** 2))), 4),
            "amzn_own_location": round(gA[0], 4) if gA else None}


def test_ornn():
    params = {"A": {"q": 1e-6}, "B": {"q": 4e-5}, "C": {"q": 1e-5}}
    assert S.ornn_q_floor(params) == 1e-5
    rng = np.random.default_rng(6)
    n = 140
    lev = np.log(2.0) + np.cumsum(0.001 + 0.004 * rng.standard_normal(n))
    u = np.zeros(n)
    for t in range(1, n):
        u[t] = 0.6 * u[t - 1] + 0.01 * rng.standard_normal()
    y = lev + u
    ll_true = S._ll_kalman(y, 0.001, 0.004 ** 2, 0.01 ** 2, 0.6)[0]
    ll_bad = S._ll_kalman(y, 0.001, 0.02 ** 2, 0.001 ** 2, 0.0)[0]
    assert ll_true > ll_bad
    dates = pd.date_range("2030-01-01", periods=n, freq="D")
    df_g = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "value": np.exp(y)})
    pr = dict(mu=0.001, mu_sd=0.0005, q=1e-7, w=1e-4, phi=0.6, n_fit=n)
    _, paths, info = S.ornn_sim(df_g, dates[-1], dates[-1], dates[-1] + pd.Timedelta(days=10), n=500,
                                rng=np.random.default_rng(7), q_floor=1e-5, params=pr)
    assert info["q"] == 1e-5 and info["q_mle"] == 1e-7 and paths.shape == (500, 10)
    # month average: 3 known days in the month + simulated rest, rounded to the cent
    known = pd.DataFrame({"date": ["2030-06-28", "2030-06-29", "2030-06-30", "2030-07-01"], "value": [1.0, 2.0, 3.0, 9.0]})
    sim_dates = pd.date_range("2030-07-02", "2030-07-03", freq="D")
    p = np.array([[1.234, 1.0], [2.0, 2.0]])
    avg = S.month_average_draws(known, pd.Period("2030-07", freq="M"), sim_dates, p)
    assert np.allclose(avg, np.round([(9 + 1.234 + 1.0) / 3, (9 + 4.0) / 3], 2))
    avg6 = S.month_average_draws(known, pd.Period("2030-06", freq="M"), sim_dates, p)
    assert np.allclose(avg6, 2.0)
    return {"ll_true_minus_bad": round(ll_true - ll_bad, 2), "avg_jul": avg.tolist()}


def test_parsers():
    ev = {"id": 1, "markets": [
        {"groupItemTitle": "$3.00", "question": "Will it be above $3.00?", "bestBid": 0.40, "bestAsk": 0.46,
         "lastTradePrice": 0.5, "outcomePrices": "[\"0.43\", \"0.57\"]", "liquidity": "5000", "closed": False},
        {"groupItemTitle": "$2.50", "question": "Will it be above $2.50?", "bestBid": 0.50, "bestAsk": 0.90,
         "lastTradePrice": 0.71, "outcomePrices": "[\"0.7\", \"0.3\"]", "liquidity": "10", "closed": False},
        {"groupItemTitle": "$3.50", "question": "Will it be above $3.50?", "bestBid": 0.29, "bestAsk": 0.62,
         "lastTradePrice": 0.26, "outcomePrices": "[\"0.455\", \"0.545\"]", "liquidity": "234", "closed": False},
        {"groupItemTitle": "$4.00", "question": "Will it be above $4.00?", "bestBid": 0.26, "bestAsk": 0.91,
         "outcomePrices": "[\"0.585\", \"0.415\"]", "liquidity": "157", "closed": False},
        {"groupItemTitle": "$4.50", "question": "Will it be above $4.50?", "outcomePrices": "[\"0.1\", \"0.9\"]",
         "closed": False},
        {"groupItemTitle": "below $2", "question": "Will it be below $2.00?", "closed": False}]}
    ev["markets"].append({"groupItemTitle": "$5.00", "question": "Will it be above $5.00?", "bestBid": 0.20,
                          "bestAsk": 0.24, "lastTradePrice": 0.3, "liquidity": "400", "closed": False})
    ev["markets"].append({"groupItemTitle": "$5.50", "question": "Will it be above $5.50?", "bestBid": 0.20,
                          "lastTradePrice": 0.3, "liquidity": "9000", "closed": False})
    lad = S.poly_ladder(ev)
    by = {r["strike"]: r for r in lad}
    assert sorted(by) == [2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5]
    assert abs(by[3.0]["p"] - 0.43) < 1e-12 and by[3.0]["rule"] == "mid"            # tight, liquid book: midpoint
    assert np.isnan(by[2.5]["p"]) and by[2.5]["rule"] == "wide_spread"              # wide book: no value (last unused)
    assert np.isnan(by[3.5]["p"]) and by[3.5]["rule"] == "wide_spread"              # AMZN 240 case: no last_clipped
    assert np.isnan(by[4.0]["p"]) and by[4.0]["rule"] == "wide_spread"
    assert np.isnan(by[4.5]["p"]) and by[4.5]["rule"] == "no_book"                  # no quotes: no displayed price
    assert np.isnan(by[5.0]["p"]) and by[5.0]["rule"] == "thin_liq"                 # tight but liquidity 400 < 500
    assert np.isnan(by[5.5]["p"]) and by[5.5]["rule"] == "one_sided"
    assert S.book_mid(0.40, 0.50, 500, 500) == (0.45, "mid")                         # spread 0.10 and $500: allowed
    assert S.book_mid(0.5, 0.4)[1] == "crossed" and S.book_mid(0.0, 1.0)[1] == "no_book"
    o = pd.Timestamp("2026-12-11")
    at = pd.Timestamp("2026-12-11T07:00:00Z")
    v, fl, det = S.pm_quote(by[3.0], "2026-12-11T03:39:02Z", o, at)   # 22:39 ET on 12-10: before the origin date
    assert abs(v - 0.43) < 1e-12 and "pm_rule=mid" in fl and not any(f.startswith("pm_blank") for f in fl)
    assert "pm_liq=5000" in fl and "bid 0.4" in det and "ask 0.46" in det and "last 0.5" in det and "$5,000" in det
    v2, fl2, _ = S.pm_quote(by[3.0], "2026-12-12T06:00:00Z", o, at)   # fetched after the origin's NY date / the run
    assert np.isnan(v2) and "pm_after_origin" in fl2 and "pm_blank=after_origin" in fl2
    v3, fl3, _ = S.pm_quote(by[2.5], None, o, at)
    assert np.isnan(v3) and "pm_fetch_time_unknown" in fl3 and "pm_blank=wide_spread+fetch_time_unknown" in fl3
    v4, fl4, _ = S.pm_quote(by[3.0], "2026-12-10T20:00:00Z", o, at)   # 11 h old at the run: stale
    assert np.isnan(v4) and "pm_stale=11h" in fl4 and "pm_blank=stale" in fl4
    v5, fl5, d5 = S.pm_quote(by[3.0], "2026-12-11T03:39:02Z", o, at, backdated=True)
    assert np.isnan(v5) and "pm_blank=backdated_replay" in fl5 and "market blank" in d5
    v6, fl6, _ = S.pm_quote(by[5.0], "2026-12-11T03:39:02Z", o, at)
    assert np.isnan(v6) and "pm_blank=thin_liq" in fl6
    # a quote refreshed during a live run (after the run started) is used: the default judges it at reading time
    today = pd.Timestamp.now(tz=S.NY).tz_localize(None).normalize()
    R0 = S.Rows(today, "x", "t")
    v7, fl7, _ = S.pm_quote(by[3.0], S.utc_now(), today, R0.asof_utc, R0.backdated)
    assert abs(v7 - 0.43) < 1e-12 and not any(f.startswith("pm_blank") for f in fl7), fl7
    # Kalshi: same rule (cents), liquidity gate, fetch-time gate
    km = {"yes_bid": 40, "yes_ask": 46, "liquidity": 120000, "open_interest": 10}
    kv, kfl, _ = S.kalshi_quote(km, "2026-12-11T03:39:02Z", o, at)
    assert abs(kv - 0.43) < 1e-12 and "kalshi_rule=mid" in kfl
    kv2, kfl2, _ = S.kalshi_quote(dict(km, yes_ask=60), "2026-12-11T03:39:02Z", o, at)
    assert np.isnan(kv2) and "pm_blank=wide_spread" in kfl2
    kv3, kfl3, _ = S.kalshi_quote(dict(km, liquidity=20000), "2026-12-11T03:39:02Z", o, at)
    assert np.isnan(kv3) and "pm_blank=thin_liq" in kfl3
    kv4, kfl4, _ = S.kalshi_quote(km, None, o, at)
    assert np.isnan(kv4) and "kalshi_fetch_time_unknown" in kfl4
    # meta files: a failed attempt records the attempt but does not move fetched_utc; KCS schedule
    with tempfile.TemporaryDirectory() as td:
        fn = Path(td) / "x.csv"
        S._mark_attempt(fn, True, source="t")
        m1 = S._read_meta(fn)
        time.sleep(1.1)
        S._mark_attempt(fn, False)
        m2 = S._read_meta(fn)
        assert m2["fetched_utc"] == m1["fetched_utc"] and m2["last_attempt_utc"] > m1["last_attempt_utc"]
        assert m2["last_attempt_ok"] is False and S._attempt_age_hours(fn) < S.RETRY_H
    assert S.kcs_last_due(pd.Timestamp("2026-12-14")) == pd.Timestamp("2026-12-11")
    assert S.kcs_last_due(pd.Timestamp("2026-11-16")) == pd.Timestamp("2026-11-16")   # 11-15 is a Sunday
    assert S.kcs_last_due(pd.Timestamp("2026-12-21")) == pd.Timestamp("2026-12-21")
    h = ('<p class="x">As of December 10, 2026</p><table><caption class="c">H100 rental price trend (30 days)</caption>'
         '<tr><th scope="row">Dec 9, 2026</th><td>3.18</td></tr><tr><th scope="row">Dec 10, 2026</th><td>3.19</td></tr></table>')
    rows, asof = S._sd_parse(h)
    assert rows == [("2026-12-09", 3.18), ("2026-12-10", 3.19)] and asof == "2026-12-10"
    return {"ladder": [(r["strike"], None if np.isnan(r["p"]) else r["p"], r["rule"]) for r in lad], "sd_rows": len(rows)}


def test_horizon_and_exits():
    o = pd.Timestamp("2026-12-11")
    now = pd.Timestamp("2026-12-11 06:35")
    assert S.base_session("am", o, now) == pd.Timestamp("2026-12-10")
    assert S.base_session("pm", o, now) == pd.Timestamp("2026-12-11")
    assert S.base_session("am", pd.Timestamp("2026-12-14"), pd.Timestamp("2026-12-14 06:35")) == pd.Timestamp("2026-12-11")
    assert S.base_session("am", o, pd.Timestamp("2026-12-11 17:00")) == o              # after 16:30: that session
    ra = S.Rows(o, "x", "t", base=S.base_session("am", o, now), now_ny=now)
    rp = S.Rows(o, "x", "t", base=S.base_session("pm", o, now), now_ny=now)
    for R in (ra, rp):
        R.add("s", "k", "p", 0.4, "prob", "e", S._exit("tf_table"), note="event: x")
        R.add("s", "k", "past", 0.4, "prob", "e", "2026-12-10", note="event: x")            # exit passed: not written
        R.add("s", "k", "rec", 5.5, "pct", "observed", "2026-11-27", flags=["observed_provisional", S.NO_SCORE])
        R.add("s", "orcl", "today_after_close", 0.4, "prob", "e", S._exit("capex_ORCL"), note="event: x")
    tf = S.sessions_between(pd.Timestamp("2026-12-10"), pd.Timestamp("2027-01-15"))
    a = {r["event"]: r for r in ra.rows}
    b = {r["event"]: r for r in rp.rows}
    assert "past" not in a and "past" not in b and ra.dropped == ["k/past@2026-12-10"]
    assert a["p"]["horizon_sessions"] == tf and b["p"]["horizon_sessions"] == tf - 1
    assert a["p"]["base_session"] == "2026-12-10" and a["p"]["info_date"] == "2026-12-11"
    assert "exit_est" in a["p"]["flags"].split(";") and "no_score" not in a["p"]["flags"].split(";")
    assert a["rec"]["horizon_sessions"] is None and "observed_provisional" in a["rec"]["flags"]
    assert a["today_after_close"]["horizon_sessions"] == S.sessions_between(pd.Timestamp("2026-12-10"),
                                                                            pd.Timestamp("2026-12-14"))
    # ORCL reports after the close on 12-14: a 12-14 run still forecasts it (am horizon 1, pm 0), a 12-15 run does not
    o14 = pd.Timestamp("2026-12-14")
    for run, hh in (("am", 1), ("pm", 0)):
        R = S.Rows(o14, "x", "t", base=S.base_session(run, o14, pd.Timestamp("2026-12-14 06:35")),
                   now_ny=pd.Timestamp("2026-12-14 06:35"))
        R.add("s", "orcl", "p", 0.4, "prob", "e", S._exit("capex_ORCL"), note="event: x")
        assert R.rows[0]["horizon_sessions"] == hh and "no_score" not in R.rows[0]["flags"]
    R = S.Rows(pd.Timestamp("2026-12-15"), "x", "t", base=pd.Timestamp("2026-12-14"), now_ny=pd.Timestamp("2026-12-15"))
    R.add("s", "orcl", "p", 0.4, "prob", "e", S._exit("capex_ORCL"), note="event: x")
    assert not R.rows
    # an Asian release on the run's own date may already be out: written but not scored
    o8 = pd.Timestamp("2027-01-08")
    R = S.Rows(o8, "x", "t", base=pd.Timestamp("2027-01-07"), now_ny=pd.Timestamp("2027-01-08 06:35"))
    R.add("s", "tsmc", "p", 0.4, "prob", "e", S._exit("tsmc_dec"), note="event: x")
    f = R.rows[0]["flags"].split(";")
    assert "exit_day_reached" in f and "no_score" in f and R.rows[0]["horizon_sessions"] == 1
    # a back-dated run is a replay: no market values, no_score
    R = S.Rows(pd.Timestamp("2026-12-10"), "x", "t", base=pd.Timestamp("2026-12-09"), now_ny=now)
    R.add("s", "k", "p", 0.4, "prob", "e", S._exit("tf_table"), market=0.3, note="event: x")
    f = R.rows[0]["flags"].split(";")
    assert R.backdated and R.rows[0]["market"] is None and "backdated_replay" in f and "no_score" in f
    return {"am_tf_table_h": tf, "pm_tf_table_h": tf - 1}


def test_rows_and_c2():
    R = S.Rows(pd.Timestamp("2026-12-11"), "2026-12-11 06:00", "test", now_ny=pd.Timestamp("2026-12-11 06:00"))
    R.add("s", "k", "e0", 0.3, "prob", "eng", "2026-12-01", market=0.25, note="event: x")    # exit passed: dropped
    R.add("s", "k", "e1", 0.3, "prob", "eng", "2027-01-15", market=0.25, note="event: x")
    R.add("s", "k", "e2", 0.3, "prob", "eng", "2027-01-15", horizon=23)
    R.dist("s", "k2", np.arange(100.0), "level", "eng", "2027-01-15")
    R.add("s", "k4", "bench", 50.0, "usd_bn", "eng", "2027-01-15", flags=["benchmark_only"])
    df = pd.DataFrame(R.rows)
    assert list(df.columns) == S.COLUMNS and R.dropped == ["k/e0@2026-12-01"]
    assert R.rows[0]["event"] == "e1" and abs(R.rows[0]["gap"] - 0.05) < 1e-12
    assert R.rows[0]["horizon_sessions"] == S.sessions_between(pd.Timestamp("2026-12-11"), pd.Timestamp("2027-01-15"))
    assert R.rows[1]["horizon_sessions"] == 23 and R.rows[1]["gap"] is None
    assert "no_score" in R.rows[-1]["flags"].split(";")
    assert list(df[df["key"] == "k2"]["event"]) == ["point", "q05", "q25", "q50", "q75", "q95"]
    # probabilities: clipped to P_CLIP unless decided; the raw value stays in a flag
    R.add("s", "k3", "hi", 0.9991, "prob", "eng", "2027-01-15", horizon=1)
    R.add("s", "k3", "lo", 0.0, "prob", "eng", "2027-01-15", horizon=1)
    R.add("s", "k3", "dec", 1.0, "prob", "eng", "2027-01-15", horizon=1, decided=True)
    R.add("s", "k3", "lvl", 1234.0, "level", "eng", "2027-01-15", horizon=1)
    r3 = {r["event"]: r for r in R.rows if r["key"] == "k3"}
    assert r3["hi"]["model"] == S.P_CLIP[1] and "p_clipped_raw=0.9991" in r3["hi"]["flags"]
    assert r3["lo"]["model"] == S.P_CLIP[0] and "p_clipped_raw=0" in r3["lo"]["flags"]
    assert r3["dec"]["model"] == 1.0 and r3["dec"]["flags"] == "decided;no_score" and r3["lvl"]["model"] == 1234.0
    R2 = S.Rows(pd.Timestamp("2026-12-11"), "2026-12-11 06:00", "test", base=pd.Timestamp("2026-12-10"),
                now_ny=pd.Timestamp("2026-12-11 06:00"))
    S.build_memory(R2, pd.Timestamp("2026-12-11"), {})
    d2 = pd.DataFrame(R2.rows)
    m = d2.set_index(["key", "event"])["model"]
    fl = d2.set_index(["key", "event"])["flags"]
    ex = d2.set_index(["key", "event"])["exit_day"]
    # first prints: observed records, never scored
    assert m[("tf_dram_1q27_first", "observed_midpoint_pct")] == 5.5 and m[("tf_dram_1q27_first", "observed_mid_le_0")] == 0.0
    assert m[("tf_dram_1q27_first", "observed_mid_ge_10")] == 0.0
    assert m[("tf_nand_1q27_first", "observed_midpoint_pct")] == -2.5 and m[("tf_nand_1q27_first", "observed_mid_le_0")] == 1.0
    first = d2[d2["key"].str.endswith("_first")]
    assert first["flags"].str.contains("no_score").all() and first["flags"].str.contains("observed_provisional").all()
    assert (first["unit"] != "prob").all() and first["note"].str.startswith("OBSERVED").all()
    # forecasts: the regular table (grades C2) and the kill-test time; one exit date per event
    for prod in ("dram", "nand"):
        assert ex[(f"tf_{prod}_1q27_table", "p_mid_le_0")] == S.RELEASE["tf_table"][0]
        assert ex[(f"tf_{prod}_1q27_kill", "p_mid_le_0")] == S.RELEASE["tf_kill"][0]
        for k in ("table", "kill"):
            f_ = fl[(f"tf_{prod}_1q27_{k}", "p_mid_le_0")]
            assert "reference_class_mismatch" in f_ and "p0_sens=forced:" in f_ and "/hist:" in f_
    c2 = d2[d2["flags"].str.split(";").apply(lambda x: "c2" in x)]
    assert set(c2["key"]) == {"tf_dram_1q27_first", "tf_dram_1q27_table"}
    assert "nand_kill" in fl[("tf_nand_1q27_first", "observed_mid_le_0")].split(";")
    assert not d2[d2["unit"] == "prob"]["flags"].str.split(";").apply(lambda x: "decided" in x).any()
    fixr = d2[d2["key"].str.startswith("fix_")]
    assert len(fixr) and fixr["flags"].str.split(";").apply(lambda x: "no_score" in x).all()
    p_nand = m[("tf_nand_1q27_table", "p_mid_le_0")]
    sens = dict(x.split(":") for x in fl[("tf_nand_1q27_table", "p_mid_le_0")].split("p0_sens=")[1].split(";")[0].split("/"))
    assert float(sens["forced"]) < p_nand < float(sens["hist"])           # Jeffreys p0 sits between the two
    return {"mem_rows": len(R2.rows), "dram_table_p_le0": round(float(m[("tf_dram_1q27_table", "p_mid_le_0")]), 3),
            "dram_table_p_ge10": round(float(m[("tf_dram_1q27_table", "p_mid_ge_10")]), 3),
            "nand_table_p_le0": round(float(p_nand), 3), "nand_kill_p_le0": round(float(m[("tf_nand_1q27_kill", "p_mid_le_0")]), 3)}


def test_silicon_data():
    # sd_var: intervals > SD_MAX_GAP days are left out; each series' own mean drift is removed
    rng = np.random.default_rng(11)
    days = np.r_[0, 196, np.arange(197, 260, 3)]                        # one 196-day gap, then 3-day steps
    sig, mu = 0.01, 0.004
    lv = np.zeros(len(days))
    for i in range(1, len(days)):
        dt = days[i] - days[i - 1]
        lv[i] = lv[i - 1] + mu * dt + sig * np.sqrt(dt) * rng.standard_normal()
    lv[0] += 0.5                                                         # a large move across the long gap only
    idx = pd.Timestamp("2030-01-01") + pd.to_timedelta(days, unit="D")
    var, dfree, n_int = S.sd_var(idx, lv)
    assert n_int == len(days) - 2 and dfree == n_int - 1                 # the 196-day interval is excluded
    assert 0.5 * sig ** 2 < var < 2.0 * sig ** 2, np.sqrt(var)
    var2, _, _ = S.sd_var(idx, lv + 0.05 * (days - days[0]))             # add a constant drift: variance unchanged
    assert abs(var2 - var) < 1e-12
    # sd_jitter: alternating 1-day changes have lag-1 autocorrelation -1; the 1-day sd is that of the changes
    jd = pd.date_range("2030-01-01", periods=9, freq="D")
    jl = np.cumsum(np.r_[0.0, np.tile([0.02, -0.01], 4)])
    jt = S.sd_jitter(jd, jl)
    assert jt["n_1day"] == 8 and jt["n_pairs"] == 7 and abs(jt["lag1_autocorr"] + 1.0) < 1e-9
    assert abs(jt["sd_1day"] - np.std(np.tile([0.02, -0.01], 4), ddof=1)) < 1e-12
    # drift rule: mult x the trailing OLS slope, sd |mult x slope|
    dd = pd.Series(pd.date_range("2030-01-01", periods=40, freq="D"))
    ll = pd.Series(0.002 * np.arange(40))
    assert abs(S.trailing_slope(dd, ll, dd.iloc[-1]) - 0.002) < 1e-12
    assert S.drift_rule(dd, ll, dd.iloc[-1], mult=0.0) == (0.0, 0.0)
    mu5, sd5 = S.drift_rule(dd, ll, dd.iloc[-1], mult=0.5)
    assert abs(mu5 - 0.001) < 1e-12 and abs(sd5 - 0.001) < 1e-12
    # point in time: readings dated on/after `before` are dropped
    sd = pd.DataFrame({"gpu": "x900", "date": ["2030-01-01", "2030-01-02", "2030-01-03"], "value": [3.0, 3.1, 3.2]})
    s = S.sd_series(sd, "x900", before=pd.Timestamp("2030-01-03"))
    assert list(s.index.strftime("%Y-%m-%d")) == ["2030-01-01", "2030-01-02"]
    # C10 events on hand-made paths: same-day reading of the card, 'each', and settlement by published readings
    dates = pd.date_range("2026-12-11", "2027-01-15", freq="D")
    k = len(dates)
    b = np.full((3, k), 7.0)
    h = np.full((3, k), 3.0)
    b[0, 5], h[0, 5] = 7.6, 3.3                                           # path 0: both on day 5
    b[1, 5], h[1, 9] = 7.6, 3.3                                           # path 1: on different days
    sb = pd.Series([7.68], index=[pd.Timestamp("2026-12-10")])
    sh = pd.Series([3.19], index=[pd.Timestamp("2026-12-10")])
    sims = {"b200": (dates, b, 7.68, {"series": sb}), "h100": (dates, h, 3.19, {"series": sh})}
    ev = S.c10_events(sims, pd.Timestamp("2026-12-11"))
    assert abs(ev["same_day"] - 1 / 3) < 1e-12 and not ev["same_day_decided"]
    assert abs(ev["each"] - 2 / 3) < 1e-12 and ev["both_on"] == 0.0     # B200 >= 7.50 on 12-10 already counts
    sh2 = pd.Series([3.30], index=[pd.Timestamp("2026-12-10")])
    sims2 = {"b200": sims["b200"], "h100": (dates, h, 3.30, {"series": sh2})}
    ev2 = S.c10_events(sims2, pd.Timestamp("2026-12-11"))
    assert ev2["same_day_decided"] and ev2["same_day"] == 1.0 and ev2["each_decided"]
    return {"sd_day": round(float(np.sqrt(var)), 4), "df": dfree, "c10_same_day": round(ev["same_day"], 3)}


def test_validation_file():
    if not S.VALID.exists():
        return "skipped: no validation file"
    v = json.loads(S.VALID.read_text())
    sha = S._code_state()["supply_py_sha256"]
    assert (v.get("code") or {}).get("supply_py_sha256") == sha, "validation file is stale: rerun --validate"
    chk = v["gpu"]["drift_rule_check"]
    assert float(chk["ornn_argmin"]) == S.DRIFT_MULT and float(chk["sd_argmin"]) == S.SD_DRIFT_MULT
    assert chk["production_is_argmin"] is True and v["gpu"]["sd_eval"]["drift_mult"] == S.SD_DRIFT_MULT
    assert v["gpu"]["ornn_eval"]["drift_mult"] == S.DRIFT_MULT
    for k, r in v["korea"].items():
        assert "wd_check" in r and r["wd_check"]["n_same_months"] > 0, k
    oe = v["gpu"]["ornn_eval"]
    assert all("cov90_widened" in r for r in oe["by_gpu"].values()) and oe["cov90_widened"] >= oe["cov90"]
    return {"sha": sha[:10], "ornn_argmin": chk["ornn_argmin"], "sd_argmin": chk["sd_argmin"],
            "ornn_cov90_widened": {g: round(r["cov90_widened"], 3) for g, r in oe["by_gpu"].items()}}


def test_cli_smoke():
    if not (S.RAW / "mops_panel.parquet").exists():
        return "skipped: no cache under data/raw/edge/supply"
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "x.supply.csv"
        t0 = time.time()
        S.main(["--origin", "2026-12-11", "--run", "am", "--out", str(out), "--refresh", "never"])
        dt = time.time() - t0
        df = pd.read_csv(out)
        man = json.loads(Path(str(out) + ".manifest.json").read_text())
        out15 = Path(td) / "y.supply.csv"
        S.main(["--origin", "2026-12-15", "--run", "am", "--out", str(out15), "--refresh", "never"])
        d15 = pd.read_csv(out15)
    assert not d15["key"].str.startswith("capex_orcl").any()
    rec15 = d15["flags"].fillna("").str.contains("observed_provisional")
    assert d15[~rec15]["horizon_sessions"].notna().all()
    assert (pd.to_datetime(d15[~rec15]["exit_day"]) >= pd.Timestamp("2026-12-15")).all()
    assert list(df.columns) == S.COLUMNS and len(df) > 100, len(df)
    assert not man["errors"], man["errors"]
    fl = df["flags"].fillna("").str.split(";")
    p = df[df["unit"] == "prob"]
    dec = fl[p.index].apply(lambda x: "decided" in x)
    assert p["model"].between(0, 1).all() and p["market"].dropna().between(0, 1).all()
    assert p[~dec]["model"].between(*S.P_CLIP).all()
    assert p["note"].str.contains("event:").all()
    assert not fl.apply(lambda x: "do_not_trade" in x and "no_score" not in x).any()
    assert not fl.apply(lambda x: ("decided" in x or "benchmark_only" in x) and "no_score" not in x).any()
    mk = df[df["market"].notna()]
    assert fl[mk.index].apply(lambda x: "pm_rule=mid" in x or "kalshi_rule=mid" in x).all()
    assert not fl[mk.index].apply(lambda x: any(f.startswith("pm_blank") for f in x)).any()
    amzn = df[(df["key"] == "capex_amzn_2026-12") & df["event"].isin(["p_fy26_gt_200", "p_fy26_gt_240"])]
    assert len(amzn) == 0 or amzn["market"].isna().all(), amzn[["event", "market", "flags"]]
    rec = fl.apply(lambda x: "observed_provisional" in x)
    assert df[~rec]["horizon_sessions"].notna().all()
    base = pd.Timestamp(man["base_session"])
    assert man["info_date"] == "2026-12-11" and (df["base_session"] == man["base_session"]).all()
    hh = [S.sessions_between(base, e) if e > base else 0 for e in pd.to_datetime(df[~rec]["exit_day"])]
    assert (df[~rec]["horizon_sessions"].astype(int).values == np.array(hh)).all()
    b200 = df[df["key"].str.startswith("ornn_avg_b200")]
    assert len(b200) == 0 or b200["flags"].str.contains("undercovered_cov90=").all()
    assert not fl.apply(lambda x: "guide_parse_mismatch" in x).any()
    assert not fl.apply(lambda x: "pm_after_origin" in x).any()
    for key, g in df[df["event"].isin(["q05", "q25", "q50", "q75", "q95"])].groupby("key"):
        v = g.set_index("event")["model"].reindex(["q05", "q25", "q50", "q75", "q95"]).values
        assert np.all(np.diff(v) >= -1e-9), (key, v)
    assert dt < 180, dt
    return {"rows": int(len(df)), "sections": sorted(df["section"].unique().tolist()), "seconds": round(dt, 1),
            "no_score_rows": int(fl.apply(lambda x: "no_score" in x).sum()), "rows_with_market": int(len(mk)),
            "base_session": man["base_session"], "rows_1215": int(len(d15)),
            "validation_code_matches": man.get("validation_code_matches")}


if __name__ == "__main__":
    for t in (test_interval_rule, test_tf_mixture, test_korea_ratio, test_tsmc_odm_capex, test_ornn, test_silicon_data,
              test_parsers, test_horizon_and_exits, test_rows_and_c2, test_validation_file, test_cli_smoke):
        print(f"{t.__name__}: {t()}")
