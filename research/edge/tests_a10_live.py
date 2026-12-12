"""Amendment A10 checks for the live exits part, the SMH call rows and their resolution (research/edge/live.py,
smhcall.py, callres.py). Synthetic inputs only; no network, no market data, nothing written outside a temporary
directory.

  python -m research.edge.tests_a10_live

1. B1S vol: k_H is 0.34 / 0.40 / 0.49 at H = 5 / 21 / 63, linear in H between them and flat outside (equal to
   interpolating the anchors' variances); the daily vol sqrt((1 - k) t63^2 + k t252^2); the trailing-252 vol leaves
   out earnings days and needs 100 returns; vol_state = t63 / t252.
2. b1_variants run on P's own draws: at iv_h = B1's vol P_ivh equals P path by path; at beta = 0 (P's drift is the
   risk-free drift) P_ivh_rf equals P_ivh; B1S equals B1's engine at the B1S vol with P's seed; inputs untouched.
3. simulate_batch identity: P equals the pre-A10 call (B1 with P's seed) bit for bit, and every pre-A10 output (P,
   K1) is identical with and without the A10 variants.
4. assemble identity and the gap decomposition: every pre-A10 column is bit-identical with and without the variants;
   gapvol + gapdrift + gaprest = gap; gapvol = 0 when P_ivh = P; vol_ratio_b1_iv; the A10 columns come last.
5. Flags: 'approximate' on every x3_next_session row (and only there); 'report_date_estimated' on the exit rows of a
   hold that ends at an unconfirmed report date (not for a Robinhood date, not for a capped hold); pre_event_flag
   and replay_plans' pre_planned.
6. The SMH call event (R6): the contract's MARK reaching the limit at the open (fill at the open's mark) or at the
   underlying's session high (fill at the limit), for P (fixed smile) and Q (scaled smile); B0's target is the BS
   mark reaching the limit, so its hit probability no longer depends on the half spread; the contract symbol.
7. callres on synthetic archives: target from the OHLC (open >= limit: fill at the open, else at the limit), time at
   the sell-by bid (floored at 0), void, pending, void_pre_A10, the scores, and which archives count (record
   snapshots after 16:15 only).
8. callres decides a row only from a complete record, whatever the outcome (A10 fixer: the R6 verifier's "sessions
   where the event cannot be decided are void" and V1's outcome-selection concern): a session without an OHLC record
   is undecided even when its closing bid is below the limit (pending, then void), and a closing bid at or above the
   limit is not a fill; an explicit zero-volume row is a decided no-trade session; a target hit early is pending
   (hit_seen) until the record is complete through the sell-by, and void if it never is; a missing sell-by quote
   voids a target as it voids a time exit; a traded bar outranks a zero-volume row of the same session.
"""
from __future__ import annotations

import json
import math
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from . import callres, evalp, live, pb1, smhcall, simbatch

SQ = math.sqrt(252)


def _same(a, b) -> bool:
    """Bit-identical arrays or series, NaN equal to NaN."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind in "fc" and b.dtype.kind in "fc":
        return bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))
    return bool(np.all((a == b) | (pd.isna(a) & pd.isna(b))))


# 1 ------------------------------------------------------------------------------------------------------------------
def test_b1s_vol():
    assert [live.b1s_k(h) for h in (5, 21, 63)] == [0.34, 0.40, 0.49]
    assert abs(live.b1s_k(13) - 0.37) < 1e-15 and abs(live.b1s_k(42) - 0.445) < 1e-15
    assert live.b1s_k(1) == 0.34 and live.b1s_k(100) == 0.49
    t63, t252 = 0.6376 / SQ, 0.4852 / SQ
    for H in (1, 2, 5, 13, 21, 42, 62, 63, 80):
        v = [(1 - k) * t63 ** 2 + k * t252 ** 2 for _, k in live.B1S_K]
        ref = math.sqrt(float(np.interp(H, [h for h, _ in live.B1S_K], v)))     # the reviewer's interp_var
        assert abs(live.b1s_sd(t63, t252, H) - ref) < 1e-15, (H, live.b1s_sd(t63, t252, H), ref)
    smh = live.b1s_sd(t63, t252, 63) * SQ
    assert abs(smh - math.sqrt(0.51 * 0.6376 ** 2 + 0.49 * 0.4852 ** 2)) < 1e-12, smh
    for bad in ((np.nan, t252, 21), (t63, np.nan, 21), (0.0, t252, 21), (t63, -1.0, 21), (t63, t252, 0)):
        assert np.isnan(live.b1s_sd(*bad)), bad
    # the trailing-252 vol and the vol state on a synthetic panel (earnings days excluded)
    rng = np.random.default_rng(3)
    T = 300
    r = rng.standard_normal((T, 2)) * np.array([0.02, 0.03])
    earn = np.zeros((T, 2), bool)
    earn[[250, 280], 0] = True
    r[250, 0], r[280, 0] = 0.5, -0.4                   # earnings jumps: must not enter either vol
    p = SimpleNamespace(r=r, earn=earn)
    i0 = T - 1
    sd = evalp.trailing_vol(p, i0, 0)
    f = live.a10_vol_fields(p, i0, 0, sd, 63)
    x = r[i0 - 251: i0 + 1, 0][~earn[i0 - 251: i0 + 1, 0]]
    t = float(np.std(x, ddof=1))
    assert f["sigma_T252_ann"] == t * SQ and f["vol_state"] == sd / t, f
    assert f["sd_b1s"] == live.b1s_sd(sd, t, 63) and f["sigma_B1S_ann"] == f["sd_b1s"] * SQ, f
    assert t < 0.025, t                                  # the jumps were left out
    f2 = live.a10_vol_fields(p, 90, 1, evalp.trailing_vol(p, 90, 1), 21)    # 91 returns < 100
    assert np.isnan(f2["sigma_T252_ann"]) and np.isnan(f2["vol_state"]) and np.isnan(f2["sd_b1s"]), f2
    assert np.isfinite(live.a10_vol_fields(p, 99, 1, evalp.trailing_vol(p, 99, 1), 21)["sd_b1s"])   # 100: enough
    return {"k_13": live.b1s_k(13), "smh_b1s_63": round(smh, 4), "vol_state": round(f["vol_state"], 4)}


# 2 ------------------------------------------------------------------------------------------------------------------
def _variant_inputs():
    batch = ["A", "B", "C", "D", "E"]
    r_f = 0.0426
    beta = np.array([1.2, 0.0, 1.0, 1.5, 0.8])
    mu_p = np.array([math.log1p(r_f + b * evalp.LAMBDA) / 252.0 for b in beta])
    ivA, ivB = 0.4762, 0.6350
    # A and B: B1's vol equals iv_h exactly as b1_variants converts it (iv_h / sqrt(252), same floating point)
    sd = np.array([ivA / math.sqrt(252), ivB / math.sqrt(252), np.nan, 0.05, 0.02])
    rows = {"A": {"iv_h": ivA, "sd_b1s": 0.028}, "B": {"iv_h": ivB, "sd_b1s": 0.035},
            "C": {"iv_h": 0.5, "sd_b1s": 0.03},             # no B1 vol: not simulated
            "D": {"iv_h": np.nan, "sd_b1s": np.nan},         # no inputs: its variants are dropped
            "E": {"iv_h": 0.45, "sd_b1s": 0.025}}
    H = np.array([40, 63, 30, 12, 5])
    nf = np.array([5, 6, 5, 3, 2])
    return batch, rows, sd, mu_p, H, nf, r_f


def test_b1_variants():
    batch, rows, sd, mu_p, H, nf, r_f = _variant_inputs()
    ib = np.flatnonzero(np.isfinite(sd) & (sd > 0))
    seed, n = [live.SEED, 20261210, 1, 4], 3000
    P = pb1.simulate(sd[ib], mu_p[ib], H[ib], np.random.default_rng(seed), n, checkpoints=nf[ib][:, None])
    sd0, mu0, H0, nf0 = sd.copy(), mu_p.copy(), H.copy(), nf.copy()
    V = live.b1_variants(batch, rows, sd, ib, mu_p, H, nf, r_f, seed, n)
    assert _same(sd, sd0) and _same(mu_p, mu0) and _same(H, H0) and _same(nf, nf0)
    assert set(V) == {"A", "B", "D", "E"} and V["D"] == {}, {k: sorted(v) for k, v in V.items()}
    blk = {batch[i]: slice(k * n, (k + 1) * n) for k, i in enumerate(ib)}
    for nm in ("A", "B"):            # iv_h = B1's vol: P_ivh is P, path by path
        for f in ("etype", "eday", "ret"):
            assert _same(V[nm]["P_ivh"][f], P[f][blk[nm]]), (nm, f)
    for f in ("etype", "eday", "ret"):  # beta 0: P's drift is log(1 + r_f) / 252, so the risk-free variant is P_ivh
        assert _same(V["B"]["P_ivh_rf"][f], V["B"]["P_ivh"][f]), f
    assert not _same(V["A"]["P_ivh_rf"]["ret"], V["A"]["P_ivh"]["ret"])        # beta 1.2: the drift matters
    assert not _same(V["E"]["P_ivh"]["ret"], P["ret"][blk["E"]])              # iv_h != B1's vol
    # B1S: B1's engine at the B1S vol (B1's vol where a name has none) with P's seed and layout
    sds = np.array([rows[batch[i]]["sd_b1s"] for i in ib])
    S = pb1.simulate(np.where(np.isfinite(sds), sds, sd[ib]), mu_p[ib], H[ib], np.random.default_rng(seed), n,
                     checkpoints=nf[ib][:, None])
    for nm in ("A", "B", "E"):
        for f in ("etype", "eday", "ret"):
            assert _same(V[nm]["B1S"][f], S[f][blk[nm]]), (nm, f)
    # the same draws: a B1S path's standardized log return equals P's (vols differ, shocks do not)
    return {"names": sorted(V), "P_ivh_equals_P": True, "rf_equals_P_ivh_at_beta0": True}


# 3 ------------------------------------------------------------------------------------------------------------------
def _fit(names, rng, M=400):
    own = []
    for _ in names:
        z = rng.standard_t(5, size=(M, 4)) * np.array([0.3, 0.5, 0.5, 0.8])
        z[:, 1] = np.abs(z[:, 1])
        z[:, 2] = -np.abs(z[:, 2])
        z[:, 3] = np.clip(z[:, 3], z[:, 2], z[:, 1])
        own.append(z)
    vp = SimpleNamespace(kind="gjr", a=0.04, g=0.06, b=0.88, rho=0.0, phi=0.0,
                         target={n: 4e-4 for n in names}, rv_ratio={n: 1.0 for n in names})
    return SimpleNamespace(params=vp, beta={n: b for n, b in zip(names, (1.2, 0.0, 1.6, 0.9))},
                           pools=dict(zip(names, own)), xs=np.concatenate(own))


def test_simulate_batch_identity():
    names = ["AAA", "BBB", "CCC", "DDD"]
    fit = _fit(names, np.random.default_rng(11))
    rows = {"AAA": {"j": 0, "H": 40, "sd_b1": 0.021, "iv_h": 0.30, "sd_b1s": 0.019},
            "BBB": {"j": 1, "H": 63, "sd_b1": 0.4762 / math.sqrt(252), "iv_h": 0.4762, "sd_b1s": 0.026},
            "CCC": {"j": 2, "H": 12, "sd_b1": np.nan, "iv_h": 0.40, "sd_b1s": np.nan},
            "DDD": {"j": 3, "H": 5, "sd_b1": 0.025, "iv_h": np.nan, "sd_b1s": 0.024}}
    s2T = np.array([4e-4, 5e-4, 6e-4, 3e-4])
    t0, r_f, n = pd.Timestamp("2026-12-10"), 0.0426, 2000
    new = live.simulate_batch(fit, names, rows, {}, s2T, None, r_f, n, t0, "am")
    orig = live.b1_variants
    try:
        live.b1_variants = lambda *a, **k: {}                # the pre-A10 batch: no variants
        old = live.simulate_batch(fit, names, rows, {}, s2T, None, r_f, n, t0, "am")
    finally:
        live.b1_variants = orig
    for nm in names:
        assert set(new[nm]) - set(old[nm]) <= {"P_ivh", "P_ivh_rf", "B1S"}, (nm, sorted(new[nm]))
        for eng in old[nm]:
            for f in old[nm][eng]:
                assert _same(new[nm][eng][f], old[nm][eng][f]), (nm, eng, f)
    # P is the pre-A10 call itself: B1 at the trailing vol and the CAPM drift, P's seed, the batch's layout
    sd = np.array([rows[x]["sd_b1"] for x in names])
    ib = np.flatnonzero(np.isfinite(sd) & (sd > 0))
    mu_p = np.array([math.log1p(r_f + fit.beta[x] * evalp.LAMBDA) / 252.0 for x in names])
    H = np.array([rows[x]["H"] for x in names])
    P = pb1.simulate(sd[ib], mu_p[ib], H[ib], np.random.default_rng([live.SEED, 20261210, 1, 4]), n,
                     checkpoints=np.ones((len(ib), 1), int))
    for k, i in enumerate(ib):
        sl = slice(k * n, (k + 1) * n)
        for f, g in (("etype", "etype"), ("eday", "eday"), ("ret", "ret")):
            assert _same(new[names[i]]["P"][f], P[g][sl]), (names[i], f)
        assert _same(new[names[i]]["P"]["cpf"], P["cp"][sl, 0])
    assert "P" not in new["CCC"] and "K1" in new["CCC"]
    assert set(new["DDD"]) == {"P", "K1", "B1S"} and set(new["AAA"]) == {"P", "K1", "P_ivh", "P_ivh_rf", "B1S"}
    for f in ("etype", "eday", "ret"):                  # iv_h = B1's vol for BBB: P_ivh = P, path by path
        assert _same(new["BBB"]["P_ivh"][f], new["BBB"]["P"][f]), f
    return {"P_bit_identical": True, "K1_bit_identical": True, "variants": sorted(new["AAA"])}


# 4 ------------------------------------------------------------------------------------------------------------------
def _fake(rng, pt, ps, n=6000, H=30):
    u = rng.random(n)
    et = np.where(u < pt, 0, np.where(u < pt + ps, 1, 2)).astype(np.int8)
    ret = np.where(et == 0, 0.2, np.where(et == 1, -0.15 - 0.05 * rng.random(n), 0.03 * rng.standard_normal(n)))
    eday = np.where(et == 2, H, rng.integers(1, H, n)).astype(np.int16)
    return {"etype": et, "eday": eday, "ret": ret, "low1": 1 + 0.02 * rng.standard_normal(n),
            "cpf": 1 + 0.05 * rng.standard_normal(n)}


def _qres(rng, pt, ps):
    Q = _fake(rng, pt, ps)
    Q.update(k_etype=_fake(rng, pt, ps)["etype"], mart_err=0.0, mart_se=0.001, carry_d=0.0002, lv=[-0.5, 0.2],
             kappa=[1.0, 0.98], kappa0=[1.0, 1.0],
             stats={"iv_rmse": 0.01, "iv_rmse_kappa_only": 0.02, "n_quotes": 12, "z_rms": 0.9,
                    "within_half_spread": 0.8, "kappa_err": 0.01, "flags": []})
    return Q


def test_assemble_identity_and_gap():
    rng = np.random.default_rng(1)
    names = ["X", "Y"]
    rows = {"X": {"name": "X", "S0": 100.0, "H": 30, "flags": ["date_estimated"], "sig_mad": 0.02, "j": 0,
                  "_r_f": 0.04, "sd_b1": 0.044, "sigma_B1_ann": 0.70, "iv_h": 0.60, "S_impl": 100.1, "n_front": 6},
            "Y": {"name": "Y", "S0": 50.0, "H": 30, "flags": [], "sig_mad": 0.03, "j": 1, "_r_f": 0.04,
                  "sd_b1": 0.03, "sigma_B1_ann": 0.4762, "iv_h": 0.4762, "S_impl": 50.0, "n_front": 6}}
    pre = [(6, SimpleNamespace(F=100.0, D=0.999, T=0.03, quotes=pd.DataFrame({"k": [-0.5, 0.5], "s": [0.1, 0.1]})))]
    qin = {"X": {"pre": pre, "S_impl": 100.1}, "Y": {"pre": pre, "S_impl": 50.0}}
    base = {nm: {"P": _fake(rng, 0.40, 0.30), "K1": _fake(rng, 0.35, 0.32), "Q": _qres(rng, 0.30, 0.26)} for nm in names}
    var = {"X": {"P_ivh": _fake(rng, 0.36, 0.27), "P_ivh_rf": _fake(rng, 0.33, 0.29), "B1S": _fake(rng, 0.38, 0.28)},
           "Y": {"P_ivh": dict(base["Y"]["P"]), "P_ivh_rf": _fake(rng, 0.37, 0.30), "B1S": _fake(rng, 0.39, 0.30)}}
    res1 = {nm: dict(base[nm], **var[nm]) for nm in names}
    w0 = live.assemble(rows, base, names, qin)
    w1 = live.assemble(rows, res1, names, qin)
    for c in w0.columns:
        assert c in w1 and _same(w0[c], w1[c]), c
    added = set(w1.columns) - set(w0.columns)
    want = ({f"{p}_{c}" for p in ("pivh", "pivhrf", "b1s") for c in ("target", "stop", "time", "e_ret")}
            | {f"{g}_{c}" for g in ("gapvol", "gapdrift", "gaprest") for c in ("target", "stop", "e_ret")})
    assert added == want, sorted(added ^ want)
    assert "vol_ratio_b1_iv" in w0 and "vol_ratio_b1_iv" in w1          # from the inputs, with or without variants
    dev = 0.0
    for c in ("target", "stop", "e_ret"):
        s = w1[f"gapvol_{c}"] + w1[f"gapdrift_{c}"] + w1[f"gaprest_{c}"]
        dev = max(dev, float((s - w1[f"gap_{c}"]).abs().max()))
        assert (w1[f"gapvol_{c}"] == w1[f"p_{c}"] - w1[f"pivh_{c}"]).all()
        assert (w1[f"gapdrift_{c}"] == w1[f"pivh_{c}"] - w1[f"pivhrf_{c}"]).all()
        assert (w1[f"gaprest_{c}"] == w1[f"pivhrf_{c}"] - w1[f"q_{c}"]).all()
        assert float(w1.loc[w1["name"] == "Y", f"gapvol_{c}"].iloc[0]) == 0.0     # P_ivh = P: no vol part
    assert dev <= 1e-15, dev
    assert (w1["vol_ratio_b1_iv"] == w1["sigma_B1_ann"] / w1["iv_h"]).all()
    # the written order: every pre-A10 column in its old place, the A10 columns after them
    for k, v in (("sigma_T252_ann", 0.5), ("vol_state", 1.1), ("hold_to_report", True), ("n_pre_planned", 2)):
        w1[k] = v
    w1["next_session"] = pd.Timestamp("2026-12-11")
    w0["next_session"] = pd.Timestamp("2026-12-11")
    wl = live.a10_last(w1)
    pre_a10 = [c for c in w0.columns if c not in live.A10_WIDE]
    assert [c for c in w1.columns if c not in live.A10_WIDE] == pre_a10
    assert list(wl.columns[:len(pre_a10)]) == pre_a10, list(wl.columns)
    assert list(wl.columns[len(pre_a10):]) == [c for c in live.A10_WIDE if c in w1.columns], list(wl.columns)
    return {"gap_sum_max_dev": dev, "n_new_cols": len(added)}


# 5 ------------------------------------------------------------------------------------------------------------------
def test_flags_write_run():
    tmp = Path(tempfile.mkdtemp())
    old = live.RUNS
    try:
        live.RUNS = tmp
        base = {"H": 5, "S0": 100.0, "exit_day": pd.Timestamp("2026-12-17"), "p_target": 0.3, "q_target": 0.25,
                "b0_target": 0.2, "k1_target": 0.28, "p_stop": 0.2, "q_stop": 0.22, "p_x3": 0.02, "q_x3": 0.015,
                "m1_f2_x3": 0.01, "sig_mad": 0.02, "p_front_le": 0.05, "q_front_le": 0.04,
                "q_front_le_smile": 0.045, "front_level": 80.0, "front_expiry": pd.Timestamp("2026-12-18"),
                "n_front": 5, "next_session": pd.Timestamp("2026-12-11"), "report_date": pd.Timestamp("2026-12-18"),
                "hold_to_report": True}
        wide = pd.DataFrame([
            dict(base, name="EST", flags="date_estimated", report_source="estimated"),
            dict(base, name="NAS", flags="date_unconfirmed", report_source="nasdaq"),
            dict(base, name="RH", flags="", report_source="robinhood"),
            dict(base, name="RHN", flags="", report_source="robinhood+nasdaq_timing"),
            dict(base, name="CAP", flags="date_estimated", report_source="estimated", hold_to_report=False, H=63),
            dict(base, name="NON", flags="", report_source="none", hold_to_report=False, report_date=pd.NaT),
            dict(base, name="QS", flags="date_estimated;q_suppressed:spot", report_source="estimated")])
        wide["hold_to_report"] = wide["hold_to_report"].astype(bool)        # numpy bools, as the run's frame has
        fn = live.write_run("2026-12-10_am_t", pd.Timestamp("2026-12-10"), pd.Timestamp("2026-12-11 06:40"), None,
                            wide, [], {"fit": {"fit_end": "2026-11-27", "kind": "gjr"}})
        t = pd.read_csv(fn)
        t["flags"] = t["flags"].fillna("")
        ex = t[t["section"] == "exit"]
        flagged = set(ex.loc[ex["flags"].str.contains("report_date_estimated"), "key"])
        assert flagged == {"EST", "NAS", "QS"}, flagged
        for k in ("EST", "NAS", "QS"):                       # every exit row of the name, after its own flags
            f = ex.loc[ex["key"] == k, "flags"]
            assert f.str.endswith("report_date_estimated").all() and len(f) >= 2, (k, f.tolist())
        assert (ex.loc[ex["key"] == "EST", "flags"] == "date_estimated;report_date_estimated").all()
        dr = t[t["section"] == "drop"]
        assert not dr["flags"].str.contains("report_date_estimated").any()
        x3 = dr[dr["event"] == "x3_next_session"]
        assert len(x3) == len(wide) and x3["flags"].str.split(";").map(lambda z: "approximate" in z).all()
        assert (x3.loc[x3["key"] == "RH", "flags"] == "approximate").all()
        assert (x3.loc[x3["key"] == "EST", "flags"] == "date_estimated;approximate").all()
        assert not dr.loc[dr["event"] != "x3_next_session", "flags"].str.contains("approximate").any()
        assert not ex["flags"].str.contains("approximate").any()
    finally:
        live.RUNS = old
        shutil.rmtree(tmp, ignore_errors=True)
    r = {"report_source": "estimated", "hold_to_report": np.bool_(True), "report_date": pd.Timestamp("2027-01-20")}
    assert live.report_date_estimated(r)
    assert not live.report_date_estimated(dict(r, hold_to_report=np.nan))
    assert not live.report_date_estimated(dict(r, report_date=pd.NaT))
    assert not live.report_date_estimated(dict(r, report_source=None))
    return {"report_date_estimated": sorted(flagged), "x3_rows_approximate": int(len(x3))}


def test_pre_event_flag():
    e1, e2 = pd.Timestamp("2026-12-18"), pd.Timestamp("2027-01-15")
    assert live.pre_event_flag({"pre": []}) == "no_pre_event_expiry"
    assert live.pre_event_flag({"pre": [], "pre_planned": []}) == "no_pre_event_expiry"
    assert live.pre_event_flag({"pre": [], "pre_planned": [(6, e1)]}) == "pre_event_quotes_unusable"
    assert live.pre_event_flag({"pre": [(6, e1)]}) == "pre_event_quotes_unusable"     # live: planned, none built
    tmp = Path(tempfile.mkdtemp())
    old = live.CHAIN_DIR
    try:
        live.CHAIN_DIR = tmp
        d = tmp / "2026-12-10_close"
        d.mkdir()
        q = pd.DataFrame({"strike": [90.0, 100.0], "bid": [1.0, 1.0], "ask": [1.2, 1.2], "lastPrice": [1.1, 1.1]})
        q.to_parquet(d / "AAA_20261218_C.parquet")
        q.to_parquet(d / "AAA_20261218_P.parquet")
        json.dump({"expiries": ["2026-12-18", "2027-01-15"], "underlying": {"regularMarketPrice": 100.0}},
                  open(d / "AAA_meta.json", "w"))

        def plans_fn(nm, exps):
            assert exps == [e1, e2]
            return {"pre": [(6, e1), (24, e2)], "b0": e2, "extra": {}, "n_of": {e1: 6, e2: 24}}
        out = live.replay_plans(["AAA"], plans_fn, "2026-12-10_close", pd.Timestamp("2026-12-10"), {"AAA": 100.0})
        plan = out["AAA"]["plan"]
        assert plan["pre"] == [(6, e1)] and plan["pre_planned"] == [(6, e1), (24, e2)], plan
        assert live.pre_event_flag(dict(plan, pre=[])) == "pre_event_quotes_unusable"
    finally:
        live.CHAIN_DIR = old
        shutil.rmtree(tmp, ignore_errors=True)
    return {"replay_pre_planned": 2}


# 6 ------------------------------------------------------------------------------------------------------------------
def _call_setup():
    t0 = pd.Timestamp("2026-12-10")
    dates = pd.bdate_range("2026-12-11", periods=3)
    expiry = pd.Timestamp("2027-03-19")
    T = (expiry - t0).days / 365.0
    e = SimpleNamespace(quotes=pd.DataFrame({"k": np.linspace(-1.5, 1.5, 31), "s": np.full(31, 0.45 * math.sqrt(T))}),
                        T=T)
    K, r, carry, S_ref = 100.0, 0.04, 0.001, 100.0
    sk = e.quotes.sort_values("k")

    def M(S, t, scale=1.0):
        tau = (expiry - dates[t - 1]).days / 365.0
        return float(smhcall.mark(np.array([S]), tau, carry, K, r, sk["k"].to_numpy(), sk["s"].to_numpy(), e.T,
                                  np.array([scale]))[0])

    def S_at(m, t):                      # the underlying level whose mark is m on session t
        return brentq(lambda s: M(s, t) - m, 1.0, 1000.0, xtol=1e-12)
    return t0, dates, expiry, e, K, r, carry, S_ref, M, S_at


def _old_outcomes(path, S_ref, n_sb, M, half, limit, entry):
    """The pre-A10 event, for reference: the BID (mark - half) at the open / at the high against the limit."""
    n = path["close"].shape[0]
    et, pr = np.full(n, 2), np.zeros(n)
    for i in range(n):
        for t in range(1, n_sb + 1):
            bo, bh = M(S_ref * path["open"][i, t - 1], t) - half, M(S_ref * path["high"][i, t - 1], t) - half
            if bo >= limit:
                et[i], pr[i] = 0, bo
                break
            if bh >= limit:
                et[i], pr[i] = 0, limit
                break
        else:
            pr[i] = max(M(S_ref * path["close"][i, n_sb - 1], n_sb) - half, 0.0)
    return et, pr / entry - 1.0


def test_call_event():
    t0, dates, expiry, e, K, r, carry, S_ref, M, S_at = _call_setup()
    half = 0.40
    entry = M(100.0, 1) + half
    limit = smhcall.lim(1.2, entry)
    lo = S_at(0.7 * limit, 1) / S_ref                        # well below the limit
    s_mid1 = S_at(limit + half / 2, 1) / S_ref               # mark in [limit, limit + half): the bid is below
    s_up1 = S_at(limit + half + 0.3, 1) / S_ref              # even the bid is above the limit
    s_up2 = S_at(limit + half + 0.3, 2) / S_ref
    # paths x sessions (open, high, close relative to S_ref)
    op = np.array([[s_up1, lo, lo], [s_mid1, lo, lo], [lo, lo, lo], [lo, lo, lo], [lo, lo, lo]])
    hi = np.array([[s_up1, lo, lo], [s_mid1, lo, lo], [s_mid1, lo, lo], [lo, lo, lo], [lo, s_up2, lo]])
    cl = np.array([[lo, lo, lo], [lo, lo, lo], [lo, lo, lo], [lo, lo, lo * 0.98], [lo, lo, lo]])
    tgt_var = 4e-4
    path = {"open": op, "high": hi, "close": cl, "s2": np.full(op.shape, tgt_var), "q": np.full(op.shape, tgt_var)}
    prm = SimpleNamespace(a=0.05, g=0.08, b=0.85, rho=0.0, phi=0.0)
    args = (3, dates, expiry, K, r, carry, e, "gjr", prm, tgt_var, 1.0, tgt_var, tgt_var, 70, entry, half, limit)
    etp, edp, Rp = smhcall.outcomes(path, S_ref, *args, scaled=False)          # P
    etq, edq, Rq = smhcall.outcomes(path, S_ref, *args, scaled=True)           # Q (variance at its target: scale 1)
    want_et = [0, 0, 0, 2, 0]
    want_day = [1, 1, 1, 3, 2]
    want_R = [M(S_ref * s_up1, 1) / entry - 1, M(S_ref * s_mid1, 1) / entry - 1, limit / entry - 1,
              max(M(S_ref * lo * 0.98, 3) - half, 0) / entry - 1, limit / entry - 1]
    for et, ed, R in ((etp, edp, Rp), (etq, edq, Rq)):
        assert et.tolist() == want_et and ed.tolist() == want_day, (et, ed)
        assert np.allclose(R, want_R, rtol=0, atol=1e-12), (R, want_R)
    # the pre-A10 bid event differs exactly where the mark is at or above the limit but the bid is not (paths 1, 2),
    # and in the open fill (path 0: the open's bid vs its mark)
    eto, Ro = _old_outcomes(path, S_ref, 3, M, half, limit, entry)
    assert eto.tolist() == [0, 2, 2, 2, 0], eto
    assert abs((Rp[0] - Ro[0]) * entry - half) < 1e-12
    # with no spread the two events coincide
    args0 = args[:-2] + (0.0, limit)
    et0, _, R0 = smhcall.outcomes(path, S_ref, *args0, scaled=False)
    eto0, Ro0 = _old_outcomes(path, S_ref, 3, M, 0.0, limit, entry)
    assert et0.tolist() == eto0.tolist() and np.allclose(R0, Ro0, rtol=0, atol=1e-12)
    # Q's scaled smile: a path whose variance is above target scales its marks up (hits sooner), same event
    path_hi = dict(path, s2=np.full(op.shape, 4 * tgt_var), q=np.full(op.shape, 4 * tgt_var))
    etq2, _, _ = smhcall.outcomes(path_hi, S_ref, *args, scaled=True)
    assert (etq2 == 0).sum() >= (etq == 0).sum()
    return {"P_target": want_et, "pre_A10_target": eto.tolist()}


def test_b0_event():
    t0 = pd.Timestamp("2026-12-10")
    days = list(pd.bdate_range("2026-12-11", periods=10))
    expiry = pd.Timestamp("2027-02-19")
    T0 = (expiry - t0).days / 365.0
    cost, limit = 9.0, 10.80
    kw = dict(n_paths=40000, seed=7, sub=13)
    h_half, R_half = smhcall.b0_call(100.0, 100.0, 0.45, 0.045, 0.004, T0, cost, 0.5, limit, days, t0, expiry, **kw)
    h_zero, _ = smhcall.b0_call(100.0, 100.0, 0.45, 0.045, 0.004, T0, cost, 0.0, limit, days, t0, expiry, **kw)
    # A10: the owner's target is the BS mark reaching the limit, whatever the spread
    assert h_half == h_zero, (h_half, h_zero)
    # pre-A10 the barrier was the limit plus the half spread (the bid reaching the limit): a rarer event
    h_bid, _ = smhcall.b0_call(100.0, 100.0, 0.45, 0.045, 0.004, T0, cost, 0.5, limit + 0.5, days, t0, expiry, **kw)
    assert h_bid < h_half, (h_bid, h_half)
    # fills at the limit
    assert abs(float(np.mean(np.isclose(R_half, limit / cost - 1.0, rtol=0, atol=1e-12))) - h_half) < 1e-3
    return {"b0_target_A10": round(h_half, 4), "b0_target_bid_event": round(h_bid, 4)}


def test_contract_symbol():
    assert smhcall.occ_symbol("SMH", pd.Timestamp("2027-03-19"), "C", 415.0) == "SMH270319C00415000"
    assert smhcall.occ_symbol("SMH", pd.Timestamp("2027-02-19"), "C", 412.5) == "SMH270219C00412500"
    K = np.array([395.0, 400.0, 405.0])
    calls = pd.DataFrame({"strike": K, "bid": [12.0, 10.0, 8.0], "ask": [12.4, 10.4, 8.4], "lastPrice": [12.2, 10.2, 8.2],
                          "volume": 5, "openInterest": 10, "lastTradeDate": None,
                          "contractSymbol": [f"SMH270319C00{int(k * 1000):06d}" for k in K]})
    e = SimpleNamespace(expiry=pd.Timestamp("2027-03-19"))
    pc = smhcall.pick_call(e, calls, 401.0)
    assert pc["K"] == 400.0 and pc["contract"] == "SMH270319C00400000", pc
    calls2 = calls.assign(contractSymbol=["X1", "X2", "X3"])
    assert smhcall.pick_call(e, calls2, 401.0)["contract"] == "X2"            # Yahoo's own symbol wins
    pc3 = smhcall.pick_call(e, calls.drop(columns="contractSymbol"), 401.0)
    assert pc3["contract"] == "SMH270319C00400000" and pc3["bid"] == 10.0, pc3
    return {"contract": pc["contract"]}


# 7 ------------------------------------------------------------------------------------------------------------------
LIMIT, ENTRY = 12.0, 10.0
SESS = pd.bdate_range("2026-12-14", "2026-12-18")          # origin 2026-12-11 (Fri); sell-by 2026-12-17


def _detail(contract, marker=True):
    d = (f"expiry 2027-03-19; strike 415; entry(ask) {ENTRY:.2f}; bid 9.60; limit {LIMIT:.2f} (1.2x); "
         f"sell-by 2026-12-17 (4 sessions); IV(K) 0.5046; B1 vol 0.6376; Q z_rms 0.87; B1S vol 0.5684")
    return d + (f"; contract {contract}; {smhcall.EVENT_A10}" if marker else "")


def _rows(key, contract, version="edge-live-1.4|exit:P=B1", marker=True):
    probs = {"model": (0.6, 0.4), "market": (1.0, 0.0), "owner": (0.5, 0.5), "other": (0.55, 0.45)}
    out = []
    for ev in ("target", "time", "e_ret", "ret_q05", "ret_q50", "ret_q95", "p_loss_gt50", "kelly_half"):
        r = {"run": "2026-12-11_am", "origin": "2026-12-11", "asof_ny": "2026-12-12 06:40", "model_version": version,
             "section": "call", "key": key, "event": ev, "exit_day": "2026-12-17", "detail": _detail(contract, marker),
             "other_name": "B1S_challenger"}
        for col, (pt, pm) in probs.items():
            r[col] = {"target": pt, "time": pm, "e_ret": 0.05, "ret_q05": -0.5, "ret_q50": 0.1, "ret_q95": 0.2,
                      "p_loss_gt50": 0.1, "kelly_half": 0.05}[ev]
        out.append(r)
    return out


def _archive(root: Path, day: str, quotes: dict, ohlc: list, started="18:25:00", fetched="18:40:00", tag=""):
    """One evening's call archive in snapshot.write_call_archive's format."""
    d = root / f"{day}_close{tag}"
    d.mkdir(parents=True, exist_ok=True)
    json.dump({"t0": day, "started_ny": f"{day} {started}", "fetched_ny": f"{day} {fetched}", "contracts": quotes},
              open(d / callres.QUOTES_FILE, "w"))
    cols = ["contract", "date", "open", "high", "low", "close", "volume"]
    o = pd.DataFrame(ohlc, columns=cols) if ohlc else pd.DataFrame(columns=cols)
    o["date"] = pd.to_datetime(o["date"])
    o["fetched_ny"] = f"{day} {fetched}"
    o.to_parquet(d / callres.OHLC_FILE, index=False)


def _quote(bid, ask=None):
    return {"status": "ok", "bid": bid, "ask": (bid + 0.4) if ask is None else ask, "last": bid, "mark": bid + 0.2}


def _bars(c, highs, opens=None, vols=None, days=("2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17")):
    """OHLC rows of contract c on the given sessions (None: no row for that session)."""
    out = []
    for i, (d, h) in enumerate(zip(days, highs)):
        if h is None:
            continue
        o = (opens or {}).get(d, min(h, 10.0))
        v = (vols or {}).get(d, 30)
        out.append((c, d, o, h, min(o, h) - 0.5, min(o, h), v))
    return out


def test_callres():
    root = Path(tempfile.mkdtemp())
    try:
        C = {k: f"SMH270319C0041{i}000" for i, k in enumerate(
            ("TGT_OPEN", "TGT_LIM", "TIME", "TIME0", "VOID", "PRE", "PRE2", "ZEROVOL", "EARLY"))}
        # archives by evening (each evening's history holds that session's bar, fetched after 16:15)
        day_rows = {d: [] for d in ("2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17")}

        def put(rows_):
            for r in rows_:
                day_rows[r[1]].append(r)
        put(_bars(C["TGT_OPEN"], [11.0, 13.0, 11.0, 10.0], opens={"2026-12-15": 12.5}))   # opens above the limit
        put(_bars(C["TGT_LIM"], [11.0, 12.2, 11.0, 10.0], opens={"2026-12-15": 11.5}))    # trades through it
        put(_bars(C["TIME"], [11.0, 11.9, 10.0, 9.5]))                                    # just below it
        put(_bars(C["TIME0"], [11.0, 11.0, 10.0, 9.5]))
        put(_bars(C["VOID"], [11.0, None, 10.0, 9.5]))                                    # no record on 12-15
        put(_bars(C["ZEROVOL"], [13.0, 11.0, 10.0, 9.5], vols={"2026-12-14": 0}))         # 13.0 with no trade
        put(_bars(C["EARLY"], [11.0, 11.0, None, 9.5]))
        quotes = {"2026-12-14": {C["VOID"]: _quote(10.0)},
                  "2026-12-15": {C["VOID"]: _quote(12.5)},       # a closing bid above the limit is not a fill
                  "2026-12-16": {C["EARLY"]: _quote(12.5)},      # taken at 15:30: not a closing quote
                  "2026-12-17": {C[k]: _quote(9.0) for k in ("TGT_OPEN", "TGT_LIM", "TIME", "VOID", "EARLY")}
                  | {C["TIME0"]: _quote(0.0, 0.05), C["ZEROVOL"]: _quote(7.0)}}
        for day in day_rows:
            early = day == "2026-12-16"
            rows_ = day_rows[day] + ([(C["EARLY"], "2026-12-16", 10.0, 11.0, 9.5, 10.5, 5)] if early else [])
            _archive(root, day, quotes.get(day, {}), rows_, started="15:30:00" if early else "18:25:00",
                     fetched="15:31:00" if early else "18:40:00")
        # the 12-16 archive was taken at 15:30, so its own-day bars are partial: the 12-17 archive's history repeats
        # 12-16 for every contract but EARLY
        _archive(root, "2026-12-17", quotes["2026-12-17"],
                 day_rows["2026-12-17"] + [r for r in day_rows["2026-12-16"] if r[0] != C["EARLY"]])
        # a development snapshot is not the record
        _archive(root, "2026-12-16", {C["TIME"]: _quote(13.0)}, [(C["TIME"], "2026-12-16", 13, 13, 13, 13, 9)], tag="_dev")
        rows = []
        key = {k: f"SMH_C_20270319_41{i}_{k}" for i, k in enumerate(C)}         # smhcall's key format
        for k in C:
            if k == "PRE":
                rows += _rows(key[k], C[k], version="edge-live-1.3|exit:P=B1", marker=False)
            elif k == "PRE2":
                rows += _rows(key[k], C[k], marker=False)
            else:
                rows += _rows(key[k], C[k])
        df = pd.DataFrame(rows)
        case = {v: k for k, v in key.items()}
        res = callres.resolve_call_rows(df, root, asof=pd.Timestamp("2026-12-18"), sessions=SESS)
        res = res.assign(case=res["key"].map(case)).set_index("case")
        st = res["status"].to_dict()
        assert st == {"TGT_OPEN": "target", "TGT_LIM": "target", "TIME": "time", "TIME0": "time", "VOID": "void",
                      "PRE": "void_pre_A10", "PRE2": "void_pre_A10", "ZEROVOL": "time", "EARLY": "void"}, st
        g = res.loc["TGT_OPEN"]
        assert g["outcome_session"] == "2026-12-15" and g["fill_source"] == "ohlc" and g["proceeds"] == 12.5
        assert abs(g["realized_return"] - 0.25) < 1e-15
        g = res.loc["TGT_LIM"]
        assert g["outcome_session"] == "2026-12-15" and g["proceeds"] == LIMIT and abs(g["realized_return"] - 0.2) < 1e-15
        g = res.loc["TIME"]                                     # high 11.9 < 12; the dev snapshot's 13 is ignored
        assert g["outcome_session"] == "2026-12-17" and g["fill_source"] == "sell_by_bid"
        assert abs(g["realized_return"] - (9.0 / ENTRY - 1)) < 1e-15
        assert res.loc["TIME0", "realized_return"] == -1.0
        # the zero-volume row's 13.0 is no trade (a decided no-hit session); sold at the sell-by bid 7.0
        assert abs(res.loc["ZEROVOL", "realized_return"] - (7.0 / ENTRY - 1)) < 1e-15
        assert "2026-12-15" in res.loc["VOID", "reason"] and res.loc["VOID", "hit_seen"] == ""
        assert "2026-12-16" in res.loc["EARLY", "reason"]       # neither the early quote nor the partial bar counts
        assert res.loc["PRE", "contract"] == C["PRE"]           # parsed (and archived) but never resolved
        # pending while a missing record can still arrive (before the sell-by has passed)
        r2 = callres.resolve_call_rows(df[df["key"] == key["VOID"]], root, asof=pd.Timestamp("2026-12-17"), sessions=SESS)
        assert r2["status"].tolist() == ["pending"], r2
        r3 = callres.resolve_call_rows(df[df["key"] == key["TIME"]], root, asof=pd.Timestamp("2026-12-16"), sessions=SESS)
        assert r3["status"].tolist() == ["pending"] and "2026-12-16" in r3["reason"].iloc[0], r3
        # a hit before the sell-by is shown, not scored, until the record is complete
        r4 = callres.resolve_call_rows(df[df["key"] == key["TGT_OPEN"]], root, asof=pd.Timestamp("2026-12-15"), sessions=SESS)
        assert r4["status"].tolist() == ["pending"] and r4["hit_seen"].tolist() == ["2026-12-15"], r4
        assert np.isnan(r4["ls_model"].iloc[0]) if "ls_model" in r4 else True
        # scores: target row, model (0.6, 0.4); market (1, 0) at the floor; e_ret 0.05; quantiles -0.5, 0.1, 0.2
        g = res.loc["TGT_OPEN"]
        assert abs(g["ls_model"] - math.log(0.6)) < 1e-12 and abs(g["br_model"] - 0.32) < 1e-12
        assert abs(g["ls_market"] - math.log(1 / (1 + 1e-4))) < 1e-12 and g["br_market"] == 0.0
        assert abs(g["se_model"] - (0.05 - 0.25) ** 2) < 1e-15
        assert abs(g["pl_model_q50"] - 0.5 * (0.25 - 0.1)) < 1e-15
        assert abs(g["pl_model_q05"] - 0.05 * (0.25 + 0.5)) < 1e-15
        assert abs(g["pl_model_q95"] - 0.95 * (0.25 - 0.2)) < 1e-15
        g = res.loc["TIME"]
        assert abs(g["ls_market"] - math.log(1e-4 / (1 + 1e-4))) < 1e-12 and abs(g["br_market"] - 2.0) < 1e-12
        assert abs(g["ls_owner"] - math.log(0.5)) < 1e-12 and abs(g["ls_other"] - math.log(0.45)) < 1e-12
        assert abs(g["pl_model_q95"] - (0.95 - 1) * (-0.1 - 0.2)) < 1e-15
        assert all(np.isnan(res.loc[k, "ls_model"]) for k in ("VOID", "PRE", "PRE2", "EARLY"))
        # the record's run files only (tagged runs and companion files are not the record)
        runs = root / "runs"
        runs.mkdir()
        df.to_csv(runs / "2026-12-11_am.csv", index=False)
        df.to_csv(runs / "2026-12-11_am_dev.csv", index=False)
        df.to_csv(runs / "2026-12-11_am.exits.csv", index=False)
        assert len(callres.record_call_rows(runs)) == len(df)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return st


def test_callres_complete_record():
    """A10 fixer (V2 MF-1, V1's R6 concern): only a complete record decides a row, whatever its outcome."""
    root = Path(tempfile.mkdtemp())
    try:
        names = ("NOOHLC_BIDLOW", "GAP_THEN_HIT", "ZEROVOL_NOQUOTE", "BID_GE_LIMIT", "HIT_THEN_GAP", "NOGAP_HIT",
                 "SYM_HIT", "SYM_TIME", "NO_SELLBY_QUOTE", "TRADED_OUTRANKS")
        C = {k: f"SMH270319C004{20 + i}000" for i, k in enumerate(names)}
        days = ("2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17")
        ohlc = {d: [] for d in days}
        quotes = {d: {} for d in days}

        def put(rows_):
            for r in rows_:
                ohlc[r[1]].append(r)
        # 1. no OHLC at all, closing bids below the limit: was 'time' at the sell-by bid; now pending, then void
        for d, b in zip(days, (11.0, 11.5, 11.0, 9.0)):
            quotes[d][C["NOOHLC_BIDLOW"]] = _quote(b)
        # 2. 12-14 without OHLC (bid 11.0 < limit), a trade through the limit on 12-15: was 'target'; now void
        quotes["2026-12-14"][C["GAP_THEN_HIT"]] = _quote(11.0)
        put(_bars(C["GAP_THEN_HIT"], [None, 13.0, 11.0, 10.0]))
        quotes["2026-12-17"][C["GAP_THEN_HIT"]] = _quote(9.0)
        # 3. an explicit zero-volume row on 12-14 (no closing quote that day): a decided no-trade session; was void
        put(_bars(C["ZEROVOL_NOQUOTE"], [float("nan"), 11.0, 11.0, 10.0], vols={"2026-12-14": 0}))
        quotes["2026-12-17"][C["ZEROVOL_NOQUOTE"]] = _quote(8.0)
        # 4. a closing bid at or above the limit on a session without OHLC is not a fill: was 'target'; now void
        put(_bars(C["BID_GE_LIMIT"], [11.0, None, 11.0, 10.0]))
        quotes["2026-12-15"][C["BID_GE_LIMIT"]] = _quote(12.5)
        quotes["2026-12-17"][C["BID_GE_LIMIT"]] = _quote(9.0)
        # 5. a hit on 12-14, then no record: was 'target' at once; now pending with hit_seen, void after the sell-by
        put(_bars(C["HIT_THEN_GAP"], [13.0, None, None, None]))
        quotes["2026-12-17"][C["HIT_THEN_GAP"]] = _quote(9.0)
        # 6. the same hit with the full record: target, scored from the sell-by evening on
        put(_bars(C["NOGAP_HIT"], [13.0, 11.0, 11.0, 10.0], opens={"2026-12-14": 11.0}))
        quotes["2026-12-17"][C["NOGAP_HIT"]] = _quote(9.0)
        # 7. outcome-independence: the same missing session (12-16) voids a hit and a no-hit row alike
        put(_bars(C["SYM_HIT"], [11.0, 12.5, None, 10.0]))
        put(_bars(C["SYM_TIME"], [11.0, 11.5, None, 10.0]))
        for k in ("SYM_HIT", "SYM_TIME"):
            quotes["2026-12-16"][C[k]] = _quote(10.0)
            quotes["2026-12-17"][C[k]] = _quote(9.0)
        # 8. full OHLC with a hit but no sell-by closing quote: void, as a time exit would be
        put(_bars(C["NO_SELLBY_QUOTE"], [11.0, 12.5, 11.0, 10.0]))
        # 9. the own-day archive lists 12-15 with volume 0; the next evening's history has a trade through the limit
        put(_bars(C["TRADED_OUTRANKS"], [11.0, 11.0, 11.0, 10.0], vols={"2026-12-15": 0}))
        quotes["2026-12-17"][C["TRADED_OUTRANKS"]] = _quote(9.0)
        extra16 = _bars(C["TRADED_OUTRANKS"], [None, 12.4, None, None], opens={"2026-12-15": 11.2})
        for d in days:
            _archive(root, d, quotes[d], ohlc[d] + (extra16 if d == "2026-12-16" else []))
        rows, key = [], {k: f"SMH_C_20270319_4{20 + i}_{k}" for i, k in enumerate(names)}
        for k in names:
            rows += _rows(key[k], C[k])
        df = pd.DataFrame(rows)
        case = {v: k for k, v in key.items()}

        def run(asof):
            r = callres.resolve_call_rows(df, root, asof=pd.Timestamp(asof), sessions=SESS)
            return r.assign(case=r["key"].map(case)).set_index("case")
        fin = run("2026-12-18")
        st = fin["status"].to_dict()
        assert st == {"NOOHLC_BIDLOW": "void", "GAP_THEN_HIT": "void", "ZEROVOL_NOQUOTE": "time",
                      "BID_GE_LIMIT": "void", "HIT_THEN_GAP": "void", "NOGAP_HIT": "target", "SYM_HIT": "void",
                      "SYM_TIME": "void", "NO_SELLBY_QUOTE": "void", "TRADED_OUTRANKS": "target"}, st
        assert fin.loc["NOOHLC_BIDLOW", "missing_sessions"] == "2026-12-14;2026-12-15;2026-12-16;2026-12-17"
        assert fin.loc["GAP_THEN_HIT", "hit_seen"] == "2026-12-15" and "2026-12-14" in fin.loc["GAP_THEN_HIT", "reason"]
        assert fin.loc["BID_GE_LIMIT", "hit_seen"] == "" and fin.loc["BID_GE_LIMIT", "missing_sessions"] == "2026-12-15"
        assert fin.loc["HIT_THEN_GAP", "hit_seen"] == "2026-12-14"
        assert fin.loc["SYM_HIT", "hit_seen"] == "2026-12-15" and fin.loc["SYM_TIME", "hit_seen"] == ""
        assert "no closing bid on the sell-by" in fin.loc["NO_SELLBY_QUOTE", "reason"]
        assert abs(fin.loc["ZEROVOL_NOQUOTE", "realized_return"] - (8.0 / ENTRY - 1)) < 1e-15
        g = fin.loc["NOGAP_HIT"]
        assert g["outcome_session"] == "2026-12-14" and g["proceeds"] == LIMIT and abs(g["ls_model"] - math.log(0.6)) < 1e-12
        g = fin.loc["TRADED_OUTRANKS"]
        assert g["outcome_session"] == "2026-12-15" and g["proceeds"] == LIMIT, g
        assert all(np.isnan(fin.loc[k, "ls_model"]) for k, v in st.items() if v == "void")
        # before the sell-by has passed nothing above is scored; hits already in the record are shown
        mid = run("2026-12-16")
        assert set(mid["status"]) == {"pending"}, mid["status"].to_dict()
        assert mid.loc["HIT_THEN_GAP", "hit_seen"] == "2026-12-14" and mid.loc["NOGAP_HIT", "hit_seen"] == "2026-12-14"
        assert mid.loc["NOGAP_HIT", "missing_sessions"] == "" and "sell-by 2026-12-17" in mid.loc["NOGAP_HIT", "reason"]
        assert all(np.isnan(mid[c]).all() for c in ("ls_model", "ls_market") if c in mid)
        # on the sell-by evening the complete rows resolve; the incomplete ones wait one more day
        sb = run("2026-12-17")
        assert sb.loc["NOGAP_HIT", "status"] == "target" and sb.loc["ZEROVOL_NOQUOTE", "status"] == "time"
        assert sb.loc["HIT_THEN_GAP", "status"] == "pending" and sb.loc["NOOHLC_BIDLOW", "status"] == "pending"
        # the archive loader: a zero-volume row is an explicit no-trade record; a traded bar outranks it
        _, oh = callres.load_archives(root, pd.Timestamp("2026-12-18"))
        z = oh[(C["ZEROVOL_NOQUOTE"], pd.Timestamp("2026-12-14"))]
        assert z["traded"] is False and z["volume"] == 0.0, z
        t = oh[(C["TRADED_OUTRANKS"], pd.Timestamp("2026-12-15"))]
        assert t["traded"] is True and t["high"] == 12.4 and t["archive"] == "2026-12-16_close", t
        _, oh15 = callres.load_archives(root, pd.Timestamp("2026-12-15"))
        assert oh15[(C["TRADED_OUTRANKS"], pd.Timestamp("2026-12-15"))]["traded"] is False
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return st


TESTS = (test_b1s_vol, test_b1_variants, test_simulate_batch_identity, test_assemble_identity_and_gap,
         test_flags_write_run, test_pre_event_flag, test_call_event, test_b0_event, test_contract_symbol, test_callres,
         test_callres_complete_record)

if __name__ == "__main__":
    for t in TESTS:
        print(f"{t.__name__}: {t()}")
    print(f"all {len(TESTS)} A10 live tests passed")
