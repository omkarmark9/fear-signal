"""A3's P-H2 scripts (research/v3/operating-characteristics/addendum_2026-12): the shock-day and episode rules
(rules_h2.py) and the operating characteristic by dependence (oc_h2_episodes.py).

Both scripts refuse any input row dated after 2026-11-23; the rules give the expected shock days and episodes on
a synthetic panel; the threshold gaps are exact; the fast statistics equal the read's own functions; severe days
are counted once per distinct session; the resampled-episode world draws the span with replacement; the JSON
outputs are deterministic (and do not depend on the number of processes). Synthetic fixtures in tmp_path only."""

import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "research/v3/operating-characteristics/addendum_2026-12"
for _p in (str(HERE), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import oc_h2_episodes as oc  # noqa: E402
import rules_h2  # noqa: E402
from fearsignal import model, report, stats  # noqa: E402

ENV = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(ROOT / "src")}

# synthetic shock sessions: (date, share of names at x >= 3)
SHOCKS = {"2025-04-03": 0.75, "2025-04-04": 0.90, "2025-04-07": 0.30, "2025-04-10": 0.55,
          "2025-08-01": 0.40, "2026-02-04": 0.35, "2026-06-05": 0.60, "2026-11-05": 0.65}


def make_panel(d: Path, n_names=80, seed=7, start="2025-03-03", late=None):
    """A synthetic in-sample panel: market calendar, stock file (date, ticker, x, q_next), frozen spec."""
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, "2026-11-23")
    T = len(dates)
    tick = [f"S{j:02d}" for j in range(n_names)]
    g = np.zeros(T)
    for t in range(1, T):                      # a persistent day factor
        g[t] = 0.9 * g[t - 1] + rng.normal(0, 0.3)
    lq = -3.4 + 0.6 * g[:, None] + 0.5 * rng.normal(size=(T, n_names))
    q_next = 1 / (1 + np.exp(-lq))
    y = np.zeros((T, n_names), bool)
    y[1:] = rng.random((T - 1, n_names)) < 1.3 * q_next[:-1]
    for ds, share in SHOCKS.items():
        t = dates.get_loc(pd.Timestamp(ds))
        y[t] = False
        y[t, rng.choice(n_names, int(round(share * n_names)), replace=False)] = True
    x = np.where(y, 3.0 + rng.random((T, n_names)) * 2, rng.random((T, n_names)) * 2.9)
    tt, nn = np.meshgrid(np.arange(T), np.arange(n_names), indexing="ij")
    st = pd.DataFrame({"date": dates[tt.ravel()].strftime("%Y-%m-%d"), "ticker": np.asarray(tick)[nn.ravel()],
                       "x": np.round(x.ravel(), 4), "q_next": np.round(q_next.ravel(), 4)})
    mk = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "n_stocks": n_names})
    if late == "stock":
        st = pd.concat([st, pd.DataFrame({"date": ["2026-11-24"], "ticker": ["S00"], "x": [0.5],
                                          "q_next": [0.03]})], ignore_index=True)
    if late == "market":
        mk = pd.concat([mk, pd.DataFrame({"date": ["2026-11-24"], "n_stocks": [n_names]})], ignore_index=True)
    st.to_csv(d / "stock.csv.gz", index=False, compression="gzip")
    mk.to_csv(d / "market.csv", index=False)
    (d / "frozen.json").write_text(json.dumps({"dev_tail_climatology": 0.035,
                                               "universe": [f"U{j:03d}" for j in range(134)]}))
    return {"stock": d / "stock.csv.gz", "market": d / "market.csv", "frozen": d / "frozen.json"}


def run(script, files, out, *extra):
    """Run a script on synthetic files; the real estimation reference never applies to them."""
    cmd = [sys.executable, str(HERE / script), "--stock", str(files["stock"]), "--market", str(files["market"]),
           "--frozen", str(files["frozen"]), "--out", str(out), *extra]
    if "--reference" not in extra:
        cmd += ["--reference", "none"]
    return subprocess.run(cmd, capture_output=True, text=True, env=ENV, cwd=str(ROOT))


# --------------------------------------------------------------------------------------- refusal after cutoff

@pytest.mark.parametrize("late", ["stock", "market"])
@pytest.mark.parametrize("script", ["rules_h2.py", "oc_h2_episodes.py"])
def test_scripts_refuse_a_row_after_the_cutoff(tmp_path, late, script):
    files = make_panel(tmp_path / "in", late=late)
    out = tmp_path / "out.json"
    extra = (("--draws", "5", "--registered", "none") if script == "oc_h2_episodes.py" else ())
    r = run(script, files, out, *extra)
    assert r.returncode != 0
    assert "after 2026-11-23" in r.stderr
    assert not out.exists()


def test_loader_refuses_and_aligns(tmp_path):
    files = make_panel(tmp_path / "in", late="stock")
    with pytest.raises(SystemExit, match="after 2026-11-23"):
        rules_h2.load_insample_pairs(files["stock"], files["market"])
    # alignment: q on target session t is the previous session's q_next; a stock absent on t-1 is not scored
    d = tmp_path / "small"
    d.mkdir()
    cal = ["2026-11-17", "2026-11-18", "2026-11-19", "2026-11-20", "2026-11-23"]
    pd.DataFrame({"date": cal}).to_csv(d / "m.csv", index=False)
    rows = [("2026-11-17", "A", 0.1, 0.01), ("2026-11-18", "A", 3.5, 0.02), ("2026-11-19", "A", 0.2, 0.03),
            ("2026-11-23", "A", 3.0, 0.05),                       # A has no row on 11-20: 11-23 not scored
            ("2026-11-18", "B", 0.0, 0.04), ("2026-11-19", "B", 10.0, 0.06), ("2026-11-20", "B", 2.9999, 0.07)]
    pd.DataFrame(rows, columns=["date", "ticker", "x", "q_next"]).to_csv(d / "s.csv", index=False)
    p = rules_h2.load_insample_pairs(d / "s.csv", d / "m.csv")
    got = sorted((cal[t], p.tickers[c], q, y) for t, c, q, y in zip(p.pos, p.col, p.q, p.y))
    assert got == [("2026-11-18", "A", 0.01, 1.0), ("2026-11-19", "A", 0.02, 0.0),
                   ("2026-11-19", "B", 0.04, 1.0), ("2026-11-20", "B", 0.06, 0.0)]


# ------------------------------------------------------------------------------------------------- the rules

def test_event_threshold_is_the_reads():
    assert rules_h2.EVENT_X == model.TAIL_THRESHOLD


def _synthetic_sample():
    """Sessions 0..40 with 100 scored names each (session 30: 40 names, thin); hits per session as below."""
    hits = {3: 30, 5: 60, 12: 25, 13: 24, 17: 50, 23: 26, 30: 20, 40: 49}
    pos, y = [], []
    for s in range(41):
        n = 40 if s == 30 else 100
        k = hits.get(s, 2)
        pos += [s] * n
        y += [1.0] * k + [0.0] * (n - k)
    return np.array(pos), np.array(y)


def test_rules_on_a_synthetic_sample():
    pos, y = _synthetic_sample()
    c = rules_h2.classify_sample(pos, y)
    shock = c["pos"][c["shock"]].tolist()
    severe = c["pos"][c["severe"]].tolist()
    # share >= 1/4 (12: exactly 0.25, a shock day; 13: 0.24, not; 30: 0.5 but thin, never)
    assert shock == [3, 5, 12, 17, 23, 40]
    assert severe == [5, 17]                     # 40: 0.49 is not severe
    assert c["thin"].tolist() == [s == 30 for s in range(41)]
    eps = [(e["first"], e["last"], e["end"], e["shock_sessions"]) for e in c["episodes"]]
    # 3 and 5 are 2 apart; 12 is 7 after 5 (new); 17 is exactly 5 after 12 (same); 23 is 6 after 17 (new)
    assert eps == [(3, 5, 10, [3, 5]), (12, 17, 22, [12, 17]), (23, 23, 28, [23]), (40, 40, 40, [40])]
    assert rules_h2.episode_sessions(c["episodes"][1]).tolist() == list(range(12, 23))
    # last_pos beyond the last scored session extends the final span
    c2 = rules_h2.classify_sample(pos, y, last_pos=43)
    assert c2["episodes"][-1]["end"] == 43
    with pytest.raises(ValueError):
        rules_h2.classify_sample(pos, y, last_pos=39)


def test_rules_reject_bad_input():
    with pytest.raises(ValueError):
        rules_h2.session_table(np.array([0, 1]), np.array([1.0, 0.5]))
    with pytest.raises(ValueError):
        rules_h2.session_table(np.array([0.0, 1.0]), np.array([1.0, 0.0]))
    with pytest.raises(ValueError):
        rules_h2.classify(np.array([10]), np.array([11]))


def test_group_episodes_gap_parameter():
    assert [e["shock_sessions"] for e in rules_h2.group_episodes([1, 7, 13], 20, gap=6)] == [[1, 7, 13]]
    assert [e["shock_sessions"] for e in rules_h2.group_episodes([1, 7, 13], 20, gap=5)] == [[1], [7], [13]]
    assert rules_h2.group_episodes([], 20) == []


# ------------------------------------------------------------------------------- statistics and their pieces

def _verdict_h2(bss, slope):
    """report.verdicts' P-H2 row on a minimal results dict (every other field a dummy)."""
    ci = {"r": 0.5, "lo": 0.4, "hi": 0.6}
    res = {"vxn": {"M": {"d5_spearman": ci}, "H1b_d5_spearman_v2M_minus_v1legacy": {"diff": 0.0, "lo": -1, "hi": 1}},
           "tail_forecast": {"bss_vs_climatology": bss, "calibration": {"slope": slope, "se_slope": 0.1},
                             "brier_gain_vs_clim_t": 1.0, "bss_vs_ewma_abs": 0.0, "bss_vs_ewma_sq": 0.0},
           "thermometer": {"share_3sigma_loss_days_Z_ge_1.5": 1.0, "n_3sigma_loss_days": 1,
                           "share_panic_readings_without_2sigma_dip_in_5d": 0.0, "n_panic_readings": 1},
           "har_oos": {"oos_r2_har": 0.1, "oos_r2_har_M": 0.1, "dm_hln_t": 0.0, "dm_hln_p_one_sided": 0.5,
                       "mse_gain_mean": 0.0},
           "forward_returns_20d": {"slope_per_M": 0.0, "hodrick_1b_t": 0.0, "hodrick_1b_p": 0.5},
           "_dev_forward_slope_sign": 1.0}
    row = [r for r in report.verdicts(res) if r[0] == "H2"]
    assert len(row) == 1
    return row[0][3]


def test_pass_rule_is_the_reads():
    for bss in (-0.01, 0.0, 1e-12, 0.02):
        for slope in (0.79999, 0.8, 0.95, 1.25, 1.25001, 1.4):
            assert bool(oc.registered_pass(bss, slope)) == _verdict_h2(bss, slope), (bss, slope)


def test_sb_indices_are_the_reads_bootstrap():
    for n, block in ((50, 20.0), (37, 5.0)):
        a = oc.sb_indices(n, n, block, np.random.default_rng(3))
        b = stats.stationary_bootstrap_indices(n, block, np.random.default_rng(3))
        assert np.array_equal(a, b)
    idx = oc.sb_indices(30, 400, 20, np.random.default_rng(1))
    assert len(idx) == 400 and idx.min() >= 0 and idx.max() < 30


def test_weighted_calibration_matches_replicated_rows():
    rng = np.random.default_rng(0)
    q = 1 / (1 + np.exp(-(-3 + rng.normal(0, 0.8, 3000))))
    y = (rng.random(3000) < 1.2 * q).astype(float)
    w = rng.integers(1, 4, 3000)
    a = oc.weighted_calibration(q, y, w)
    b = stats.logistic_calibration(np.repeat(q, w), np.repeat(y, w))
    assert abs(a["slope"] - b["slope"]) < 1e-9 and abs(a["intercept"] - b["intercept"]) < 1e-9


def test_fast_path_equals_the_reads_functions(tmp_path):
    files = make_panel(tmp_path / "in")
    pairs = rules_h2.load_insample_pairs(files["stock"], files["market"])
    panel = oc.Panel(pairs, 0.035)
    rng = np.random.default_rng(5)
    ids = rng.integers(0, panel.nd, oc.N_SESSIONS)
    rows, lens = panel.rows(ids)
    c = stats.logistic_calibration(panel.q[rows], panel.y[rows], groups=np.repeat(np.arange(oc.N_SESSIONS), lens))
    cnt = np.bincount(ids, minlength=panel.nd).astype(float)
    bss = 1 - (cnt @ panel.Lm) / (cnt @ panel.Lc)
    bss_e, slope_e, n_e = panel.explicit_stats(ids, lambda v: v)
    assert n_e == len(rows) and abs(bss - bss_e) < 1e-12 and abs(c["slope"] - slope_e) < 1e-10
    # affine equivariance: the slope of a rescaled q is the slope of q times b / b0
    m, k = -3.3, 1.4
    tr = lambda v: 1 / (1 + np.exp(-(m + (np.log(v / (1 - v)) - m) * k)))  # noqa: E731
    _, slope_k, _ = panel.explicit_stats(ids, tr)
    assert abs(slope_k - c["slope"] / k) < 1e-8


# ------------------------------------------------------------------------------------------- determinism

def _is_canonical(text):
    return text == json.dumps(json.loads(text), sort_keys=True, indent=1) + "\n"


def test_outputs_are_deterministic(tmp_path):
    files = make_panel(tmp_path / "in")
    outs = []
    for k in (1, 2):    # one process, then two: the same bytes
        o = tmp_path / f"oc{k}.json"
        r = run("oc_h2_episodes.py", files, o, "--draws", "12", "--check-draws", "1", "--reference", "none",
                "--registered", "none", "--jobs", str(k))
        assert r.returncode == 0, r.stderr
        outs.append(o.read_bytes())
    assert outs[0] == outs[1]
    text = outs[0].decode()
    assert _is_canonical(text)
    doc = json.loads(text)
    assert doc["design"]["draws_per_world_and_block"] == 12
    assert set(doc["oc"]) == {"w2026", "one_episode", "one_episode_resampled", "insample"}
    ep = doc["worlds"]["one_episode"]["episode"]
    assert ep["first_shock_day"] == "2025-04-03" and ep["last_shock_day"] == "2025-04-10"
    assert doc["worlds"]["one_episode_resampled"]["episode"] == ep
    for k in ("population_slope_b0", "pivot_mean_logit_q", "per_b"):     # the same population
        assert doc["worlds"]["one_episode_resampled"][k] == doc["worlds"]["one_episode"][k]
    assert "upper bounds" in doc["worlds"]["one_episode"]["note"]
    # severe days in the synthetic panel: 3 in April 2025, 2 in 2026
    assert {w: doc["worlds"][w]["severe_days_in_population"] for w in doc["worlds"]} == {
        "w2026": 2, "one_episode": 5, "one_episode_resampled": 5, "insample": 5}
    for name, w in doc["oc"].items():
        k_max = doc["worlds"][name]["severe_days_in_population"]
        for bk, blk in w.items():
            assert blk["verification"]["draws_checked"] == 1
            assert set(blk["by_b"]) == {"b_1.25", "b_1.00", "b_0.90", "b_0.80", "b_0.70"}
            sd = blk["severe_days_per_draw"]
            assert list(sd["share_by_distinct_count"]) == [str(k) for k in range(k_max + 1)]
            assert abs(sum(sd["share_by_distinct_count"].values()) - 1) < 1e-6
            assert sd["distinct_mean"] <= sd["copies_mean"]
            cond = doc["conditional_on_severe_days"][name][bk]
            cells = cond["by_distinct_count"]
            assert list(cells) == [str(k) for k in range(k_max + 1)]
            assert sum(c["draws"] for c in cells.values()) == 12
            assert sum(c["draws"] for c in cond["audit_bins_copies"].values()) == 12
            for k, c in cells.items():
                if c["draws"]:
                    assert 0 <= c["share_with_a_repeated_severe_session"] <= 1
                    assert c["mean_severe_copies"] >= int(k)
                    assert c["no_repeat"]["draws"] <= c["draws"]
                    if k == "0":
                        assert c["no_repeat"]["draws"] == c["draws"]
    assert doc["oc"]["one_episode"]["block_20"]["severe_days_per_draw"]["distinct_mean"] >= 3
    rr = []
    for k in (1, 2):
        o = tmp_path / f"rules{k}.json"
        r = run("rules_h2.py", files, o)
        assert r.returncode == 0, r.stderr
        rr.append(o.read_bytes())
    assert rr[0] == rr[1]
    assert _is_canonical(rr[0].decode())
    rdoc = json.loads(rr[0])
    rule = rdoc["rule"]
    assert rule["frozen_universe_names"] == 134 and rule["min_scored_is_half_the_frozen_universe"] is True
    assert set(rule["text"]) == {"shock_day", "severe_day", "episode", "positions", "input", "distinct_from"}
    ev = rdoc["insample"]
    assert [s["date"] for s in ev["shock_days"]] == sorted(SHOCKS)
    assert [s["date"] for s in ev["severe_days"]] == ["2025-04-03", "2025-04-04", "2025-04-10", "2026-06-05",
                                                      "2026-11-05"]
    assert ev["counts"]["episodes"] == 5
    assert ev["scored"]["estimation_reference"] is None              # --reference none
    # the synthetic calendar is every weekday, so NYSE holidays are rows on no NYSE session
    cc = ev["calendar_check"]
    assert "2025-04-18" in cc["rows_on_no_nyse_session"] and cc["rows_equal_the_nyse_schedule"] is False
    assert "differs from the NYSE schedule" in rdoc["source"]["a1_mask_note"]
    assert "two NYSE sessions" in rdoc["source"]["a1_mask_note"]
    assert "read_companions.py" in rdoc["source"]["after_the_read"]
    assert "[2.99995, 3)" in rdoc["source"]["after_the_read_cross_check"]


def test_different_seed_changes_the_draws(tmp_path):
    files = make_panel(tmp_path / "in")
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    common = ("--draws", "6", "--check-draws", "0", "--reference", "none", "--registered", "none")
    assert run("oc_h2_episodes.py", files, a, *common).returncode == 0
    assert run("oc_h2_episodes.py", files, b, *common, "--seed", "11").returncode == 0
    assert json.loads(a.read_text())["oc"] != json.loads(b.read_text())["oc"]


# ------------------------------------------------------------------------------- exact bounds in the rules

def test_inside_4dp_and_ceil_3dp_round_toward_safety():
    a, b = rules_h2.inside_4dp(Fraction(32, 134), Fraction(38, 134))
    assert (float(a), float(b)) == (0.2389, 0.2835)
    a, b = rules_h2.inside_4dp(Fraction(58, 123), Fraction(66, 123))
    assert (float(a), float(b)) == (0.4716, 0.5365)
    # an open lower bound on the 4-dp grid is excluded; a closed upper bound on it is included
    a, b = rules_h2.inside_4dp(Fraction(1, 4), Fraction(3, 10))
    assert (a, b) == (Fraction(2501, 10000), Fraction(3, 10))
    assert rules_h2.inside_4dp(Fraction(2500001, 10 ** 7), Fraction(2500009, 10 ** 7)) is None
    assert rules_h2.ceil_3dp(0.09291) == 0.093 and rules_h2.ceil_3dp(0.25) == 0.25


def test_threshold_gap_is_exact_at_its_ends():
    # shares 32/134 (below 1/4), 38/134 and 50/100 (at or above), and a thin session that never counts
    n_scored = np.array([134, 134, 100, 40])
    n_event = np.array([32, 38, 50, 39])
    thin = n_scored < rules_h2.MIN_SCORED
    g = rules_h2.threshold_gap(n_event, n_scored, thin, 1, 4)
    assert g["largest_share_below_as_count"] == "32/134" and g["smallest_share_at_or_above_as_count"] == "38/134"
    assert g["days_at_or_above"] == 2
    lo, hi = (Fraction(t) for t in g["same_days_for_any_4dp_threshold_from_to"])
    for t, days in ((lo, 2), (hi, 2), (hi + Fraction(1, 10000), 1), (lo - Fraction(1, 10000), 3)):
        assert int(np.sum([Fraction(int(e), int(n)) >= t for e, n in zip(n_event[~thin], n_scored[~thin])])) == days
    assert rules_h2.threshold_gap(np.array([1]), np.array([100]), np.array([False]), 1, 4)[
        "smallest_share_at_or_above"] is None


def test_calendar_check_and_a_dropped_session(tmp_path):
    """A NYSE session missing for every name is no row: the next row's x spans two NYSE sessions, P-H2's
    alignment scores it (so the rules classify it), and the calendar check lists the session."""
    cal = ["2026-11-16", "2026-11-17", "2026-11-19", "2026-11-20", "2026-11-21"]   # 11-18 dropped, 11-21 a Saturday
    cc = rules_h2.calendar_check(pd.DatetimeIndex(cal))
    assert cc["nyse_sessions_with_no_row"] == ["2026-11-18"]
    assert cc["rows_on_no_nyse_session"] == ["2026-11-21"]
    assert cc["rows_equal_the_nyse_schedule"] is False
    assert "differs from the NYSE schedule" in rules_h2.a1_note(cc)
    full = rules_h2.calendar_check(pd.bdate_range("2026-11-16", "2026-11-20"))
    assert full["rows_equal_the_nyse_schedule"] is True and "neither case occurs" in rules_h2.a1_note(full)
    d = tmp_path / "cal"
    d.mkdir()
    pd.DataFrame({"date": cal[:4]}).to_csv(d / "m.csv", index=False)
    rows = [(c, t, 0.5, 0.03) for c in cal[:4] for t in ("A", "B")]
    pd.DataFrame(rows, columns=["date", "ticker", "x", "q_next"]).to_csv(d / "s.csv", index=False)
    p = rules_h2.load_insample_pairs(d / "s.csv", d / "m.csv")
    scored = sorted({(cal[t], cal[t - 1]) for t in p.pos})
    assert ("2026-11-19", "2026-11-17") in scored        # the target after the dropped session is scored


def test_reference_check_refuses_a_different_scored_set(tmp_path):
    files = make_panel(tmp_path / "in")
    pairs = rules_h2.load_insample_pairs(files["stock"], files["market"])
    n, ev = len(pairs.y), int(pairs.y.sum())
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps({"tail_forecast": {"n": n, "event_rate": ev / n}}))
    bad.write_text(json.dumps({"tail_forecast": {"n": n - 1, "event_rate": ev / (n - 1)}}))
    assert rules_h2.reference_check(pairs, good)["equal_to_the_csv_counts"] is True
    with pytest.raises(SystemExit, match="refusing"):
        rules_h2.reference_check(pairs, bad)
    out = tmp_path / "rules.json"
    r = run("rules_h2.py", files, out, "--reference", str(bad))
    assert r.returncode != 0 and "refusing" in r.stderr and not out.exists()
    r = run("rules_h2.py", files, out, "--reference", str(good))
    assert r.returncode == 0, r.stderr
    assert json.loads(out.read_text())["insample"]["scored"]["estimation_reference"]["n"] == n


# --------------------------------------------------------------------- distinct severe days, resampled episode

def test_count_in_draw_counts_copies_and_distinct_sessions():
    flags = np.array([True, False, True, True, False])
    cnt = np.array([2.0, 5.0, 0.0, 1.0, 0.0])          # session 0 drawn twice, session 3 once
    assert oc.count_in_draw(cnt, flags) == (3, 2)
    assert oc.count_in_draw(np.zeros(5), flags) == (0, 0)


def test_conditional_cells_count_distinct_severe_days():
    """Draws: (copies, distinct) = (0, 0), (1, 1), (3, 1), (2, 2), (4, 2); k_max = 2."""
    sev = np.array([0, 1, 3, 2, 4])
    dist = np.array([0, 1, 1, 2, 2])
    n = len(sev)
    sim = {"slope_raw": np.array([0.9, 1.0, 1.1, 0.95, 1.05]), "severe": sev, "severe_distinct": dist,
           "bss": {b: np.full(n, 0.01) for b in oc.SLOPES}, "bss_raw": np.full(n, 0.01)}
    c = oc.conditional(sim, 1.0, 2)
    cells = c["by_distinct_count"]
    assert [cells[k]["draws"] for k in ("0", "1", "2")] == [1, 2, 2]
    assert cells["1"]["share_with_a_repeated_severe_session"] == 0.5
    assert cells["1"]["mean_severe_copies"] == 2.0
    assert cells["1"]["no_repeat"]["draws"] == 1 and cells["2"]["no_repeat"]["draws"] == 1
    assert c["audit_bins_copies"]["3+"]["draws"] == 2 and c["audit_bins_distinct"]["3+"]["draws"] == 0
    assert c["audit_bins_copies"]["1-2"]["draws"] == 2 and c["audit_bins_distinct"]["1-2"]["draws"] == 4
    assert "audit_method_recentred_p_pass" in c["audit_bins_copies"]["0"]["by_b"]["b_1.00"]
    sim["severe_distinct"] = np.array([0, 1, 1, 2, 3])
    with pytest.raises(RuntimeError):
        oc.conditional(sim, 1.0, 2)


def test_episode_worlds_draw_the_span_fixed_or_with_replacement(tmp_path):
    files = make_panel(tmp_path / "in")
    pairs = rules_h2.load_insample_pairs(files["stock"], files["market"])
    panel = oc.Panel(pairs, 0.035)
    worlds, episode = oc.build_worlds(panel)
    fixed, resampled = worlds["one_episode"], worlds["one_episode_resampled"]
    span = fixed["fixed"]
    L = len(span)
    assert L == episode["span_sessions"] and np.array_equal(resampled["fixed"], span)
    assert np.array_equal(fixed["weight"], resampled["weight"])
    # the span-fixed world draws exactly what it drew before this variant existed
    a = oc.draw_ids(fixed, 20, np.random.default_rng(9))
    rng = np.random.default_rng(9)
    old = np.concatenate([span, fixed["pool"][oc.sb_indices(len(fixed["pool"]), oc.N_SESSIONS - L, 20, rng)]])
    assert np.array_equal(a, old)
    rng = np.random.default_rng(10)
    differs = 0
    for _ in range(20):
        ids = oc.draw_ids(resampled, 20, rng)
        assert len(ids) == oc.N_SESSIONS
        assert np.isin(ids[:L], span).all() and np.isin(ids[L:], resampled["pool"]).all()
        differs += not np.array_equal(np.sort(ids[:L]), np.sort(span))
    assert differs > 0
    d1, b1, _, _ = oc.describe_world(panel, "one_episode", fixed, episode)
    d2, b2, _, _ = oc.describe_world(panel, "one_episode_resampled", resampled, episode)
    assert b1 == b2 and d1["pivot_mean_logit_q"] == d2["pivot_mean_logit_q"] and d1["per_b"] == d2["per_b"]
