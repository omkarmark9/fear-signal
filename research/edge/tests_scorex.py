"""Tests of the events/supply scorer (scorex.py) on synthetic run files, bars and outcomes (A10: the `other` column).
  python -m pytest -q research/edge/tests_scorex.py"""
import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from research.edge import scorex

NOTE_R = ("Q: ... resolves: R = official close on exit_day 2026-12-18 / official close on 2026-12-10 - 1 "
          "(primary-exchange closes as in the run bars)")


def _row(section, key, event, model, market=np.nan, unit="prob", flags="", note="", exit_day="2026-12-18",
         asof="2026-12-11 06:40:00"):
    return {"run": "2026-12-10_am", "origin": "2026-12-10", "asof_ny": asof, "section": section, "key": key,
            "event": event, "model": model, "market": market, "unit": unit, "flags": flags, "note": note,
            "exit_day": exit_day, "market_method": "x"}


def _bars():
    d = pd.to_datetime(["2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17",
                        "2026-12-18"])
    mu = pd.DataFrame({"date": d, "ticker": "MU", "close": [100, 101, 99, 102, 104, 103, 110.0]})
    return mu


def _write(tmp, rows, outcomes):
    run = Path(tmp) / "2026-12-10_am.csv"
    pd.DataFrame(rows).to_csv(run, index=False)
    oc = Path(tmp) / "outcomes.csv"
    pd.DataFrame(outcomes, columns=scorex.OUT_COLS).to_csv(oc, index=False)
    return run, oc


def test_move_rows_pinball_mean_and_coverage():
    rows = [_row("events.move", "MU:2026-12-17", f"R_q{l:02d}", m, mk, unit="return", note=NOTE_R)
            for l, m, mk in ((5, -0.3, -0.25), (25, -0.1, -0.1), (50, 0.0, 0.0), (75, 0.15, 0.05), (95, 0.4, 0.08))]
    rows += [_row("events.move", "MU:2026-12-17", "E_absR", 0.2, 0.13, unit="return", note=NOTE_R),
             _row("events.move", "MU:2026-12-17", "straddle_move", 0.2, 0.135, unit="return", note=NOTE_R),
             _row("events.move", "MU:2026-12-17", "shrink_w", 0.25, unit="level", flags="no_score", note=NOTE_R)]
    with tempfile.TemporaryDirectory() as tmp:
        run, oc = _write(tmp, rows, [])
        R, C, s = scorex.score_all([run], _bars(), oc)
    y = 110 / 100 - 1
    q = R[R["kind"] == "quantile"].set_index("level")
    assert len(q) == 5 and abs(q.loc[0.95, "y"] - y) < 1e-12
    # pinball: y = 0.10 above q75 model 0.15? no: 0.10 < 0.15 -> (0.10 - 0.15) * (0.75 - 1) = 0.0125
    assert abs(q.loc[0.75, "pl_model"] - 0.0125) < 1e-12
    # market q75 0.05 < y: (0.10 - 0.05) * 0.75 = 0.0375
    assert abs(q.loc[0.75, "pl_market"] - 0.0375) < 1e-12
    m = R[R["kind"] == "mean"].set_index("event")
    assert abs(m.loc["E_absR", "se_model"] - (0.2 - 0.1) ** 2) < 1e-12
    assert abs(m.loc["straddle_move", "se_market"] - (0.135 - 0.1) ** 2) < 1e-12
    assert "shrink_w" not in set(R["event"])
    c = C.iloc[0]
    assert c["in90_model"] == 1.0 and c["in90_market"] == 0.0 and c["in50_model"] == 1.0 and c["in50_market"] == 0.0
    assert s["events:quantile"]["n_rows"] == 5 and s["events:mean"]["n_rows"] == 2
    assert R["cluster"].iloc[0] == "2026-W51"



def test_move_rows_other_column_scored():
    """A10: the challenger in `other` is scored beside the model (pinball, squared error, coverage, binary log score
    and Brier; model minus other over clusters, positive = model better)."""
    rows = [dict(_row("events.move", "MU:2026-12-17", f"R_q{l:02d}", m, mk, unit="return", note=NOTE_R), other=o)
            for l, m, mk, o in ((5, -0.3, -0.25, -0.35), (25, -0.1, -0.1, -0.12), (50, 0.0, 0.0, 0.0),
                                (75, 0.15, 0.05, 0.2), (95, 0.4, 0.08, 0.5))]
    rows += [dict(_row("events.move", "MU:2026-12-17", "E_absR", 0.2, 0.13, unit="return", note=NOTE_R), other=0.25)]
    rows += [dict(_row("events.beat", "ORCL:2026-12-15", "eps_beat_consensus", 0.8, 0.7), other=0.6),
             _row("events.beat", "AVGO:2026-12-11", "eps_beat_consensus", 0.9)]
    oc = [{"part": "events", "key": "ORCL:2026-12-15", "event": "eps_beat_consensus", "y": "1",
           "published_ny": "2026-12-15 16:10"},
          {"part": "events", "key": "AVGO:2026-12-11", "event": "eps_beat_consensus", "y": "0",
           "published_ny": "2026-12-11 16:10"}]
    with tempfile.TemporaryDirectory() as tmp:
        run, ocf = _write(tmp, rows, oc)
        R, C, s = scorex.score_all([run], _bars(), ocf)
    q = R[R["kind"] == "quantile"].set_index("level")
    # y = 0.10 below the challenger's q75 0.20: (0.10 - 0.20) * (0.75 - 1) = 0.025
    assert abs(q.loc[0.75, "pl_other"] - 0.025) < 1e-12 and abs(q.loc[0.75, "pl_model"] - 0.0125) < 1e-12
    m = R[R["kind"] == "mean"].set_index("event")
    assert abs(m.loc["E_absR", "se_other"] - (0.25 - 0.1) ** 2) < 1e-12
    b = R[R["kind"] == "binary"].set_index("key")
    assert abs(b.loc["ORCL:2026-12-15", "ls_other"] - math.log(0.6)) < 1e-12
    assert abs(b.loc["ORCL:2026-12-15", "br_other"] - 0.16) < 1e-12
    assert np.isnan(b.loc["AVGO:2026-12-11", "ls_other"])                     # no challenger number: not scored
    assert C.iloc[0]["in90_other"] == 1.0 and C.iloc[0]["in50_other"] == 1.0
    assert s["events:quantile"]["with_other"] == 5 and "model_minus_other_pinball" in s["events:quantile"]
    assert s["events:mean"]["with_other"] == 1 and "model_minus_other_sqerr" in s["events:mean"]
    mo = s["events:binary"]["model_minus_other_logscore"]
    assert s["events:binary"]["with_other"] == 1 and mo["n_rows"] == 1
    assert abs(mo["mean"] - (math.log(0.8) - math.log(0.6))) < 1e-12
    assert s["events:coverage"]["in90_other"] == 1.0 and s["events:coverage"]["n_with_other"] == 1


def test_files_without_other_score_as_before():
    """A10: a file without the `other` column, or with no number in it, scores exactly as before: the same records,
    coverage and summary, and no `other` field anywhere."""
    rows = [_row("events.move", "MU:2026-12-17", f"R_q{l:02d}", m, mk, unit="return", note=NOTE_R)
            for l, m, mk in ((5, -0.3, -0.25), (25, -0.1, -0.1), (50, 0.0, 0.0), (75, 0.15, 0.05), (95, 0.4, 0.08))]
    rows += [_row("events.move", "MU:2026-12-17", "E_absR", 0.2, 0.13, unit="return", note=NOTE_R),
             _row("events.beat", "ORCL:2026-12-15", "eps_beat_consensus", 0.8, 0.7)]
    oc = [{"part": "events", "key": "ORCL:2026-12-15", "event": "eps_beat_consensus", "y": "1",
           "published_ny": "2026-12-15 16:10"}]
    out = []
    for other in (None, np.nan):
        rr = [r if other is None else dict(r, other=other) for r in rows]
        with tempfile.TemporaryDirectory() as tmp:
            run, ocf = _write(tmp, rr, oc)
            out.append(scorex.score_all([run], _bars(), ocf))
    (R0, C0, s0), (R1, C1, s1) = out
    assert not any("other" in c for c in list(R0.columns) + list(C0.columns))
    assert R0.equals(R1) and C0.equals(C1) and s0 == s1
    assert not any("other" in k for v in s0.values() if isinstance(v, dict) for k in v)


def test_binary_rules_ties_void_and_event_lines():
    rows = [
        _row("events.mu", "MU:2026-12-17", "fq2_rev_guide_mid_gt_61.5B", 0.85),
        _row("events.mu", "MU:2026-12-17", "fq2_gm_guide_mid_ge_86.25", 0.78),
        _row("events.mu", "MU:2026-12-17", "fq1_rev_gt_guide_mid_61.5B", 0.94),
        _row("events.mu", "MU:2026-12-17", "fq2_rev_guide_q50", 74.0, unit="usd_bn"),
        _row("events.mu", "MU:2026-12-17", "fq2_no_kill", 0.74),
        _row("events.beat", "ORCL:2026-12-15", "eps_beat_consensus", 0.8, 0.7),
        _row("events.beat", "ORCL:2026-12-15", "rev_beat_consensus", 0.6, flags="no_score;no_score_reason=x"),
        _row("supply_korea", "kr_semis_2026-12", "p_gt_62977", 0.9, unit="prob", exit_day="2026-12-31"),
        _row("supply_korea", "kr_semis_2026-12", "p_ge_70000", 0.7, unit="prob", exit_day="2026-12-31"),
        _row("supply_korea", "kr_semis_2026-12", "p_yoy_gt_264.9", 0.44, unit="prob", exit_day="2026-12-31"),
        _row("supply_korea", "kr_semis_2026-12", "q50", 71000.0, unit="usd_m", exit_day="2026-12-31"),
        _row("supply_mem", "tf_dram_1q27_table", "p_mid_le_0", 0.19, exit_day="2027-01-15"),
        _row("supply_mem", "tf_dram_1q27_table", "p_lo_le_0", 0.22, exit_day="2027-01-15"),
        _row("supply_capex", "capex_orcl_2026-11", "p_gt_prev_qtr_28.499", 0.78, exit_day="2026-12-14"),
        _row("supply_capex", "capex_msft_2026-12", "p_gt_42.6_guide_ex_fl", 0.69, exit_day="2027-01-27"),
        # logged after publication: void
        _row("supply_gpu", "ornn_avg_h100_2026-12", "p_above_2.40", 0.98, 0.995, exit_day="2027-01-02",
             asof="2027-01-03 06:40:00"),
        _row("supply_gpu", "ornn_avg_h200_2026-12", "p_above_5.00", 0.98, 0.99, exit_day="2027-01-02"),
    ]
    oc = [
        {"part": "events", "key": "MU:2026-12-17", "quantity": "fq2_rev_guide", "value": "61.5",
         "published_ny": "2026-12-17 16:05"},          # equal: gt resolves No
        {"part": "events", "key": "MU:2026-12-17", "quantity": "fq2_gm_guide", "value": "86.25",
         "published_ny": "2026-12-17 16:05"},          # equal: ge resolves Yes
        {"part": "events", "key": "MU:2026-12-17", "quantity": "fq1_rev", "value": "64.2",
         "published_ny": "2026-12-17 16:05"},
        {"part": "events", "key": "MU:2026-12-17", "event": "fq2_no_kill", "y": "0",
         "published_ny": "2026-12-17 16:05"},
        {"part": "events", "key": "ORCL:2026-12-15", "event": "eps_beat_consensus", "y": "1",
         "published_ny": "2026-12-15 16:10"},
        {"part": "supply", "key": "kr_semis_2026-12", "quantity": "value", "value": "70000",
         "published_ny": "2027-01-01 09:00"},
        {"part": "supply", "key": "kr_semis_2026-12", "quantity": "yoy", "value": "264.9",
         "published_ny": "2027-01-01 09:00"},
        {"part": "supply", "key": "tf_dram_1q27_table", "quantity": "mid", "value": "5.5",
         "published_ny": "2027-01-05 01:00"},
        {"part": "supply", "key": "tf_dram_1q27_table", "quantity": "lo", "value": "-2",
         "published_ny": "2027-01-05 01:00"},
        {"part": "supply", "key": "capex_orcl_2026-11", "quantity": "value", "value": "30.1",
         "published_ny": "2026-12-14 16:10"},
        {"part": "supply", "key": "capex_msft_2026-12", "quantity": "value", "value": "41.0",
         "published_ny": "2027-01-27 16:10"},
        {"part": "supply", "key": "ornn_avg_h100_2026-12", "quantity": "value", "value": "2.55",
         "published_ny": "2027-01-02 09:00"},
        {"part": "supply", "key": "ornn_avg_h200_2026-12", "quantity": "value", "value": "5.00",
         "published_ny": "2027-01-02 09:00"},          # equal: above resolves No
    ]
    with tempfile.TemporaryDirectory() as tmp:
        run, ocf = _write(tmp, rows, oc)
        R, C, s = scorex.score_all([run], pd.DataFrame(columns=["date", "ticker", "close"]), ocf)
    b = R.set_index(["key", "event"])
    assert b.loc[("MU:2026-12-17", "fq2_rev_guide_mid_gt_61.5B"), "y"] == 0
    assert b.loc[("MU:2026-12-17", "fq2_gm_guide_mid_ge_86.25"), "y"] == 1
    assert b.loc[("MU:2026-12-17", "fq1_rev_gt_guide_mid_61.5B"), "y"] == 1
    assert b.loc[("MU:2026-12-17", "fq2_no_kill"), "y"] == 0
    assert abs(b.loc[("MU:2026-12-17", "fq2_rev_guide_q50"), "pl_model"] - (61.5 - 74.0) * (0.5 - 1)) < 1e-12
    e = b.loc[("ORCL:2026-12-15", "eps_beat_consensus")]
    assert abs(e["ls_model"] - math.log(0.8)) < 1e-12 and abs(e["ls_market"] - math.log(0.7)) < 1e-12
    assert abs(e["br_model"] - 0.04) < 1e-12
    assert ("ORCL:2026-12-15", "rev_beat_consensus") not in b.index           # no_score
    assert b.loc[("kr_semis_2026-12", "p_gt_62977"), "y"] == 1
    assert b.loc[("kr_semis_2026-12", "p_ge_70000"), "y"] == 1                # equal: ge resolves Yes
    assert b.loc[("kr_semis_2026-12", "p_yoy_gt_264.9"), "y"] == 0            # equal: gt resolves No
    assert abs(b.loc[("kr_semis_2026-12", "q50"), "pl_model"] - (70000 - 71000) * (0.5 - 1)) < 1e-9
    assert b.loc[("tf_dram_1q27_table", "p_mid_le_0"), "y"] == 0
    assert b.loc[("tf_dram_1q27_table", "p_lo_le_0"), "y"] == 1
    assert b.loc[("capex_orcl_2026-11", "p_gt_prev_qtr_28.499"), "y"] == 1
    assert b.loc[("capex_msft_2026-12", "p_gt_42.6_guide_ex_fl"), "y"] == 0
    assert ("ornn_avg_h100_2026-12", "p_above_2.40") not in b.index          # logged after publication: void
    assert b.loc[("ornn_avg_h200_2026-12", "p_above_5.00"), "y"] == 0        # equal: above resolves No
    assert b.loc[("kr_semis_2026-12", "p_gt_62977"), "cluster"] == "supply_korea:2027-01-01"
    assert b.loc[("ORCL:2026-12-15", "eps_beat_consensus"), "cluster"] == "2026-W51"
    assert s["events:binary"]["n_rows"] == 5 and s["supply:binary"]["n_rows"] == 8   # h100 row void


def test_cluster_t_rule():
    rng = np.random.default_rng(0)
    c = pd.Series([f"w{i // 3}" for i in range(60)])
    d = pd.Series(0.05 + 0.01 * rng.standard_normal(60))
    out = scorex.cluster_t(d, c)
    assert out["n_clusters"] == 20 and out["t"] > 2 and out["a6_rule_informational"]
    few = scorex.cluster_t(d[:30], c[:30])
    assert few["n_clusters"] == 10 and not few["a6_rule_informational"]


def test_event_line_needs_binary_y():
    with tempfile.TemporaryDirectory() as tmp:
        oc = Path(tmp) / "o.csv"
        pd.DataFrame([{"part": "events", "key": "A:2026-12-15", "event": "eps_beat_consensus", "y": "yes"}],
                     columns=scorex.OUT_COLS).to_csv(oc, index=False)
        try:
            scorex.load_outcomes(oc)
        except ValueError:
            return
        raise AssertionError("a non-binary y must be refused")


def test_due_lists_missing_outcomes_once():
    rows = [_row("supply_korea", "kr_semis_2026-12", "p_gt_62977", 0.9, exit_day="2026-12-31",
                 note="event: ... resolves: MOTIE release"),
            _row("supply_korea", "kr_semis_2026-12", "q50", 71000.0, unit="usd_m", exit_day="2026-12-31"),
            _row("supply_gpu", "c10_joint", "p_both_same_day_by_20270115", 0.6, exit_day="2027-01-15"),
            _row("events.mu", "MU:2026-12-17", "fq2_rev_guide_mid_gt_61.5B", 0.85, exit_day="2026-12-17"),
            _row("events.mu", "MU:2026-12-17", "dec18_buy_rule", np.nan, exit_day="2026-12-17")]
    with tempfile.TemporaryDirectory() as tmp:
        run, oc = _write(tmp, rows, [])
        d = scorex.due([run], pd.Timestamp("2027-01-01"), oc)
    got = set(zip(d["key"], d["needed"]))
    assert got == {("kr_semis_2026-12", "quantity:value"), ("MU:2026-12-17", "quantity:fq2_rev_guide")}, got
    assert int(d.set_index("key").loc["kr_semis_2026-12", "rows"]) == 2
