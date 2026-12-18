"""The message (LIVE_LETF 9.10) and the hook (section 16); test list 19.2 "message and hook": at most 8 lines, the
fixed closer, no banned word, no dollar amount; the hook's v1 output pinned; forecast columns unchanged by the
hook."""
from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import pandas as pd
import pytest

import fyl_common as C
import fyl_hook as HOOK
import fyl_message as MSG
import fyl_run as RUN
import fyl_world as W

T = "2026-12-18"
CLOSER = "Forecasts only. No rule has passed a test; nothing here says buy, sell or how much."


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return W.prepare(tmp_path_factory.mktemp("base"), T)


@pytest.fixture(scope="module")
def sealed(base, tmp_path_factory):
    w = W.clone(base[0], tmp_path_factory.mktemp("sealed"))
    mk = W.make_ctx_factory(w)
    a = W.am(w, mk, T)
    p = W.pm(w, mk, T)
    assert a["finish"]["exit"] == 0 and p["finish"]["exit"] == 0
    return w


def runs(w):
    return w.root / "outputs" / "fy" / "runs"


# --------------------------------------------------------------------------- the message of a sealed run

@pytest.mark.parametrize("kind", ["am", "pm"])
def test_sealed_message_shape(sealed, kind):
    rid = f"{T}_{kind}"
    text = (runs(sealed) / f"{rid}.msg.txt").read_text()
    lines = text.rstrip("\n").split("\n")
    assert len(lines) <= 8 and lines[-1] == CLOSER
    assert MSG.check(text) == []
    for ln in lines[:-1]:
        assert MSG.banned_hits(ln) == [], ln
        assert "$" not in ln and not re.search(r"\d\s*(usd|dollars?)\b", ln, re.I)
        for w in ("option", "account", "balance", "position"):
            assert w not in ln.lower()
    wide_b = (runs(sealed) / f"{rid}.csv").read_bytes()
    wide = pd.read_csv(runs(sealed) / f"{rid}.csv")
    if kind == "am":
        assert lines[0] == f"FY am {T} | preview, not the record (the pm run is)"
    else:
        mv, cv = wide["model_version"].iloc[0], wide["cmp_version"].iloc[0]
        assert lines[0] == (f"FY pm {T} | entry at today's close | {len(wide)} funds, {wide['pair_id'].nunique()} "
                            f"pairs | model {mv} vs {cv} | no tested rule yet")
    assert lines[1].startswith("Market (context only): VIX ")
    assert re.search(r"\| VIX/VIX3M [0-9.\-]+ \(prev close\) \| VXN [0-9.\-]+ \(prev close\)", lines[1])
    assert lines[2].startswith("Model tilts to tp: ") and lines[3].startswith("Model tilts to st: ")
    assert lines[4].startswith("Networking/optics (") and "| earnings in hold: " in lines[4]
    assert lines[5].startswith("Flags: earnings cut ")
    extra = "(+grid, run.json)" if kind == "pm" else "(+run.json)"
    sha8 = hashlib.sha256(wide_b).hexdigest()[:8]
    assert re.fullmatch(rf"Files: outputs/fy/runs/{rid}\.csv {re.escape(extra)} sha256 {sha8} \| sealed "
                        r"\d\d:\d\d ET \| warnings: .+", lines[6])
    # lines 3-4: pair leaders with hold_eff >= 5 and no quote/state flag, by the tilt, three each way
    lead = wide[(wide["pair_rank"] == 1) & (wide["hold_eff"] >= 5) & wide["p_tp_m"].notna()].copy()
    lead = lead[[not ({f.split(":")[0] for f in str(x).split(";") if f and x == x} & set(MSG.BLOCK_FLAGS))
                 for x in lead["flags"]]]
    lead["tilt"] = (lead["p_tp_m"] - lead["p_tp_c"]) - (lead["p_stop_m"] - lead["p_stop_c"])
    lead["cap"] = lead["capacity_usd"].fillna(0.0)
    up = lead.sort_values(["tilt", "cap", "ticker"], ascending=[False, False, True])["ticker"].head(3).tolist()
    dn = lead.sort_values(["tilt", "cap", "ticker"], ascending=[True, False, True])["ticker"].head(3).tolist()
    assert re.findall(r"(?:: |; )([A-Z]+) tp ", lines[2]) == up
    assert re.findall(r"(?:: |; )([A-Z]+) tp ", lines[3]) == dn


# --------------------------------------------------------------------------- the builder on a hand-made frame

def wide_frame(n: int = 8) -> pd.DataFrame:
    rows = []
    for i in range(n):
        tilt = 0.04 * (i - n / 2)
        rows.append({"ticker": f"F{chr(65 + i)}X", "pair_id": f"U{i}:3", "pair_rank": 1, "hold_eff": 30,
                     "p_tp_m": round(0.30 + tilt / 2, 4), "p_tp_c": 0.30, "p_stop_m": round(0.20 - tilt / 2, 4),
                     "p_stop_c": 0.20, "flags": "", "capacity_usd": 1e6 * (i + 1), "netoptics": 0,
                     "earn_in_hold": 0, "earn_next": ""})
    df = pd.DataFrame(rows)
    df.loc[1, "hold_eff"] = 3                                             # too short: never ranked
    df.loc[2, "flags"] = "stale_quote"                                    # blocked: never ranked
    df.loc[6, ["p_tp_m", "p_stop_m"]] = df.loc[5, ["p_tp_m", "p_stop_m"]].to_numpy()   # a tie with F
    df.loc[3, ["netoptics", "earn_in_hold", "earn_next"]] = [1, 1, "2027-01-07"]
    df.loc[4, "flags"] = "earn_block;wide_spread"
    df.loc[4, "earn_in_hold"] = 1
    return df


def info(**kw):
    d = {"model_version": "fy-gjr-fhs-1.0", "cmp_version": "fy-cmp-1.0", "wide_sha8": "0123abcd", "sealed_hm": "15:12",
         "warnings": [], "universe_in": 1, "universe_out": 2}
    d.update(kw)
    return d


MARKET = {"vix": 21.37, "vix_band": "elevated", "vix_ratio50": 1.11, "vix_vix3m": 0.97, "vxn": 25.4,
          "selloff_state": "none"}


def test_build_ranks_ties_and_flags():
    wide = wide_frame()
    text = MSG.build("pm", T, f"{T}_pm", wide, MARKET, info())
    lines = text.rstrip("\n").split("\n")
    assert len(lines) == 8 and lines[-1] == CLOSER and MSG.check(text) == []
    assert lines[0] == (f"FY pm {T} | entry at today's close | 8 funds, 8 pairs | model fy-gjr-fhs-1.0 vs fy-cmp-1.0 "
                        "| no tested rule yet")
    assert lines[1] == ("Market (context only): VIX 21.37 (elevated; 50-session ratio 1.11) | VIX/VIX3M 0.97 (prev "
                        "close) | VXN 25.40 (prev close)")
    up = re.findall(r"(?:: |; )(\w+) tp ", lines[2])
    dn = re.findall(r"(?:: |; )(\w+) tp ", lines[3])
    assert up == ["FHX", "FGX", "FFX"]                                   # F and G tie: G has the larger capacity
    assert dn == ["FAX", "FDX", "FEX"]
    assert "FBX" not in lines[2] + lines[3] and "FCX" not in lines[2] + lines[3]
    assert "FAX tp 0.22|0.30 st 0.28|0.20" in lines[3]
    assert lines[4] == ("Networking/optics (1 funds): FDX tp 0.28|0.30 st 0.22|0.20 | earnings in hold: FDX 01-07")
    assert lines[5] == ("Flags: earnings cut 2 (blocked: FEX) | wide spread 1 | universe +1/-2 | stale 1 | none")
    assert lines[6] == ("Files: outputs/fy/runs/2026-12-18_pm.csv (+grid, run.json) sha256 0123abcd | sealed 15:12 ET "
                        "| warnings: none")


def test_banned_words_and_dollars_are_scrubbed():
    wide = wide_frame()
    text = MSG.build("pm", T, f"{T}_pm", wide, MARKET,
                     info(warnings=["buy_signal_check", "cost $120 over", "attractive"]))
    assert MSG.check(text) == []
    line7 = text.split("\n")[6]
    assert "buy" not in line7 and "signal" not in line7 and "$" not in line7 and "attractive" not in line7
    assert "?" in line7
    for bad in ("You should buy TQQQ", "size up", "allocate 5%", "Kelly says", "cheap entry", "$1,000",
                "costs 250 dollars", "an options view", "account value"):
        assert MSG.banned_hits(bad), bad
    for ok in ("window", "address", "shortfall", "addition", "sizeable"):         # whole words only
        assert MSG.banned_hits(ok) == [], ok
    probs = MSG.check("\n".join(["x"] * 9) + "\n")
    assert "more than 8 lines" in probs and "closer missing" in probs
    assert any(p.startswith("banned") for p in MSG.check("one\nwe recommend it\n" + CLOSER + "\n"))


def test_provisional_episode_line_and_failure_line():
    m = dict(MARKET, selloff_state="provisional", new_episode_possible=True, episode_level=23.456)
    text = MSG.build("pm", T, f"{T}_pm", wide_frame(), m, info())
    l2 = text.split("\n")[1]
    assert l2.endswith("| if VIX closes at or above 23.46, this run is an episode record")
    assert "selloff provisional" in text.split("\n")[5]
    assert MSG.check(text) == []
    f = MSG.failure("pm", T, "compute", "the model raised for 4 of 14 leaders")
    assert f == f"FY pm {T} FAILED at compute: the model raised for 4 of 14 leaders | record: {T}_am (fallback_am)\n"
    assert MSG.failure("am", T, "plan", "sell everything $5") == f"FY am {T} FAILED at plan: ? everything ? | record: " \
                                                                   "none yet\n"


# --------------------------------------------------------------------------- the hook

def rows3() -> pd.DataFrame:
    return pd.DataFrame({"ticker": ["TQQQ", "SQQQ", "NVDL"], "pair_id": ["NDX:3", "NDX:-3", "NVDA:2"],
                         "p_tp_m": [0.31, 0.22, 0.40], "p_stop_m": [0.20, 0.35, 0.18],
                         "u_trend200": [1.05, 1.05, 1.2], "u_dd252": [-0.02, -0.02, -0.1]})


def test_hook_v1_output_pinned(tmp_path):
    rows = rows3()
    before = rows.copy(deep=True)
    hk = HOOK.apply(rows, {"run_id": f"{T}_pm"}, tmp_path / "FINALISTS.json", tmp_path / "promotion.json")
    expected = pd.DataFrame({"rule_status": ["no tested rule yet"] * 3, "rule_F": [""] * 3, "rule_tp": [""] * 3,
                             "rule_stop": [""] * 3, "rule_hold": [""] * 3, "rule_size": [""] * 3,
                             "rule_id": [""] * 3, "rule_hash": [""] * 3},
                            index=pd.Index(["TQQQ", "SQQQ", "NVDL"], name="ticker")).astype(object)
    pd.testing.assert_frame_equal(hk, expected)
    assert list(hk.columns) == HOOK.RULE_COLUMNS
    pd.testing.assert_frame_equal(rows, before)
    assert HOOK.apply(rows, {}, None, None).equals(expected)


def test_sealed_run_carries_the_v1_rule_columns(sealed):
    for kind in ("am", "pm"):
        wide = pd.read_csv(runs(sealed) / f"{T}_{kind}.csv", dtype=str, keep_default_na=False)
        assert (wide["rule_status"] == "no tested rule yet").all()
        for c in HOOK.RULE_COLUMNS[1:]:
            assert (wide[c] == "").all(), c


HOOK_SRC = '''
SEEN = []

def rule(df):
    SEEN.append(list(df.columns))
    out = {}
    for t, trend in zip(df["ticker"], df["u_trend200"]):
        out[t] = {"F": "buy" if trend > 1.1 else "no", "tp": 0.2, "stop": 0.15, "hold": 30}
    df["ticker"] = "MUTATED"
    return out

def sizing(df):
    return 0.05
'''


def finalists(tmp_path, sha=None, passed=True, sizing=True):
    mod = tmp_path / "code" / "fy_rule_r1.py"
    mod.parent.mkdir(parents=True, exist_ok=True)
    mod.write_text(HOOK_SRC)
    hook = {"module": "fy_rule_r1.py", "function": "rule", "sha256": sha or C.sha256_file(mod),
            "inputs": ["u_trend200", "u_dd252"]}
    if sizing:
        hook["sizing_function"] = "sizing"
    doc = {"rules": [{"id": "R1", "holdout_passed": passed, "read_record": "research/fy/results/read_R1.json",
                      "live_hook": hook}]}
    fp = tmp_path / "FINALISTS.json"
    fp.write_text(json.dumps(doc))
    return fp, mod.parent


def test_hook_with_a_frozen_rule_fills_rule_columns_only(tmp_path, monkeypatch):
    fp, code = finalists(tmp_path)
    monkeypatch.setattr(C, "CODE", code)
    rows = rows3()
    before = rows.copy(deep=True)
    hk = HOOK.apply(rows, {}, fp, tmp_path / "promotion.json")
    pd.testing.assert_frame_equal(rows, before)                          # the rule mutated only its own copy
    assert (hk["rule_status"] == "rule R1 informational (not sized)").all()
    assert hk.loc["NVDL", "rule_F"] == "buy" and hk.loc["TQQQ", "rule_F"] == "no"
    assert (hk["rule_size"] == "").all() and (hk["rule_id"] == "R1").all()
    # sized only once promotion.json says promoted
    (tmp_path / "promotion.json").write_text(json.dumps({"status": "promoted"}))
    hk = HOOK.apply(rows, {}, fp, tmp_path / "promotion.json")
    assert (hk["rule_status"] == "rule R1 sized").all() and (hk["rule_size"] == 0.05).all()
    pd.testing.assert_frame_equal(rows, before)
    # a changed module, an unpassed rule: empty rule columns and the reason
    fp2, _ = finalists(tmp_path / "b", sha="0" * 64)
    monkeypatch.setattr(C, "CODE", tmp_path / "b" / "code")
    hk = HOOK.apply(rows, {}, fp2, None)
    assert (hk["rule_status"] == "rule R1: hook module sha256 differs").all() and (hk["rule_F"] == "").all()
    fp3, code3 = finalists(tmp_path / "c", passed=False)
    monkeypatch.setattr(C, "CODE", code3)
    assert (HOOK.apply(rows, {}, fp3, None)["rule_status"] == "no tested rule yet").all()


def test_forecast_columns_unchanged_by_the_hook(base, sealed, tmp_path, monkeypatch):
    """The same pm with a hook that fills every rule column: every other column of the wide file, the grid and the
    forecast log are identical to the v1 run's."""
    def filled(rows, run_ctx, finalists_path, promotion_path):
        out = HOOK._empty(rows["ticker"], "rule R9 informational (not sized)")
        out["rule_F"], out["rule_tp"], out["rule_stop"], out["rule_hold"] = "no", 0.2, 0.15, 30
        out["rule_id"], out["rule_hash"] = "R9", "f" * 16
        return out
    monkeypatch.setattr(HOOK, "apply", filled)
    w = W.clone(base[0], tmp_path / "w")
    mk = W.make_ctx_factory(w)
    assert W.am(w, mk, T)["finish"]["exit"] == 0
    assert W.pm(w, mk, T)["finish"]["exit"] == 0
    stamp = {"written_utc"}
    keep = [c for c in RUN.WIDE_COLUMNS if c not in set(HOOK.RULE_COLUMNS) | stamp]
    for kind in ("am", "pm"):
        a = pd.read_csv(runs(sealed) / f"{T}_{kind}.csv", dtype=str, keep_default_na=False)
        b = pd.read_csv(runs(w) / f"{T}_{kind}.csv", dtype=str, keep_default_na=False)
        pd.testing.assert_frame_equal(a[keep], b[keep])
        assert (b["rule_status"] == "rule R9 informational (not sized)").all() and (b["rule_F"] == "no").all()
    ga = pd.read_csv(runs(sealed) / f"{T}_pm.grid.csv.gz", dtype=str, keep_default_na=False)
    gb = pd.read_csv(runs(w) / f"{T}_pm.grid.csv.gz", dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(ga, gb)
    la = pd.read_csv(sealed.root / "outputs" / "fy" / "letf_forecasts.csv", dtype=str, keep_default_na=False)
    lb = pd.read_csv(w.root / "outputs" / "fy" / "letf_forecasts.csv", dtype=str, keep_default_na=False)
    cols = [c for c in la.columns if c not in ("sealed_utc", "run_file_sha8")]
    pd.testing.assert_frame_equal(la[cols], lb[cols])
    _ = np
