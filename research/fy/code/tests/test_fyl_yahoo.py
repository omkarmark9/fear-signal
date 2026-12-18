"""fyl_yahoo: append, rebase with the attic, quarantine, batch retries, new funds, ticker reuse, the no-go windows on an
injected clock, the 5-minute budget and atomic writes (LIVE_LETF 13.6, 19.2 "yahoo"). Fake yfinance only."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

import fyl_common as C
import fyl_world as W
import fyl_yahoo as YH


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return W.World(tmp_path_factory.mktemp("yworld"), start="2023-01-03", end="2027-01-29")


def _ctx(world, root, now_ny: str, stored_through: str, **kw):
    w = W.World.__new__(W.World)
    w.__dict__.update(world.__dict__)
    w.root = root
    w.write_tree(stored_through, params=False)
    now = C.at_ny(now_ny[:10], now_ny[11:])
    ctx = w.ctx(now, **kw)
    return w, ctx


def _bars(ctx, sym):
    return pd.read_parquet(ctx.bars / f"{sym}.parquet")


def test_append_updates_files_manifest_market(world, tmp_path):
    w, ctx = _ctx(world, tmp_path, "2026-12-18 07:31", "2026-12-10")
    rep = YH.refresh_am(ctx, "2026-12-18", ["SSO", "QQQ", "SOXL"], run_id="2026-12-18_am")
    assert set(rep["appended"]) >= {"SSO", "QQQ", "SOXL", "^VIX", "^IRX"}
    assert rep["stopped"] is None and not rep["failed"] and not rep["quarantined"]
    b = _bars(ctx, "QQQ")
    assert C.ds(b["date"].max()) == "2026-12-17"
    assert list(b.columns) == W.BAR_COLS
    assert not b["date"].duplicated().any()
    # the appended rows equal Yahoo's view
    y = w.yahoo_view("QQQ", "2026-12-17")
    assert np.allclose(b["close"].to_numpy(), y["close"].to_numpy())
    man = json.loads((ctx.raw / "manifest.json").read_text())
    assert man["files"]["bars/QQQ.parquet"]["last"] == "2026-12-17"
    assert man["files"]["bars/QQQ.parquet"]["sha256"] == C.sha256_file(ctx.bars / "QQQ.parquet")
    vix = pd.read_parquet(ctx.raw / "vix.parquet")
    assert C.ds(vix["date"].max()) == "2026-12-17" and set(vix["vix_src"].tail(3)) == {"yahoo:^VIX"}
    rates = pd.read_parquet(ctx.raw / "rates.parquet")
    assert C.ds(rates["date"].max()) == "2026-12-17" and rates["source"].iloc[-1] == "yahoo:^IRX"
    assert rep["market"]["rf_stale"] is False
    # every read of the stored tails is logged (H9), reader fyl_yahoo
    lines = C.read_jsonl(ctx.state_log)
    assert {x["purpose"] for x in lines} == {"yahoo_refresh", "yahoo_market"}
    assert all(x["reader"] == "fyl_yahoo" for x in lines)
    # nothing for T itself, and a second refresh is a no-op
    rep2 = YH.refresh_am(ctx, "2026-12-18", ["SSO", "QQQ", "SOXL"])
    assert set(rep2["unchanged"]) >= {"SSO", "QQQ", "SOXL"} and not rep2["appended"]
    # refresh log written
    assert (ctx.live / "yahoo" / "refresh_log.jsonl").exists()


def test_reverse_split_full_download_attic_equal_returns(world, tmp_path):
    # SQQQ has a 1:10 reverse split on 2026-11-05; the stored file ends before it
    w, ctx = _ctx(world, tmp_path, "2026-11-10 07:40", "2026-11-03")
    old = _bars(ctx, "SQQQ")
    old_sha = C.sha256_file(ctx.bars / "SQQQ.parquet")
    rep = YH.refresh_am(ctx, "2026-11-10", ["SQQQ"])
    assert [r["symbol"] for r in rep["rebased"]] == ["SQQQ"]
    assert "split" in rep["rebased"][0]["why"]
    attic = ctx.raw / "attic" / "2026-11-10" / "SQQQ.parquet"
    assert attic.exists() and C.sha256_file(attic) == old_sha
    new = _bars(ctx, "SQQQ")
    assert C.ds(new["date"].max()) == "2026-11-09"
    # returns on the common range are equal (the rebase checks them); closes differ by the split factor
    o = old.set_index("date")
    n = new.set_index("date")
    common = o.index.intersection(n.index)
    r_o = (o["close"] + o["dividend"]) / o["close"].shift(1) - 1
    r_n = (n["close"] + n["dividend"]) / n["close"].shift(1) - 1
    assert np.allclose(r_o.loc[common].iloc[1:], r_n.loc[common].iloc[1:], atol=1e-9)
    assert np.allclose((n["close"] / o["close"]).loc[common].dropna(), 10.0)
    assert float(n.loc[pd.Timestamp("2026-11-05"), "split"]) == 0.1


def test_common_factor_rebases(world, tmp_path):
    w, ctx = _ctx(world, tmp_path, "2026-12-18 07:31", "2026-12-10")
    p = ctx.bars / "SSO.parquet"
    df = pd.read_parquet(p)
    for c in ("open", "high", "low", "close"):
        df[c] = df[c] * 1.5                        # an old basis that Yahoo has since rescaled
    C.atomic_write_bytes(p, YH._bytes(df))
    rep = YH.refresh_am(ctx, "2026-12-18", ["SSO"])
    assert [r["symbol"] for r in rep["rebased"]] == ["SSO"]
    assert "common factor" in rep["rebased"][0]["why"]
    assert (ctx.raw / "attic" / "2026-12-18" / "SSO.parquet").exists()


def test_mismatch_quarantines_and_keeps_file(world, tmp_path):
    w, ctx = _ctx(world, tmp_path, "2026-12-18 07:31", "2026-12-10")
    p = ctx.bars / "UPRO.parquet"
    df = pd.read_parquet(p)
    rng = np.random.default_rng(3)
    df.loc[df.index[-6:], "close"] = df["close"].iloc[-6:] * (1 + rng.normal(0, 0.01, 6))
    C.atomic_write_bytes(p, YH._bytes(df))
    before = C.sha256_file(p)
    rep = YH.refresh_am(ctx, "2026-12-18", ["UPRO"])
    assert rep["quarantined"] and rep["quarantined"][0]["symbol"] == "UPRO"
    assert rep["revision"] == ["UPRO"]
    assert C.sha256_file(p) == before
    q = ctx.live / "yahoo" / "quarantine" / "UPRO_2026-12-18.parquet"
    assert q.exists() and len(pd.read_parquet(q)) > 0
    assert "UPRO" in rep["stale"]


def test_batch_retries_40_8_1(world, tmp_path):
    w, ctx = _ctx(world, tmp_path, "2026-12-18 07:31", "2026-12-10")
    ctx.yf = w.fake_yf(None, clock=ctx.now, fail_batch_over=8)
    syms = [f[0] for f in W.FUNDS if f[0] not in ("NEWF",)] + list(W.PROXIES)
    rep = YH.Refresh(ctx, "2026-12-18", "am").run(syms)
    sizes = [len(x["symbols"]) for x in ctx.yf.log]
    assert sizes[0] > 8 and max(sizes[1:]) <= 8
    assert set(rep["appended"]) >= {"SSO", "QQQ"}
    ctx.yf = w.fake_yf(None, clock=ctx.now, fail=("SSO",))
    rep = YH.Refresh(ctx, "2026-12-18", "am").run(["SSO", "QQQ"])
    assert rep["failed"] == ["SSO"] and "SSO" in rep["stale"]
    assert [len(x["symbols"]) for x in ctx.yf.log] == [2, 1, 1]


def test_new_fund_and_ticker_reuse(world, tmp_path):
    w, ctx = _ctx(world, tmp_path, "2026-12-18 07:31", "2026-12-10")
    (ctx.bars / "NEWF.parquet").unlink()
    rep = YH.Refresh(ctx, "2026-12-18", "am", inception={"NEWF": "2026-11-02"}).run(["NEWF"])
    assert rep["new"] == ["NEWF"]
    assert C.ds(_bars(ctx, "NEWF")["date"].min()) == "2026-11-02"
    (ctx.bars / "NEWF.parquet").unlink()
    rep = YH.Refresh(ctx, "2026-12-18", "am", inception={"NEWF": "2015-01-02"}).run(["NEWF"])
    assert rep["ticker_reuse"] == ["NEWF"] and not (ctx.bars / "NEWF.parquet").exists()
    # a stored history whose full download starts later than the stored start: not merged
    p = ctx.bars / "COHX.parquet"
    df = pd.read_parquet(p)
    early = df.iloc[:1].copy()
    early["date"] = pd.Timestamp("2015-01-05")
    df2 = pd.concat([early, df], ignore_index=True)
    df2["close"] = df2["close"] * 2.0
    C.atomic_write_bytes(p, YH._bytes(df2))
    rep = YH.Refresh(ctx, "2026-12-18", "am").run(["COHX"])
    assert rep["ticker_reuse"] == ["COHX"]


@pytest.mark.parametrize("hm,ok", [("06:05", False), ("07:19", False), ("16:41", False), ("17:49", False),
                                    ("07:21", True), ("14:55", True), ("17:51", True)])
def test_no_go_windows_on_the_injected_clock(world, tmp_path, hm, ok):
    w, ctx = _ctx(world, tmp_path, f"2026-12-18 {hm}", "2026-12-10")
    rep = YH.Refresh(ctx, "2026-12-18", "am").run(["SSO", "QQQ"])
    if ok:
        assert ctx.yf.log and rep["stopped"] is None
    else:
        assert ctx.yf.log == [] and "no-go" in rep["stopped"]
        assert set(rep["stale"]) == {"SSO", "QQQ"} and not rep["failed"]
    # the earnings history and the pm fallback obey the same windows
    out = YH.earnings_history(ctx, ["NVDA"], "2026-12-19")
    assert ("stopped" in out) is (not ok)
    if not ok:
        with pytest.raises(YH.NoGo):
            YH.intraday(ctx, ["SSO"], "2026-12-18", "2026-12-18_pm")


def test_clock_is_checked_before_every_batch(world, tmp_path):
    # the window opens between batches: the second batch never goes out
    w, ctx = _ctx(world, tmp_path, "2026-12-18 07:31", "2026-12-10")

    def clock():
        return C.at_ny("2026-12-18", "05:58" if not ctx.yf.log else "06:00")

    ctx.now = clock
    ctx.yf = w.fake_yf(None, clock=clock, fail_batch_over=5)
    syms = [f[0] for f in W.FUNDS][:10]
    rep = YH.Refresh(ctx, "2026-12-18", "am").run(syms)
    assert len(ctx.yf.log) == 1 and "no-go" in (rep["stopped"] or "")
    assert set(rep["stale"]) == set(syms)


def test_budget_of_five_minutes(world, tmp_path):
    w, ctx = _ctx(world, tmp_path, "2026-12-18 07:31", "2026-12-10")
    assert YH.Y["budget_s"] == 300
    rep = YH.Refresh(ctx, "2026-12-18", "am", budget_s=-1).run(["SSO", "QQQ"])
    assert "budget" in rep["stopped"] and set(rep["stale"]) == {"SSO", "QQQ"}
    assert ctx.yf.log == []


def test_atomic_writes_leave_old_file_on_crash(world, tmp_path, monkeypatch):
    w, ctx = _ctx(world, tmp_path, "2026-12-18 07:31", "2026-12-10")
    p = ctx.bars / "SSO.parquet"
    before = C.sha256_file(p)
    real = os.replace

    def boom(a, b):
        if str(b).endswith("SSO.parquet"):
            raise OSError("crash during replace")
        return real(a, b)

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        YH.Refresh(ctx, "2026-12-18", "am").run(["SSO"])
    monkeypatch.setattr(os, "replace", real)
    assert C.sha256_file(p) == before
    rep = YH.Refresh(ctx, "2026-12-18", "am").run(["SSO"])
    assert rep["appended"] == ["SSO"]
    assert not [x for x in ctx.bars.iterdir() if x.name.startswith(".tmp-")]


def test_rehearsal_downloads_but_writes_nothing(world, tmp_path):
    w, ctx = _ctx(world, tmp_path, "2026-12-18 07:31", "2026-12-10", yahoo_apply=False)
    before = {x.name: C.sha256_file(x) for x in ctx.bars.iterdir()}
    rep = YH.refresh_am(ctx, "2026-12-18", ["SSO", "QQQ"])
    assert ctx.yf.log and rep["applied"] is False
    assert {x.name: C.sha256_file(x) for x in ctx.bars.iterdir()} == before
    assert not (ctx.live / "yahoo" / "refresh_log.jsonl").exists()


def test_earnings_history_drops_eps_and_intraday(world, tmp_path):
    w, ctx = _ctx(world, tmp_path, "2026-12-19 12:45", "2026-12-17")
    out = YH.earnings_history(ctx, ["NVDA", "COHR"], "2026-12-19")
    doc = json.loads((ctx.live / "yahoo" / "earnings" / "2026-12-19.json").read_text())
    assert out["symbols"] == 2 and set(doc["symbols"]) == {"NVDA", "COHR"}
    text = json.dumps(doc)
    assert "Reported EPS" not in text and "Estimate" not in text and "Surprise" not in text
    row = doc["symbols"]["NVDA"][0]
    assert set(row) == {"date", "time", "timing"} and row["timing"] in ("am", "pm", "")
    ctx2 = w.ctx(C.at_ny("2026-12-18", "14:55"))
    d = YH.intraday(ctx2, ["SSO", "QQQ"], "2026-12-18", "2026-12-18_pm")
    assert set(d["prices"]) == {"SSO", "QQQ"}
    assert (ctx2.live / "yahoo" / "2026-12-18" / "2026-12-18_pm" / "intraday.json").exists()
