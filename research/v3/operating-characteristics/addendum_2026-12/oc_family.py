"""Addendum A3 (2026-12): false-claim rates for the rest of v3's claim family.

Audit F20, fix items (1), (2), (4) and (5). Reported only: nothing here changes a hypothesis,
statistic, threshold, N, verdict mapping or claim rule of docs/PREREGISTRATION_v3.md.

A false-claim rate is the probability that a registered claim rule claims when there is no
effect. Each rate is simulated at the read's N = 400 sessions, with day-level dependence, in a
data model calibrated only on sessions through 2026-11-23. The script reads pre-sample files only
and refuses (exit 2) if a row dated after 2026-11-23 reaches it. It reads no VXN and starts no
part of the read.

Registered rules are quoted from the hypotheses table of docs/PREREGISTRATION_v3.md, read from
its '## Hypotheses' section only (up to the next '## ' heading). Text appended under the Addenda,
A3 included, cannot change what is quoted or cited; a family id that appears twice in the
section, a table header other than the registered one, or a row with the wrong number of cells is
refused. The output records the SHA-256 of that section, not of the whole file.

Tests and their registered rules:

P-H2b  q beats an |x| EWMA. Statistic: pooled Brier skill of q against the |x| EWMA,
       1 - sum Brier(q) / sum Brier(EWMA) over the scored stock-days (validate.tail_forecast).
       Rule: claimed if > 0.
       * Daily sums are rebuilt from committed in-sample files: x from the estimation panel
         (features.compute), q_next from outputs/v3/stock_fear_v3_insample.csv.gz, the EWMA
         from evaluate.ewma_tail_forecast with config/frozen_v3.json's dev_zero_rate. n and BSS
         are checked against outputs/v3/estimation_reference.json.
       * No-edge world: whole days (every stock of a day together) are drawn from a pool of
         in-sample days by a circular stationary bootstrap (generation block below), and q's
         daily Brier sums are multiplied by 1 / (1 - pool BSS), so q and the EWMA have equal
         pooled Brier score in the pool. A world with edge e uses (1 - e) / (1 - pool BSS).
       * Reported: P(BSS > 0), the claim rate; and P(lower bound > 0), where the interval is
         the reading F20(2) prints: a 95% percentile interval of the pooled BSS from 2000
         stationary-bootstrap resamples of the 400 days, mean block 20 (the pre-registration's
         convention, stats.stationary_bootstrap_indices, np.quantile linear). The mean, median
         and s.d. of the simulated BSS.
       * Data models: all in-sample scored days with generation block 20 and block 60, and the
         2026 days (2026-01-02..2026-11-23) with block 20.
       * Also at the dev walk-forward edge (+0.35%, outputs/dev/walkforward.json,
         summary.S1_v1_refit.brier_skill_vs_ewma_abs), for the likelihood ratio of a claim
         (both rates come from the same draws; the delta-method s.e. allows for that).
       * The audit's construction, from the same draws: the 400-day BSS draws recentred on their
         own mean, with an additive edge, P(BSS - mean + e > 0) (audit_comparison below).

P-H4   M adds to HAR for 5-day basket volatility. Statistic: validate.har_recursive's Clark-West
       t (expanding window, coefficients from rows s <= t-5, Bartlett kernel with 4 lags via
       stats.newey_west_se_mean). Rule: "adds" claimed if the one-sided p < 0.05.
       * Robustness line (F20(4)): the same Clark-West differential with the rectangular 4-lag
         long-run variance of stats.diebold_mariano (stats.py:88-101), gamma_0 + 2 (gamma_1 +
         ... + gamma_4), falling back to the Bartlett weights 1 - k/5 when it is not positive;
         t = mean / sqrt(v / n) against the one-sided standard normal, as stats.clark_west does.
       * Null: M carries no information beyond the HAR regressors. Simulated M = (projection of
         in-sample M on the HAR regressors, coefficients fitted in sample) applied to simulated
         regressors + an independent residual. Only the residual's dependence enters the test:
         the projection lies in the span of the HAR regressors, so it drops out of every
         forecast, and the residual's scale drops out of the t.
       * Residual models, both fitted to the in-sample residual: an AR(1) by OLS (it matches
         the lag-1 autocorrelation, but its autocorrelations at lags 5-20 fall far below the
         data's), and the sum of two independent AR(1)s fitted by least squares to the sample
         autocorrelations at lags 1-20 (it matches their slow decay too). Each model's own
         sample autocorrelations at the in-sample length are simulated beside the data's.
       * Design as at the read: 846 training rows at the first prospective session (in-sample
         rows with a finite HAR+M design through the session 5 before it), 400 sessions of
         which the last 5 have no 5-day target, so 395 Clark-West rows.
       * Data models for the basket return: GARCH(1,1) with Student-t shocks fitted by maximum
         likelihood, and a log-AR(1) stochastic-volatility model fitted by the moments of
         log r^2 (lags 1-20) with t shocks matched to the kurtosis; both on in-sample basket
         returns (validate.basket_returns). Calibrated models: both return models x both
         residual models.
       * Sensitivity, not calibrated: (i) the SV model with log volatility shifted up by 0.4
         from the first prospective session (the audit's stress setting); (ii) AR(1) residuals
         with persistence 0.95 and 0.97 (the audit's settings) under both fitted return models;
         (iii) the audit's own synthetic data models run in this design: the finding's (SV
         persistence 0.985, log-volatility s.d. 0.45, t(5) shocks; AR(1) residual 0.95) and the
         skeptic's (SV persistence 0.98, log-volatility innovation s.d. 0.12, t(5); AR(1)
         residual 0.97).
       * Analytic: if the differential is MA(4) with triangular autocorrelations 0.8, 0.6, 0.4,
         0.2, the Bartlett(4) weights capture 3.4 / 5 = 0.68 of its long-run variance and a
         nominal one-sided 5% test has size Phi(-1.645 sqrt(0.68)). The same figure is also
         given with the simulated mean autocorrelations at lags 1-4. Both assume a centred normal
         t; the simulated t's mean, median, s.d. and share below 0 are reported beside them, with
         the mean of the differential in units of its s.d. (its average f-bar / sd(f)).

P-H5   M predicts basket returns. Statistics: validate.forward_returns' 20-day slope (OLS of the
       20-day forward log return on M, 380 rows at the read) and stats.hodrick_1b's p (400
       rows). Rule: claimed only if p < 0.05 and the sign matches dev.
       * The reference is resolved as F20(1) says, not redefined: "dev" is the stored 20-day
         slope of outputs/dev/dev_reference.json (forward_returns_20d.slope_per_M), as v2's
         rule reads it (src/fearsignal/report.py:41-42; render() at :71 passes that slope). It
         is negative, so a claim needs p < 0.05 and a slope <= 0. The estimation window's
         slope (outputs/v3/estimation_reference.json) is a tier-C in-sample fit and is not a
         reference; it is printed for the record only.
       * Coupled null: M is an AR(1) with its in-sample persistence and innovation s.d.; the
         next session's basket log return has a constant mean, a volatility that rises with
         the previous M (exp(k z_M), k fitted in sample), and a shock correlated with M's
         same-day innovation (fear rises when the basket falls; correlation fitted in sample).
       * Data models: Gaussian shocks with the fitted correlation; a residual bootstrap that
         draws the in-sample (M innovation, standardized return) pairs together; and an
         uncoupled Gaussian reference (no correlation, constant volatility). Sensitivity, not
         calibrated: the Gaussian model with persistence 0.98 (the audit's upper setting).
       * Reported for each sign: P(p < 0.05 and slope <= 0), the false-claim rate under the
         registered reference; P(p < 0.05 and slope > 0), a significant result written "not
         claimed: opposite to dev" (and the false-claim rate a '+' reference would have had);
         and the mean 1B t, the coupling bias.

P-H1b, P-F5: not simulated, nominal.

Audit comparison: the output's audit_comparison block quotes each figure the audit gives for this
family (its result.json, finding F20; labelled "audit estimate (2026-12-05)"; not a committed
file), sets this file's figure beside it, and names the cause of each gap with numbers computed
here.

Monte Carlo: fixed seeds (SEED below, one stream per data model via np.random.SeedSequence) and
the draw counts below. Monte Carlo s.e.: binomial sqrt(p (1 - p) / R) for rates; s.d. / sqrt(R)
for means; sqrt((m4 - s^4) / (4 s^2 R)) for s.d.s; the order-statistic rule for medians (half the
distance between the quantiles at 0.5 -+ sqrt(0.25 / R)); the delta method for likelihood ratios,
for the analytic sizes computed from simulated autocorrelations, and for the family-wise line.
Single-threaded BLAS. The JSON is written with sorted keys, indent 1 and a trailing newline, so a
rerun is byte-identical; it records this script's own SHA-256.

Usage: python research/v3/operating-characteristics/addendum_2026-12/oc_family.py
Output: oc_family.json next to this file. Runtime: about eight minutes on one core.
"""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import optimize, signal  # noqa: E402
from scipy import stats as sst  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]                     # addendum_2026-12 -> operating-characteristics -> v3 -> research -> repo
sys.path.insert(0, str(ROOT / "src"))

from fearsignal import config, data, evaluate, features, stats, validate  # noqa: E402
from fearsignal import model as mdl  # noqa: E402

CUTOFF = pd.Timestamp("2026-11-23")
OUT = HERE / "oc_family.json"
SEED = 20261205
N_SESSIONS = 400           # the read's sample (PREREGISTRATION_v3.md:22)
ALPHA = 0.05

# the hypotheses table
FAMILY = ("P-H1b", "P-H2b", "P-H4", "P-H5", "P-F5")
HYP_HEADING = "## Hypotheses"
HYP_HEADER = ["id", "claim", "statistic", "pass / claim rule"]
# P-H2b
H2B_OUTER = 4000           # simulated 400-session samples per data model
H2B_INNER = 2000           # resamples in each sample's interval (the registered convention)
H2B_CI_BLOCK = 20.0
H2B_MODELS = (("all_days_block20", "all", 20.0), ("all_days_block60", "all", 60.0),
              ("days_2026_block20", "2026", 20.0))
# P-H4
H4_REPS = 20000
H4_SENS_REPS = 10000
H4_BURN = 500
H4_BATCH = 250
H4_SHIFT = 0.4             # sensitivity only (audit stress setting), not calibrated
H4_RESID_PHI_SENS = (0.95, 0.97)   # sensitivity only (the audit's residual persistence), not calibrated
ACF_LAGS = 20              # lags used to fit the two-component residual
ACF_SHOW = (1, 2, 5, 10, 20)
ACF_DIAG_SERIES = 2000     # simulated series per residual model for the autocorrelation check
# the audit's synthetic return models (sensitivity only, not calibrated; audit estimate (2026-12-05) settings)
H4_AUDIT_MODELS = (
    ("audit_finding_sv_residual_ar1_phi_0.95", {"phi": 0.985, "sd_h": 0.45, "nu": 5.0, "scale": 0.018}, 0.95,
     "the audit finding's data model: SV log-vol persistence 0.985, s.d. 0.45, t(5); AR(1) residual 0.95"),
    ("audit_skeptic_sv_residual_ar1_phi_0.97",
     {"phi": 0.98, "sd_h": 0.12 / float(np.sqrt(1 - 0.98 ** 2)), "nu": 5.0, "scale": 0.02}, 0.97,
     "the audit skeptic's data model: SV log-vol persistence 0.98, innovation s.d. 0.12, t(5); AR(1) residual 0.97"),
)
# P-H5
H5_REPS = 20000
H5_SENS_REPS = 10000
H5_BURN = 300
H5_H = 20
H5_SENS_PHI = 0.98         # sensitivity only (audit upper setting), not calibrated

REL = {  # input files, relative to the repo root
    "dev": "data/raw/dev.parquet",
    "holdout": "data/raw/holdout.parquet",
    "market": "outputs/v3/market_fear_v3_insample.csv",
    "stock": "outputs/v3/stock_fear_v3_insample.csv.gz",
    "frozen_v3": "config/frozen_v3.json",
    "dev_reference": "outputs/dev/dev_reference.json",
    "estimation_reference": "outputs/v3/estimation_reference.json",
    "walkforward": "outputs/dev/walkforward.json",
    "prereg": "docs/PREREGISTRATION_v3.md",
}

# Figures the audit gives for this family: quoted, not computed here (its result.json, finding F20).
AUDIT_LABEL = "audit estimate (2026-12-05)"
AUDIT = {
    "P-H2b": {
        "P_claim_no_edge": "0.51-0.53 (quant_result); 52-55% (claim)",
        "P_claim_at_the_dev_edge": "0.64-0.69; 0.80-0.90 on 2026-like days (quant_result)",
        "sd_bss_at_N400_pp": "0.93 (block 20), 0.78 (block 60); 0.41 / 0.28 on 2026-like days (quant_result)",
        "likelihood_ratio_of_a_claim": "about 1.2-1.9 (corrected_claim); 1.3-1.8 (claim)",
        "construction": "400-day BSS draws recentred on their own mean, an additive edge"},
    "P-H4": {
        "analytic": "8.7% (claim); about 8.4% from simulated autocorrelations (quant_result)",
        "simulated_bartlett4": "6.3-8.1% (claim, the finding's simulation); 7.9-8.9% (quant_result, 1,500 reps)",
        "simulated_rect4": "3.9-5.5% (claim); 5.1-5.9% (quant_result)",
        "residual_persistence_in_its_data_models": "AR(1) 0.95 (finding; 0.93 in one variant); 0.97 (quant_result)"},
    "P-H5": {
        "coupled": ("'+' 4.4-4.9%, '-' 1.1-1.3%, mean 1B t +0.28 to +0.33 (coupling -0.5 to -0.7, persistence "
                    "0.93); persistence 0.98: '+' 6.2%, mean t +0.45 (quant_result); '-' 0.5-1.8% (fix_verdict)"),
        "uncoupled": "'+' 2.6%, '-' 2.2% (quant_result)"},
    "family_wise": "about 0.6, or 0.16-0.19 without P-H2b (claim)",
}


# ----------------------------------------------------------------------------- guards and inputs

def refuse(msg: str):
    sys.stderr.write(f"oc_family: refused: {msg}\n")
    raise SystemExit(2)


def guard_dates(dates, name: str) -> None:
    """Refuse if any row is dated after 2026-11-23."""
    d = pd.to_datetime(pd.Series(dates))
    late = d[d > CUTOFF]
    if len(late):
        refuse(f"{name} has {len(late)} row(s) dated after {CUTOFF.date()} (first {late.min().date()})")


def read_rows(path: Path, name: str) -> pd.DataFrame:
    """A row-level input (parquet or csv), refused if any row is after the cutoff."""
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    if "date" not in df.columns:
        refuse(f"{name} has no date column")
    guard_dates(df["date"], name)
    df["date"] = pd.to_datetime(df["date"])
    return df


def estimation_panel(root: Path = ROOT):
    """v3's estimation panel 2023-01-03..2026-11-23, built as data.load_holdout_panel and
    data.load_v3_estimation_panel build it, from the guarded files."""
    dev = read_rows(root / REL["dev"], REL["dev"])
    hold = read_rows(root / REL["holdout"], REL["holdout"])
    dev = dev[dev["date"] <= config.DEV_END]
    dev = data.align_adjustment_basis(dev, hold)
    hold = hold[hold["date"] >= config.HOLDOUT_START]
    panel = data.to_panel(pd.concat([dev, hold], ignore_index=True)).slice(end=CUTOFF)
    if panel.dates.max() != CUTOFF:
        refuse(f"the estimation panel ends {panel.dates.max().date()}, expected {CUTOFF.date()}")
    return panel


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def line_of(path: Path, key: str, after=(), value=None) -> int:
    """1-based line of the first line containing ``key`` that follows each anchor in ``after``
    in turn. With ``value``, the line must also carry that number exactly (as json.dump wrote it),
    so a citation cannot point at another block's key."""
    lines = Path(path).read_text().splitlines()
    start = 0
    for anchor in ([after] if isinstance(after, str) else list(after)):
        start = next(i for i in range(start, len(lines)) if anchor in lines[i]) + 1
    i = next(i for i in range(start, len(lines)) if key in lines[i])
    if value is not None and repr(float(value)) not in lines[i]:
        refuse(f"citation check failed: {path}:{i + 1} does not carry {key} = {value!r}")
    return i + 1


def cite(rel: str, key: str, after=(), value=None) -> str:
    return f"{rel}:{line_of(ROOT / rel, key, after, value)}"


def hypotheses_section(path: Path) -> tuple[int, list[str]]:
    """(0-based index of the '## Hypotheses' heading, the section's lines up to the next '## '
    heading). Refused unless there is exactly one such heading."""
    lines = Path(path).read_text().splitlines()
    heads = [i for i, line in enumerate(lines) if line.rstrip() == HYP_HEADING]
    if len(heads) != 1:
        refuse(f"{REL['prereg']} has {len(heads)} '{HYP_HEADING}' headings, expected 1")
    s = heads[0]
    e = next((i for i in range(s + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return s, lines[s:e]


def table_cells(line: str) -> list[str]:
    return [c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]]


def registered_rules(path: Path) -> dict:
    """The 'statistic' and 'pass / claim rule' cells of each family test's row in the hypotheses
    table, read from the '## Hypotheses' section only, with its 1-based line."""
    s, sec = hypotheses_section(path)
    heads = [j for j, line in enumerate(sec) if line.startswith("| id |")]
    if len(heads) != 1 or table_cells(sec[heads[0]]) != HYP_HEADER:
        refuse(f"the hypotheses table in {REL['prereg']} does not have the header {HYP_HEADER}")
    out = {}
    for j, line in enumerate(sec):
        for hid in FAMILY:
            if line.startswith(f"| {hid} |"):
                if hid in out:
                    refuse(f"{hid} appears twice in the hypotheses table of {REL['prereg']}")
                cells = table_cells(line)
                if len(cells) != len(HYP_HEADER):
                    refuse(f"{REL['prereg']}:{s + j + 1} has {len(cells)} cells, expected {len(HYP_HEADER)}")
                out[hid] = {"claim_rule": cells[3], "statistic": cells[2], "cite": f"{REL['prereg']}:{s + j + 1}"}
    return out


def hypotheses_record(path: Path) -> dict:
    """The SHA-256 of the '## Hypotheses' section (its lines joined by newlines, with a final one)."""
    s, sec = hypotheses_section(path)
    text = "\n".join(sec) + "\n"
    return {"sha256_of_hypotheses_section": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "section_lines": [s + 1, s + len(sec)],
            "hashed": ("the '## Hypotheses' section only (to the next '## ' heading), its lines joined by newlines "
                       "with a final newline; not the whole file, so text appended under the Addenda does not "
                       "change this output")}


def rnd(x, nd: int = 6):
    if x is None:
        return None
    return float(round(float(x), nd))


def rnd_floats(v, nd: int):
    """Round floats (also inside lists and dicts); leave ints, bools, strings and None as they are."""
    if isinstance(v, (bool, np.bool_)) or v is None or isinstance(v, str):
        return bool(v) if isinstance(v, np.bool_) else v
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return rnd(v, nd)
    if isinstance(v, (list, tuple)):
        return [rnd_floats(a, nd) for a in v]
    if isinstance(v, dict):
        return {k: rnd_floats(a, nd) for k, a in v.items()}
    return v


def mc_se(p: float, n: int) -> float:
    return float(np.sqrt(max(p * (1 - p), 0.0) / n))


def mean_mc_se(x) -> float:
    x = np.asarray(x, float)
    return float(x.std(ddof=1) / np.sqrt(len(x)))


def sd_mc_se(x) -> float:
    """Delta-method s.e. of the sample s.d.: sqrt((m4 - s^4) / (4 s^2 n))."""
    x = np.asarray(x, float)
    n = len(x)
    u = x - x.mean()
    s2 = float(u @ u / (n - 1))
    m4 = float(np.mean(u ** 4))
    return float(np.sqrt(max(m4 - s2 ** 2, 0.0) / (4 * s2 * n))) if s2 > 0 else 0.0


def quantile_mc_se(x, p: float) -> float:
    """Order-statistic s.e. of the p-quantile: half the distance between the quantiles at
    p -+ sqrt(p (1 - p) / n)."""
    x = np.asarray(x, float)
    h = float(np.sqrt(p * (1 - p) / len(x)))
    return float((np.quantile(x, min(p + h, 1.0)) - np.quantile(x, max(p - h, 0.0))) / 2)


def ratio_of_rates(i1, i0) -> tuple:
    """P(i1) / P(i0) from paired indicator draws, with its delta-method s.e. (the pairing enters
    through P(i1 and i0)). None if either rate is 0."""
    i1, i0 = np.asarray(i1, bool), np.asarray(i0, bool)
    n = len(i1)
    p1, p0, p10 = float(i1.mean()), float(i0.mean()), float((i1 & i0).mean())
    if p0 == 0 or p1 == 0:
        return None, None
    lr = p1 / p0
    var_log = ((1 - p1) / p1 + (1 - p0) / p0 - 2 * (p10 - p1 * p0) / (p1 * p0)) / n
    return float(lr), float(lr * np.sqrt(max(var_log, 0.0)))


def stream(k: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([SEED, k]))


# ----------------------------------------------------------------------------- shared helpers

def sb_paths(m: int, length: int, block: float, rng, n_paths: int) -> np.ndarray:
    """Circular stationary-bootstrap index paths into range(m), shape (n_paths, length): the
    distribution of stats.stationary_bootstrap_indices (a new block starts with probability
    1/block at a uniform position, otherwise the next index, modulo m)."""
    new = rng.random((n_paths, length)) < 1.0 / block
    new[:, 0] = True
    starts = rng.integers(0, m, (n_paths, length))
    t = np.arange(length)
    last = np.maximum.accumulate(np.where(new, t, 0), axis=1)
    return (np.take_along_axis(starts, last, axis=1) + (t - last)) % m


def fwd_sum(x: np.ndarray, h: int) -> np.ndarray:
    """sum_{u=t+1}^{t+h} x_u along the last axis, NaN for the last h positions
    (validate._fwd_sum on a series without NaN)."""
    x = np.asarray(x, float)
    c = np.concatenate([np.zeros(x.shape[:-1] + (1,)), np.cumsum(x, axis=-1)], axis=-1)
    n = x.shape[-1]
    out = np.full(x.shape, np.nan)
    out[..., : n - h] = c[..., 1 + h:] - c[..., 1: n - h + 1]
    return out


def back_mean(x: np.ndarray, h: int) -> np.ndarray:
    """mean of x_{t-h+1..t} along the last axis, NaN for the first h-1 positions
    (validate._back_mean on a series without NaN)."""
    x = np.asarray(x, float)
    c = np.concatenate([np.zeros(x.shape[:-1] + (1,)), np.cumsum(x, axis=-1)], axis=-1)
    out = np.full(x.shape, np.nan)
    out[..., h - 1:] = (c[..., h:] - c[..., :-h]) / h
    return out


def har_xy(r: np.ndarray):
    """validate.har_design on a simulated return path: y and the HAR regressors."""
    r2 = np.asarray(r, float) ** 2
    y = 0.5 * np.log(fwd_sum(r2, 5) / 5 + 1e-10)
    cols = [np.ones(r2.shape)] + [0.5 * np.log(back_mean(r2, h) + 1e-10) for h in validate.HAR_LAGS]
    return y, np.stack(cols, axis=-1)


def ar1_fit(z: np.ndarray) -> dict:
    """OLS AR(1) on a contiguous series: z_t = c + phi z_{t-1} + e_t."""
    phi, c = np.polyfit(z[:-1], z[1:], 1)
    e = z[1:] - (c + phi * z[:-1])
    return {"phi": float(phi), "c": float(c), "mu": float(c / (1 - phi)),
            "sd_innov": float(e.std(ddof=2)), "resid": e}


def sample_acf(z: np.ndarray, lags) -> np.ndarray:
    """Sample autocorrelations sum u_t u_{t-k} / sum u_t^2 of the demeaned series."""
    u = np.asarray(z, float) - np.mean(z)
    den = u @ u
    return np.array([u[k:] @ u[:-k] / den for k in lags])


# ----------------------------------------------------------------------------- P-H2b

def ph2b_daily(feat, q_next: np.ndarray, zero_rate: float):
    """Per-day Brier sums of q and of the |x| EWMA over the stock-days validate.tail_forecast
    scores (q, y and both EWMA baselines finite)."""
    obs = feat.obs
    y = mdl.tail_event(obs, mdl.TAIL_THRESHOLD)
    q = np.vstack([np.full((1, y.shape[1]), np.nan), q_next[:-1]])
    qa = evaluate.ewma_tail_forecast(obs, zero_rate, power=1)
    qs = evaluate.ewma_tail_forecast(obs, zero_rate, power=2)
    ok = np.isfinite(q) & np.isfinite(y) & np.isfinite(qa) & np.isfinite(qs)
    sq = np.where(ok, (q - y) ** 2, 0.0).sum(axis=1)
    se = np.where(ok, (qa - y) ** 2, 0.0).sum(axis=1)
    n = ok.sum(axis=1)
    has = n > 0
    return obs.dates[has], sq[has], se[has], n[has]


def ph2b_sim(sq: np.ndarray, se: np.ndarray, kappas: dict, n_outer: int, n_inner: int,
             n_sess: int, gen_block: float, ci_block: float, rng, additive_edges: dict | None = None) -> dict:
    """Simulated pooled BSS and its interval at n_sess days, for each multiplier on q's sums.

    Each outer draw is n_sess whole days drawn by a circular stationary bootstrap (mean block
    gen_block) from the pool; its interval is the 2.5/97.5% percentile interval of n_inner
    stationary-bootstrap resamples (mean block ci_block) of those days. The multipliers scale
    q's Brier sums only, so one set of draws serves every edge. With ``additive_edges``, the
    same draws (unscaled) are also recentred on their mean and each edge is added (the audit's
    construction). Likelihood ratios are against the 'no_edge' multiplier when it is given.
    """
    m = len(sq)
    stat = {k: np.empty(n_outer) for k in kappas}
    lo = {k: np.empty(n_outer) for k in kappas}
    raw = np.empty(n_outer)
    for r in range(n_outer):
        ix = sb_paths(m, n_sess, gen_block, rng, 1)[0]
        a, b = sq[ix], se[ix]
        jx = sb_paths(n_sess, n_sess, ci_block, rng, n_inner)
        ratio_in = a[jx].sum(axis=1) / b[jx].sum(axis=1)
        ratio = a.sum() / b.sum()
        raw[r] = 1 - ratio
        for k, kap in kappas.items():
            stat[k][r] = 1 - kap * ratio
            lo[k][r] = np.quantile(1 - kap * ratio_in, 0.025)
    out = {}
    for k in kappas:
        s = stat[k]
        p_claim = float(np.mean(s > 0))
        p_lo = float(np.mean(lo[k] > 0))
        out[k] = {"P_claim": p_claim, "P_claim_mc_se": mc_se(p_claim, n_outer),
                  "P_lower_bound_gt_0": p_lo, "P_lower_bound_gt_0_mc_se": mc_se(p_lo, n_outer),
                  "mean_bss": float(s.mean()), "mean_bss_mc_se": mean_mc_se(s),
                  "median_bss": float(np.median(s)), "median_bss_mc_se": quantile_mc_se(s, 0.5),
                  "sd_bss": float(s.std(ddof=1)), "sd_bss_mc_se": sd_mc_se(s)}
        if k != "no_edge" and "no_edge" in kappas:
            lr, lr_se = ratio_of_rates(s > 0, stat["no_edge"] > 0)
            out[k]["likelihood_ratio_of_a_claim"], out[k]["likelihood_ratio_of_a_claim_mc_se"] = lr, lr_se
            lr, lr_se = ratio_of_rates(lo[k] > 0, lo["no_edge"] > 0)
            out[k]["likelihood_ratio_of_lower_bound_gt_0"] = lr
            out[k]["likelihood_ratio_of_lower_bound_gt_0_mc_se"] = lr_se
    if additive_edges:
        c = raw - raw.mean()
        rec = {}
        for k, e in additive_edges.items():
            p = float(np.mean(c + e > 0))
            rec[k] = {"edge": float(e), "P_claim": p, "P_claim_mc_se": mc_se(p, n_outer)}
        out["recentred_on_draw_mean"] = rec
    return out


def run_ph2b(feat, q_next, zero_rate, est_ref, wf_edge) -> dict:
    dates, sq, se, n = ph2b_daily(feat, q_next, zero_rate)
    bss_all = 1 - sq.sum() / se.sum()
    check = {"n_stock_days": int(n.sum()), "bss_vs_ewma_abs": rnd(bss_all, 8),
             "committed_n": int(est_ref["tail_forecast"]["n"]),
             "committed_bss_vs_ewma_abs": rnd(est_ref["tail_forecast"]["bss_vs_ewma_abs"], 8),
             "abs_diff_bss": rnd(abs(bss_all - est_ref["tail_forecast"]["bss_vs_ewma_abs"]), 10),
             "cite": cite(REL["estimation_reference"], "bss_vs_ewma_abs", ['"tail_forecast"'],
                          est_ref["tail_forecast"]["bss_vs_ewma_abs"]),
             "note": ("q_next is read from the committed in-sample file, rounded to 4 dp; the "
                      "committed values come from the unrounded signal")}
    if check["n_stock_days"] != check["committed_n"] or check["abs_diff_bss"] > 1e-4:
        refuse(f"P-H2b rebuild does not match the committed estimation reference: {check}")
    pools = {"all": np.ones(len(sq), bool), "2026": dates >= pd.Timestamp("2026-01-01")}
    res = {"in_sample_rebuild_check": check, "models": {}}
    for k, (lab, pool, gblock) in enumerate(H2B_MODELS):
        m = pools[pool]
        a, b = sq[m], se[m]
        bss_pool = 1 - a.sum() / b.sum()
        kappas = {"no_edge": 1.0 / (1 - bss_pool), "dev_walkforward_edge": (1 - wf_edge) / (1 - bss_pool)}
        t0 = time.time()
        sim = ph2b_sim(a, b, kappas, H2B_OUTER, H2B_INNER, N_SESSIONS, gblock, H2B_CI_BLOCK, stream(100 + k),
                       additive_edges={"no_edge": 0.0, "dev_walkforward_edge": wf_edge})
        print(f"  P-H2b {lab}: {time.time() - t0:.0f}s", flush=True)
        ne, de = sim["no_edge"], sim["dev_walkforward_edge"]
        rc = sim["recentred_on_draw_mean"]
        res["models"][lab] = {
            "pool": {"first_day": str(dates[m][0].date()), "last_day": str(dates[m][-1].date()),
                     "days": int(m.sum()), "stock_days": int(n[m].sum()), "pool_bss": rnd(bss_pool, 6)},
            "generation_block": gblock, "interval_block": H2B_CI_BLOCK,
            "outer_draws": H2B_OUTER, "inner_resamples": H2B_INNER, "seed_stream": [SEED, 100 + k],
            "no_edge": {kk: rnd(v, 5) for kk, v in ne.items()},
            "dev_walkforward_edge": {kk: rnd(v, 5) for kk, v in de.items()
                                     if not kk.startswith("likelihood_ratio")},
            "likelihood_ratio_of_a_claim": rnd(de["likelihood_ratio_of_a_claim"], 3),
            "likelihood_ratio_of_a_claim_mc_se": rnd(de["likelihood_ratio_of_a_claim_mc_se"], 3),
            "likelihood_ratio_of_lower_bound_gt_0": rnd(de["likelihood_ratio_of_lower_bound_gt_0"], 3),
            "likelihood_ratio_of_lower_bound_gt_0_mc_se": rnd(de["likelihood_ratio_of_lower_bound_gt_0_mc_se"], 3),
            "audit_construction_recentred": {
                "what": ("the same outer draws, unscaled, recentred on their own mean, with an additive edge: "
                         "P(BSS - mean + edge > 0)"),
                "no_edge": {kk: rnd(v, 5) for kk, v in rc["no_edge"].items()},
                "dev_walkforward_edge": {kk: rnd(v, 5) for kk, v in rc["dev_walkforward_edge"].items()}},
        }
    return res


# ----------------------------------------------------------------------------- P-H4

def fit_garch_t(x: np.ndarray) -> dict:
    """GARCH(1,1) with standardized Student-t shocks, maximum likelihood (demeaned returns)."""
    x = np.asarray(x, float)
    x = x - x.mean()
    v0 = x.var()

    def unpack(u):
        a = 1 / (1 + np.exp(-u[1]))
        b = (1 - a) / (1 + np.exp(-u[2]))
        return np.exp(u[0]), a, b, 2.05 + np.exp(u[3])

    def nll(u):
        w, a, b, nu = unpack(u)
        s2 = np.empty(len(x))
        s2[0] = v0
        for t in range(1, len(x)):
            s2[t] = w + a * x[t - 1] ** 2 + b * s2[t - 1]
        sc = np.sqrt(s2 * (nu - 2) / nu)
        return -np.sum(sst.t.logpdf(x / sc, nu) - np.log(sc))

    best = None
    for a0 in (0.03, 0.08, 0.15):
        for pers in (0.9, 0.97, 0.99):
            for nu0 in (5.0, 8.0, 15.0):
                bb = (pers - a0) / (1 - a0)
                u0 = [np.log(v0 * (1 - pers)), np.log(a0 / (1 - a0)), np.log(bb / (1 - bb)), np.log(nu0 - 2.05)]
                r = optimize.minimize(nll, u0, method="L-BFGS-B")
                if best is None or r.fun < best.fun:
                    best = r
    r = optimize.minimize(nll, best.x, method="Nelder-Mead",
                          options={"xatol": 1e-9, "fatol": 1e-10, "maxiter": 40000, "maxfev": 80000})
    w, a, b, nu = unpack(r.x if r.fun <= best.fun else best.x)
    return {"omega": float(w), "alpha": float(a), "beta": float(b), "nu": float(nu),
            "persistence": float(a + b), "loglik": float(-min(r.fun, best.fun)), "n": int(len(x))}


def fit_sv_moments(x: np.ndarray, lags: int = 20) -> dict:
    """Log-AR(1) stochastic volatility r = s exp(h) z, h_t = phi h_{t-1} + sd_eta eta_t:
    phi and var(h) from the autocovariances of log r^2 at lags 1..lags (which are
    4 var(h) phi^k whatever z's law), Student-t z matched to the sample kurtosis."""
    x = np.asarray(x, float)
    x = x - x.mean()
    u = np.log(x ** 2 + 1e-12)
    u = u - u.mean()
    g = np.array([u[k:] @ u[:-k] / len(u) for k in range(1, lags + 1)])
    kk = np.arange(1, lags + 1)
    fit = optimize.least_squares(lambda p: g - p[1] * p[0] ** kk, [0.95, 0.3],
                                 bounds=([0.0, 1e-6], [0.9999, 10.0]))
    phi, v2h = fit.x
    var_h = v2h / 4
    kurt = float(sst.kurtosis(x, fisher=False))
    kz = kurt / np.exp(4 * var_h)            # kurtosis left for the shocks
    nu = float(max((4 * kz - 6) / (kz - 3), 4.5)) if kz > 3 else None
    return {"phi": float(phi), "var_h": float(var_h), "sd_eta": float(np.sqrt(var_h * (1 - phi ** 2))),
            "nu": nu, "sample_kurtosis": kurt, "scale": float(x.std() * np.exp(-var_h)),
            "lags": lags, "n": int(len(x))}


def sv_params(phi: float, sd_h: float, nu: float, scale: float) -> dict:
    """sim_returns' SV parameters from the persistence and unconditional s.d. of log volatility."""
    return {"phi": float(phi), "var_h": float(sd_h ** 2), "sd_eta": float(sd_h * np.sqrt(1 - phi ** 2)),
            "nu": float(nu), "scale": float(scale)}


def two_ar1_fit(eta: np.ndarray, lags: int = ACF_LAGS) -> dict:
    """Sum of two independent zero-mean AR(1)s with autocorrelations w phi_slow^k + (1 - w) phi_fast^k
    (w = the slow part's share of the variance), fitted by least squares to the sample
    autocorrelations of ``eta`` at lags 1..lags; the total variance is eta's."""
    eta = np.asarray(eta, float)
    kk = np.arange(1, lags + 1)
    g = sample_acf(eta, kk)

    def res(p):
        return g - (p[0] * p[1] ** kk + (1 - p[0]) * p[2] ** kk)

    best = None
    for w0 in (0.3, 0.6, 0.9):
        for a0 in (0.9, 0.95, 0.99):
            for b0 in (0.2, 0.5, 0.8):
                r = optimize.least_squares(res, [w0, a0, b0], bounds=([0.0, 0.0, 0.0], [1.0, 0.9999, 0.9999]))
                if best is None or r.cost < best.cost:
                    best = r
    w, a, b = (float(v) for v in best.x)
    if b > a:
        w, a, b = 1 - w, b, a
    var = float(np.mean((eta - eta.mean()) ** 2))
    return {"kind": "two_ar1", "w_slow": w, "phi_slow": a, "phi_fast": b,
            "sd_innov_slow": float(np.sqrt(w * var * (1 - a * a))),
            "sd_innov_fast": float(np.sqrt((1 - w) * var * (1 - b * b))),
            "acf_fit_rmse": float(np.sqrt(np.mean(res(best.x) ** 2))), "lags": lags}


def implied_acf(rm: dict, lags) -> list:
    k = np.asarray(lags, float)
    if rm["kind"] == "ar1":
        return [float(v) for v in rm["phi"] ** k]
    return [float(v) for v in rm["w_slow"] * rm["phi_slow"] ** k + (1 - rm["w_slow"]) * rm["phi_fast"] ** k]


def m_projection(R: np.ndarray, M: np.ndarray) -> dict:
    """In-sample M on the HAR regressors (rows with a finite HAR+M design), and the residual's
    two models: the null's M is the projection plus an independent residual."""
    _, X0 = validate.har_design(R)
    fin = np.all(np.isfinite(X0), axis=1) & np.isfinite(M)
    idx = np.flatnonzero(fin)
    if not np.all(np.diff(idx) == 1):
        refuse("the in-sample HAR+M rows are not contiguous")
    beta = np.linalg.lstsq(X0[fin], M[fin], rcond=None)[0]
    eta = M[fin] - X0[fin] @ beta
    ar = ar1_fit(eta)
    return {"beta": [float(b) for b in beta], "r2": float(1 - eta.var() / M[fin].var()),
            "eta_phi": ar["phi"], "eta_sd_innov": ar["sd_innov"], "rows": int(fin.sum()),
            "two_component": two_ar1_fit(eta), "eta": eta}


def ar1_model(phi: float, sd_innov: float) -> dict:
    return {"kind": "ar1", "phi": float(phi), "sd_innov": float(sd_innov)}


def sim_returns(model: str, p: dict, B: int, T: int, rng, shift_from: int | None = None,
                shift: float = 0.0) -> np.ndarray:
    if model == "garch_t":
        nu = p["nu"]
        z = rng.standard_t(nu, (B, T)) * np.sqrt((nu - 2) / nu)
        s2 = np.empty((B, T))
        r = np.empty((B, T))
        s2[:, 0] = p["omega"] / (1 - p["alpha"] - p["beta"])
        for t in range(T):
            r[:, t] = np.sqrt(s2[:, t]) * z[:, t]
            if t + 1 < T:
                s2[:, t + 1] = p["omega"] + p["alpha"] * r[:, t] ** 2 + p["beta"] * s2[:, t]
        return r
    if model == "sv_t":
        e = rng.standard_normal((B, T)) * p["sd_eta"]
        e[:, 0] = rng.standard_normal(B) * np.sqrt(p["var_h"])
        h = signal.lfilter([1.0], [1.0, -p["phi"]], e, axis=1)
        if shift_from is not None:
            h[:, shift_from:] += shift
        nu = p["nu"]
        z = (rng.standard_t(nu, (B, T)) * np.sqrt((nu - 2) / nu)) if nu else rng.standard_normal((B, T))
        return p["scale"] * np.exp(h) * z
    raise ValueError(model)


def ar1_paths(phi: float, sd: float, B: int, T: int, rng) -> np.ndarray:
    """Zero-mean stationary AR(1) paths."""
    e = rng.standard_normal((B, T)) * sd
    e[:, 0] = rng.standard_normal(B) * sd / np.sqrt(1 - phi ** 2)
    return signal.lfilter([1.0], [1.0, -phi], e, axis=1)


def resid_paths(rm: dict, B: int, T: int, rng) -> np.ndarray:
    """B paths of M's part beyond the HAR regressors."""
    if rm["kind"] == "ar1":
        return ar1_paths(rm["phi"], rm["sd_innov"], B, T, rng)
    if rm["kind"] == "two_ar1":
        return (ar1_paths(rm["phi_slow"], rm["sd_innov_slow"], B, T, rng)
                + ar1_paths(rm["phi_fast"], rm["sd_innov_fast"], B, T, rng))
    raise ValueError(rm["kind"])


def resid_acf_check(eta: np.ndarray, models: dict, n_series: int, rng) -> dict:
    """The in-sample residual's sample autocorrelations at ACF_SHOW, beside each residual model's
    implied ones and its own sample autocorrelations at the in-sample length (mean of n_series
    simulated series, with the Monte Carlo s.e.)."""
    n = len(eta)
    out = {"lags": list(ACF_SHOW), "in_sample": [float(v) for v in sample_acf(eta, ACF_SHOW)],
           "series_length": int(n), "series_per_model": int(n_series), "models": {}}
    for lab, rm in models.items():
        x = resid_paths(rm, n_series, n, rng)
        x = x - x.mean(axis=1, keepdims=True)
        den = np.einsum("ij,ij->i", x, x)
        acs = np.stack([np.einsum("ij,ij->i", x[:, k:], x[:, :-k]) / den for k in ACF_SHOW], axis=1)
        out["models"][lab] = {"implied": implied_acf(rm, ACF_SHOW),
                              "sample_acf_at_in_sample_length": [float(v) for v in acs.mean(axis=0)],
                              "sample_acf_at_in_sample_length_mc_se":
                                  [float(v) for v in acs.std(axis=0, ddof=1) / np.sqrt(n_series)]}
    return out


def cw_rect(f: np.ndarray, lags: int = 4) -> tuple[float, bool]:
    """t of the mean of f with the rectangular long-run variance of stats.diebold_mariano
    (autocovariances to lag ``lags``), Bartlett weights 1 - k/(lags+1) if it is not positive."""
    n = len(f)
    u = f - f.mean()
    gam = [u @ u / n] + [u[k:] @ u[:-k] / n for k in range(1, lags + 1)]
    v = gam[0] + 2 * sum(gam[1:])
    fallback = bool(v <= 0)
    if fallback:
        v = gam[0] + 2 * sum((1 - k / (lags + 1)) * g for k, g in enumerate(gam[1:], start=1))
    return float(f.mean() / np.sqrt(v / n)), fallback


def recursive_forecasts(y: np.ndarray, X0: np.ndarray, X1: np.ndarray, first: int, t0: int, t_end: int):
    """validate.har_recursive's forecasts for t in [t0, t_end): coefficients from rows
    first..t-5, all of which have a finite design and target in the simulated paths."""
    rows = slice(first, t_end - 5)
    out = []
    for X in (X0, X1):
        Xa, ya = X[rows], y[rows]
        G = np.cumsum(Xa[:, :, None] * Xa[:, None, :], axis=0)
        g = np.cumsum(Xa * ya[:, None], axis=0)
        j = np.arange(t0, t_end) - 5 - first
        b = np.linalg.solve(G[j], g[j][..., None])[..., 0]
        out.append(np.einsum("ij,ij->i", X[t0:t_end], b))
    return out[0], out[1]


def h4_replicate(r: np.ndarray, eta: np.ndarray, beta: np.ndarray, burn: int, n_train0: int,
                 n_sess: int) -> dict:
    """One simulated read of P-H4 from one return path and one M residual path."""
    y, X0 = har_xy(r)
    M = X0 @ beta + eta
    M[:burn] = np.nan                       # M starts late, as in the panel: the first row is `burn`
    X1 = np.column_stack([X0, M])
    t0 = burn + n_train0 + 4                # the first prospective session: rows burn..t0-5 train
    t_end = t0 + n_sess - 5                 # the last 5 sessions have no 5-day target
    f0, f1 = recursive_forecasts(y, X0, X1, burn, t0, t_end)
    yy = y[t0:t_end]
    cw = stats.clark_west(yy, f0, f1, horizon=5)
    f = (yy - f0) ** 2 - ((yy - f1) ** 2 - (f0 - f1) ** 2)
    t_rect, fb = cw_rect(f, 4)
    u = f - f.mean()
    ac = [float(u[k:] @ u[:-k] / (u @ u)) for k in range(1, 9)]
    return {"t_bartlett4": cw["t"], "t_rect4": t_rect, "fallback": fb, "ac": ac,
            "mean_over_sd": float(f.mean() / f.std()), "f0": f0, "f1": f1, "y": yy}


def h4_simulate(model: str, p: dict, proj: dict, n_rep: int, n_train0: int, n_sess: int, rng,
                burn: int = H4_BURN, batch: int = H4_BATCH, shift: float = 0.0, resid: dict | None = None) -> dict:
    """Size of the registered rule and of the rect-4 line under the null. ``resid`` is the
    residual model (default: the AR(1) of ``proj``)."""
    rm = resid if resid is not None else ar1_model(proj["eta_phi"], proj["eta_sd_innov"])
    T = burn + n_train0 + 4 + n_sess
    t0 = burn + n_train0 + 4
    beta = np.asarray(proj["beta"])
    tb, tr, fb, acs, dd = [], [], 0, [], []
    done = 0
    while done < n_rep:
        B = min(batch, n_rep - done)
        r = sim_returns(model, p, B, T, rng, shift_from=t0 if shift else None, shift=shift)
        eta = resid_paths(rm, B, T, rng)
        for i in range(B):
            o = h4_replicate(r[i], eta[i], beta, burn, n_train0, n_sess)
            tb.append(o["t_bartlett4"])
            tr.append(o["t_rect4"])
            fb += o["fallback"]
            acs.append(o["ac"])
            dd.append(o["mean_over_sd"])
        done += B
    tb, tr = np.array(tb), np.array(tr)
    crit = sst.norm.isf(ALPHA)
    pb, pr = float(np.mean(tb > crit)), float(np.mean(tr > crit))
    ac = np.mean(acs, axis=0)
    ratio = (1 + 2 * sum((1 - k / 5) * ac[k - 1] for k in range(1, 5))) / (1 + 2 * sum(ac[:4]))
    # delta method for the quantities computed from the mean autocorrelations at lags 1-4
    wk = 1 - np.arange(1, 5) / 5
    num, den = 1 + 2 * float(wk @ ac[:4]), 1 + 2 * float(ac[:4].sum())
    grad = (2 * wk * den - 2 * num) / den ** 2
    acs4 = np.asarray(acs)[:, :4]
    se_ratio = float(np.sqrt(max(grad @ np.atleast_2d(np.cov(acs4, rowvar=False)) @ grad / n_rep, 0.0)))
    z = crit * np.sqrt(ratio)
    fbs = fb / n_rep
    return {"reps": n_rep, "size_registered_bartlett4": pb, "size_registered_bartlett4_mc_se": mc_se(pb, n_rep),
            "size_rect4_robustness_line": pr, "size_rect4_robustness_line_mc_se": mc_se(pr, n_rep),
            "rect4_fallback_share": fbs, "rect4_fallback_share_mc_se": mc_se(fbs, n_rep),
            "mean_t_bartlett4": float(tb.mean()), "mean_t_bartlett4_mc_se": mean_mc_se(tb),
            "sd_t_bartlett4": float(tb.std(ddof=1)), "sd_t_bartlett4_mc_se": sd_mc_se(tb),
            "median_t_bartlett4": float(np.median(tb)), "median_t_bartlett4_mc_se": quantile_mc_se(tb, 0.5),
            "share_t_bartlett4_below_0": float(np.mean(tb < 0)),
            "share_t_bartlett4_below_0_mc_se": mc_se(float(np.mean(tb < 0)), n_rep),
            "mean_t_rect4": float(tr.mean()), "mean_t_rect4_mc_se": mean_mc_se(tr),
            "sd_t_rect4": float(tr.std(ddof=1)), "sd_t_rect4_mc_se": sd_mc_se(tr),
            "mean_differential_in_sd_units": float(np.mean(dd)),
            "mean_differential_in_sd_units_mc_se": float(np.std(dd, ddof=1) / np.sqrt(n_rep)),
            "mean_autocorrelation_of_f_lags_1_8": [float(a) for a in ac],
            "mean_autocorrelation_of_f_lags_1_8_mc_se":
                [float(v) for v in np.asarray(acs).std(axis=0, ddof=1) / np.sqrt(n_rep)],
            "analytic_bartlett4_share_from_simulated_ac_1_4": float(ratio),
            "analytic_bartlett4_share_from_simulated_ac_1_4_mc_se": se_ratio,
            "analytic_bartlett4_size_from_simulated_ac_1_4": float(sst.norm.sf(crit * np.sqrt(ratio))),
            "analytic_bartlett4_size_from_simulated_ac_1_4_mc_se":
                float(sst.norm.pdf(z) * crit / (2 * np.sqrt(ratio)) * se_ratio),
            "sd_t_if_analytic_from_simulated_ac_1_4": float(1 / np.sqrt(ratio)),
            "sd_t_if_analytic_from_simulated_ac_1_4_mc_se": float(0.5 * ratio ** -1.5 * se_ratio),
            "residual_model": rm["kind"]}


def _round_h4(o: dict) -> dict:
    out = {}
    for kk, v in o.items():
        if isinstance(v, list):
            out[kk] = [rnd(a, 5 if kk.endswith("_mc_se") else 4) for a in v]
        elif isinstance(v, float):
            out[kk] = rnd(v, 5)
        else:
            out[kk] = v
    return out


def run_ph4(R: np.ndarray, M: np.ndarray, dates: pd.DatetimeIndex, est_ref: dict) -> dict:
    proj = m_projection(R, M)
    _, X1 = validate.har_design(R, M)
    fin = np.all(np.isfinite(X1), axis=1)
    first = int(np.argmax(fin))
    last = len(dates) - 1                   # 2026-11-23; the first prospective session is last + 1
    n_train0 = int(fin[first: last - 4 + 1].sum())
    x = R[np.isfinite(R)]
    garch = fit_garch_t(x)
    sv = fit_sv_moments(x)
    crit = sst.norm.isf(ALPHA)
    tri = np.array([0.8, 0.6, 0.4, 0.2])
    share_tri = (1 + 2 * sum((1 - k / 5) * tri[k - 1] for k in range(1, 5))) / (1 + 2 * tri.sum())
    ar1 = ar1_model(proj["eta_phi"], proj["eta_sd_innov"])
    two = proj["two_component"]
    sens_res = {phi: ar1_model(phi, proj["eta_sd_innov"]) for phi in H4_RESID_PHI_SENS}
    acf_models = {"ar1_ols": ar1, "two_component": two,
                  **{f"ar1_phi_{phi}": rm for phi, rm in sens_res.items()}}
    res = {
        "design": {"n_train_rows_at_first_prospective_session": n_train0,
                   "first_training_row": str(dates[first].date()),
                   "last_training_row_at_first_prospective_session": str(dates[last - 4].date()),
                   "n_clark_west_rows": N_SESSIONS - 5, "horizon": 5, "minimum_rows": 60},
        "in_sample_reference_not_null": {
            "clark_west_t": rnd(est_ref["har_recursive"]["clark_west_t"], 4),
            "n": est_ref["har_recursive"]["n"],
            "cite": cite(REL["estimation_reference"], "clark_west_t", ['"har_recursive"'],
                         est_ref["har_recursive"]["clark_west_t"]),
            "note": "in-sample (tier C); M does add there; printed for orientation, not used"},
        "calibration": {
            "basket_returns": {"first": str(dates[np.argmax(np.isfinite(R))].date()), "last": str(dates[-1].date()),
                               "n": int(len(x)), "sd": rnd(x.std(), 6)},
            "garch_t": {k: (rnd(v, 8) if isinstance(v, float) else v) for k, v in garch.items()},
            "sv_t": {k: (rnd(v, 6) if isinstance(v, float) else v) for k, v in sv.items()},
            "m_null": {"beta_on_har_regressors": [rnd(b, 6) for b in proj["beta"]], "r2": rnd(proj["r2"], 4),
                       "residual_ar1_phi": rnd(proj["eta_phi"], 4),
                       "residual_innovation_sd": rnd(proj["eta_sd_innov"], 4), "rows": proj["rows"],
                       "residual_two_component": rnd_floats(two, 6),
                       "only_the_residual_matters": ("the projection on the HAR regressors lies in their span and "
                                                     "drops out of every forecast; the residual's scale drops out "
                                                     "of the t"),
                       "residual_autocorrelation_check": rnd_floats(
                           resid_acf_check(proj["eta"], acf_models, ACF_DIAG_SERIES, stream(250)), 4),
                       "residual_autocorrelation_check_seed_stream": [SEED, 250]}},
        "analytic_triangular_ma4": {
            "autocorrelations": tri.tolist(), "bartlett4_share_of_long_run_variance": rnd(share_tri, 4),
            "size_of_nominal_one_sided_5pct": rnd(sst.norm.sf(crit * np.sqrt(share_tri)), 4)},
        "models": {}, "sensitivity": {},
    }
    runs = [("garch_t", "garch_t", garch, ar1, H4_REPS, 0.0, 200, "models", None),
            ("sv_t", "sv_t", sv, ar1, H4_REPS, 0.0, 201, "models", None),
            ("sv_t_level_shift_0.4", "sv_t", sv, ar1, H4_SENS_REPS, H4_SHIFT, 202, "sensitivity",
             "not calibrated: log volatility +0.4 from the first prospective session (audit stress setting)"),
            ("garch_t_two_component_residual", "garch_t", garch, two, H4_REPS, 0.0, 203, "models", None),
            ("sv_t_two_component_residual", "sv_t", sv, two, H4_REPS, 0.0, 204, "models", None)]
    k = 205
    for phi, rm in sens_res.items():
        for lab, model, p in (("garch_t", "garch_t", garch), ("sv_t", "sv_t", sv)):
            runs.append((f"{lab}_residual_ar1_phi_{phi}", model, p, rm, H4_SENS_REPS, 0.0, k, "sensitivity",
                         f"not calibrated: AR(1) residual with persistence {phi} (the audit's setting) instead of "
                         f"the fitted {proj['eta_phi']:.3f}"))
            k += 1
    for lab, pa, phi, note in H4_AUDIT_MODELS:
        runs.append((lab, "sv_t", sv_params(pa["phi"], pa["sd_h"], pa["nu"], pa["scale"]),
                     ar1_model(phi, proj["eta_sd_innov"]), H4_SENS_REPS, 0.0, k, "sensitivity",
                     f"not calibrated: {note} ({AUDIT_LABEL} settings)"))
        k += 1
    for lab, model, p, rm, reps, shift, kk, where, note in runs:
        t0 = time.time()
        o = h4_simulate(model, p, proj, reps, n_train0, N_SESSIONS, stream(kk), shift=shift, resid=rm)
        print(f"  P-H4 {lab}: {time.time() - t0:.0f}s", flush=True)
        o = _round_h4(o)
        o["seed_stream"] = [SEED, kk]
        if note:
            o["note"] = note
        res[where][lab] = o
    return res


# ----------------------------------------------------------------------------- P-H5

def h5_calibrate(M: np.ndarray, lr: np.ndarray) -> dict:
    """AR(1) of M, volatility of the next return rising with M, and the same-day coupling of
    M's innovation with the standardized return, all on in-sample sessions.

    Return model: lr_t = mu_r + s0 exp(k z_{t-1}) e_t, z = (M - mean) / sd, e with mean 0 and
    variance 1. k is the slope of log|lr_t - mu_r| on z_{t-1}; s0 standardizes e; the coupling
    is corr(innovation of M_t, e_t). The bootstrap pairs are centred and scaled exactly, so the
    null E[lr_{t+1} | F_t] = mu_r holds in every data model.
    """
    idx = np.flatnonzero(np.isfinite(M) & np.isfinite(lr))
    if not np.all(np.diff(idx) == 1):
        refuse("in-sample M is not contiguous")
    m = M[idx]
    ar = ar1_fit(m)
    v = ar["resid"]                            # innovation of M_t, t = idx[1:]
    mM, sM = float(m.mean()), float(m.std())
    r = lr[idx[1:]]                            # the return of session t
    zprev = (m[:-1] - mM) / sM                 # M at t-1, standardized
    mu_r = float(r.mean())
    k = float(np.polyfit(zprev, np.log(np.abs(r - mu_r)), 1)[0])
    w = (r - mu_r) * np.exp(-k * zprev)
    s0 = float(w.std())
    e = w / s0
    c = float(np.corrcoef(v, e)[0, 1])
    zv = (v - v.mean()) / v.std()
    ze = (e - e.mean()) / e.std()
    return {"phi": ar["phi"], "mu": ar["mu"], "sd_innov": ar["sd_innov"], "mean_M": mM, "sd_M": sM,
            "mu_r": mu_r, "k": k, "s0": s0, "coupling": c, "n_pairs": int(len(v)),
            "mean_e_before_centring": float(e.mean()), "pairs": np.column_stack([zv, ze])}


def h5_replicate(Mv: np.ndarray, lr: np.ndarray, n: int, h: int) -> tuple[float, float, float]:
    """validate.forward_returns on a simulated path whose last n sessions are the sample:
    the h-day slope on rows with a forward window inside the path, and stats.hodrick_1b."""
    T = len(Mv)
    mask = np.zeros(T, bool)
    mask[T - n:] = True
    fwd = fwd_sum(lr, h)
    ok = mask & np.isfinite(fwd)
    xm, ym = Mv[ok], fwd[ok]
    slope = float(((xm - xm.mean()) @ (ym - ym.mean())) / ((xm - xm.mean()) @ (xm - xm.mean())))
    hb = stats.hodrick_1b(np.where(mask, lr, np.nan), Mv, h)
    return hb["t"], hb["p"], slope


def h5_paths(model: str, p: dict, B: int, T: int, rng, phi: float, sd_v: float):
    """B paths of M and of the basket log return under the null."""
    if model == "resid_bootstrap":
        j = rng.integers(0, len(p["pairs"]), (B, T))
        zv, e, k = p["pairs"][j, 0], p["pairs"][j, 1], p["k"]
    else:
        z1, z2 = rng.standard_normal((B, T)), rng.standard_normal((B, T))
        if model == "uncoupled":
            zv, e, k = z1, z2, 0.0
        elif model == "gauss":
            c = p["coupling"]
            zv, e, k = z1, c * z1 + np.sqrt(1 - c * c) * z2, p["k"]
        else:
            raise ValueError(model)
    d = sd_v * zv
    d[:, 0] = rng.standard_normal(B) * sd_v / np.sqrt(1 - phi ** 2)     # stationary start
    Mv = p["mu"] + signal.lfilter([1.0], [1.0, -phi], d, axis=1)
    lr = np.empty((B, T))
    lr[:, 0] = p["mu_r"]
    lr[:, 1:] = p["mu_r"] + p["s0"] * np.exp(k * (Mv[:, :-1] - p["mean_M"]) / p["sd_M"]) * e[:, 1:]
    return Mv, lr


def h5_simulate(model: str, p: dict, n_rep: int, rng, n: int = N_SESSIONS, h: int = H5_H,
                burn: int = H5_BURN, phi: float | None = None, dev_slope: float = -1.0,
                batch: int = 500) -> dict:
    """Rates of the registered rule under the null E[r_{t+1} | F_t] = mu_r. With ``phi`` the
    persistence is replaced and M's unconditional s.d. is kept."""
    sd_v = p["sd_innov"]
    if phi is not None:
        sd_v = p["sd_innov"] * np.sqrt((1 - phi ** 2) / (1 - p["phi"] ** 2))
    else:
        phi = p["phi"]
    T = burn + n
    t_, p_, s_ = np.empty(n_rep), np.empty(n_rep), np.empty(n_rep)
    done = 0
    while done < n_rep:
        B = min(batch, n_rep - done)
        Mv, lr = h5_paths(model, p, B, T, rng, phi, sd_v)
        for i in range(B):
            t_[done + i], p_[done + i], s_[done + i] = h5_replicate(Mv[i], lr[i], n, h)
        done += B
    sig = p_ < ALPHA
    claim = sig & ((s_ > 0) == (dev_slope > 0))       # report.py:42 with the dev reference
    pos = sig & (s_ > 0)
    neg = sig & (s_ <= 0)
    either = float(np.mean(sig))
    n_sig = int(sig.sum())
    opp = float(np.mean(np.sign(t_[sig]) != np.sign(s_[sig]))) if n_sig else None
    out = {"reps": n_rep,
           "P_claim_registered_negative_reference": float(np.mean(claim)),
           "P_significant_and_slope_le_0": float(np.mean(neg)),
           "P_significant_and_slope_gt_0": float(np.mean(pos)),
           "P_significant_either_sign": either,
           "mean_1b_t": float(t_.mean()), "mean_1b_t_mc_se": mean_mc_se(t_),
           "sd_1b_t": float(t_.std(ddof=1)), "sd_1b_t_mc_se": sd_mc_se(t_),
           "mean_slope": float(s_.mean()), "mean_slope_mc_se": mean_mc_se(s_),
           "n_significant": n_sig,
           "share_of_significant_with_1b_t_and_slope_of_opposite_sign": opp,
           "share_of_significant_with_1b_t_and_slope_of_opposite_sign_mc_se": (mc_se(opp, n_sig) if n_sig else None)}
    for kk in ("P_claim_registered_negative_reference", "P_significant_and_slope_le_0",
               "P_significant_and_slope_gt_0", "P_significant_either_sign"):
        out[kk + "_mc_se"] = mc_se(out[kk], n_rep)
    return out


def run_ph5(M: np.ndarray, lr: np.ndarray, dates: pd.DatetimeIndex, dev_ref: dict, est_ref: dict) -> dict:
    dev_slope = float(dev_ref["forward_returns_20d"]["slope_per_M"])
    if not dev_slope < 0:
        refuse("the stored dev slope is not negative; the resolution in this addendum assumed it is")
    p = h5_calibrate(M, lr)
    used = dates[np.isfinite(M) & np.isfinite(lr)]
    res = {
        "reference": {
            "dev_slope_per_M": dev_slope,
            "dev_hodrick_1b_t": float(dev_ref["forward_returns_20d"]["hodrick_1b_t"]),
            "dev_n": int(dev_ref["forward_returns_20d"]["n"]),
            "cite_slope": cite(REL["dev_reference"], "slope_per_M", ['"forward_returns_20d"'], dev_slope),
            "cite_1b_t": cite(REL["dev_reference"], "hodrick_1b_t", ['"forward_returns_20d"'],
                              dev_ref["forward_returns_20d"]["hodrick_1b_t"]),
            "read_as_by": "src/fearsignal/report.py:41-42 (h5_pass: p < 0.05 and (slope > 0) == (dev slope > 0)); "
                          "report.py:71 passes dev['forward_returns_20d']['slope_per_M']",
            "claim_needs": "Hodrick 1B p < 0.05 and a prospective 20-day slope <= 0",
            "significant_positive_written": "not claimed: opposite to dev"},
        "not_a_reference": {
            "estimation_window_slope_per_M": float(est_ref["forward_returns_20d"]["slope_per_M"]),
            "estimation_window_hodrick_1b_t": float(est_ref["forward_returns_20d"]["hodrick_1b_t"]),
            "cite": cite(REL["estimation_reference"], "slope_per_M", ['"forward_returns_20d"'],
                         est_ref["forward_returns_20d"]["slope_per_M"]),
            "why": "tier C in-sample fit (docs/V3.md:24: 'never a choice'); not dev"},
        "design": {"n_sessions": N_SESSIONS, "horizon": H5_H, "slope_rows": N_SESSIONS - H5_H,
                   "hodrick_1b_rows": N_SESSIONS},
        "calibration": {kk: rnd_floats(v, 6) for kk, v in p.items() if kk != "pairs"},
        "models": {}, "sensitivity": {},
    }
    res["calibration"]["window"] = (f"{used[0].date()}..{used[-1].date()} (M from {REL['market']}; basket "
                                    f"returns from the estimation panel)")
    runs = (("gauss_coupled", "gauss", H5_REPS, None, 300, "models"),
            ("resid_bootstrap", "resid_bootstrap", H5_REPS, None, 301, "models"),
            ("uncoupled_reference", "uncoupled", H5_REPS, None, 302, "models"),
            ("gauss_coupled_phi_0.98", "gauss", H5_SENS_REPS, H5_SENS_PHI, 303, "sensitivity"))
    for lab, model, reps, phi, k, where in runs:
        t0 = time.time()
        o = h5_simulate(model, p, reps, stream(k), phi=phi, dev_slope=dev_slope)
        print(f"  P-H5 {lab}: {time.time() - t0:.0f}s", flush=True)
        o = {kk: (rnd(v, 5) if isinstance(v, float) else v) for kk, v in o.items()}
        o["seed_stream"] = [SEED, k]
        if phi is not None:
            o["note"] = f"not calibrated: M persistence {phi} instead of the fitted {p['phi']:.3f} (audit upper setting)"
        res[where][lab] = o
    return res


# ----------------------------------------------------------------------------- family table

def family_wise(parts: dict) -> tuple[float, float]:
    """1 - prod(1 - p) over independent parts {name: (p, mc_se)}, with its delta-method s.e."""
    ps = np.array([v[0] for v in parts.values()], float)
    ses = np.array([v[1] for v in parts.values()], float)
    surv = 1 - ps
    grad = np.array([np.prod(np.delete(surv, j)) for j in range(len(ps))])
    return float(1 - np.prod(surv)), float(np.sqrt(np.sum((grad * ses) ** 2)))


def mean_and_se(vals: list, ses: list) -> tuple[float, float]:
    """Mean of independent estimates and its s.e."""
    return float(np.mean(vals)), float(np.sqrt(np.sum(np.square(ses))) / len(ses))


def family_table(rules: dict, h2b: dict, h4: dict, h5: dict) -> tuple[list, dict]:
    def rng_of(vals):
        return [min(vals), max(vals)]

    h2b_models = h2b["models"]
    pool_all = h2b_models["all_days_block20"]["pool"]
    pool_26 = h2b_models["days_2026_block20"]["pool"]
    h4m, h4s = h4["models"], h4["sensitivity"]
    des = h4["design"]
    h5m = h5["models"]
    claim_h2b = [m["no_edge"]["P_claim"] for m in h2b_models.values()]
    lo_h2b = [m["no_edge"]["P_lower_bound_gt_0"] for m in h2b_models.values()]
    size_b = [m["size_registered_bartlett4"] for m in h4m.values()]
    size_r = [m["size_rect4_robustness_line"] for m in h4m.values()]
    coupled = {k: v for k, v in h5m.items() if k != "uncoupled_reference"}
    h5_claim = [m["P_claim_registered_negative_reference"] for m in coupled.values()]
    h5_pos = [m["P_significant_and_slope_gt_0"] for m in coupled.values()]
    table = [
        {"test": "P-H1b", **rules["P-H1b"], "status": "not simulated, nominal",
         "nominal_false_claim_rate": 0.025,
         "nominal_basis": ("lower bound of a 95% stationary-bootstrap percentile interval > 0, i.e. "
                           "one-sided 2.5%, for each of the two comparisons (v3 vs v2-frozen, v3 vs v1)")},
        {"test": "P-H2b", **rules["P-H2b"],
         "simulated_false_claim_rate": {lab: {"rate": m["no_edge"]["P_claim"], "mc_se": m["no_edge"]["P_claim_mc_se"]}
                                        for lab, m in h2b_models.items()},
         "simulated_false_claim_rate_range": rng_of(claim_h2b),
         "likelihood_ratio_of_a_claim_at_the_dev_edge": {
             lab: {"value": m["likelihood_ratio_of_a_claim"], "mc_se": m["likelihood_ratio_of_a_claim_mc_se"]}
             for lab, m in h2b_models.items()},
         "interval_reading": {
             "definition": ("called evidence of an edge only if the lower bound of the 95% percentile "
                            "interval (2000 stationary-bootstrap resamples of whole days, mean block 20) is > 0"),
             "P_lower_bound_gt_0_given_no_edge": {lab: {"rate": m["no_edge"]["P_lower_bound_gt_0"],
                                                        "mc_se": m["no_edge"]["P_lower_bound_gt_0_mc_se"]}
                                                  for lab, m in h2b_models.items()},
             "range": rng_of(lo_h2b)},
         "nominal_false_claim_rate": None,
         "nominal_basis": "a point-estimate rule has no nominal level",
         "data_model": (f"in-sample scored days ({pool_all['first_day']}..{pool_all['last_day']}, "
                        f"{pool_all['days']} days; or the {pool_26['days']} days of 2026 only) drawn whole by a "
                        "stationary bootstrap (mean block 20 or 60), q's Brier sums scaled to zero pooled edge")},
        {"test": "P-H4", **rules["P-H4"],
         "simulated_false_claim_rate": {lab: {"rate": m["size_registered_bartlett4"],
                                              "mc_se": m["size_registered_bartlett4_mc_se"],
                                              "residual_model": m["residual_model"]} for lab, m in h4m.items()},
         "simulated_false_claim_rate_range": rng_of(size_b),
         "sensitivity_not_calibrated": {lab: {"rate": m["size_registered_bartlett4"],
                                              "mc_se": m["size_registered_bartlett4_mc_se"],
                                              "rect4_rate": m["size_rect4_robustness_line"],
                                              "rect4_mc_se": m["size_rect4_robustness_line_mc_se"],
                                              "setting": m["note"]} for lab, m in h4s.items()},
         "analytic_triangular_ma4": h4["analytic_triangular_ma4"]["size_of_nominal_one_sided_5pct"],
         "analytic_from_simulated_autocorrelations": {
             lab: {"value": m["analytic_bartlett4_size_from_simulated_ac_1_4"],
                   "mc_se": m["analytic_bartlett4_size_from_simulated_ac_1_4_mc_se"]} for lab, m in h4m.items()},
         "analytic_assumes": "a centred normal t with s.d. 1 / sqrt(the Bartlett(4) share of the long-run variance)",
         "t_of_registered_statistic": {lab: {"mean": m["mean_t_bartlett4"], "mean_mc_se": m["mean_t_bartlett4_mc_se"],
                                             "median": m["median_t_bartlett4"],
                                             "median_mc_se": m["median_t_bartlett4_mc_se"],
                                             "sd": m["sd_t_bartlett4"], "sd_mc_se": m["sd_t_bartlett4_mc_se"],
                                             "sd_if_analytic": m["sd_t_if_analytic_from_simulated_ac_1_4"],
                                             "share_below_0": m["share_t_bartlett4_below_0"],
                                             "mean_differential_in_sd_units": m["mean_differential_in_sd_units"]}
                                       for lab, m in h4m.items()},
         "robustness_line_rect4": {
             "definition": ("same Clark-West differential; rectangular 4-lag long-run variance (stats.py:88-101), "
                            "Bartlett weights 1 - k/5 if not positive; one-sided normal p"),
             "simulated_size": {lab: {"rate": m["size_rect4_robustness_line"],
                                      "mc_se": m["size_rect4_robustness_line_mc_se"]} for lab, m in h4m.items()},
             "range": rng_of(size_r)},
         "nominal_false_claim_rate": 0.05, "nominal_basis": "one-sided p < 0.05",
         "data_model": (f"recursive HAR vs HAR+M at {des['n_train_rows_at_first_prospective_session']} training rows "
                        f"and {des['n_clark_west_rows']} Clark-West rows; basket returns from GARCH(1,1)-t (ML) or "
                        "log-AR(1) SV with t shocks (moments), fitted in sample; M = in-sample projection on the HAR "
                        "regressors + an independent residual, an AR(1) (OLS) or a sum of two AR(1)s (fitted to "
                        "lags 1-20), both fitted in sample")},
        {"test": "P-H5", **rules["P-H5"],
         "reference_resolved": h5["reference"],
         "simulated_false_claim_rate": {lab: {"rate": m["P_claim_registered_negative_reference"],
                                              "mc_se": m["P_claim_registered_negative_reference_mc_se"]}
                                        for lab, m in h5m.items()},
         "simulated_false_claim_rate_range_coupled": rng_of(h5_claim),
         "significant_positive_not_claimed": {lab: {"rate": m["P_significant_and_slope_gt_0"],
                                                    "mc_se": m["P_significant_and_slope_gt_0_mc_se"]}
                                              for lab, m in h5m.items()},
         "significant_positive_range_coupled": rng_of(h5_pos),
         "coupling_bias_mean_1b_t": {lab: {"value": m["mean_1b_t"], "mc_se": m["mean_1b_t_mc_se"]}
                                     for lab, m in h5m.items()},
         "nominal_false_claim_rate": 0.025, "nominal_basis": "two-sided 5% test, one sign",
         "data_model": ("M AR(1) fitted in sample; next-session basket log return with constant mean, volatility "
                        "rising with M, shock coupled to M's same-day innovation (Gaussian, or in-sample pairs "
                        "drawn together); uncoupled Gaussian reference")},
        {"test": "P-F5", **rules["P-F5"], "status": "not simulated, nominal",
         "nominal_false_claim_rate": 0.05,
         "nominal_basis": ("one-sided p < 0.05 (NW(10) s.e.); the market-layer condition can only lower the "
                           "claim rate")},
    ]
    # orientation only: independent tests, central simulated values
    parts = {"P-H1b (two comparisons, nominal)": (1 - (1 - 0.025) ** 2, 0.0),
             "P-H2b (simulated, mean of models)": mean_and_se(claim_h2b, [m["no_edge"]["P_claim_mc_se"]
                                                                          for m in h2b_models.values()]),
             "P-H4 (simulated, mean of calibrated models)": mean_and_se(
                 size_b, [m["size_registered_bartlett4_mc_se"] for m in h4m.values()]),
             "P-H5 (simulated, mean of coupled models)": mean_and_se(
                 h5_claim, [m["P_claim_registered_negative_reference_mc_se"] for m in coupled.values()]),
             "P-F5 (nominal)": (0.05, 0.0)}
    allp, allp_se = family_wise(parts)
    nob, nob_se = family_wise({k: v for k, v in parts.items() if not k.startswith("P-H2b")})
    fw = {"assumption": "independent tests (they are not: P-H1b's two comparisons share v3's rho); not simulated jointly",
          "parts": {k: rnd(v[0], 4) for k, v in parts.items()},
          "parts_mc_se": {k: rnd(v[1], 4) for k, v in parts.items()},
          "P_at_least_one_false_claim": rnd(allp, 3), "P_at_least_one_false_claim_mc_se": rnd(allp_se, 4),
          "P_at_least_one_false_claim_without_P-H2b": rnd(nob, 3),
          "P_at_least_one_false_claim_without_P-H2b_mc_se": rnd(nob_se, 4),
          "_parts_unrounded": parts}
    return table, fw


# ----------------------------------------------------------------------------- audit comparison

def _fmt_list(vals, nd: int = 3) -> str:
    return "[" + ", ".join(f"{v:.{nd}f}" for v in vals) + "]"


def audit_comparison(h2b: dict, h4: dict, h5: dict, fw: dict) -> dict:
    """Each audit figure for this family beside this file's, with the cause of any gap."""
    ms = h2b["models"]
    m20, m60, m26 = ms["all_days_block20"], ms["all_days_block60"], ms["days_2026_block20"]
    rc = {lab: m["audit_construction_recentred"] for lab, m in ms.items()}
    ne20 = m20["no_edge"]
    h2b_cause = (
        "The no-edge world's construction. This file scales q's daily Brier sums so the pool's pooled BSS is 0 "
        "(equal expected Brier sums in the pool). The audit recentred its 400-day BSS draws on their own mean. A rule "
        "'BSS > 0' claims more than half the time when the draws' median is above 0; recentring sets their mean, not "
        f"their median, to 0. In this file's no-edge world (all days, block 20) the draws' mean is "
        f"{ne20['mean_bss']:+.5f} (s.e. {ne20['mean_bss_mc_se']:.5f}) and their median {ne20['median_bss']:+.5f} "
        f"(s.e. {ne20['median_bss_mc_se']:.5f}). Recentred, this file's own draws give P(claim | no edge) "
        f"{rc['all_days_block20']['no_edge']['P_claim']:.3f} / {rc['all_days_block60']['no_edge']['P_claim']:.3f} / "
        f"{rc['days_2026_block20']['no_edge']['P_claim']:.3f} and P(claim) at the dev edge "
        f"{rc['all_days_block20']['dev_walkforward_edge']['P_claim']:.3f} / "
        f"{rc['all_days_block60']['dev_walkforward_edge']['P_claim']:.3f} / "
        f"{rc['days_2026_block20']['dev_walkforward_edge']['P_claim']:.3f} (all days block 20 / block 60 / 2026 "
        "days), against this file's scaled figures below.")
    h2b_block = {
        AUDIT_LABEL: AUDIT["P-H2b"],
        "this_file": {lab: {"P_claim_no_edge": m["no_edge"]["P_claim"],
                            "P_claim_at_the_dev_edge": m["dev_walkforward_edge"]["P_claim"],
                            "sd_bss_no_edge_pp": rnd(100 * m["no_edge"]["sd_bss"], 3),
                            "likelihood_ratio_of_a_claim": m["likelihood_ratio_of_a_claim"]} for lab, m in ms.items()},
        "audit_construction_from_this_files_draws": {
            lab: {"P_claim_no_edge": r["no_edge"]["P_claim"], "P_claim_no_edge_mc_se": r["no_edge"]["P_claim_mc_se"],
                  "P_claim_at_the_dev_edge": r["dev_walkforward_edge"]["P_claim"],
                  "P_claim_at_the_dev_edge_mc_se": r["dev_walkforward_edge"]["P_claim_mc_se"]}
            for lab, r in rc.items()},
        "cause": h2b_cause}

    mm, ss = h4["models"], h4["sensitivity"]
    chk = h4["calibration"]["m_null"]["residual_autocorrelation_check"]
    cm = chk["models"]
    ar1_sizes = [mm[k]["size_registered_bartlett4"] for k in ("garch_t", "sv_t")]
    two_sizes = [mm[k]["size_registered_bartlett4"] for k in ("garch_t_two_component_residual",
                                                              "sv_t_two_component_residual")]
    s95 = [ss[f"{k}_residual_ar1_phi_0.95"]["size_registered_bartlett4"] for k in ("garch_t", "sv_t")]
    s97 = [ss[f"{k}_residual_ar1_phi_0.97"]["size_registered_bartlett4"] for k in ("garch_t", "sv_t")]
    fin = ss["audit_finding_sv_residual_ar1_phi_0.95"]
    skp = ss["audit_skeptic_sv_residual_ar1_phi_0.97"]
    phi_ols = h4["calibration"]["m_null"]["residual_ar1_phi"]
    h4_cause = (
        "The persistence of M's part beyond the HAR regressors. Under this null only that part's dependence enters "
        "the test: the projection on the HAR regressors drops out of every forecast and the residual's scale drops "
        "out of the t (tests/test_oc_addendum_family.py checks both). In sample, the residual's autocorrelations at "
        f"lags {chk['lags']} are {_fmt_list(chk['in_sample'])}. The AR(1) fitted by OLS (persistence {phi_ols:.3f}) "
        "matches lag 1, but its own sample autocorrelations at the in-sample length are "
        f"{_fmt_list(cm['ar1_ols']['sample_acf_at_in_sample_length'])}; the two-component residual's are "
        f"{_fmt_list(cm['two_component']['sample_acf_at_in_sample_length'])}; AR(1)s with persistence 0.95 and "
        f"0.97 give {_fmt_list(cm['ar1_phi_0.95']['sample_acf_at_in_sample_length'])} and "
        f"{_fmt_list(cm['ar1_phi_0.97']['sample_acf_at_in_sample_length'])}. Size of the registered rule in this "
        f"design: AR(1) residual {min(ar1_sizes):.4f}-{max(ar1_sizes):.4f}; two-component residual "
        f"{min(two_sizes):.4f}-{max(two_sizes):.4f}; not calibrated: AR(1) 0.95 {min(s95):.4f}-{max(s95):.4f}, "
        f"AR(1) 0.97 {min(s97):.4f}-{max(s97):.4f}. The audit's own data models (not calibrated), run here: the finding's "
        f"{fin['size_registered_bartlett4']:.4f} (s.e. {fin['size_registered_bartlett4_mc_se']:.4f}), the skeptic's "
        f"{skp['size_registered_bartlett4']:.4f} (s.e. {skp['size_registered_bartlett4_mc_se']:.4f}).")
    rect_cause = (
        "The same cause. Rect-4 size in this design: AR(1) residual "
        f"{min(mm[k]['size_rect4_robustness_line'] for k in ('garch_t', 'sv_t')):.4f}-"
        f"{max(mm[k]['size_rect4_robustness_line'] for k in ('garch_t', 'sv_t')):.4f}; two-component residual "
        f"{min(mm[k]['size_rect4_robustness_line'] for k in ('garch_t_two_component_residual', 'sv_t_two_component_residual')):.4f}-"
        f"{max(mm[k]['size_rect4_robustness_line'] for k in ('garch_t_two_component_residual', 'sv_t_two_component_residual')):.4f}; "
        f"the audit finding's data model {fin['size_rect4_robustness_line']:.4f}, the skeptic's "
        f"{skp['size_rect4_robustness_line']:.4f}.")
    h4_block = {
        AUDIT_LABEL: AUDIT["P-H4"],
        "this_file_calibrated": {k: {"bartlett4": m["size_registered_bartlett4"], "rect4": m["size_rect4_robustness_line"],
                                     "residual_model": m["residual_model"]} for k, m in mm.items()},
        "audit_data_models_run_here": {
            "finding": {"bartlett4": fin["size_registered_bartlett4"], "bartlett4_mc_se": fin["size_registered_bartlett4_mc_se"],
                        "rect4": fin["size_rect4_robustness_line"], "rect4_mc_se": fin["size_rect4_robustness_line_mc_se"]},
            "skeptic": {"bartlett4": skp["size_registered_bartlett4"], "bartlett4_mc_se": skp["size_registered_bartlett4_mc_se"],
                        "rect4": skp["size_rect4_robustness_line"], "rect4_mc_se": skp["size_rect4_robustness_line_mc_se"]}},
        "analytic": {"triangular_ma4": h4["analytic_triangular_ma4"]["size_of_nominal_one_sided_5pct"],
                     "from_simulated_autocorrelations": {k: m["analytic_bartlett4_size_from_simulated_ac_1_4"]
                                                         for k, m in mm.items()},
                     "why_the_simulated_size_is_lower": (
                         "the analytic figure assumes a centred t; the simulated t's mean is "
                         f"{min(m['mean_t_bartlett4'] for m in mm.values()):+.3f} to "
                         f"{max(m['mean_t_bartlett4'] for m in mm.values()):+.3f} across the calibrated models")},
        "cause_bartlett4": h4_cause, "cause_rect4": rect_cause}

    h5m, h5s = h5["models"], h5["sensitivity"]
    cal = h5["calibration"]
    cpl = [h5m[k] for k in ("gauss_coupled", "resid_bootstrap")]
    s98 = h5s["gauss_coupled_phi_0.98"]
    h5_block = {
        AUDIT_LABEL: AUDIT["P-H5"],
        "this_file": {k: {"minus": m["P_significant_and_slope_le_0"], "plus": m["P_significant_and_slope_gt_0"],
                          "mean_1b_t": m["mean_1b_t"]} for k, m in {**h5m, **h5s}.items()},
        "cause": (
            f"No gap of substance. Here the coupling, persistence and volatility slope are fitted in sample (coupling "
            f"{cal['coupling']:+.3f}, persistence {cal['phi']:.3f}, k {cal['k']:.3f}); the audit set coupling -0.5 to "
            f"-0.7 and persistence 0.93. Coupled rates here: '-' {min(m['P_significant_and_slope_le_0'] for m in cpl):.4f}-"
            f"{max(m['P_significant_and_slope_le_0'] for m in cpl):.4f}, '+' "
            f"{min(m['P_significant_and_slope_gt_0'] for m in cpl):.4f}-{max(m['P_significant_and_slope_gt_0'] for m in cpl):.4f}, "
            f"mean 1B t {min(m['mean_1b_t'] for m in cpl):+.3f} to {max(m['mean_1b_t'] for m in cpl):+.3f}; at "
            f"persistence 0.98 '+' {s98['P_significant_and_slope_gt_0']:.4f}, mean t {s98['mean_1b_t']:+.3f}.")}

    parts = fw["_parts_unrounded"]
    an = h4["analytic_triangular_ma4"]["size_of_nominal_one_sided_5pct"]
    hi_sens = max(m["size_registered_bartlett4"] for m in ss.values())

    def without_h2b(p4: float) -> float:
        pp = {k: v for k, v in parts.items() if not k.startswith("P-H2b")}
        key = next(k for k in pp if k.startswith("P-H4"))
        pp[key] = (p4, 0.0)
        return family_wise(pp)[0]

    p4_cal = next(v[0] for k, v in parts.items() if k.startswith("P-H4"))
    p2b = next(v[0] for k, v in parts.items() if k.startswith("P-H2b"))
    p5 = next(v[0] for k, v in parts.items() if k.startswith("P-H5"))
    fw_block = {
        AUDIT_LABEL: AUDIT["family_wise"],
        "this_file": {"all": fw["P_at_least_one_false_claim"], "without_P-H2b": fw["P_at_least_one_false_claim_without_P-H2b"]},
        "without_P-H2b_by_P-H4_size": {
            "calibrated_mean": {"P-H4": rnd(p4_cal, 4), "family_wise": rnd(without_h2b(p4_cal), 3)},
            "analytic_triangular_ma4": {"P-H4": an, "family_wise": rnd(without_h2b(an), 3)},
            "largest_not_calibrated_sensitivity": {"P-H4": hi_sens, "family_wise": rnd(without_h2b(hi_sens), 3)}},
        "cause": (
            f"With P-H2b, the line is dominated by its no-edge claim rate ({p2b:.3f}, mean of its models). Without "
            f"it, the line moves mainly with P-H4's size (P-H1b and P-F5 are nominal; P-H5's coupled rate is "
            f"{p5:.4f}): {without_h2b(p4_cal):.3f} at the calibrated mean size {p4_cal:.4f}, "
            f"{without_h2b(hi_sens):.3f} at the largest not-calibrated sensitivity {hi_sens:.4f} and "
            f"{without_h2b(an):.3f} at the analytic {an:.4f}.")}
    return {"about": (f"each figure the audit gives for this family ({AUDIT_LABEL}: quoted from its result.json, "
                      "finding F20; not a committed file) beside this file's, and the cause of any gap, computed here"),
            "P-H2b": h2b_block, "P-H4": h4_block, "P-H5": h5_block, "family_wise": fw_block}


# ----------------------------------------------------------------------------- main

def main() -> dict:
    t_start = time.time()
    rules = registered_rules(ROOT / REL["prereg"])
    if set(rules) != set(FAMILY):
        refuse(f"could not find every family row in {REL['prereg']}: {sorted(rules)}")
    panel = estimation_panel(ROOT)
    feat = features.compute(panel)
    R = validate.basket_returns(feat)
    mk = read_rows(ROOT / REL["market"], REL["market"]).set_index("date")
    if not mk.index.equals(panel.dates):
        refuse("the committed market file's calendar differs from the estimation panel's")
    M = mk["M"].to_numpy(float)
    st = read_rows(ROOT / REL["stock"], REL["stock"])
    qn = st.pivot(index="date", columns="ticker", values="q_next").reindex(index=panel.dates, columns=panel.tickers)
    spec = json.loads((ROOT / REL["frozen_v3"]).read_text())
    dev_ref = json.loads((ROOT / REL["dev_reference"]).read_text())
    est_ref = json.loads((ROOT / REL["estimation_reference"]).read_text())
    wf = json.loads((ROOT / REL["walkforward"]).read_text())
    wf_edge = float(wf["summary"]["S1_v1_refit"]["brier_skill_vs_ewma_abs"])

    print("P-H2b ...", flush=True)
    h2b = run_ph2b(feat, qn.to_numpy(float), float(spec["dev_zero_rate"]), est_ref, wf_edge)
    h2b["dev_walkforward_edge"] = {
        "value": rnd(wf_edge, 6),
        "cite": cite(REL["walkforward"], "brier_skill_vs_ewma_abs", ['"summary"', '"S1_v1_refit"'], wf_edge),
        "what": "S1's dev walk-forward Brier skill vs the |x| EWMA (summary.S1_v1_refit)"}
    print("P-H4 ...", flush=True)
    h4 = run_ph4(R, M, panel.dates, est_ref)
    print("P-H5 ...", flush=True)
    h5 = run_ph5(M, np.log1p(R), panel.dates, dev_ref, est_ref)
    table, fw = family_table(rules, h2b, h4, h5)
    comparison = audit_comparison(h2b, h4, h5, fw)
    fw.pop("_parts_unrounded")
    inputs = {}
    for key, rel in REL.items():
        if key == "prereg":
            inputs[rel] = hypotheses_record(ROOT / rel)
            continue
        rec = {"sha256": sha256(ROOT / rel)}
        if key in ("dev", "holdout", "market", "stock"):
            df = read_rows(ROOT / rel, rel)
            rec.update({"rows": int(len(df)), "first_date": str(df["date"].min().date()),
                        "last_date": str(df["date"].max().date())})
        inputs[rel] = rec
    out = {
        "about": {
            "what": ("A3 (2026-12): simulated false-claim rates for v3's claim family at N = 400 with day-level "
                     "dependence (audit F20 (1), (2), (4), (5)); reported only"),
            "cutoff": str(CUTOFF.date()),
            "calibration": "sessions through 2026-11-23 only; no prospective session is read or simulated from data",
            "changes_nothing": ("no hypothesis, statistic, threshold, N = 400, verdict mapping or claim rule of "
                                "docs/PREREGISTRATION_v3.md changes"),
            "script": "research/v3/operating-characteristics/addendum_2026-12/oc_family.py",
            "script_sha256": sha256(Path(__file__)),
            "false_claim_rate": "the probability that a registered claim rule claims when there is no effect"},
        "inputs": inputs,
        "monte_carlo": {"seed": SEED, "streams": "np.random.SeedSequence([seed, k]); k is listed per data model",
                        "P-H2b": {"outer_draws": H2B_OUTER, "inner_resamples": H2B_INNER},
                        "P-H4": {"reps": H4_REPS, "sensitivity_reps": H4_SENS_REPS, "burn": H4_BURN,
                                 "residual_autocorrelation_check_series": ACF_DIAG_SERIES},
                        "P-H5": {"reps": H5_REPS, "sensitivity_reps": H5_SENS_REPS, "burn": H5_BURN},
                        "mc_se": ("rates: binomial, sqrt(p (1 - p) / draws); means: s.d. / sqrt(draws); s.d.s: "
                                  "sqrt((m4 - s^4) / (4 s^2 draws)); medians: half the distance between the quantiles "
                                  "at 0.5 -+ sqrt(0.25 / draws); likelihood ratios, analytic sizes from simulated "
                                  "autocorrelations and the family-wise line: delta method")},
        "P-H2b": h2b, "P-H4": h4, "P-H5": h5,
        "family_table": table,
        "family_wise_independence_approximation": fw,
        "audit_comparison": comparison,
    }
    OUT.write_text(json.dumps(out, sort_keys=True, indent=1) + "\n")
    print(f"wrote {OUT} in {time.time() - t_start:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    main()
