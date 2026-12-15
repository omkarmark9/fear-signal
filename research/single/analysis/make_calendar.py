"""Write research/single/CALENDAR.md from facts/ant_calendar.csv and the player cards."""
import json, sys
import pandas as pd
ST = "/tmp/claude-0/-home-user-fear-signal/746ee66c-3d9a-5a30-89ca-deab40db82a0/scratchpad/ant"
OUT = "/home/user/fear-signal/research/single/CALENDAR.md"
cal = pd.read_csv(f"{ST}/facts/ant_calendar.csv")
cards = json.load(open(f"{ST}/results/ant/graph/player_cards.json"))
legend = cards.pop("legend")
# correction made on 2026-12-15: the model paths put the first report after the close of Feb 24
cards["2027-02-24"]["title"] = "First report (scenario: after the close Feb 24, reaction Feb 25; date not announced)"

TRADE = {
    "2026-12-15": "No trade (lock-up drift failed: P1 t 0.31; inverse-fund version S1 lost money)",
    "2026-12-18": "No trade (the Nasdaq-100 run-up was in the announcement gap; tradable part about zero)",
    "2026-12-21": "No trade (post-inclusion reversal P4 rests on two names)",
    "2027-01-05": "No trade (as Dec 15)",
    "2027-01-19": "No trade (as Dec 15)",
    "2027-02-02": "No trade (as Dec 15)",
    "2027-02-23": "Study assumes after the close Feb 24, reaction Feb 25. No trade; paper forecast row 102 (run-up Feb 17-24)",
    "2027-02-25": "No trade (date not set; lock-up drift failed)",
    "2027-02-26": "No trade (date not set; lock-up drift failed)",
    "2027-03-01": "No trade (date not set; lock-up drift failed)",
}
def esc(s):
    s = "" if pd.isna(s) else str(s)
    return s.replace("|", "/").replace("\n", " ")

lines = []
A = lines.append
A("# ANT calendar through 2027 (players mapped through March 2027): trade or no trade")
A("")
A("Written 2026-12-15 before the open. Research only: every row says what the study found, not an order. Facts")
A("come from the filings and notices linked in each row; rows marked `derived` follow from the NYSE calendar or")
A("from a lock-up formula, and rows marked `scenario` depend on a date the company has not announced. The study's")
A("base case for every scheduled date is **no trade** (see `REPORT.md`, bottom line).")
A("")
A("Three current forecasts in `outputs/single/forecasts.csv` bear on trades: rows 102-104 below. The log also holds")
A("earlier versions of rows 103 and 104 and event-window, terminal-odds, exit, trigger and volatility rows; `grade.py`")
A("grades each row once its outcome is final, and a scheduled task outside this repository runs it at 5:23 pm ET each")
A("weekday. They are paper only:")
A("")
A('- **Rows 103 and 104 (the first qualifying session from Dec 15 to Mar 19):** if ANT falls 10% or more on a')
A('  non-earnings session while QQQ is above -2%, the chance it closes higher 5 sessions later. ANT has never had such')
A('  a drop, so the rows use first drops only (none in the same name in the previous 65 sessions): 0.48 (mean -0.5%),')
A('  and 0.42 (mean -5.0%) for young listings like ANT. They supersede rows 100 and 101 (all drops: 0.52 and 0.46),')
A("  which are still graded. The market's number is taken at the trigger close.")
A("- **Row 102 (Feb 17 to Feb 24 close):** the first-report run-up, model 0.58 against the market's 0.49; void if")
A("  the reaction session is not Feb 25.")
A("")
A("Assumption used everywhere below: ANT's first report comes after the close of **2027-02-24** with the reaction on")
A("**2027-02-25** (no date is announced; the brief's window was Feb 23-25). This corrects the Dec 14 notes, which")
A("said Feb 23 and Feb 24.")
A("")
A("## Dates")
A("")
A("| Date | Time (ET) | Event | Shares or flow | Status | Source | Study's call |")
A("|---|---|---|---|---|---|---|")
for _, r in cal.iterrows():
    d = str(r.date)
    u = "" if pd.isna(r.source_url) else str(r.source_url)
    src = f"[link]({u})" if u.startswith("http") else ("Robinhood option chain" if u.startswith("robinhood") else u)
    call = TRADE.get(d, "")
    ev = str(r.event)
    if not call:
        if d <= "2026-12-14":
            call = "context only"
        elif "release" in ev and ("Lock-up" in ev or "lock-up" in ev or "FY26" in ev):
            call = "no trade (lock-up drift failed)"
        elif "expiration" in ev or r.status != "derived":
            call = "no trade (no tested effect)"
        else:
            call = ""
    A(f"| {d} | {esc(r.time_et)} | {esc(r.event)} | {esc(r.shares_or_flow)} | {esc(r.status)} | {src} | {call} |")
A("")
A("## Player map for the key dates")
A("")
A(f"Tags: *measured* = {legend['measured']}; *assumed* = {legend['assumed']}.")
A("")
for d in sorted(cards):
    c = cards[d]
    A(f"### {d}: {c['title']}")
    A("")
    for p in c.get("players", []):
        A(f"- **{p['who']}** ({p['kind']}; {p['tag']}): wants {p['wants']}. Flow: {p['flow']}.")
    ev = c.get("evidence", [])
    if ev:
        A(f"- Evidence: " + "; ".join(ev) + ".")
    A(f"- **{c['trade']}**")
    A("")
A("## Why the forced flows do not make a trade")
A("")
A("- **Index buying (Dec 18 close).** Nasdaq-100 trackers must buy about $6B-$12.7B at the close, 0.3-0.7 days of")
A("  volume. In 22 past Nasdaq-100 adds the gain from the announcement to the inclusion close was +1.9% (t 1.93),")
A("  but 94% of it came in the overnight gap after the announcement; from the next close it was +0.2% (t 0.18).")
A("  ANT's announcement came on Dec 3, so that gap is gone.")
A("- **Unlocks.** Each release adds up to 303-353M sellable shares, about 2 days of volume, but borrowing ANT is")
A("  cheap and available, so short sellers can position in advance. In 25 past lock-up episodes the predicted")
A("  drop did not appear (CAR[-5,+1] +0.6%, t 0.31), and the 2x inverse fund lost money over the same window.")
A("- **Leveraged-fund rebalancing.** All ANT 2x and inverse funds together trade about $13.3M per 1% move in ANT,")
A("  0.07% of a day's volume: too small to move the price.")
A("- **Tax timing.** Holders with gains may wait for January to sell, which could weigh on Jan 5; there is no")
A("  tested estimate of its size.")
open(OUT, "w").write("\n".join(lines) + "\n")
print("wrote", OUT, len(lines))
