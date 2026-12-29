"""Nasdaq's own past Nasdaq-100 lists (the address Qlib's collector uses). ndx_hist.py <out.csv> <date> [date ...]"""
import sys, json, urllib.request, csv
out, days = sys.argv[1], sys.argv[2:]; rows = []
for d in days:
    q = urllib.request.Request('https://indexes.nasdaqomx.com/Index/WeightingData', data=f'id=NDX&tradeDate={d}T00%3A00%3A00.000&timeOfDay=SOD'.encode(), headers={'User-Agent': 'Mozilla/5.0 (research-client)', 'Content-Type': 'application/x-www-form-urlencoded; charset=UTF-8', 'X-Requested-With': 'XMLHttpRequest'})
    try: j = json.load(urllib.request.urlopen(q, timeout=20)).get('aaData', [])
    except Exception as e: print(d, 'failed', type(e).__name__, str(e)[:120]); continue
    s = sorted(x.get('Symbol') for x in j); rows += [(d, x) for x in s]; print(d, len(s), s[:8])
csv.writer(open(out, 'w')).writerows([('date', 'symbol')] + rows)
