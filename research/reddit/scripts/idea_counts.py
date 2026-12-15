# Counts independent posts/comments per merged idea (hand mapping of screened items; c = comment). Writes results/idea_counts.json.
import json, sys
from scipy import stats
M = {
 "post_ipo_fade_skip_and_buy_later": ["1xtkgvt:c121", "1xtkgvt:c32reply", "1y17s5w:post", "1y17s5w:c9", "1y4n0jl:post", "1y7rw08:post", "1unrdvx:post", "1y0r75m:c1", "1vqx80k:c59", "1y0e5x9:post", "1y0lkoh:c18(comments batch)"],
 "bearish_or_short_ant_ipo_valuation": ["1t14g6s:post", "1vqx80k:c215", "1vqx80k:c27", "1vqx80k:c17puts", "1vxfjtr:post", "1w1o966:post", "1wbgus0:post", "1ww51n2:post", "1x4acpo:post", "1y0m2if:post", "1xxhq8d:c5short", "1y99ak7:post", "1y0r75m:c4", "1y13o1g:post", "1vgavzy:post", "1wf2pzv:post", "1wlvzh3:post", "1v77nof:post"],
 "bullish_buy_ant_ipo_or_valuation_floor": ["1vnxx92:post", "1wvsdgv:post", "1xbdgdz:post", "1y07m60:post", "1xtkgvt:c28", "1xtkgvt:c24", "1y17s5w:c13", "1u0h894:post", "1ueiibp:post", "1sexct3:post", "1sgq3uq:post", "1tjgrh1:post", "1xk6d1l:post", "1y3csji:post"],
 "ipo_day_one_buyers_at_first_trade_lose": ["1xxhq8d:post", "1y0r75m:c1"],
 "ipo_day_one_contrary_buy_at_open": ["1wvsdgv:post", "1y07m60:post"],
 "allocation_sell_at_first_close_or_preset_gain": ["1xxhq8d:post", "1vqx80k:c17ride"],
 "priced_at_or_above_range_day_one_pop": ["1xxhq8d:post"],
 "lockup_insider_selling_pressure": ["1unrdvx:post", "1xyg7p8:post", "1y17s5w:post", "1y0e5x9:post", "1y4dmky:post", "1y4gl4t:post"],
 "ndx_add_falls_first_month": ["1yee88v:post"],
 "sp500_inclusion": ["1vqx80k:c6(comments batch)"],
 "mega_ipo_liquidity_drain": ["1tp4h5m:post", "1y0r75m:post", "1xvurgk:post", "1u52weq:post"],
 "anthropic_launch_hits_cyber_software": ["1rebz35:post", "1yh474b:post(event list, CRM)", "1x5mjg9:post"],
 "listed_proxies_for_anthropic_stake": ["1sjsdvl:post", "1tqxt1c:post", "1tsf28y:post", "1t05igw:post", "1s1ueuu:post", "1xjtoun:post"],
 "policy_geopolitical_shock_ai_selloff": ["1rgpgab:post", "1u4jp7z:post", "1xp0xn5:post", "1xneu7k:post", "1sjon0x:post", "1unp90m:post"],
 "chinese_model_release_risk_off": ["1v1hwl0:post", "1y13o1g:post"],
 "anthropic_model_delay_moves_ant": ["1y9fjht:post"],
 "prediction_market_mispricing": ["1u9ntba:post", "1uelpb4:post", "1x9eeoz:post"],
 "pre_ipo_platform_arbitrage": ["1t5kls7:post"],
 "contrarian_sentiment_signal": ["1xtkgvt:c24", "1xk6d1l:post", "1y3k3xt:post"],
 "post_ipo_volatility": ["1xdddmn:post"],
 "unrelated_single_names_or_assets": ["1tvrak1:post(INTC)", "1tvrak1:post(gold/silver)", "1syoxcm:post(India x2)"],
}
def threads(v):
    return len({x.split(":")[0] for x in v})
out = {k: {"items": len(v), "threads": threads(v), "ids": v} for k, v in M.items()}
for k, v in sorted(out.items(), key=lambda kv: -kv[1]["items"]):
    print(f"{k}: {v['items']} posts/comments in {v['threads']} threads")
p = stats.binomtest(8, 10, 0.5, alternative="greater").pvalue
print("binomial one-sided p for 8 of 10 vs 0.5:", round(p, 4))
out["_binom_8_of_10_one_sided_p"] = p
json.dump(out, open(sys.argv[1], "w"), indent=1)
