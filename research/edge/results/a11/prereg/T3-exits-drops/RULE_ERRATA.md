# RULE_ERRATA.md (T3)

## E1 (2026-12-11 ~17:02 New York; before any candidate score was computed). Implementation details the rule left open.

1. D2's "origin day's own v_t": implemented as v = g^2 + RS on the most recent non-earnings session within the last
   5 sessions (origin included), so that an origin on its own earnings reaction day keeps its row with the earnings
   move excluded, as every other range input is. Reason: the rule excludes own-earnings days from every range
   component; an origin that is itself a reaction day would otherwise have no v_t and drop out of the common sample.
2. SPY sd63 / sd252 (D1's state term) need at least 60 / 240 returns in the window.
3. D1's penalty: sum of the negative log-likelihood + (1e-3 / 2) x (b^2 + c^2 + d^2) (the rule's "L2 penalty 1e-3").
4. Training rows of D1: "next session not an own-earnings reaction day" uses the panel's reaction-day flags
   (pmodel.Panel.earn; an untimed report flags both candidate sessions).
5. The walk-forward QLIKE fits of E2, E3 and B1S-WF use one common training set: rows where t63, t252, YZ63, YZ252
   and M5..M252 are all finite and positive.
