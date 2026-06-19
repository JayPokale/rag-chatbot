# Routing Fixes TODO (route_accuracy 0.70 → target ~0.84)

From the full-eval routing audit (45/150 misrouted). Root causes + fixes below.
Status: ✅ done · 🚧 doing · ⏸ deferred

## Fixes this pass — DONE. route_accuracy 0.700 → 0.827 (45→26 misroutes), 0 regressions

- [x] **FIX A — Named-section guard** — `route()`: `named = qa.sections or qa.rules`;
      rate + procedural branches gated by `not named`. Zero break (all correct
      rate+procedural items are named_sec=False).
- [x] **FIX B — Tighten `_PROC_HINTS`** — dropped bare `register/registration/return/
      file`; kept `how to / procedure / due date / deadline / form gstr / gstr-N`.
      Correct procedural preserved (4/6; the 2 lost were pre-existing).
- [x] **FIX C — Tighten `_RATE_HINTS`** — dropped `percentage/percent/%`; `route()`
      excludes "interest rate". Rate preserved 3/3.
- Tests: tests/test_routing_fixes.py (7). Suite 194 passed/1 skipped.

## Deferred (needs design / not a clean bug)

- [ ] ⏸ **FIX D — multi_hop heuristic** — `understand()` flags single-provision
      questions ("when does liability arise under §12") as multi_hop, but 4 CORRECT
      multi_hop items (`mh-itc-rcm-eligible`, `mh-itc-blocked-restaurant`,
      `mh-pos-interstate-igst-itc`, `mh-rcm-advocate-itc`) rely on the SAME flag.
      Needs a concept-based multi-hop detector (2+ distinct GST concepts), not a regex
      tweak. Bigger change.
- [ ] ⏸ **Golden-set labeling** — some "misroutes" are debatable labels, not bugs:
      "difference between composite & mixed supply" (golden=provision, both in §8),
      "procedure for X under §25" (golden=provision). Not a router fix.

## Known residuals after A+B+C (accepted)
- `appeal-107-commissioner` ("procedure for filing an appeal") + `returns-reconciliation-9c`
  ("file ... GSTR-9C") — genuinely ambiguous vs correct procedural items that use the
  same words; left misrouted to avoid breaking `refund-unutilized-itc` / `returns-gstr-1-nil`.
- Out-of-corpus rate (`ooc-vat`, `ooc-excise`, `ooc-labour-pf`) abstain anyway; routing
  ding is cosmetic.
