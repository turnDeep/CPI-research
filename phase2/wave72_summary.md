# Wave 72 summary — SERFF/WARFF auto-insurance effective-date ledger (EXP2-0217) and monthly aggregation + item diagnosis (EXP2-0218)

Pipeline: `run_p2_wave72.py` (re-runnable). Outputs: `ca_serff_ledger.csv` (Step 1),
`serff_ledger_full.csv` (Step 2), `results_p2_wave72.json` (Step 3, all series values + diagnostics).
Draft inputs (`oh_ledger_draft.csv`, `ca_ledger_draft.csv`) were not modified.

## Step 1 — CA SERFF parse (6 filings, downloads idx 251–272)

Effective dates come from the Change Sheet footer "Effective: <date> NB & RNL" — a single
date covering new and renewal business, identical on the main and per-program
(Affinity/Professional/Skilled) Change Sheets of each GEICO filing. Overall % is the
statewide rate change stated in the CA Filing Memo. Cover letters propose earlier
implementation dates in 4 of 5 GEICO filings; the Change Sheet dates were used and the
cover-letter dates recorded in the ledger notes.

| Filing | Status | Eff. (new = renewal) | Overall % |
|---|---|---|---|
| GECC-133722056 (386-Auto Rate/Rule) | Approved 2023-12-28 | 2024-04-30 | +12.8 |
| GECC-133274260 (252-Auto Rate) | Approved 2022-12-07 | 2023-01-20 | +6.9 |
| GECC-133537712 (673-Auto Rate) | Approved 2023-05-04 | 2023-06-27 | +6.9 |
| GECC-134122006 (264-Auto Rate) | **Withdrawn** 2025-08-01 | 2024-11-01 (filed, never effective) | +6.9 |
| GECC-134953695 (177-Auto Rate/Rule) | Approved 2026-11-04 | 2026-12-17 | +6.9 |
| PRGS-132127313 (Progressive Select) | **Withdrawn** 2020-08-24 | 2020-07-01 (memo proposal, never effective) | +6.9 (max indication +13.0) |

No premium/policyholder figures appear in the CA SERFF documents (left blank).

## Step 2 — Unified ledger `serff_ledger_full.csv`: 160 rows

- OH draft 141 → 140 rows: one draft row was the CA WARFF package for CDI 19-544
  (idx165, SFMA-131795251) that the OH parse had grouped as an OH State Farm row; it was
  dropped from the OH side (the filing is present once, as a CA WARFF row).
  141 + 14 + 6 would double-count it, hence 160 rather than 161.
- CA WARFF draft: 14 rows. eff = DISPOSITION effective dates; pct_overall = pct_impact;
  requested dates and indicated % moved into notes.
- CA SERFF: 6 rows (Step 1).
- Metadata joins: for OH rows, tracking #, submitted/disposition dates, status and the
  GEICO subtype class were joined from the SERFF Filing Access summary-screen inventory,
  correcting several draft values taken from document text (which cites other filings),
  e.g. 2024-146C → GECC-134230195 (draft had GECC-133906073, the 651 filing), Allstate
  R55036 → ALSE-133459643, R56701 → ALSE-134077930, GEICO 2026-002 → GECC-134797630,
  GEICO 2025-048 disposition 2025-03-25 (draft had the eff-new date). The draft's GEICO
  subtype labels were unreliable (many Auto filings labelled "Recreational Vehicle");
  classification follows the filing program (Cycle → Motorcycle, RV → RV, Auto → PPA),
  and the extracted dates/% for those rows are automobile values (memo text: "voluntary
  automobile"). Progressive "Personal Auto" and Allstate "VPM/EGR" rows are PPA.
- The 14 State Farm OH placeholder rows (PPA IV and Motorcycle IV filings with no summary
  document in SERFF) were filled with tracking/program/dates from the same inventory;
  their eff/pct remain blank — extraction was not possible from the attachments.
- Withdrawn rows: 3 (PRGS-132133678 CA WARFF; GECC-134122006, PRGS-132127313 CA SERFF).
  Pending / under review: 3 (GECC-135071590, PRGS-135085925, ALSE-135145769).

## Step 3 — EXP2-0218 diagnosis (pre-registered design, unchanged)

Population: not Withdrawn/Pending/Under Review, subtype PPA or PV combinations
(19.0000, flagged), with both eff_renewal and pct_overall → **61 filings**
(OH 44 / CA 17; GEICO 20, State Farm 19, Progressive 17, Allstate 5; PV-flagged 15).

Main series S_t (2020-01–2026-10, by eff_renewal month; weights premium → policyholders
→ equal, per filing): premium is available only for CA WARFF rows, so the basis across
filing-months is premium 12 / equal 42 / policyholders 0 — in months mixing a CA WARFF
filing with OH filings the CA filing dominates (e.g. 2020-07 S = −2.1). S_t ≠ 0 in
**34 of 82 months**. Sensitivities (eff_new timing; CA-only; OH-only) are in the JSON.

Diagnostics (evaluation months 2020-01–2026-10):
- (a) corr(S_t, fr_auto) = **+0.136** (n = 79; fr_auto missing 2025-10/11/12)
- (b) corr(S_t, wave-45 item-model surprise) = **+0.092** (n = 77);
      corr(S_t, avg12-naive surprise) = **+0.004** (n = 79)
- (c) Coverage: months with S_t ≠ 0 hold **44.5%** of EXP2-0027's total squared residual
      over the 78 OOS months (covered SSE 0.7772 of total 1.7485).

Reading: the ledger signal is non-trivially present in the right months (coverage 44%),
but its contemporaneous correspondence with the auto item's first-release values and,
more importantly, with the item surprises beyond the item model / naive benchmarks is
weak (≤0.14, and ≈0 against the avg12 surprise). On this diagnosis the filing-event
series does not show a "beyond the item model" component; per the pre-registration, no
core-integration (B0/B1) test follows from this wave.

## Caveats / known gaps

- OH Allstate memos rarely state effective dates (only 1 Allstate OH PPA filing enters
  the population); Allstate's OH presence is mostly pct-only.
- State Farm OH PPA (IV) filings have no summary document in SERFF — dates/% unextractable;
  State Farm enters via PV combination packets (flagged) and CA filings.
- PV-43632 (OH State Farm): packet memo date 2020-03-01 precedes its submitted date
  2020-12-17 (flagged in the OH parse); kept as extracted.
- CA WARFF premium weights are state-level CA premiums; mixing them with equal-weighted
  OH filings in one average is a property of the pre-registered weighting hierarchy,
  bounded by the CA-only / OH-only sensitivity series in the JSON.
- 2 states / 4 insurer groups is not the national CPI auto item; any correspondence is
  limited to that scope.
