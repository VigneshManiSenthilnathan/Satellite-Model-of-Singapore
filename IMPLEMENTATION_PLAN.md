# SMS Replication — Implementation Plan

Working checklist for building the Satellite Model of Singapore over several
sessions. The model specification (equations, variables, source-document
inconsistencies) is in [README.md](README.md); this file covers **what to build,
in what order, and how to know it's done**.

**Last updated:** 2026-12-19 (session 7: Q15 decided; P3.10 rerun, P3.11 MCMC, P3.12 identification)  ·  **Current phase:** 3 (backing out the unknowns) in progress — **P3.0–P3.16 done** (Phase 3 complete); **P3.10 accepted** under the Q15 decision (2011 targets at the 2014 band, ρ_yf matched): best J 528, 8 of 11 hard targets, 3 near-misses documented; P3.11 converged on the 30k rerun (ESS ≥ 965; R-hat ≤ 1.011, only κ above 1.01); P3.15 priors built (`config/priors.yaml`, 53 entries); P3.16 accepted with the benchmark criterion read per statement (20 of 23 ≥ 70%; 3 documented misses); **next: Phase 4 (Bayesian estimation on data)**. See [Status and handoff](#status-and-handoff-2026-12-19)  ·  **User decisions:** D1–D7 plus the session decisions in the [Decision log](#decision-log)

---

## Status and handoff (2026-12-19)

### Session 7 (2026-12-19): Q15 decided; P3.10 rerun, P3.11, P3.12

User decision: adopt the 2014 band for the 2011 magnitude targets with ρ_yf matched (Q15), rerun P3.10, then P3.11 and P3.12 on the best fit.
- **Code:** `estimation/irf_matching.py` `decided_specs()` is the default run: `secondary='band2014'` in all four Q12 × Q13 readings, `rho_yf` matched in the two unanticipated readings (it only shapes expectations of a surprise YF path; fixed at 0.8 in the anticipated ones). `summary.json` now stores each reading's Spec, and `spec_from_summary()` rebuilds it; `quasi_bayes.py` and `identification.py` use it (they used to rebuild the Spec from the label, which would have dropped the band and ρ_yf) and take the box and names from the Spec. `prior_predictive.py` uses the 2014 band. Session-5 results moved to `estimation/results/p3_10_session5/`. 221 tests pass (1 skipped: live), ruff clean.
- **P3.10** (`estimation/results/p3_10/`, 16 starts × 4 readings, 15 workers): reproduces the session-6 result.

  | Reading | best J | starts within 1% | hard targets met |
  |---|---|---|---|
  | **unanticipated / quarterly, ρ_yf free** | **528** | 5 of 16 | **8 / 11** |
  | anticipated / quarterly | 3,957 | 5 | 3 / 11 |
  | unanticipated / annualised, ρ_yf free | 10,410 | 7 | 4 / 11 |
  | anticipated / annualised | 13,118 | 6 | 4 / 11 |

  Best fit: τ 0.057, β1–β5 0.34 / 0.41 / 0.21 / 0.40 / 0.66, λ1–λ5 0.69 / 0.30 / 0.21 / 0.094 / 0.034, γ1–γ4 0.22 / 4.74 / 8.83 / 3.22, κ 0.057, ψ1 0.999 (upper bound), α1 0.74, α2 −0.081, ρ_yf 0.922; σ's RES_Y 0.31, RES_PIE 1.39, RES_DOT_LS 1.33, RES_RS_DIFF 0.42, RES_G 0.093, RES_LGDP_BAR 0.83. **Documented misses:** exogenous GDP year-1 −1.51 vs −1.6, CPI year-1 −0.97 vs −0.9, CPI trough at h = 3 vs 4 (a near-tie in the source chart).
- **P3.11** first run (`estimation/results/p3_11_10k/`, 4 chains × 10,000 after 5,000 burn-in, 502 s): acceptance 0.22–0.31; max R-hat 1.027, min bulk ESS 272 — short of the targets. **Rerun** (`estimation/results/p3_11/`, 4 × 30,000 after 10,000 burn-in, 1,474 s; the first 30k attempt was killed by a session interruption and relaunched): acceptance 0.20–0.29, **min ESS 965, max R-hat 1.011** (κ 1.0108; every other parameter ≤ 1.0074); ranges within ±0.001–0.03 of the 10k run. 10k-run detail: J over the draws 545–568 (5–95%). 5–95% ranges are tight (the bands make J steep): e.g. γ2 4.49–5.06, γ3 8.38–9.30, γ4 3.04–3.38, β5 0.64–0.68, λ1 0.685–0.693, ρ_yf 0.915–0.929; ψ1 is the only wide one, 0.88–0.996.
- **P3.12** (`estimation/results/p3_12/`): rank **26/26**, condition 74; 25 identified, **γ3 weak** (collinearity 0.991 with γ1/γ2/γ4); ψ1 has the lowest sensitivity (0.03 relative).
- **P3.15** (user decisions this session): `estimation/build_priors.py` (`python -m estimation.build_priors`) generates `config/priors.yaml` — 53 priors, every entry sourced. Matched (26): centre = P3.10 (ψ1 at its bound → P3.11 median 0.966), sd = smallest ≥ 25% of the centre whose 90% interval covers the P3.11 5–95% range and the in-domain P3.14 estimates; γ2–γ4 centred on P3.10, wide (90%: γ2 0.27–14.0, γ3 0.62–25.2, γ4 0.59–7.6) so P3.14 is covered; λ3 (−0.65) and γ1 (−0.002) P3.14 values are outside the domain, not covered. Unmatched (12 params, 15 σ's): P3.13 literature value (α4, ρ, ψ2, θ2, σ_DOT_LZ_BAR, σ_UNR_GAP) else placeholder, sd 50%; unmatched trend σ's (UNR, S$NEER/REER, CSI, RR blocks) wide (sd 100%), **not HP-calibrated**. **GDP trend:** σ(RES_LGDP_BAR) kept at 0.83 — the 2014 overview §5.1.1 says Charts 5.1–5.6 are one-sd shocks, and Chart 5.6(b) shows y/y growth +0.83 pp for exactly 4 quarters (a 0.83% level jump), so the matched value is MAS's own; the smoothed LGDP_BAR is far rougher than HP(1600) (ratio 0.86 vs 8e-5) — a documented difference, not an error. HP comparison of every trend in `estimation/results/p3_15/trend_report.csv` (information only; `--hp-calibrate` keeps the HP signal-to-noise scaling as an option). **Q14:** RR_US_BAR and θ3 HAC half-widths × 1.5 (`WIDEN` in `estimation/steady_states.py`).
- **P3.16** (`estimation/results/p3_16/`, 2,000 draws, unanticipated / quarterly): 94% determinate. **Coverage:** every point of 29 of 30 chart series inside the 5–95% band (100%); the 30th, Chart 6.1 exogenous S$NEER, is a digitised flat line at 0.000258 (pixel offset from 0) while the model holds it at exactly 0 — artefact. All 8 hard text targets inside. **Benchmarks:** only **20% of draws pass all 23 statements jointly** (plan: ~70%); per statement 20 of 23 ≥ 70%, lowest RES_PIE 'output gap above baseline ~2 years' 58.5%, RES_PIE 'S$NEER dips on impact' 66.5%, RES_Y 'CPI level above baseline ~10 quarters' 67.7%. At the prior means 22 of 23 pass (RES_Y CPI ~10 quarters fails at the centre too), so the joint shortfall is mostly prior width. 233 tests pass (1 skipped), ruff clean.
- **P3.16 decision (user):** the ~70% criterion is read per statement, not jointly: 20 of 23 statements pass; documented misses RES_PIE 'output gap above baseline ~2 years' (58.5%), RES_PIE 'S$NEER dips on impact' (66.5%), RES_Y 'CPI level above baseline ~10 quarters' (67.7%; fails at the prior means too). Priors unchanged.
- **Next:** Phase 4 (P4.1 log posterior = Kalman likelihood + `config/priors.yaml`).


### Session 6 (2026-11-16): Q15 diagnostic round

User: run the diagnostic round; Q16 resolved (25 parameters). `estimation/irf_matching.py` gained diagnostic `Spec` options (defaults unchanged = the decided setup): `secondary` = `timing` (2011 targets as sign/timing checks only: their magnitude targets dropped from J, timing kept) or `band2014` (2011 magnitudes get the 2014 one-decimal band ±0.05, still variance × 4), and `extra=("rho_yf",)` (frees the YF closure persistence, box (0.001, 0.999)). `python -m estimation.irf_matching --q15`: 12 specs × 16 starts, 15 workers, ~15 min → `estimation/results/p3_10_q15/`. Reported only; nothing adopted.

| 2011 targets | ρ_yf | best reading | best J | hard targets met |
|---|---|---|---|---|
| decided (session 5) | fixed 0.8 | unanticipated / quarterly | 5,513 | 2 / 11 |
| timing only | fixed | unanticipated / quarterly | 764 | 4 / 11 |
| 2014 band | fixed | unanticipated / annualised | 10,826 | 7 / 11 |
| 2014 band | fixed | unanticipated / quarterly | 1,069 | 5 / 11 |
| timing only | **free → 0.922** | unanticipated / quarterly | **290** | 7 / 11 |
| 2014 band | **free → 0.922** | unanticipated / quarterly | **528** | **8 / 11** |

Best (2014 band, ρ_yf free; 5 of 16 starts within 1%): RES_Y impact 0.338, exogenous GDP Q1 −1.43, peak −1.98 at h = 1, CPI trough −1.41, endogenous GDP −1.40, CPI −1.21 — all within band. **Still missed:** exogenous GDP year-1 −1.51 vs −1.6 (0.04 beyond the band), CPI year-1 −0.97 vs −0.9 (0.02 beyond), CPI trough at h = 3 vs 4. The timing miss is a near-tie in the source: MAS Chart 6.1 CPI is −1.419 at h = 3 and −1.435 at h = 4 (0.016 apart); the model gives −1.406 / −1.354. Year-1 GDP misses because the model's GDP recovers a little faster at h = 2–3 (−1.62, −0.99 vs MAS −1.70, −1.11). ψ1 stays at its upper bound (0.999) and γ2–γ4 stay large (4.7, 8.8, 3.2) in every quarterly-reading fit. Anticipated readings remain clearly worse (J ≥ 3,591).

### Session 5 (2026-11-16): Phase 3, P3.10 — stopped at the hard-target exit criterion

On branch `phase-2/model-core` from `75db282`, uncommitted. No Bloomberg or public-data fetches; the real panel read only for P3.14 (`SMS_SYNTHETIC=0`). PDFs not consulted. One web-research subagent read the GPM/QPM papers for P3.13 (public IMF working papers; no project data sent).
- **Speed-up (exact):** `solve(..., financial=False)` drops the financial block (eqs 11–15b, CSI_BAR's 39-lag chain, E_CSI lags) and its 3 shocks; every other response unchanged to 5e-14, BK unchanged; 7.5 ms per solve instead of ~100 ms. One P3.10 objective evaluation ≈ 25–30 ms.
- **P3.10** `estimation/irf_matching.py` (`python -m estimation.irf_matching`): 25 matched parameters (the decided list has 25 entries, not the 24 stated — Q16), wide sign-respecting box, J = r'r over 30 chart series × h 0–20 + 32 text targets (2011 σ × 2), timing / 'below' as smooth one-sided penalties (user decision this session), least squares in logit coordinates with restarts, 16 starts × 4 readings (Q12 × Q13), 9 workers, ~10 min. **Result (`estimation/results/p3_10/`):**

  | Reading | best J | starts within 1% | hard misses |
  |---|---|---|---|
  | unanticipated / DOT_LS/4 (quarterly) | **5,513** | 3 of 16 | 9 of 11 |
  | anticipated / quarterly | 12,937 | 4 | 9 |
  | unanticipated / annualised | 15,165 | 5 | 9 |
  | anticipated / annualised | 21,175 | 4 | 8 |

  Hard targets at the best fit (model vs target, band ±0.05 except impact ±0.005): RES_Y impact 0.328 vs 0.34; exogenous GDP Q1 −1.30 vs −1.4, peak −1.72 vs −2.0, year-1 −1.36 vs −1.6, CPI trough −1.16 vs −1.4 **at h = 3 not 4**, CPI year-1 −0.79 vs −0.9; endogenous GDP peak −1.25 vs −1.4, CPI peak −1.02 vs −1.2. Met: GDP peak timing (h = 1), CPI below baseline in year 2. **At bounds:** ψ1 = 0.999 (upper) in 3 of 4 readings (0.60 in unanticipated/annualised). Large policy-rule coefficients: γ2 1.8–4.3, γ3 5.4–9.7, γ4 2.5–4.6; κ ≈ 0.06. Persistent across all fits: the CPI trough comes at h = 3, one quarter early.
- **Why (diagnosis):** (i) the 2011 Table 2 values have two decimals, so even with variance × 4 their σ (0.005) is 5× tighter than the 2014 one-decimal hard targets (0.025); the fit pulls Chart 6.1 towards the earlier model's smaller magnitudes (e.g. year-1 GDP −1.36 between −1.31 (2011) and −1.6 (2014)). (ii) A **diagnostic-only** refit on 2014 targets alone (`--hard-only`, `estimation/results/p3_10_hard_only/`; no weights changed) gets J = 763 (unanticipated/quarterly) and still misses 7 of 11: exogenous GDP Q1 −1.56 vs −1.4 (too deep on impact), year-1 −1.67 vs −1.6, peak −2.11 vs −2.0, CPI trough −1.33 at h = 3, endogenous GDP peak −1.59 vs −1.4, RES_Y impact 0.332 — so part of the miss is structural (impact too strong relative to the peak, policy cushions GDP too little, CPI turns one quarter early). (iii) Iskrev at the best fit: **rank 25/25, condition 97, every parameter identified** (diagnostic, `estimation/results/p3_12_diagnostic/`) — not an identification problem.
- **Q12/Q13 evidence:** the DOT_LS/4 (quarterly) reading of Charts 5.3(c)/5.4(c) fits better under every combination (5,513 vs 15,165; 12,937 vs 21,175; 2014-only 763 vs 10,476); the unanticipated Chart 6.1 path fits better under both readings. Not adopted while P3.10 fails.
- **P3.14 done** (`estimation/single_equation.py`, `python -m estimation.single_equation`; 2SLS with Newey–West, recovery tested on 1,000 simulated quarters). Replication sample (current sample): Okun α1 0.43 ± 0.06 (0.50), α2 −0.078 ± 0.010 (−0.065); Phillips λ1 0.97 ± 0.18, λ2 0.05 ± 0.27, λ3 −0.65 ± 1.09 (uninformative); policy rule γ1 0.00 ± 0.16, γ2 0.30 ± 1.12 (0.95 ± 0.47), γ3 0.73 ± 0.54, γ4 0.64 ± 0.36 (0.45 ± 0.23); UIP κ 0.02 ± 0.02, ψ1 0.96 ± 0.18.
- **P3.13 table** `config/literature_priors.yaml`: every value read from MC08/US08 (WP/08/279, 278), GPM6 (WP/13/87, EA6 column), BKL (WP/06/80, 81) and Parrado (WP/04/10 — MAS Staff Paper 31 itself not read), with table/page and form differences. No literature counterpart: α3, κ (all sources use pure UIP, κ = 1), γ3, β6, ω, θ1, λ4–λ6.
- **Built and tested, not yet run on an accepted estimate:** `estimation/quasi_bayes.py` (P3.11 RW-MH on exp(−J/2), Gauss–Newton proposal, burn-in scale adaptation, arviz R-hat/ESS), `estimation/identification.py` (P3.12), `estimation/priors.py` (P3.15 families by mean/sd), `estimation/prior_predictive.py` (P3.16).
- **Next session:** user decision on Q15 → rerun P3.10 (`python -m estimation.irf_matching`, ~10 min), then P3.11 MCMC (background), P3.12, P3.15 (ask prior families/tightness and Q14), P3.16.

### Done

| Area | Tasks | Notes |
|------|-------|-------|
| Phase 0 — environment & skeleton | P0.1–P0.7 ✅ | Exit criteria met. Python 3.13 pins, pyproject + ruff, `tasks.py` / `run_sms.py`, synthetic mode (since session 3: simulated from the solved model) |
| Bloomberg layer | P1.1 ✅, P1.2 ✅, P1.3 ✅ | Cached wrapper with session-drop retry; cache-only `vintage=` reads |
| Ticker registry | P1.4–P1.6 ✅, P1.6b ✅, P1.6a ◐ | 187 → **190** unique tickers (193 series + 88 consensus = 281 pulls, 279 OK; only `ECPOUS 26/27` empty). Added in session 2: `INBGDRQY` (India y/y, bridges a base-year break), `TWRGSARP` (Taiwan SA level, now primary), `TWGDCONY` (Taiwan y/y check); bank company-basis NIM promoted to role `post` |
| Non-Bloomberg sources | P1.7 ✅, P1.8 ✅ | `capreq.yaml` (MAS releases, Tier 1 + buffer); SingStat client — all 51 cross-checked series agree with Bloomberg |
| Processing | P1.10–P1.13 ✅, P1.13a ◐, P1.14 ✅, P1.15 ✅ | Panel built: `data/processed/panel.parquet` 1980Q1–2026Q3, 11 columns, no interior gaps; foreign panel 60 series; `outputs/lineage.csv` 66 rows; `outputs/data_qa.html` — 94 anomalies (\|z\| > 4), **0 unexplained** |
| Phase 2 — model core | P2.1–P2.11 ✅ | 37 equations + foreign block (103 variables with auxiliaries); Klein solver; exact-diffuse Kalman filter + DK smoother (matches statsmodels to 1e-9); IRFs, policy switch, anticipated/unanticipated simulation; `python run_sms.py --synthetic irf` works |
| Phase 3 (part) | P3.0–P3.10 ✅ (P3.10 accepted under Q15, 8/11 hard targets), P3.11 ✅, P3.12 ✅, P3.15 ✅, P3.16 ✅, P3.13 ◐, P3.14 ✅ | Steady states from the loaded vintage (every run); 33 chart series + 32 text targets with bands; replication sample 1995Q1–2013Q4; GPM7 blocs, NODX/exports/TiVA/import weights, bloc gaps (3 methods); panel rebuilt (YF/LCPIF no longer provisional); QA 142 anomalies, 0 unexplained. Session 5: IRF matching, literature table, single-equation checks; MCMC / identification / priors / prior-predictive code ready |
| Tests | — | 233 offline tests pass (1 skipped: live) + 1 live Bloomberg test; ruff clean |

### Session 4 (2026-10-28): Phase 3, P3.0–P3.9

On branch `phase-2/model-core` (the P3.0 plan addition committed as `7d2d357`; session-4 work committed after it). Real data used read-only from the 2026-10-27 Bloomberg cache (no new pulls); public IMF WEO and OECD TiVA fetched and cached (`python -m data.public_sources`). PyMuPDF installed (user approval). PDFs consulted: the 2014 overview (Charts 5.1–5.6, 6.1 and Sections 5–6 text) and the 2011 overview (Table 2 and its text); nothing else.
- **P3.0** `estimation/steady_states.py`, wired into `SMSParams.load(steady_states=...)`, `run_sms.py` (`steady_states.json` + `meta.json`). Current-use values (1995Q1–2026Q3): growth 4.71, unr 2.37, rr 0.18, PIETARF 2.61, RR_US_BAR 1.84, θ3 4.95, θ4 10.5 (dot_lz 0.37 reported, held 0; PIETAR 2.0 kept).
- **P3.1–P3.4** `analysis/digitise.py` → `targets/` (exact vector extraction), `targets/text_targets.yaml` (11 hard 2014 + 21 secondary 2011 targets), `analysis/targets.py` (bands, checks). All 11 hard text targets agree with the digitised charts.
- **New source inconsistency:** Chart 5.1(c) duplicates Chart 5.2(c) (README table row added; 5.1(c) excluded).
- **P3.5–P3.6** `config/samples.yaml`, `estimation/samples.py`, `estimation/breaks.py`. Replication 1995Q1–2013Q4: growth 5.50, unr 2.51, rr 0.18, PIETARF 2.90, RR_US_BAR 2.35, θ3 4.90, θ4 6.0; Singapore–US differential −2.19 pp. Q11 resolved (dot_lz_ss = 0).
- **P3.7–P3.9** `config/blocs.yaml`, `data/public_sources.py`, `data/trade_weights.py`, `data/foreign_blocs.py`; `data/process_data.py` builds YF/LCPIF from the blocs, back-casts China GDP/CPI (and the Philippines GDP) with registry y/y history rows. YF 1995Q1–2026Q2; corr with the provisional YF 0.93, LCPIF growth 0.97. β5 sensitivity (HP-gap IS curve, replication sample, `estimation/single_equation.py`): 1.37 (s.e. 0.27) with the primary YF, 0.96–1.47 across variants (WEO-gap variant lowest); full sample 1.03–1.15.
- **Finding:** the AR(1)-plug-in HAC intervals undercover in simulation for RR_US_BAR and θ3 (~60–70% vs 90%); treat their P3.5 ranges as lower bounds on uncertainty when setting priors.
- **Next session — P3.10–P3.16** with decisions already taken (decision log 2026-10-28): match 24 parameters (τ, β1–β5, λ1–λ5, γ1–γ4, κ, ψ1, α1, α2 + 6 σ's), W = diag(1/σ²) from the P3.4 bands on h = 0–20 with 2011 targets at weight 1/4, fit Chart 6.1 both anticipated and unanticipated, test the DOT_LS/4 reading of Charts 5.3(c)/5.4(c), then a Laplace-type quasi-Bayesian MCMC (4 chains, background) for the acceptable-range region. Still to ask then: prior families/tightness where the plan doesn't fix them (P3.15).

### Session 3 (2026-10-28): Phase 2 — model core

Built on branch `phase-2/model-core` (uncommitted), synthetic mode only, no Bloomberg:
- `model/linear.py` (expression objects, auxiliary lead/lag chains, `H_m x(-1) + H_0 x + H_p E x(+1) + G e + d = 0`), `model/equations.py` (`SMSParams`, the 37 equations, foreign closures, policy switch), `model/steady_state.py`, `model/solver.py` (Klein), `model/kalman.py`, `model/state_space.py`, `model/irf.py`, `model/simulate.py`, `analysis/verification.py` (README benchmark table as checks), `config/placeholder_params.yaml`; `data/synthetic.py` now simulates the solved model; `run_sms.py irf` wired.
- System size: 37 core + 5 foreign variables + 61 auxiliaries = **103**; 83 predetermined; 21 shocks (18 `RES_*` + 3 closure shocks). Unit roots: exactly 5 (`LGDP_BAR`, `LS_BAR`, `LZ_BAR`, `LCPIF`, `CAPREQ_BAR`) under endogenous policy, 6 under exogenous (`LS` becomes a random walk).
- Timings: solve + 18 IRFs 0.08 s; Kalman filter on 124 quarters 0.09 s, filter + smoother 0.35 s.
- **Finding — the GPM starting values are explosive.** With λ1 = 0.35 (backward-dominant Phillips curve) and β3 = 0.10, the model has a complex root pair at |λ| ≈ 1.03 (no stable solution). Cause: the nominal rate is set by UIP (eq 18), so higher inflation lowers the real rate and raises demand (a Walters-type loop); only the slow REER channel pulls inflation back. Fixes are a forward-looking Phillips curve (λ1 ≥ 0.5) or a small β3. A random search over GPM-plausible ranges (1,762 determinate draws) found 3 that pass every README benchmark; the placeholders are a rounded local refinement of one of them (all moves recorded as `TUNED` in the YAML). Notable: λ1 = 0.83, γ1 = 0.18, γ3 = 0.91, β3 = 0.08 < β4 = 0.27. With σ(RES_Y) = 0.30 the impact on the output gap is 0.36 (Chart 5.1: 0.34). Expect P3 IRF matching to move these.
- **New inconsistency (Q11):** with `dot_lz_ss ≠ 0`, eq 18 gives `RR_ss = rr_bar_ss − dot_lz_ss` and eq 10 then needs `LZ_GAP_ss = β3·dot_lz_ss/β4 ≠ 0`. `SMSParams` rejects `dot_lz_ss ≠ 0` until resolved.
- PDF consulted (README ambiguous) for: the sign of ω in eq 12 (text fits either sign → ω = −0.1 placeholder, sign free in P3), eq 18's form (README transcription confirmed), Chart 5.2 timing (confirms "S$NEER above baseline from the next quarter"), and section 6.2 (says nothing about whether the GDPF path is anticipated).

### Phase 2 exit criteria

| Criterion | Status |
|---|---|
| P2.3 steady-state residuals < 1e-10 (every equation, both policies, several anchors and periods) | ✅ `tests/test_equations.py` (max ≈ 2e-16) |
| P2.5 3-equation NK model matches its closed form | ✅ `tests/test_solver.py` (to 1e-10) |
| P2.7 Kalman filter/smoother vs statsmodels | ✅ `tests/test_kalman.py`: local linear trend (missing data), time-varying shock covariance, two series with mixed diffuse/stationary initialisation — llf, filtered, smoothed states and covariances to 1e-9 |
| IRFs for all 18 shocks in < 1 s | ✅ 0.08 s including the solve (test asserts < 1 s) |
| Qualitative signs match the README benchmark table (placeholders) | ✅ 23/23 statements; all 18 IRFs return to baseline under both policies |

### Session 2 (2026-10-27): audit of session 1, then Phase 1 completion

Audit: every checked claim held (tests, lint, live test, synthetic run, 278-series vintage rebuild, SingStat 51/51, NEER episode agreement and correlations, RS shifts, CAPREQ steps, registry split/groups, git ignores), except: the P1.4 ticker count (164 → 168, now 190; corrected), the stale README status note (corrected), the "X-13 hang" (not reproduced: Hong Kong CPI finishes in 41 s by the same code path; all 21 adjusted series together ≈ 6 min, slowest Malaysia CPI 74 s), the claim that the first principal component equals the CSI blend (false: spread and NIM correlate −0.52, so PC1 ≈ their difference), and the claim that the CSI is NIM-only from 2021Q3 (the T12 NIM turned semi-annual from 2020).

Fixed in session 2 (all with tests):
- **Q9** — X-13 calls have a 300 s limit; on expiry `x13as.exe` itself is killed (verified: no stray processes after any run) and the series falls back to STL, recorded as `stl (x13 timed out)`; X-13 errors fall back as `stl (x13 error)` (Peru CPI). Each call uses its own temp directory (statsmodels left X-13 output files in `%TEMP%`).
- **Bank NIM** — T12 NIM used to the end of its last run of ≥ 4 consecutive quarters (2019Q4 DBS/OCBC, 2020Q2 UOB), then company-basis NIM level-shifted over the overlap.
- **CSI** — one-component segments (spread-only before 2003, NIM-only from 2021Q3) level-matched to the blend over 4 quarters at each join; the 1.5 pp step at 2021Q3 is gone.
- **LS** — IMF NEER back-cast ratio-matched over the first 4 overlap quarters (1994) instead of all of 1994–2026; removes a −4.3 pp artificial step in 1994Q1.
- **India GDP** — `INBGGDRQ` has a base-year break at 2022Q2 (level ×1.49); pre-break levels rescaled ×1.618 so growth across it matches published y/y (`INBGDRQY`).
- **Taiwan GDP** — primary switched to the SA level `TWRGSARP` (reproduces official annual growth; the chained `TWRGSAAR` gave 2008 −2.0% vs +0.7%).
- Smaller: unsorted `concat` index (pandas 3.1) in the NIM mean and foreign panel; `to_quarterly` now drops a daily final quarter ending > 7 days early; `sa_candidates()` = exactly what P1.13 adjusts (21 series); lineage records splice fields from the registry, chain truncation, the YF coverage rule, Indonesia's flat anchor year; `LCPIF` refuses to chain across a coverage gap; registry `validate()` requires `freq`; dead `DEFAULT_FREQ` fallback removed.
- New: `tests/test_process_data.py` (helpers + fake-registry build), `data/qa_report.py` + tests, `tasks.py process` / `tasks.py qa`.

### Phase 1 exit criteria

| Criterion | Status |
|---|---|
| `python -m data.collect_data && python -m data.process_data` builds the panel from cache using only registry tickers | ✅ (CAPREQ from `config/capreq.yaml`) |
| No `gap` / `check_units` entries on primary series | ✅ since P3.8 (2026-10-28): the 3 NODX `gap` primaries (`SIEXTOID`, `SIEXTOPH`, `SIEXTOAU`) are handled by the imputation rule in `data/trade_weights.py` (India used to its 2024 end; PH, AU imputed); the registry statuses stay `gap` to describe the series. No `check_units` remain |
| QA report has no unexplained anomalies | ✅ 94 flagged, all explained (`KNOWN_EVENTS` in `data/qa_report.py`) |

### Still open (decisions taken 2026-10-28; work scheduled)

1. **Q10 — CSI definition (D3).** The CSI does not tighten in 1998 (−0.01 pp) or 2001 (+0.01); it does in 2008–09 (+0.40 blend, +0.17 spread-only). **Decided:** keep D3 through Phases 2–3; before P4, search the Terminal for a market-based lending spread (e.g. SGD corporate bond spreads) and compare it with D3 on the stress check. Stress table is in the QA report.
2. **NODX gaps** (Philippines, Australia; India covers the replication sample) — **decided for P3.8:** NODX shares where available; PH and AU NODX imputed as their total exports × the average NODX / total-exports ratio of the other partners.
3. **Q8 — expected US policy-rate path** — **decided for P5.6:** fed funds futures (generic `FF1`…`FF12 Comdty`, added to the registry when P5.6 starts).
4. **Indonesia GDP level** — still built from y/y with a flat anchor year (not changed in P3.9); it enters EA7 with 16% of the PPP weight (gaps only, not CPI). Optional: anchor with `IDGDQY` (q/q NSA from 2008).
5. **Q11 — `dot_lz_ss`**: resolved 2026-10-28, kept at 0.
6. **RC7 coverage** — only AU, CA, GB of the 17 GPM6 'remaining countries' (user decision); revisit only if RC7 matters in estimation.

### Git state

Session 5 (2026-11-16): uncommitted on `phase-2/model-core` (HEAD `75db282`): modified `model/solver.py`, `estimation/single_equation.py`, this plan, the README; new `estimation/{irf_matching,quasi_bayes,identification,priors,prior_predictive}.py`, `config/literature_priors.yaml`, `tests/test_{irf_matching,quasi_bayes,identification,single_equation,priors}.py`. Run outputs in `estimation/results/` (git-ignored).

Phase 0–1 committed on `setup/phase-0` (HEAD `813b803`, not merged into `main`). Branch **`phase-2/model-core`**: Phase 2 committed (`2762e7b`), the P3.0 plan addition committed (`7d2d357`). Session-4 work (P3.0–P3.9) committed on 2026-11-16 as the commit after `7d2d357` (`model: Phase 3 P3.0-P3.9 ...`): modified `config/{calibration,blocs}.yaml`, `data/{panel,process_data,qa_report}.py`, `model/equations.py`, `run_sms.py`, `tests/{test_synthetic,test_process_data}.py`, this plan and the README; new `config/samples.yaml`, `analysis/{digitise,targets}.py`, `estimation/{steady_states,samples,breaks,single_equation}.py`, `data/{public_sources,trade_weights,foreign_blocs}.py`, `targets/` (33 CSVs, `charts.yaml`, `text_targets.yaml`), `tests/test_{steady_states,digitise,targets,samples,blocs}.py`.

### Open questions needing a user decision

- **Q15 (blocks P3.10–P3.16):** session-6 round done (8 of 11 at best; see Session 6). Earlier:  the minimum-distance fit misses 9 of 11 hard targets under the decided weights (7 of 11 even on 2014 targets alone). See Session 5 and the Open questions table.
- Q16 resolved: 25 matched parameters (user confirmed 2026-11-16).
- None open for Phase 3. Phase 4 decisions are raised when it starts.

---

## How to use this plan

- Each task has an ID (`P2.4`) so a session can say "continue from P2.4".
- Tick `[x]` when done, `[~]` when partly done (add a note), and leave `[ ]` open.
- At the end of every session:
  1. Update the checkboxes and the **Current phase** line above.
  2. Add an entry to the [Decision log](#decision-log) for every choice made.
  3. Record new unknowns under [Open questions](#open-questions).
- A phase is finished only when its **exit criteria** are met, not just when its boxes are ticked.
- Take Bloomberg tickers only from [config/tickers.yaml](config/tickers.yaml) (see 1B). Add any new series there first, with a comment.
- Don't commit Bloomberg data. `data/raw/`, `data/processed/` and `data/foreign/` are already git-ignored; keep it that way (see [Bloomberg licensing](#bloomberg-licensing)).

### Phase map

```
P0 Environment & skeleton
 └─► P1 Data layer (Bloomberg + supplementary sources)
      └─► P2 Model core (equations, steady state, RE solver, IRFs)     ◄── can start in parallel with P1 using synthetic data
           └─► P3 Backing out unknowns (digitised targets, IRF matching, priors, weights, sample)
                └─► P4 Bayesian estimation on data
                     └─► P5 Outputs (filtering, forecasts, scenarios, decompositions)
                          └─► P5B Backtest & forecast-error evaluation
                               └─► P6 Charting & HTML report
P7 Testing, validation & documentation runs alongside every phase
```

---

## Phase 0 — Environment and project skeleton

**Goal:** a reproducible environment that can run the code and talk to Bloomberg.

- [x] **P0.1** Stay on the installed Python 3.13 (decision D4). `.venv` (Python 3.13.15) has `blpapi` 3.26.9.1 plus everything in `requirements.txt`, all installed from 3.13 wheels.
- [x] **P0.2** Done 2026-10-27: top-level exact pins in `requirements.txt` (numpy 2.5.4, scipy 1.18.1, pandas 3.1.0, statsmodels 0.15.0, matplotlib 3.11.2, arviz 1.3.0, plotly 7.1.0, pytest 9.1.1, ruff 0.17.3, …); `blpapi` installed separately from Bloomberg's index and documented in the README; optional extras `fast` (numba 0.68.0) and `pdf` (pymupdf 2.0) in `pyproject.toml`, wheels confirmed for 3.13. Original task: Re-pin `requirements.txt` for Python 3.13: upgrade `numpy`, `scipy`, `pandas`, `matplotlib`, `statsmodels`, `contourpy` and so on to releases with 3.13 wheels, and confirm `blpapi` has a 3.13 wheel before relying on it. Update the README's Python-version note (it currently says 3.9–3.12). Add:
  - `blpapi` — from Bloomberg's index: `pip install --index-url=https://blpapi.bloomberg.com/repository/releases/python/simple/ blpapi`. Document this in the README because plain `pip install -r` won't find it.
  - `pyarrow` (parquet cache), `pyyaml` (config), `arviz` (MCMC diagnostics), `plotly` (hover-enabled charts in the HTML report), `jinja2` (report template), `pytest`, `jupyter`
  - Optional: `numba` (speeding up the Kalman filter), `pymupdf` (extracting chart data from the PDF, P3.1)
- [x] **P0.3** Done 2026-10-27: empty packages `model/`, `estimation/`, `analysis/`, `backtest/`, `report/`; `tests/`, `targets/`, `outputs/` (git-ignored except `.gitkeep`); config stubs `blocs.yaml`, `capreq.yaml`, `priors.yaml`, `calibration.yaml` (the last seeded with the README's assumed steady states). `notebooks/` and `docs/` are deferred until they have content. Original task: Create the package skeleton from the README's planned structure, plus:
  - `config/` — `tickers.yaml`, `blocs.yaml`, `calibration.yaml`, `priors.yaml`, `capreq.yaml`
  - `data/bloomberg.py` — the Bloomberg client wrapper
  - `targets/` — digitised chart data from the PDF (committed; it's derived from a public document)
  - `backtest/` — pseudo-out-of-sample engine, benchmarks and error metrics (Phase 5B)
  - `outputs/` — run outputs (git-ignored)
  - `tests/`
  - `report/` — HTML report template and builder
- [x] **P0.4** `pyproject.toml` (metadata, dependencies read from `requirements.txt`, optional extras, ruff and pytest config). `ruff check .` passes.
- [x] **P0.5** `tasks.py` (`test`, `lint`, `bloomberg`, `all` and the pipeline steps) forwarding to `run_sms.py`, whose steps `data`, `estimate`, `irf`, `simulate`, `backtest`, `report` are stubs naming the task that implements them. Every run writes `outputs/{run_id}/meta.json`.
- [x] **P0.6** Bloomberg connectivity smoke test — `python -m data.check_bloomberg`, passed 2026-10-27 with `blpapi` 3.26.9.1 on Python 3.13. Its pulls go through the cache. With the Terminal logged in, the Desktop API (`C:\blp\DAPI`, already installed) listens on `localhost:8194`. Script: open a session, open `//blp/refdata`, pull `PX_LAST` for `USGG3M Index` over 5 days.
- [x] **P0.7** Synthetic-data mode: `run_sms.py --synthetic` or `SMS_SYNTHETIC=1`. `data/synthetic.py` generates a seeded quarterly panel with the real panel's columns (`data/panel.py`: 6 observables, `YF`, `LCPIF`, `RR_US`, `RR_US_BAR`, `CAPREQ_BAR`); `data.bloomberg` refuses to open a session in this mode. Tests run in it by default; live tests use the `bloomberg` marker. Session 3 (2026-10-28): the AR(1) stand-ins were replaced by a draw from the solved model at the placeholder parameters (`simulate_panel()` also returns every model state, for recovery tests); the AR(1) generator was removed.

**Exit criteria:** ✅ met 2026-10-27 (27 tests pass; `check_bloomberg` returns data; `run_sms.py --synthetic` runs end to end as a stub). `pytest` runs (even with no tests yet); the Bloomberg smoke test returns data; `python run_sms.py --synthetic` runs end to end as a stub.

---

## Phase 1 — Data layer

**Goal:** a quarterly, model-ready panel of all observables and foreign inputs, reproducible from one command, with lineage recorded.

### 1A. Bloomberg wiring

- [x] **P1.1** `data/bloomberg.py` — built and tested 2026-10-27, including session-drop retry. Contents:
  - `bdh(tickers, fields, start, end, periodicity="QUARTERLY", overrides=...)` → tidy DataFrame, using `HistoricalDataRequest` with `periodicitySelection`, `periodicityAdjustment="CALENDAR"`, `nonTradingDayFillOption`, `currency`
  - `bdp(tickers, fields)` → reference data such as `NAME`, `SECURITY_DES`, `INDX_FREQ`, `INDX_SOURCE`, and seasonal-adjustment flags
  - `search_instruments(query)` via `//blp/instruments` (the API's `SECF`) and `search_fields(query)` via `//blp/apiflds` (the API's `FLDS`) — both cached
  - Error handling: log and continue on per-security errors (`securityError`, `fieldExceptions`); retry on session drop — `SessionConnectionDown` / `SessionTerminated` / `RequestFailure`, timeouts and failed session starts raise `BloombergSessionError`, and the request functions reopen the session and retry (3 attempts, 2 s then 4 s wait). Caller-supplied sessions are not retried. Tested with a fake `blpapi`.
- [x] **P1.2** Cache layer — every pull is written to `data/raw/bloomberg/vintage=YYYY-MM-DD/{bdh|bdp}_{request-hash}.parquet` with a `.json` sidecar (request, pull time, row count, field warnings, blpapi version) **before** it is returned. Same request → read from cache; `refresh=True` forces a live pull. Open-ended requests (`end=None`) key on today's date, so they refresh at most daily. Tested: cache hits make no Bloomberg call and return frames identical to the live pull.
- [x] **P1.3** Vintage handling, done 2026-10-27: refreshes land in dated folders (`vintage=YYYY-MM-DD/`) and normal lookups return the latest vintage. `bdh(..., vintage="YYYY-MM-DD")` / `bdp(..., vintage=...)` read the data as it stood on that date: the newest cached copy at or before the vintage, with `end=None` meaning the vintage date. Vintage reads are cache-only (never call Bloomberg; `FileNotFoundError` if absent). `list_vintages()` lists what is cached; `python -m data.collect_data --vintage YYYY-MM-DD` rebuilds the manifest and registry checks from a vintage without a Terminal (verified on the 2026-10-27 vintage: all 259 series at the time; 278 after the 19 S$ bilateral rates were added for P1.12, re-run in the audit session: 276 OK, 2 empty = `ECPOUS 26/27`). Note that `PX_LAST` returns latest-revised history, not first releases. Record this as a known limitation for real-time output-gap analysis (Okun's law, eq 20, is meant to help real-time estimation).

### 1B. Ticker registry — `config/tickers.yaml`

**[config/tickers.yaml](config/tickers.yaml) is the single source of truth for every Bloomberg series.** Code reads tickers from it and never hard-codes them; any new or replaced series is added there first, with a comment saying what it is. Each entry records `ticker`, `var` (model input it feeds), `role` (primary / history / post / crosscheck / reference), `freq`, `sa`, `form` (level / index / qoq / yoy / rate — drives the transformation in P1.13), `span`, optional `field` (default `PX_LAST`) and optional `status` (`gap` / `check_units`). The file's `known_gaps` section lists open data issues.

- [x] **P1.4** Singapore domestic series — 168 unique tickers across sections 1–4 of the registry (originally miscounted as 164; 187 since the 19 `neer_bilateral` rates were added for P1.12), all resolved and returning history on 2026-10-27 (verification pulls cached). Primaries: `SGDSTOTL` (GDP), `SICPISA` (CPI), `SIQUTOTA` (unemployment), `SIBF3M` → `SORACA3M` with `5766586` back-cast (RS), `NBISSING` with `576.023` back-cast (S$NEER, D2), lending/deposit rates and bank NIM `T12_NET_INT_MARGIN` (CSI, D3).
- [x] **P1.5** Foreign series — US block (incl. `USNRUS` HLW r*), real GDP and CPI for 20 candidate bloc countries (CPI primary = IMF IFS `{code}6639` for one consistent long series), and consensus templates `ECGD/ECPI{cc} {yy}` for 21 countries plus `ECPOUS` (D6).
- [x] **P1.6** Trade by partner — NODX (`SIEXTO*`), total exports (`SEMC*`) and imports (`SIMC*`) for all 20 partners.
- [~] **P1.6a** Session 2 (2026-10-27): only the 3 NODX `gap` primaries remain (P3.8); new data issues found and resolved — bank T12 NIM semi-annual from 2020 (continued with company-basis NIM), India GDP base-year break (bridged with `INBGDRQY`), Taiwan chained GDP inconsistent with official growth (`TWRGSARP` now primary). Earlier progress 2026-10-27: units confirmed (`CGE9ANN` = q/q % SAAR, `PHNAGDP` = q/q % SA; registry corrected); `5766586` behaves like an overnight rate (vs overnight SORA RMSE 0.24 pp; vs 3M SIBOR −0.25 pp bias), so the back-cast is level-shifted in P1.11; Terminal search found no post-2021 lending rate → CSI averages the available components (decision below). Remaining items belong to later tasks: NODX partner breaks (P3.8), Indonesia GDP level (P1.13), bloc membership (P3.7), `ECPOUS` (Q8). Original task: Resolve the registry's `known_gaps` before building the panel:
  - post-2021 Singapore lending rate for the CSI
  - CSI is spread-only before 2003 (bank NIM data start then)
  - NODX partner breaks (India, Philippines, Australia)
  - no SA GDP level for Indonesia
  - units of `CGE9ANN` and `PHNAGDP` (confirm with `DES <GO>`)
  - definition of the pre-1999 RS back-cast (`5766586`)
  - provisional bloc assignment (closes with P3.7)
  - US policy-rate consensus `ECPOUS {yy}` resolves but has no data for any year (found by the P1.6b re-verification; needed by P5.6, see Q8)
- [x] **P1.6b** Done 2026-10-27.
  - `data/tickers.py`: `series()`, `select()`, `expand_template()`, `consensus_tickers()`, `singapore_consensus_tickers()`, with validation of roles, forms, frequencies, statuses and duplicates.
  - `data/collect_data.py` (`python tasks.py collect`): pulls every registry series at native frequency from 1980, one cached request per series, plus consensus tickers for the current and next year. It writes `manifest_YYYY-MM-DD.csv`, then re-verifies the registry (every ticker resolves; pulled spans vs registry `span`) into `verify_YYYY-MM-DD.csv`.
  - First full run, 2026-10-27: 259 series (168 registry tickers + 88 consensus), 257 with data, all tickers resolve. The registry held **168** unique tickers (the P1.4 note's 164 was a miscount); **187** after the 19 S$ bilateral rates (`neer_bilateral`) were added, giving 190 (ticker, field) series + 88 consensus = 278 pulls. Five registry spans were too short and have been corrected (`SIIRPLRT`, `SIIRSADE`, `SIEXPNO`, `SIEXDOME`, `UKRPCJYR`). `ECPOUS 26/27` return no data — added to `known_gaps` and P1.6a.
  - Original task: `data/tickers.py` loader: read the registry, expand consensus templates for a given year, and select series by `var`/`role`. `collect_data.py` pulls everything listed through `data/bloomberg.py`, so all pulls are cached. Re-verify the registry (resolve + span) after each data refresh and on every edit.

### 1C. Non-Bloomberg sources

- [x] **P1.7** Done 2026-10-27. `config/capreq.yaml`: 12 sourced steps from public MAS media releases (1998, 2000, 2004, 2007, 2011): Tier 1 minimum 12% (1992) → 10% (Dec 1998) → 8% (Sep 2000) → 7% (Jun 2004) → 6% (Mar 2007) → Basel III 6/7/8% (2013–15), plus the 2.5% conservation buffer phased in 2016–19. `CAPREQ_BAR` = Tier 1 minimum + buffer (10.5% from 2019); the minimum-only series is kept as a variant. Undefined before 1992. `data/capreq.py` → quarterly series (value in force on the quarter's last day). Post-2019 minima reconfirmed 2026-10-28 against DBS's 30 Jun 2026 Pillar 3 disclosure (MAS Notice 637 Annex 11A template: CET1 6.5 / Tier 1 8.0 / Total 10.0%, CCB 2.5%, no D-SIB buffer); the 2024–26 Notice versions left the minima unchanged. Original task: `config/capreq.yaml`: hand-coded timeline of the minimum Tier-1 capital ratio from MAS Notice 637 and its earlier versions, including the Basel III phase-in dates. Cite the notice version for each step.
- [x] **P1.8** Done 2026-10-27. `data/singstat.py` (`python tasks.py singstat`): Table Builder API client (pages by data points, 5,000 per call), cached like Bloomberg under `data/raw/singstat/vintage=YYYY-MM-DD/` with cache-only `vintage=` reads. `config/singstat.yaml` maps 51 SingStat series to registry tickers: GDP `M015662`, CPI SA `M213752`, NODX `M451301` (S$ **thousand**, scaled), exports `M451521`, imports `M451491`. First cross-check: all 51 agree (GDP, CPI, exports, imports exactly; NODX within 0.014% rounding). SingStat has no euro-area trade row and its NODX covers only 10 markets, so it can't fill the NODX gaps. `collect_data.load_series()` added: cache-only read of a collected series (latest vintage by default). Original task: SingStat Table Builder API fallback for GDP, CPI and trade-by-partner, used to cross-check Bloomberg values (P1.14).
- [x] **P1.9a** ~~BIS NEER download~~ — not needed: the BIS broad NEER for Singapore is on Bloomberg (`NBISSING Index`).
- [x] **P1.9** ~~NY Fed r* download~~ — not needed: HLW US r* is on Bloomberg (`USNRUS Index`). An HP trend of `RR_US` remains the robustness variant.

### 1D. Processing

- [x] **P1.10** Done 2026-10-27. `data/seasonal.py`: `adjust(series)` → (SA series, method used), multiplicative (logs); X-13ARIMA-SEATS build 62 (`tools/x13as/x13as.exe`, git-ignored, from census.gov; `X13PATH` overrides) with automatic outliers, STL fallback when the binary is absent, on X-13 error, or after a 300 s per-call time limit (Q9, session 2: `x13as.exe` is killed on expiry; each call uses its own temp directory). `sa_candidates()` = the 21 primary NSA GDP/CPI series P1.13 adjusts (18 IFS/national CPIs, China CPI after chaining, India GDP, Indonesia GDP after chaining). Timed on the 2026-10-27 vintage: all finish (≈ 6 min in total; slowest Malaysia 74 s, Indonesia 71 s, Hong Kong 41 s CPI); Peru CPI fails in X-13 → STL. On real data X-13 removes more seasonality than STL (Japan CPI seasonal range 0.75 → 0.08 pp vs 0.15; India GDP 14.4 → 1.1 pp vs 2.5). Original task: Seasonal adjustment for any NSA series: X-13ARIMA-SEATS through `statsmodels` (needs the `x13as` binary), or STL as fallback. Record which series were adjusted and how.
- [x] **P1.11** Done 2026-10-27. `data/transform.py`: `to_quarterly()` (mean/sum/last; drops an incomplete final quarter), `splice()` (level or ratio shift by the mean gap over the overlap), `build_rs()`. RS = quarterly-average 3M SIBOR (1999Q3–2024Q4); SORA 3M compounded from 2025Q1 shifted **+0.45 pp** (overlap 2005Q4–2024Q4, 77 quarters); IMF money-market rate before 1999Q3 shifted **+0.25 pp** (overlap 1999Q3–2021Q2, 88 quarters). Result: continuous 1980Q1–2026Q3, no gaps. Original task: SIBOR → SORA splice: use 3M compounded SORA from the cut-over date, with a level adjustment equal to the ISDA/SC-STS fixed spread or the average basis over the overlap window. Record the choice.
- [x] **P1.12** Done 2026-10-27. `data/neer_check.py` (`python -m data.neer_check`).
  - Proxies vs BIS NEER, 12-month changes: IMF NEER corr 0.98 (tracking error 0.47 pp), Bloomberg `SNEER` 0.95 (0.66), Goldman `GSSGSGD` 0.95 (0.72), our trade-weighted index of 19 S$ bilateral rates (registry group `neer_bilateral`, total-trade weights 2003–25) 0.79 (1.76 pp — no third-market weighting, and pulled around by 1997–98 crisis currencies).
  - `config/mas_policy.yaml`: 69 MAS policy decisions 1994–2026 (2001+ from every Monetary Policy Statement, high confidence; 1994–2000 reconstructed from MAS annual reports, medium/low). Spot-checked against the statements of Apr 2004, Apr 2010 and Mar 2020.
  - Episode check (trend slope per policy episode ≥ 6 months; "zero" agrees if |slope| < 2% p.a.): BIS NEER agrees in 14/16 episodes, IMF 15/16, Bloomberg 13/13, Goldman 11/11, TWI 14/16. **Disagreements:** (1) Oct 1997–Jul 1998, announced zero/widened band, BIS +8.7% p.a. — Asian crisis, regional currencies collapsed against the S$ (all proxies show it); (2) Jan 2002–Jul 2003, zero, BIS −2.1% p.a. — just outside tolerance (Bloomberg −1.1, Goldman −0.6). The BIS NEER is a sound policy proxy (D2 stands).
  - Original task: S$NEER validation: check that the BIS NEER slope matches published MAS policy statements (appreciating / neutral / easing episodes), and compare it with a Bloomberg S$NEER proxy and a simple trade-weighted index of SGD bilateral rates. Document any episodes where they disagree.
- [x] **P1.13** Done 2026-10-27 (session 2). `data/process_data.py` (`python tasks.py process` / `python -m data.process_data [--vintage]`) builds `data/processed/panel.parquet` (1980Q1–2026Q3, 11 columns, no interior gaps), `panel.json` (vintage, SA methods, weights), `data/foreign/foreign_panel.parquet` (60 series) from one cached vintage, in ≈ 6 min (X-13). `RR_US = RS_US − PIE_EXP_US`; `LS` = BIS NEER with the IMF NEER ratio-matched over the first 4 overlap quarters before 1994; provisional `YF` (from 1995Q1, ≥ 50% export weight covered) / `LCPIF`; India GDP base-year break bridged with `INBGDRQY`; Taiwan GDP from the SA level `TWRGSARP`. Spans and plausibility checked (growth, inflation, NEER, rates). Tests: `tests/test_process_data.py` (helpers + fake-registry build). Original task: `data/process_data.py`: raw → model-ready panel using the transformations in the README (`100·ln`, `PIE = 4·ΔLCPI`, `DOT_LS = 4·ΔLS`, `LZ = LS − LCPIF + LCPI`, and so on). Output `data/processed/panel.parquet` with one column per observable and per foreign input.
- [~] **P1.13a** Built 2026-10-27: spread = prime lending − 3M fixed deposit (IMF back-casts 1980–82, identical to the MAS series), NIM = mean of DBS/OCBC/UOB (T12 to 2019Q4/2020Q2, then company-basis NIM level-shifted); CSI = mean of available z-scores, one-component segments level-matched to the blend over 4 quarters at each join; window parameter; `variant="spread"` robustness. The first-principal-component variant is **not** the blend up to scale (spread–NIM correlation −0.52 ⇒ PC1 ≈ their difference), so it was not added. **Stress check fails for 1998 (−0.01 pp) and 2001 (+0.01 pp)**, passes 2008–09 (+0.40 pp) → Q10. Original task: CSI construction (D3): `CSI = mean(z(loan − deposit spread), z(NIM))`, with z-scores computed over the estimation sample, rescaled to percentage points of the spread so magnitudes are interpretable. Robustness variants: spread only, and first principal component. Check that the CSI tightens in known stress periods (1998, 2001, 2008–09).
- [x] **P1.14** Done 2026-10-27. `data/qa_report.py` (`python tasks.py qa`) → `outputs/data_qa.html` (self-contained, offline, Plotly hover): panel summary (spans, gaps, outliers, sources), a chart per panel column, build checks (RS splice parts, LS join, CSI variants + stress table, bank NIM), foreign inputs and weights, SA methods, coverage of all 193 raw series (spans, interior gaps), Bloomberg vs SingStat, and the anomaly list. Anomaly = \|z\| > 4 on the quarterly change (annualised for 100·ln levels; level for gaps), matched against `KNOWN_EVENTS`: 94 flagged, 0 unexplained. Original task: Data QA report (`outputs/data_qa.html`): plots of every series, start and end dates, gaps, outliers (|z| > 4), and Bloomberg vs SingStat differences.
- [x] **P1.15** Done 2026-10-27. `outputs/lineage.csv` (66 rows): var / source ticker / field / transformation / vintage (= pull date) / provisional flag for every panel column and per-country foreign series; reviewed — splice shifts and windows, NIM continuation, seasonal-adjustment method (incl. fallbacks), chain truncation, India bridge factor and Indonesia's flat anchor are all recorded. Original task: Lineage table, generated automatically into `outputs/lineage.csv`: model variable ← transformation ← source series ← ticker and field ← pull date.

**Exit criteria:** `python -m data.collect_data && python -m data.process_data` builds the panel from cache using only tickers from `config/tickers.yaml`; the registry has no remaining `gap`/`check_units` entries on primary series; the QA report has no unexplained anomalies.

---

## Phase 2 — Model core (can run with synthetic data)

**Goal:** a correct, tested implementation of the 37-equation system that produces IRFs for any parameter vector.

- [x] **P2.1** Done 2026-10-28. `SMSParams` (every README parameter, steady state and one σ per shock; `load()` reads `config/calibration.yaml` + `config/placeholder_params.yaml`; `sign_violations()` per the README table; rejects `dot_lz_ss ≠ 0`, Q11) and `equations()` = the 37 equations numbered as in the README with all adopted resolutions, plus the foreign block (PIEF, LCPIF closure, AR(1) closures for YF, RR_US_BAR and the RR_US gap). PIETAR/PIETARF kept as variables pinned to their steady states (Appendix B). Equations are written with small expression objects (`model/linear.py`). Original task: `model/equations.py`: `SMSParams` dataclass with every parameter from the README table, plus symbolic or matrix form of all equations. Follow the adopted resolutions in the README's inconsistencies table.
- [x] **P2.2** Done 2026-10-28. `model/linear.expand()` adds `X_Lj` / `X_Fj` chains for every lag/lead beyond one period (`CSI_BAR_L1…L39`, `E_CSI_L1…L6`, `PIE_L1–L2`, `LGDP_L1–L3`, `LGDP_BAR_L1–L3`, `LS_L1–L3`, `Y_F1–F3`, `PIE4_F1–F2`): 103 variables, `H_m, H_0, H_p, G, d`. Levels stay in levels; the 5 unit roots sort with the predetermined block (tolerance 1 + 1e-6). Original task: Rewrite in canonical linear RE form `A·E_t[x_{t+1}] = B·x_t + C·ε_t`:
  - Auxiliary variables for multi-period leads (`Y(+4)` in eq 12, `PIE4(+3)` in eq 17) and lags (`CSI_BAR(-40)`, `E_CSI(-1…-7)`, `PIE(-1…-3)`, `LGDP(-4)`)
  - Non-stationary trends (`LGDP_BAR`, `LS_BAR`, `LZ_BAR`, `LCPI`, `LS`, `CAPREQ_BAR`) handled in levels: unit roots are allowed, and the BK count must treat them correctly
- [x] **P2.3** Done 2026-10-28. `model/steady_state.py`: analytic level + per-quarter growth for every variable (unit-root levels set by `anchors`, default 0 and CAPREQ_BAR = θ4); residuals ≈ 2e-16 (test: < 1e-10, both policies, several anchors and periods). Original task: Steady state: analytic solution for the gaps (all zero) and growth rates. Unit test: plugging the steady state into every equation leaves residuals < 1e-10.
- [x] **P2.4** Done 2026-10-28. `klein()` on `w_t = [x^b_{t-1}; x_t]` via `ordqz` (complex, stable first); flags `determinate` / `indeterminate` (too many stable roots, 0/0 pencil, Z11 rank failure) / `explosive`; also returns `Phi = −(H_p T + H_0)⁻¹ H_p` for anticipated shocks. `solve(p, policy)` adds the levels constant `c = x̄_1 − T x̄_0` (checked: `(I − T) g = 0`). Original task: `model/solver.py`: Klein (2000) solution via `scipy.linalg.ordqz`, sorting eigenvalues inside the unit circle (with a tolerance of 1 + 1e-6 for unit roots). Return the state transition `T`, shock impact `R`, and a BK flag (determinate / indeterminate / explosive).
- [x] **P2.5** Done 2026-10-28. Galí-style NK model with AR(1) demand and cost-push shocks: T and R equal the undetermined-coefficients solution to 1e-10; φπ = 0.5 flagged indeterminate; unit-root and explosive AR cases flagged correctly. Original task: Cross-check the solver on a 3-equation New Keynesian model with a known closed-form solution.
- [x] **P2.6** Done 2026-10-28. State = all 103 model variables; Z maps the 11 panel columns one to one (6 observables + YF, LCPIF, RR_US, RR_US_BAR, CAPREQ_BAR); `csi_error` adds measurement error on CSI only. On the simulated panel the smoother reproduces the observables exactly and recovers Y, LGDP_BAR, LZ_BAR, UNR_GAP with correlation > 0.9. Original task: `model/state_space.py`: measurement equations for the 6 observables (no measurement error by default; optional small measurement error for `CSI`). Exogenous foreign inputs enter as observed variables with AR(1) closure processes.
- [x] **P2.7** Done 2026-10-28. `model/kalman.py`: univariate exact-diffuse filter (P∞ from the unit-root Schur block of T, P* from a Lyapunov solve on the stable block), missing values skipped, time-varying Q via `shock_scale` (D5); Durbin–Koopman smoother (session-3 decision: same result as RTS without inverting P). Matches statsmodels (llf, filtered/smoothed states and covariances to 1e-9) for a local linear trend with missing data, with time-varying Q, and for two series with mixed diffuse/stationary states. Original task: Kalman filter and RTS smoother with diffuse initialisation for unit-root states (exact diffuse or a large-κ approximation), supporting a time-varying shock covariance for the COVID variance scaling (D5). Unit test against `statsmodels` `UnobservedComponents` on a local-linear-trend model.
- [x] **P2.8** Done 2026-10-28. `model/irf.py`: `irfs(sol)` → {shock: DataFrame h = 0…40 (0 = impact) × variables}, one-σ shocks; 100·ln levels in % deviation, rates/gaps in pp (`UNITS`); `to_long()` for saving. 18 IRFs + solve in 0.08 s. Original task: IRF engine: one-σ shock to any `RES_*`, 40-quarter horizon, outputs in the units of the MAS charts (% deviation for levels, percentage-point difference for rates).
- [x] **P2.9** Done 2026-10-28. `solve(p, policy="exogenous")` replaces eq 17 with `DOT_LS = DOT_LS_BAR_ss + RES_DOT_LS` (session-3 decision); LS stays on baseline for every other shock. Test: equals the endogenous model with LS exogenised through an anticipated RES_DOT_LS path (160 quarters) to 1e-6 over 40 quarters. Original task: Policy switch: `policy="endogenous" | "exogenous"`. Exogenous holds `LS` on its baseline path by solving for the `RES_DOT_LS` sequence (or replacing eq 17).
- [x] **P2.10** Done 2026-10-28. `model/simulate.py`: unanticipated (`x_t = T x_{t-1} + R e_t`) and anticipated (news-shock expansion with Phi, session-3 decision) paths; exogenised variables (`exog={"YF": (path, "RES_YF")}`) hit exactly by solving for the shock path. Anticipated paths match a sparse stacked-time perfect-foresight solve of the full SMS to 1e-8. Original task: Deterministic simulation with anticipated or unanticipated exogenous paths — needed for the foreign-demand scenario in Chart 6.1. Implement both (anticipated paths need a stacked-time or news-shock approach).
- [x] **P2.11** Done 2026-10-28. `config/placeholder_params.yaml` (values + sources; GPM starting values were explosive, so the values were tuned as recorded there and in the session 3 notes). BK holds under both policies; all 23 README benchmark statements pass (`analysis/verification.py`); all 18 IRFs return to baseline (5% of peak at h = 40; RES_CSI_BAR / RES_CAPREQ_BAR at h = 80 because of eq 1's 40-quarter drag). `python run_sms.py --synthetic irf` writes `outputs/{run_id}/irf.parquet` and prints the checks. Original task: Smoke run with GPM-style placeholder parameters: all six IRFs return to baseline and BK holds.

**Exit criteria:** ✅ met 2026-10-28 (see [Phase 2 exit criteria](#phase-2-exit-criteria)). The unit tests for P2.3, P2.5 and P2.7 pass; IRFs for all 18 shocks run in < 1 s; qualitative signs match the README benchmark table using placeholder parameters.

---

## Phase 3 — Backing out the unknowns

**Goal:** turn what the MAS documents *do* publish (charts and simulation numbers) into quantitative bounds on what they don't (parameters, priors, shock sizes, sample, weights). The approach has three steps: **digitise the published results → find the parameter region that reproduces them → use that region as the Bayesian prior.**

### 3·0. Data-based steady states that float with the data (do first)

- [x] **P3.0** Done 2026-10-28 (session 4). `estimation/steady_states.py`: `steady_states(panel, as_of, start, window)` → `SteadyStates` (value, 90% HAC interval, n, bandwidth per quantity; vintage, as_of, start, window), `steady_states_history()`, `hac_mean()` (Bartlett kernel, **Andrews 1991 AR(1) plug-in bandwidth**, session-4 decision; matches statsmodels at fixed lags). Default start = **common sample** (first quarter with every panel column, 1995Q1 on the real panel; session-4 decision); rr = **RS_t − PIE_{t+1}** (the model's RR; as_of drops out). Also reports `pie_mean` and `rr_diff` (P3.5). `SMSParams.load(steady_states=...)` + `resolve_steady_states()` (precedence: calibration override > data > calibration fallback > placeholder); `calibration.yaml` entries are a number or `{value, override}`; `PIETAR_SS` and `dot_lz_ss` are overrides. `data.panel.panel_vintage()`; every run writes `outputs/{run_id}/steady_states.json` (estimates, used values + sources, vintage, as_of, pseudo-real-time note) and a `steady_states` entry in `meta.json`; `irf` uses them. Real data (vintage 2026-10-27, 1995Q1–2026Q3): growth 4.71 [3.43, 6.00], unr 2.37 [2.08, 2.66], rr 0.18 [−0.75, 1.12], dot_lz 0.37 [−0.63, 1.37] (held at 0), PIETARF 2.61 [2.22, 3.00] (after the P3.9 LCPIF), RR_US_BAR 1.84 [1.18, 2.50], θ3 4.95 [4.19, 5.71], θ4 10.5. Tests (`tests/test_steady_states.py`): coverage over 20 synthetic seeds (≥ 75% for the well-behaved quantities; **RR_US_BAR and θ3 undercover, ~60–70%**: near-unit-root RR_US_BAR and persistent CSI_BAR + noise defeat the AR(1) plug-in; noted for P3.5 ranges), no look-ahead, metadata, rolling vs expanding, precedence. Original task (added 2026-10-28). Replace the assumed steady states with values computed from the panel, recomputed automatically from whichever data vintage is loaded, so later phases never run on stale constants.
  - **Module** `estimation/steady_states.py`: `steady_states(panel, as_of=None, start=None, window=None)` → each steady state with a HAC (Newey–West) 90% interval, using only quarters ≤ `as_of` (default: last quarter in the panel). Expanding window from `start` by default; `window=N` quarters for a rolling variant.
  - **Quantities:** `growth_ss` (mean `4·ΔLGDP`), `unr_ss` (mean `UNR`), `rr_bar_ss` (mean ex-post `RS − PIE`), `dot_lz_ss` (mean `4·ΔLZ`, reported but held at 0 until Q11 is resolved), `PIETARF_SS` (mean `4·ΔLCPIF`), `RR_US_BAR_SS` (mean `RR_US_BAR`), `θ4` (`CAPREQ_BAR` at `as_of`), `θ3` (mean `CSI` over the quarters with `CAPREQ_BAR = θ4`, or the CSI mean if too few). `PIETAR_SS` stays at the 2% assumption unless the user decides otherwise (MAS has no formal target), with mean inflation reported alongside.
  - **Wiring:** `SMSParams.load(steady_states=...)` takes these values ahead of `config/calibration.yaml`. `calibration.yaml` keeps explicit overrides and fallbacks (a non-null entry there wins only if marked `override: true`). The vintage comes from `data/processed/panel.json`. Each run writes `outputs/{run_id}/steady_states.json` (values, intervals, vintage, `as_of`, window) and adds it to `meta.json`.
  - **Backfill:** `steady_states_history(panel, first, last)` gives one row per `as_of` quarter, for P4.8 recursive estimates and the per-origin re-estimation in P5B.1. This is pseudo-real-time (revised `PX_LAST` history truncated at each date; only the 2026-10-27 vintage is cached), and outputs must say so (P5B.2).
  - **Tests:** on the model-simulated synthetic panel the estimates' intervals cover the placeholder steady states; no look-ahead (changing data after `as_of` leaves the result unchanged); vintage and `as_of` recorded; rolling and expanding windows agree on a stationary synthetic sample.
  - Covers the computation in P3.5; P3.5 keeps the full-sample vs replication-sample comparison and the acceptable ranges.

### 3A. Turn published charts into numeric targets

- [x] **P3.1** Done 2026-10-28 (session 4). PyMuPDF installed (`pdf` extra, user-approved). The charts are vector paths: `analysis/digitise.py` (`python -m analysis.digitise`) reads each panel's polylines (41 points, h = 0…40), calibrates y on the tick marks (nice step 1/2/2.5/4/5/8 × 10^k that reproduces every printed label under Excel half-away-from-zero rounding; tick residual ≤ 0.07 pt), names series by legend colour/dash, and writes 33 series to `targets/chart_{chart}_{slug}.csv` + generated `targets/charts.yaml` (variable, units, shock, policy, page, axis, precision ≈ 0.1–0.3% of axis range from the 600 dpi coordinate grid). Checks: Chart 6.1 GDPF reads −0.99997 (true −1), exogenous S$NEER 0.00003. **Source inconsistency found:** Chart 5.1(c) (RES_Y S$NEER/S$REER) is a copy of Chart 5.2(c) — identical values, and LZ = LS + LCPI holds with 5.2(b)'s CPI (residual 0.002) but not 5.1(b)'s (0.36); flagged `identical_to`, 5.1(c) `exclude` (user decision). Charts 5.3(c)/5.4(c) mapped to DOT_LS (% p.a.); the DOT_LS/4 reading is tested in P3.10 (user decision). Tests: `tests/test_digitise.py` (axis calibration, a synthetic vector PDF, committed CSVs reproduce from the PDF). Original task: Extract Charts 5.1–5.6 and 6.1 from the 2014 PDF:
  - First try vector extraction (`pymupdf` `page.get_drawings()`): if the charts are vector paths, the line coordinates can be recovered exactly and mapped to axis units from the tick labels.
  - Fallback: WebPlotDigitizer at high zoom.
  - Save each series as `targets/chart_5_1_output_gap.csv` and so on, with `quarter, value`.
- [x] **P3.2** Done 2026-10-28. `targets/text_targets.yaml`: 11 hard 2014 targets (RES_Y impact 0.34; Chart 6.1 exogenous GDP Q1 −1.4, min −2.0 at h = 1, year-1 −1.6, CPI min −1.4 at h = 4, year-1 −0.9, year-2 below 0; endogenous GDP min −1.4, CPI min −1.2), each with quote and page, plus the `chart_6_1` scenario (YF path −1 ×4, −0.75, −0.5, −0.25, 0). `analysis/targets.py`: loaders, `statistic()`, `check_text_targets()`. All 11 agree with the digitised charts (e.g. year-1 GDP −1.552, CPI trough −1.435 at h = 4). Original task: Add the point values stated in the text as hard targets in `targets/text_targets.yaml`. Examples: RES_Y impact on output gap = 0.34; foreign-demand shock under exogenous policy: GDP Q1 −1.4, peak ≈ −2.0 at Q2, year-1 GDP −1.6, CPI trough −1.4 at Q5, year-1 CPI −0.9; endogenous policy: GDP peak −1.4, CPI peak −1.2.
- [x] **P3.3** Done 2026-10-28. 21 secondary targets: Table 2 (GDP/CPI/UNR, year 1 and 2, both policies; e.g. exogenous GDP −1.31 / +0.59) and the 2011 text (GDP Q1 −1.2, UNR peak +0.3 at Q4, CPI trough −1.2 at Q5, endogenous peaks −1.2 / −0.9 / +0.2). Same signs and timing as the 2014 charts, magnitudes 20–30% smaller (earlier model). Chart 1 of 2011 not extracted (user decision). Original task: Add the 2011 Table 2 numbers as secondary targets (earlier model version; lower weight).
- [x] **P3.4** Done 2026-10-28. Chart bands = ±2.5% of the panel's axis range (user decision: vector precision is too tight to define 'acceptable'); text = ± half the last printed digit (0.1 → 0.05, 0.34/Table 2 → 0.005); timing exact; σ = band / 2 for W. In `analysis/targets.py`; tests `tests/test_targets.py`. Original task: Uncertainty band for each target. Digitisation error is about ±2–3% of the axis range; text values are rounded to 0.1. These bands define what "acceptable" means in P3.10.

### 3B. Steady states and sample period

- [x] **P3.5** Done 2026-10-28. `estimation/samples.py` (`python -m estimation.samples`): `steady_state_table()` for both samples. Replication 1995Q1–2013Q4: growth 5.50 [3.81, 7.18], unr 2.51 [2.11, 2.90], rr 0.18 [−1.11, 1.47], dot_lz 0.24 [−1.05, 1.54], PIETARF 2.90 [2.41, 3.39], RR_US_BAR 2.35, θ3 4.90 [4.59, 5.22], θ4 6.0, rr_diff −2.19 [−3.09, −1.29]; current 1995Q1–2026Q3 as in P3.0 (rr_diff −1.66). **Q11 resolved:** keep dot_lz_ss = 0 (every interval covers 0; user decision). The HAC intervals are the 5–95% ranges; RR_US_BAR's is likely too narrow (P3.0 coverage test). Original task: Steady states from data (the computation is built in P3.0; this task applies it to both samples and sets the ranges). For each period (full sample and the replication sample from P3.6), compute: mean potential growth (≈ mean `GROWTH`); mean unemployment; mean ex-post real rate; mean REER trend appreciation; and the Singapore–US real-rate differential (this pins down `rr_bar_ss − RR_US_BAR_SS`). Use HAC confidence intervals as acceptable ranges for `growth_ss`, `unr_ss`, `rr_bar_ss` and `dot_lz_ss`.
- [x] **P3.6** Done 2026-10-28. `config/samples.yaml`: replication **1995Q1–2013Q4**, current 1995Q1–latest, COVID window 2020Q1–2021Q4 (user decision: common start, last full year before the Oct-2014 document, clean θ4 = 6.0). `estimation/breaks.py`: Bai–Perron mean breaks (DP, BIC, 15% trim). Whole panel: no breaks in GROWTH, PIE, DOT_LS; from 1992: GROWTH none, DOT_LS 1998Q3 and 2004Q1 (Asian-crisis easing), PIE 1997Q4/2007Q2/2013Q2/2021Q1. Recursive/rolling estimates stay in P4.8. Original task: Sample period:
  - **Replication sample:** end ≈ 2013Q4–2014Q2 (latest data available to the 2014 document). Start = latest first-available date across the six observables (probably set by `UNR` or the `CSI` components) — check that this is roughly mid-1990s or later.
  - **Current-use sample:** to the latest quarter. COVID (2020Q1–2021Q4) is handled by **scaling shock variances** (D5, Lenza–Primiceri 2022 style): all shock σ's are multiplied by estimated factors `s_2020Q1 … s_2021Q4` (or a peak factor plus geometric decay to save parameters), with Pareto/weak priors on the factors. Implemented in the Kalman filter as time-varying shock covariance (P2.7) and estimated in P4.
  - Robustness: Bai–Perron break tests on `GROWTH`, `PIE` and `DOT_LS`; recursive and rolling estimates in P4.8.

### 3C. GPM7 trade weights and foreign gaps

- [x] **P3.7** Done 2026-10-28. `config/blocs.yaml` from GPM6 (Carabenciov et al. 2013, WP/13/87, p.10 fn 6–8) and GPM7 (Blagrave et al. 2013, WP/13/256: China split out of emerging Asia): US, EU (euro area), JA, CH, EA7 = HK IN ID KR MY PH TW TH, LA7 = BR CL CO MX PE, RC7 = AU CA GB (registry members only, 3 of 17; user decision), Singapore excluded; WEO and TiVA codes per country. Q6 closed. Original task: Bloc membership in `config/blocs.yaml`, from public sources only (D1). GPM7 splits China (CH) out of GPM6's emerging Asia. Check membership of EA7, LA7 and RC7 against Carabenciov et al. (2013) and the IMF GPM papers, and record the source. Singapore is excluded from its own foreign aggregate.
- [x] **P3.8** Done 2026-10-28. `data/trade_weights.py`: annual partner flows → bloc shares; ω variants NODX (primary; a partner's own NODX only if it covers 2003–2013, else total exports × the mean NODX/TX ratio of partners with both — PH, AU, LA7, CA, GB imputed; NODX 'EU' scaled by euro-area/EU exports), total exports, OECD TiVA value added in final demand (user decision to fetch); ξ = total imports (retained imports by partner unavailable). Fixed = mean shares 2003–2013, time-varying = trailing 3-year means; range = min–max over variants. Primary ω: US 0.142, EU 0.124, JA 0.073, CH 0.115, EA7 0.460, LA7 0.010, RC7 0.077 (ranges e.g. EA7 0.25–0.60, US 0.06–0.27); ξ: US 0.139, EU 0.114, JA 0.100, CH 0.127, EA7 0.466, LA7 0.011, RC7 0.044. NODX `gap` primaries now handled (Phase 1 exit item closed). `data/public_sources.py` (`python -m data.public_sources`): cached IMF WEO SDMX (PPPSH, NGAP_NPGDP) and OECD TiVA FDVA, vintage reads offline. Original task: Weights:
  - `ω_i` (export shares for `YF`): Singapore **domestic exports** by partner, since re-exports add little domestic value. Robustness checks with total exports and OECD TiVA value-added exports.
  - `ξ_i` (import shares for `LCPIF`): retained imports by partner, with total imports as a robustness check.
  - Fixed weights = average over the replication sample; time-varying variant = rolling 3-year averages (chain-linked). Report the range of each weight across these variants as its acceptable range.
- [x] **P3.9** Done 2026-10-28. `data/foreign_blocs.py`: bloc GDP = WEO-PPP-weighted, bloc CPI = Singapore-import-weighted (2003–2013; user decision after PPP weights put India at 41% of EA7 and PIETARF_SS at 3.29%) chain of members' log changes (≥ 50% of bloc weight); gaps (a) HP 1600, (b) one-sided HP, (c) WEO gaps interpolated (only US, EU, JA, RC7 have them; YF_weo uses HP elsewhere); YF = fixed-NODX-weighted HP bloc gaps, LCPIF = import-weighted bloc CPIs, chain-linked. China GDP (from 2011) and CPI (from 2001) now back-cast with their registry y/y `history` rows (to 1991 / 1987); `backcast_yoy()` in `data/process_data.py`. Provisional YF/LCPIF replaced (`panel.json` `provisional: []`); variants YF_hp1s, YF_weo, YF_hp_tv, YF_hp_exports, YF_hp_tiva, LCPIF_tv in the foreign panel. β5 sensitivity: `estimation/single_equation.py` (see Status). Original task: Bloc output gaps `Y_i`: (a) HP filter (λ = 1600) on GDP-weighted bloc real GDP, (b) one-sided HP filter (real-time-like), (c) IMF WEO output gaps where available (annual, interpolated). Use the spread across methods as uncertainty about `YF`, and test sensitivity of β5.

### 3D. Parameter and shock-size ranges by IRF matching

- [x] **P3.10** Done 2026-12-19 (session 7), accepted under the Q15 decision (2011 magnitudes at the 2014 band, ρ_yf matched when unanticipated): best J 528 (unanticipated / quarterly), 8 of 11 hard targets; misses documented (GDP year-1 −1.51 vs −1.6, CPI year-1 −0.97 vs −0.9, CPI trough at h = 3 vs 4); ψ1 at its upper bound. Session 5 (2026-11-16): `estimation/irf_matching.py` built, tested (`tests/test_irf_matching.py`) and run (16 starts × 4 readings); best J = 5,513 (unanticipated, DOT_LS/4), but **9 of 11 hard text targets missed** (exit criterion) → stopped; see Session 5 and Q15. Q12/Q13 evidence favours DOT_LS/4 and unanticipated. Original task: Minimum-distance IRF matching (Christiano–Eichenbaum–Evans style). Find θ minimising `(m(θ) − m̂)' W (m(θ) − m̂)`, where `m̂` stacks the digitised IRF and simulation targets and `W` is the inverse of the target variances from P3.4.
  - Shock σ's are identified by impact magnitudes. For example, `σ_RES_Y` = 0.34 / (impact multiplier of RES_Y on Y).
  - Persistence and slope parameters are identified by the IRF shapes (peak timing, half-lives, sign changes).
  - Steady states are fixed at P3.5 values (IRFs don't identify them).
- [x] **P3.11** Done 2026-12-19 (session 7) on the accepted P3.10 fit: 4 × 30,000 after 10,000 burn-in, min ESS 965, max R-hat 1.011 (κ only; others ≤ 1.0074 — accepted as converged); ranges in `estimation/results/p3_11/ranges.csv` (the 10k run, R-hat 1.027 / ESS 272, kept in `p3_11_10k/`). Session 5: `estimation/quasi_bayes.py` built and tested (sampler recovers a known Gaussian; R-hat/ESS via arviz); not run, waiting on an accepted P3.10 estimate. Original task: Acceptable-range region. Run a quasi-Bayesian (Laplace-type, Chernozhukov–Hong) MCMC over the matching objective with wide sign-respecting bounds, or ABC/SMC with a tolerance set by the P3.4 bands. The accepted draws define a **region of parameter vectors consistent with MAS's published model**; report the 5–95% range per parameter.
- [x] **P3.12** Done 2026-12-19 (session 7) on the accepted P3.10 fit: rank 26/26, condition 74, all identified except γ3 (weak: collinearity 0.991 with the other policy-rule coefficients); ψ1 least sensitive. γ3 → lean on the P3.14 estimate / a tighter prior in P3.15. Session 5: `estimation/identification.py` built and tested; diagnostic run at the (rejected) best P3.10 fit: rank 25/25, condition 97, all identified. Re-run on the accepted estimate. Original task: Identification checks:
  - Iskrev (2010) rank test on the Jacobian of the IRF targets with respect to θ at the minimum-distance estimate: list parameters that the published IRFs can't identify.
  - For those, fall back to literature priors (P3.13) and single-equation estimates (P3.14).
- [~] **P3.13** Session 5: literature table `config/literature_priors.yaml` (every value with paper, table/page, type and form differences; α3, κ, γ3, β6, ω, θ1, λ4–λ6 have no literature counterpart); conversion into priors is P3.15. Original task: Literature prior table (`config/priors.yaml`, source column required): GPM family (Carabenciov et al. 2008, 2013), Berg–Karam–Laxton (2006), Parrado (2004) for the S$NEER rule, and other small open-economy semi-structural models (e.g. other central banks' QPMs).
- [x] **P3.14** Done 2026-11-16 (session 5): Okun (OLS), Phillips curve, policy rule (delta-method γ2–γ4) and UIP (κ, ψ1 with eq 19 substituted), 2SLS with lags 1–2 as instruments and Newey–West (4) errors on HP(1600) gaps; recovery on simulated true gaps tested; results in Session 5. Started 2026-10-28: `estimation/single_equation.py` has the P3.9 β5 check (IS curve on the HP gap with each YF variant; replication-sample β5 0.96–1.47). Okun, Phillips curve, policy rule and UIP checks remain. Original task: Single-equation data checks on HP-filtered gaps (OLS / GMM with lagged instruments for forward terms): Okun's law (α1, α2), Phillips curve (λ1–λ3), policy rule (γ1–γ4), UIP (κ). Used for plausibility bounds, not as final estimates.
- [x] **P3.15** Done 2026-12-19 (session 7): `estimation/build_priors.py` → `config/priors.yaml` (53 priors; rules and results in Session 7). Session 5: `estimation/priors.py` (beta / gamma / neg_gamma / invgamma / normal by mean and sd; source required) ready; `config/priors.yaml` still empty pending Q15 and the prior-family questions. Combine into the final prior. For each parameter:
  - Centre = IRF-matching estimate (P3.10), or the literature value if not identified
  - Spread = wide enough to cover the P3.11 range and the plausible single-equation estimates
  - Distribution: Beta for (0,1) parameters; Gamma for positive slopes; Inverse-Gamma for σ's
  - Also calibrate trend-shock σ's relative to gap-shock σ's (signal-to-noise) so filtered trends are smooth; compare `LGDP_BAR` with an HP(1600) trend as a sanity check
- [x] **P3.16** Done 2026-12-19 (session 7): chart and text coverage met (100%, one degenerate digitised series excluded); benchmark criterion read per statement (user decision): 20 of 23 ≥ 70%, 3 documented misses (58.5%, 66.5%, 67.7%); joint pass 20%. Session 5: `estimation/prior_predictive.py` ready and tested; not run. Prior predictive check: draw from the prior, compute IRFs, and confirm that ≥ ~70% of draws match the qualitative signs in the README benchmark table and that the published IRFs lie inside the prior predictive band.

**Exit criteria:** `config/priors.yaml` complete with sources; table of 5–95% ranges for every parameter, σ, steady state and trade weight; the minimum-distance fit reproduces all hard text targets within tolerance.

---

## Phase 4 — Bayesian estimation on data

- [ ] **P4.1** Log posterior = Kalman log-likelihood (P2.7) + log prior (P3.15). Return −∞ for BK failures.
- [ ] **P4.2** Posterior mode: multiple starts (L-BFGS-B / Nelder–Mead), followed by a numerical Hessian.
- [ ] **P4.3** Random-walk Metropolis–Hastings: 4 chains × 10,000 draws after 5,000 burn-in; proposal = scaled inverse Hessian; target acceptance 20–35%.
- [ ] **P4.4** Diagnostics via `arviz`: R-hat < 1.01, ESS > 400, trace and rank plots, and prior-vs-posterior plots (flag parameters whose posterior ≈ prior, i.e. not informed by data).
- [ ] **P4.5** Posterior IRFs (median and 68/90% bands) compared against the P3.1 targets. If they diverge, adjust prior tightness and re-run. Log each iteration in the decision log; this is the MAS-style "IRF properties" step.
- [ ] **P4.6** Save posterior draws to `estimation/results/{run_id}/draws.parquet` along with config hashes and the data vintage.
- [ ] **P4.7** Marginal likelihood (modified harmonic mean) for comparing specification variants, e.g. ΔLZ_GAP vs LZ_GAP in the Phillips curve, or fixed vs time-varying weights.
- [ ] **P4.8** Stability: recursive estimates (expanding end date) and rolling estimates. Report parameter drift.

**Exit criteria:** chains converge; posterior IRFs lie within the target bands for every hard text target; results are reproducible from `run_id`.

---

## Phase 5 — Outputs: links and calculations

**Goal:** turn the estimated model into the quantities used for analysis. Each output below lists its calculation chain.

### 5A. History (Kalman smoother)

- [ ] **P5.1** Unobservables at posterior mode and across posterior draws, with bands: `LGDP_BAR`, `Y` (output gap), `G`, `UNR_BAR`, `UNR_GAP`, `RR_BAR`, `LS_BAR`, `LZ_BAR`, `LS_GAP`, `LZ_GAP`, `CSI_BAR`, `CSI_GAP`, `E_CSI`.
  - Chain: panel.parquet → state space at θ → RTS smoother → states → (posterior draws) → percentiles
- [ ] **P5.2** Smoothed shocks (`RES_*` history) plus a normality / autocorrelation check for each.
- [ ] **P5.3** Historical shock decomposition of `Y`, `PIE4` and `DOT_LS` into contributions from: foreign demand, domestic demand, cost-push, monetary policy, risk premium, financial/credit, supply, initial conditions.
- [ ] **P5.4** Rule-implied policy: the S$NEER slope given by eq 17 with `RES_DOT_LS = 0` vs the actual slope, i.e. the history of "policy stance relative to the rule".

### 5B. Forecasts

- [ ] **P5.5** Unconditional baseline forecast (h = 12 quarters) from the last smoothed state.
- [ ] **P5.6** Conditional forecast on foreign paths built from **Bloomberg consensus** (D6):
  - Country consensus GDP growth and CPI forecasts (mostly calendar-year) → interpolate to quarterly paths (Denton / cubic-spline consistent with the annual totals) → bloc aggregates with P3.8 weights
  - Foreign output-gap path `YF` = forecast GDP level minus a trend extended at its latest growth rate (same filter as P3.9)
  - `PIEF` from aggregated CPI paths; `RR_US` from the US policy-rate consensus minus expected inflation
  - Fallback for countries without consensus coverage: AR projections, flagged in the output
  - Hard conditioning via shocks to the foreign AR processes, as GPM feeds the SMS in the original. Optional judgement tunes (e.g. a nowcast for the current quarter)
- [ ] **P5.7** Fan charts: simulate future shocks × posterior parameter draws → 30/60/90% bands.
- [ ] **P5.8** Conversions to headline numbers, in `analysis/outputs.py`:
  - Quarterly SAAR growth: `GROWTH = 4·ΔLGDP` (log approximation); exact form `100·(exp(ΔLGDP/100)^4 − 1)`
  - Year-on-year growth: `100·(exp((LGDP − LGDP(-4))/100) − 1)`
  - **Calendar-year GDP growth**: rebuild levels `exp(LGDP/100)`, sum the four quarters of each year, compute the % change. This is the number comparable with official annual forecasts
  - CPI inflation y-o-y and calendar-year average, computed the same way from `LCPI`. Note: the model's CPI is headline; MAS Core Inflation is not in the model
  - S$NEER policy slope (% p.a.): `DOT_LS`, and the equilibrium slope `DOT_LS_BAR`
  - Unemployment rate level: `UNR = UNR_BAR + UNR_GAP`

### 5C. Scenarios

- [ ] **P5.9** Scenario engine with a YAML spec: shock name or exogenous variable, path, anticipated/unanticipated, and policy endogenous/exogenous. Output = deviation from baseline for every variable, plus the P5.8 conversions.
- [ ] **P5.10** Standard scenario library:
  - Chart 6.1 foreign-demand shock (−1% for 4 quarters, then +0.25 pp per quarter back to 0) under both policy settings — the validation scenario
  - Policy slope change (±1 pp p.a. on `DOT_LS` for N quarters)
  - Risk-premium shock (`RES_RS_DIFF`)
  - Capital-requirement increase (`CAPREQ_BAR` +1 pp) — exercises the financial module (eqs 1, 15, 16)
  - Credit tightening (`E_CSI` > 0 for 4 quarters)
  - Foreign inflation / oil shock via `PIEF`
- [ ] **P5.11** Year-1 and year-2 summary table for each scenario in the format of MAS 2011 Table 2 (GDP, CPI, unemployment; % or pp deviation).

**Exit criteria:** the Chart 6.1 scenario reproduces the hard targets within tolerance; the forecast and fan chart run from a single command; every output is saved to `outputs/{run_id}/` as parquet with metadata.

---

## Phase 5B — Backtesting and forecast-error evaluation

**Goal:** measure how well the SMS forecasts, compared with simple benchmarks and with what forecasters actually expected at the time. The IRF checks in P3/P4 test whether the model *behaves* like MAS's; this phase tests whether it *forecasts* usefully. Lives in `backtest/` (package) and writes to `outputs/{run_id}/backtest/`.

### 5B-A. Design

- [ ] **P5B.1** Pseudo-out-of-sample, expanding window. At each forecast origin *t*:
  1. Truncate the panel at *t*.
  2. Re-estimate. Default: posterior mode re-estimated every origin. Full MCMC once a year (Q4 origins), reused for the next three origins' density forecasts.
  3. Run the Kalman filter to *t*.
  4. Forecast *h* = 1…8 quarters ahead.
  - Origins: quarterly from **2005Q1** (first full year of MAS SPF benchmarks) to the latest quarter with 8 quarters of outcomes, giving about 75 origins. A shorter run from 2010Q1 is the quick variant for development.
- [ ] **P5B.2** Data vintages: Bloomberg `PX_LAST` returns revised history, so this is **pseudo** real-time (revised data, but only data up to *t*).
  - State this limitation in every output.
  - Approximate publication lags at each origin: GDP and unemployment available to *t*−1, CPI to *t*, rates and NEER to *t*.
  - Optional later: a true real-time check on Singapore GDP using the advance-estimate history in `SGDSTOTQ`, if the vintage history is recoverable.
- [ ] **P5B.3** Three conditioning variants, run at every origin:
  - **(a) Unconditional** — foreign block follows its AR closure rules.
  - **(b) Ex-post conditional** — foreign paths set to their *actual* outcomes. Isolates domestic-model error from foreign-outlook error.
  - **(c) Real-time conditional** — foreign paths from the Bloomberg consensus available at *t* (the `ECGD/ECPI{cc} {yy}` history as of that date), exactly as the production forecast would run (P5.6).
  - Comparing (b) and (c) shows how much error comes from the foreign outlook.
- [ ] **P5B.4** Policy setting: endogenous (eq 17 active) by default. Also report a variant with the S$NEER path set to its actual outcome, to separate policy-rule error from the rest of the model.
- [ ] **P5B.5** COVID: report every metric for the full sample **and** excluding forecasts whose target falls in 2020Q1–2021Q4 (D5). GFC (2008Q3–2009Q4) is reported as a separate sub-period, not excluded.

### 5B-B. What is forecast and scored

- [ ] **P5B.6** Target variables, each at h = 1, 2, 4, 8 quarters plus calendar-year (current and next year):
  - Real GDP growth: q/q SAAR, y/y, calendar-year (P5.8 definitions)
  - CPI inflation: y/y and calendar-year
  - Unemployment rate (level)
  - 3M interbank rate (`RS`)
  - S$NEER slope (`DOT_LS`, % p.a.)
  - Outcomes = latest-vintage actuals from the panel.
- [ ] **P5B.7** Output-gap reliability (Orphanides–van Norden). Compare the real-time gap (filtered at origin *t*, end-point estimate) with the final gap (smoothed on the full sample). Report the revision mean, standard deviation, correlation, and sign-agreement rate, for the SMS gap and an HP-filter gap.

### 5B-C. Benchmarks

All benchmark forecasts use only information available at the origin. Their tickers are in `config/tickers.yaml` (`singapore.consensus`, `singapore.mas_spf`).

- [ ] **P5B.8** Statistical benchmarks: no-change random walk (level variables), AR(p) on growth/inflation with BIC lag choice re-estimated each origin, and the historical mean.
- [ ] **P5B.9** Survey benchmarks (calendar-year targets only):
  - **Bloomberg consensus** `ECGDSG/ECPISG {yy}`, taking the value as of each origin date.
  - **MAS SPF** median (`SGCFGDP`, `SGCFCPI`, `SGCFUNEM`; 2004Q3+). Match each survey round to the origin quarter.
  - Surveys have a timing advantage (they see monthly data within the quarter). Note this whenever the SMS is compared with them.
- [ ] **P5B.10** Optional: a hand-entered table of MAS official forecast ranges from past Monetary Policy Statements (`config/mas_official_forecasts.yaml`, midpoint used). Low priority.

### 5B-D. Error metrics and tests

For every variable × horizon × conditioning variant × sub-period, computed in `backtest/metrics.py`:

- [ ] **P5B.11** Point accuracy:
  - **Mean error (bias)** = mean(actual − forecast), with a HAC (Newey–West, lag *h*−1) t-test of bias = 0
  - Mean absolute error, root mean squared error
  - Theil's U = RMSE(SMS) / RMSE(random walk)
  - Relative RMSE against each benchmark
- [ ] **P5B.12** Forecast comparison: Diebold–Mariano tests against each benchmark, with the Harvey–Leybourne–Newbold small-sample correction (squared and absolute loss).
- [ ] **P5B.13** Forecast efficiency: Mincer–Zarnowitz regression `actual = a + b·forecast + e` (H0: a = 0, b = 1, HAC errors), and an error-autocorrelation check for h = 1.
- [ ] **P5B.14** Direction: hit rate for the sign of the change (GDP growth and inflation up/down vs previous period) and for turning points around the GFC and COVID.
- [ ] **P5B.15** Density forecasts (from the P5.7 fan-chart machinery):
  - Empirical coverage of the 68% and 90% bands vs nominal
  - PIT histogram and uniformity test (Berkowitz / Knüppel)
  - CRPS and log predictive score
- [ ] **P5B.16** Rolling diagnostics: 12-origin rolling RMSE and bias for GDP and CPI, to show whether performance has drifted (links to P4.8 parameter stability).
- [ ] **P5B.17** Error decomposition: for GDP and CPI, split total error in variant (c) into the foreign-outlook part (c − b) and the domestic-model part (b − actual). Also run a historical shock decomposition (P5.3) of the forecast errors for the largest misses.

### 5B-E. Outputs and acceptance

- [ ] **P5B.18** Save every origin's forecasts, actuals and errors in long form to `outputs/{run_id}/backtest/forecasts.parquet`. Columns: origin, target, h, variant, model, forecast, actual, plus density quantiles. Metrics tables go to `metrics.parquet`.
- [ ] **P5B.19** Backtest charts for the report (P6.9):
  - RMSE and bias by horizon, SMS vs benchmarks
  - Forecast-vs-actual fan of all origins ("hedgehog" chart) for GDP and CPI
  - Rolling RMSE
  - PIT histograms and band coverage
  - Real-time vs final output gap
- [ ] **P5B.20** Single command: `python run_sms.py backtest [--start 2005Q1] [--variants a,b,c] [--quick]`. Cache per-origin estimates so re-runs only compute new origins.
- [ ] **P5B.21** Acceptance criteria. These are targets, not hard gates; record any misses and their explanation in the decision log:
  - **Bias:** for GDP growth and CPI inflation, no statistically significant bias at h ≤ 4 (5% level, ex-COVID sample).
  - **vs simple benchmarks:** Theil's U < 1 for CPI at all horizons and for GDP at h ≥ 2. Relative RMSE vs AR ≤ 1.0 at h ≤ 4.
  - **vs surveys:** calendar-year RMSE within ~20% of the Bloomberg consensus and MAS SPF. Not expected to beat them, given their timing advantage.
  - **Bands:** 68% and 90% band coverage within ±10 pp of nominal.

**Exit criteria:** backtest runs end to end for all three conditioning variants from a single command; metrics, tests and charts are in the report; acceptance results are recorded in the decision log.

---

## Phase 6 — Charting and HTML report

Output format is a **static HTML report per run** (D7) — no live app. Interactive scenarios are run from the command line or notebooks and then re-rendered into the report.

### 6A. Charts (matplotlib, publication style)

- [x] **P6.1** Output format decided: static HTML report (D7). Charts in matplotlib; optionally Plotly for hover-enabled versions embedded as self-contained HTML.
- [ ] **P6.2** `analysis/plots.py`: shared style (fonts, colours, 2×2 panel layout like the MAS charts, "difference from baseline" vs "% deviation" axis labels).
- [ ] **P6.3** Replication charts: Charts 5.1–5.6 and 6.1 with the **digitised MAS line overlaid** (dashed) on the replicated IRF and its posterior band. This is the main validation visual.
- [ ] **P6.4** History charts: output gap with bands; potential growth; NAIRU vs actual unemployment; r* vs the real rate; S$NEER vs its trend and the rule-implied path; CSI vs its trend.
- [ ] **P6.5** Historical decomposition stacked bars for `Y` and `PIE4` (P5.3).
- [ ] **P6.6** Forecast fan charts for GDP growth, CPI inflation, unemployment and the S$NEER slope.
- [ ] **P6.7** Estimation diagnostics: prior vs posterior densities, trace plots, and recursive-estimate drift.
- [ ] **P6.8** A one-command run report: `outputs/{run_id}/report.html` with all of the above, the data vintage, `run_id` and config hashes.

### 6B. HTML report structure

- [ ] **P6.9** Report sections (one self-contained HTML file, with a table of contents):
  1. **Overview** — latest output gap, inflation, policy stance vs rule, headline forecast table
  2. **History** — unobservables with bands; historical decompositions
  3. **Forecast** — fan charts; quarterly and calendar-year tables; foreign outlook used (consensus vintage, fallbacks flagged)
  4. **Scenarios** — every scenario run in this `run_id`, both policy settings, plus a Table-2-style summary
  5. **IRFs** — all six replication charts, replicated vs MAS-digitised
  6. **Backtest** — P5B.19 charts, metrics tables by variable × horizon × variant, benchmark comparison, acceptance results (P5B.21)
  7. **Model & data** — parameter table (prior / posterior), MCMC diagnostics, data QA, lineage, decision log
- [ ] **P6.10** The report builder reads **only** from `outputs/{run_id}/` (model outputs), never from raw Bloomberg pulls. Chart data shown is model output; raw Bloomberg series appear only as charts (no data tables), and the report is for internal use (see [Bloomberg licensing](#bloomberg-licensing)).
- [ ] **P6.11** Export alongside the report: charts (PNG/SVG) and tables (CSV/XLSX) for briefing notes.
- [ ] **P6.12** Scenario CLI: `python run_sms.py scenario config/scenarios/<name>.yaml` runs a scenario and regenerates the report's Scenarios section.

**Exit criteria:** the report generates from a single command and opens offline in a browser; replication charts show replicated and MAS lines together.

---

## Phase 7 — Testing, validation and documentation (runs throughout)

- [~] **P7.1** Session 3: steady-state residuals, identities along IRFs and smoothed paths, BK on known cases, Kalman vs `statsmodels` done; P1.13 transformations done in Phase 1; P5.8 conversions pending. Original task: Unit tests: steady-state residuals, identities hold in simulated paths, BK on known cases, Kalman vs `statsmodels`, the transformations in P1.13, and the growth conversions in P5.8.
- [ ] **P7.2** Regression tests: IRFs at a frozen parameter vector match stored values (to 1e-8).
- [~] **P7.3** Session 3: `analysis/verification.py` encodes the IRF benchmark table and the return-to-baseline / BK checks, printed by `run_sms.py irf`; text targets, Chart 6.1, MCMC and backtest checks pending. Original task: Validation checklist in `run_sms.py`, which prints pass/fail for:
  - Every qualitative IRF property in the README benchmark table
  - Hard text targets within tolerance (P3.2)
  - Chart 6.1 targets under both policy settings
  - BK at the posterior mode; all IRFs back to baseline within 40 quarters
  - MCMC convergence (R-hat, ESS)
  - Backtest acceptance criteria (P5B.21), when a backtest has been run
- [ ] **P7.4** CI (GitHub Actions) running tests in synthetic-data mode. No Bloomberg in CI.
- [ ] **P7.5** Keep the README in sync: the "Status" note, Quick Start, and any changes to the specification resolutions.
- [ ] **P7.6** Final replication note (`docs/replication_note.md`): what matches, what doesn't, parameter table, deviations from MAS, known limitations.

---

## Cross-cutting constraints

### Bloomberg licensing
Bloomberg Terminal data is licensed for the user's own use; redistribution is restricted. Hence:
- Raw and processed Bloomberg data are never committed or published (already git-ignored).
- The HTML report is for internal use and shows **model outputs**; check the Bloomberg data-licence terms before circulating it beyond your team.
- The synthetic-data mode (P0.7) is what CI and external collaborators use.

### Reproducibility
Every run records the data vintage, config file hashes, git commit and random seeds in `outputs/{run_id}/meta.json`.

### Known limitations to carry through
- `PX_LAST` gives revised data, so the real-time output gap can't be replicated exactly.
- The S$NEER is a proxy (P1.12), so the policy-rule fit depends on proxy quality.
- GPM7 isn't available; foreign gaps are our own estimates (P3.9).
- The CSI construction is undocumented; ours is an approximation.

---

## Open questions

| # | Question | Needed by | Status |
|---|----------|-----------|--------|
| Q1 | Output format and hosting | P6.1 | Resolved → D7 |
| Q2 | S$NEER source | P1.4 | Resolved → D2 |
| Q3 | Foreign outlook source for conditional forecasts | P5.6 | Resolved → D6 |
| Q4 | COVID handling in the current-use sample | P3.6 | Resolved → D5 |
| Q5 | CSI construction | P1.4 | Resolved → D3 |
| Q6 | GPM7 bloc membership of EA7 / LA7 / RC7 | P3.7 | Resolved 2026-10-28 → GPM6 (WP/13/87) with China split out (WP/13/256); RC7 = AU, CA, GB (`config/blocs.yaml`) |
| Q7 | Does `blpapi` publish a Python 3.13 wheel? If not, revisit D4 | P0.2 | Resolved — 3.26.x ships `py3-none-win_amd64` wheels; installed and tested |
| Q8 | Source for the expected US policy-rate path, since `ECPOUS {yy}` has no data: find the field that carries it, or use fed funds futures / OIS | P5.6 | Resolved 2026-10-28 → fed funds futures (`FF1`…`FF12 Comdty`), implemented in P5.6 |
| Q9 | X-13 hangs on some NSA CPI series (Hong Kong > 23 min, Indonesia > 60 s): per-call time limit with STL fallback (recorded per series), or restricted X-13 settings for those series | P1.13 | Resolved 2026-10-27 → 300 s limit + STL fallback (hang not reproduced: all series finish, slowest 74 s) |
| Q10 | CSI definition: the D3 blend does not tighten in 1998 or 2001 (posted-rate spread is sticky and moves with rate cuts; NIM is negatively correlated with it). Keep D3, or redefine (e.g. a market-based lending spread)? | P4 | Decided 2026-10-28 → keep D3 through Phases 2–3; before P4 compare with a market-based lending spread (evidence in `outputs/data_qa.html`) |
| Q11 | Steady state with trend REER appreciation: with `dot_lz_ss ≠ 0`, eq 18 gives `RR_ss = rr_bar_ss − dot_lz_ss`, so eq 10 needs `LZ_GAP_ss = β3·dot_lz_ss/β4 ≠ 0` (gaps not zero; README check `RR = rr_bar_ss` fails). Keep `dot_lz_ss = 0`, accept a non-zero steady-state gap, or add `DOT_LZ_BAR` to eq 18's risk premium? | P3.5 | Resolved 2026-10-28 → keep `dot_lz_ss = 0` (data intervals cover 0); `SMSParams` still rejects non-zero values |
| Q12 | Chart 5.3(c)/5.4(c) units: DOT_LS (% p.a.) or the non-annualised q/q change? | P3.10 | Evidence 2026-11-16: DOT_LS/4 fits better in every combination (J 5,513 vs 15,165; 2014-only 763 vs 10,476); to adopt once P3.10 passes; 2026-12-19: the accepted P3.10 fit (and P3.11–P3.12) uses unanticipated / DOT_LS/4, the best reading again (J 528 vs ≥ 3,957) |
| Q13 | Chart 6.1 GDPF path anticipated or not? | P3.10 | Evidence 2026-11-16: unanticipated fits better under both readings (5,513 vs 12,937; 15,165 vs 21,175); to adopt once P3.10 passes; 2026-12-19: the accepted P3.10 fit (and P3.11–P3.12) uses unanticipated / DOT_LS/4, the best reading again (J 528 vs ≥ 3,957) |
| Q14 | HAC intervals undercover for RR_US_BAR and θ3 (~60–70% for nominal 90% in simulation): widen their P3.5 ranges when setting priors? | P3.15 | Decided 2026-12-19 → half-widths × 1.5 (`WIDEN` in `estimation/steady_states.py`) |
| Q15 | P3.10 misses 9 of 11 hard 2014 text targets under the decided weights (best J 5,513; 7 of 11 on 2014 targets alone, J 763). Causes: 2011 two-decimal targets outweigh the 2014 one-decimal ones even at variance × 4; structurally the model's exogenous GDP response is too deep on impact relative to its peak, policy cushions GDP too little, and CPI troughs at h = 3 not 4. Options: change the 2011 weighting (e.g. drop Table 2 from J, or one common band), widen bands, free more parameters (ρ_yf, fixed σ's), or revisit the YF-path mapping. Session-6 round: with 2011 at the 2014 band and ρ_yf free, 8 of 11 met (J 528); remaining misses GDP year-1 (−1.51 vs −1.6), CPI year-1 (−0.97 vs −0.9), CPI trough timing (h = 3 vs 4; source near-tie of 0.016) | P3.10 | Decided 2026-12-19 → 2011 magnitudes at the 2014 one-decimal band (variance × 4 kept), ρ_yf matched in the unanticipated readings; 8 of 11 hard targets, 3 near-misses documented |
| Q16 | The matched-parameter list (τ, β1–β5, λ1–λ5, γ1–γ4, κ, ψ1, α1, α2 + 6 σ) has 25 entries; the decision says 24 | P3.10 | Resolved 2026-11-16 → 25 (user confirmed) |

---

## Decision log

Add one row per decision, newest at the bottom.

| Date | ID | Decision | Rationale |
|------|----|----------|-----------|
| 2026-10-27 | Spec | Follow Appendix B of the 2014 Technical Overview where it conflicts with the main text; resolutions listed in README | Appendix is the complete equation listing; main text has symbol clashes |
| 2026-10-27 | D1 | No internal MAS materials; build from the two public PDFs plus Bloomberg (including Bloomberg proxies) and other public data | User has public-document access only — Phase 3 reverse-engineering is required |
| 2026-10-27 | D2 | S$NEER = BIS broad NEER for Singapore | Published, documented, monthly; Bloomberg proxies used only as cross-checks |
| 2026-10-27 | D3 | CSI = blend of z-scored loan–deposit spread and local banks' NIM | Closest to the source description of the CSI |
| 2026-10-27 | D4 | Re-pin dependencies for Python 3.13 rather than install 3.12 | User preference; 3.13 already installed (verify blpapi wheel, Q7) |
| 2026-10-27 | D5 | COVID handled by scaling shock variances (Lenza–Primiceri) | Keeps the data while stopping 2020–21 dominating estimates |
| 2026-10-27 | D6 | Foreign outlook from Bloomberg consensus forecasts (ECFC) | Available on the Terminal, updated frequently; AR fallback for uncovered countries |
| 2026-10-27 | D7 | Output = static HTML report per run, no live dashboard | Simplest to share internally; avoids hosting and licensing questions |
| 2026-10-27 | P1.4–P1.6 | `config/tickers.yaml` is the sole ticker source; 168 tickers verified against the Terminal (first written as 164, a miscount; 187 after the `neer_bilateral` additions) | One place to audit and change data sources; every series checked to resolve and return history |
| 2026-10-27 | P1.5 | Foreign CPI primary = IMF IFS `{code}6639` series (national series as cross-checks); euro area, China and Taiwan use national series | IFS gives one consistent, long (1980+) definition per country; national indices often rebase or start late |
| 2026-10-27 | P1.5 | Foreign GDP from national SA levels (or chained q/q growth); Bloomberg Economics `EHGQ*` series rejected | `EHGQ*` tickers resolve but return no data for this login |
| 2026-10-27 | P1.4 | Bank NIM field = `T12_NET_INT_MARGIN`; RS before 1999Q3 back-cast with IMF interbank rate; NEER before 1994 with IMF NEER | Longest consistent coverage for all three banks; extends the sample start limited by SIBOR and BIS NEER |
| 2026-10-27 | P5B | Backtest = expanding-window pseudo-out-of-sample from 2005Q1, three conditioning variants (unconditional / ex-post foreign / real-time consensus foreign), benchmarks = random walk, AR, Bloomberg consensus as of each origin, MAS SPF | Separates domestic-model error from foreign-outlook error; survey benchmarks are information-matched because Bloomberg keeps each target-year consensus history |
| 2026-10-27 | P3 | Prior construction = IRF matching to digitised MAS charts → literature priors for unidentified parameters → Bayesian estimation on data | MAS publishes model responses but no parameters; this mirrors their stated practice of tuning priors via IRF properties |
| 2026-10-27 | P0.2 | `requirements.txt` = exact pins of top-level packages only (transitives resolved by pip); `blpapi` kept out of it and installed from Bloomberg's index | User choice. Short, readable list that is easy to re-pin; synthetic mode and CI need no `blpapi`, and keeping Bloomberg's index out of the requirements file avoids mixing package indexes |
| 2026-10-27 | P0.2 | `arviz` pinned at 1.3.0, the restructured 1.x API (`arviz_base` / `arviz_stats` / `arviz_plots`) | Latest release with 3.13 wheels; P4.4 diagnostics must be written against the 1.x API, not 0.x examples |
| 2026-10-27 | P0.4 | `pyproject.toml` + `requirements.txt`: pyproject holds metadata, ruff/pytest config and optional extras (`fast`, `pdf`), and reads its dependencies from `requirements.txt` | User choice. One config file; pins live in one place. Ruff: line length 110 (existing code reached 108), rules E, W, F, I, B, UP, NPY |
| 2026-10-27 | P0.5 | `tasks.py` (plain Python) wrapping `run_sms.py`; pipeline steps are `run_sms.py` positional steps (no step = all). No Makefile | User choice. `make` is not installed on this Windows machine; matches the `run_sms.py` commands in P5B.20 and P6.12 |
| 2026-10-27 | P0.7 | Synthetic mode = seeded AR(1)/random-walk panel, turned on by `--synthetic` or `SMS_SYNTHETIC=1`; Bloomberg sessions refused in that mode; tests default to it, and live tests use the `bloomberg` pytest marker (`SMS_SYNTHETIC=0 pytest -m bloomberg`) | User choice. Pipeline and CI run without a Terminal, and nothing can reach Bloomberg by accident. To be replaced by model-simulated data after Phase 2 |
| 2026-10-27 | P0.7 | Panel contract (`data/panel.py`): quarterly `PeriodIndex` named `quarter`; columns `LGDP, UNR, LCPI, RS, LS, CSI, YF, LCPIF, RR_US, RR_US_BAR, CAPREQ_BAR` in README units | The synthetic and real panels must be interchangeable; P1.13 must produce this shape |
| 2026-10-27 | P0.3 | Config stubs created with planned shapes; `calibration.yaml` seeded with the README's assumed steady states (`RR_US_BAR_SS`, θ3, θ4 left null); `outputs/` ignored except `.gitkeep`; `notebooks/` and `docs/` deferred | Gives later tasks a fixed place to write to without inventing values |
| 2026-10-27 | P1.6b | Registry flattening defaults: missing `role` → `primary`, missing `status` → `verified`, missing `field` → `meta.default_field`; foreign rows get `var` = `Y_{cc}` (GDP) / `LCPI_{cc}` (CPI), following `Y_US` / `LCPI_US` | Rows such as `SEMCUSA` carry no role while their `SEMCEU` sibling is marked `crosscheck`; one naming scheme for all country series |
| 2026-10-27 | P1.6b | `collect_data.py` pulls at **native frequency** (daily / monthly / quarterly, calendar-aligned) from 1980; quarterly aggregation (averages for rates and indices, sums for flows) is left to P1.13 | User choice. Bloomberg's QUARTERLY periodicity returns end-of-quarter values, which are wrong for CPI, interest rates and trade flows |
| 2026-10-27 | P1.6b | Consensus tickers pulled for the current and next calendar year only, sampled at month-ends; backtest history (2005+) deferred to P5B | User choice. About 90 tickers instead of about 1,000; keeps the pull well inside the Terminal's API data limits |
| 2026-10-27 | P1.6b | One `bdh` request per (ticker, field, frequency), each with its own retry-protected session; trade rows default to monthly | Editing one registry entry re-pulls only that series; one bad ticker can't fail a batch; the registry's trade section is documented as all monthly |
| 2026-10-27 | P1.6b | Re-verification rules: an unresolved ticker, failed/empty pull, changed start or earlier end is a problem; a later end is only reported. Five spans corrected in the registry after the first full run | The registry `span` must describe the data actually available; new data arriving is expected and not a problem |
| 2026-10-27 | P1.3 | Vintage reads use as-of semantics (newest cached copy ≤ the vintage date; `end=None` → the vintage date) and are cache-only | Reproduces exactly what a pipeline run on that date saw, and a vintage read can never silently fetch newer data |
| 2026-10-27 | P1.7 | `CAPREQ_BAR` = minimum Tier 1 CAR **plus** the capital conservation buffer (phased in 2016–19, 10.5% from 2019); minimum-only kept as a robustness variant; countercyclical buffer excluded | User choice: the buffer is the effective constraint, since dipping into it restricts distributions |
| 2026-10-27 | P1.7 | `CAPREQ_BAR` undefined before 1992; quarterly value = requirement in force on the quarter's last day | User choice: no public source before 1992, and the sample starts in the mid-1990s (P3.6); quarter-end matches how the step dates (e.g. 30 Sep 2000, 30 Jun 2004) are announced |
| 2026-10-27 | P1.6a / P1.13a | CSI = mean of the z-scored components available each quarter: loan–deposit spread only before 2003, spread + NIM 2003–2021Q2, NIM only from 2021Q3 | User choice. No Singapore lending rate exists on Bloomberg after 2021Q2; treats both ends of the sample the same way with no new data source |
| 2026-10-27 | P1.11 | RS splice: SORA (after SIBOR ends) and the IMF rate (before 1999Q3) are each shifted by their average gap to 3M SIBOR over the overlap | User choice. One data-driven method for both ends; the IMF rate behaves like an overnight rate (~0.25 pp below SIBOR) |
| 2026-10-27 | P1.10 | Seasonal adjustment by X-13ARIMA-SEATS (statsmodels + Census `x13as.exe` in a git-ignored `tools/`), STL as fallback when the binary is absent | User choice. Statistical-agency standard; handles outliers and trading days |
| 2026-10-27 | P1.13 | Provisional `YF` / `LCPIF` until P3.7–P3.9: country-level (not bloc) aggregation; `YF` = total-export-share-weighted HP(1600) gaps of 100·ln SA real GDP, `LCPIF` = import-share-weighted chain-linked CPI; weights = 2003–2025 average shares, renormalised over countries with data; flagged provisional in the lineage | User choice. Lets the pipeline run end to end on real data now; Phase 3 replaces both |
| 2026-10-27 | P1.13a | CSI z-scores computed over each component's full available sample for now; the window is a parameter for P3.6 | User choice. Avoids guessing the estimation sample before P3.6 |
| 2026-10-27 | P1.13 | Registry: the two legs of `RR_US` get their own vars — `RS_US` (USGG3M, FDTR) and `PIE_EXP_US` (CONSPXMD, CIEFMICH); `RR_US = RS_US − PIE_EXP_US` | Code must find each leg from the registry without hard-coding tickers |
| 2026-10-27 | P1.12 | S$NEER episode check: a new episode starts at each slope change or re-centre; trend = OLS slope of 100·ln NEER within the episode (boundary months dropped, ≥ 6 months); "zero" agrees if \|slope\| < 2% p.a.; simple TWI uses fixed 2003–25 total-trade weights, chain-linked; `SGDPEN` excluded (history from 2025) | The band allows roughly ±2% around its path; short episodes give no reliable trend; chain-linking lets currencies enter mid-sample |
| 2026-10-27 | P1.12 | MAS decision history compiled by a research subagent from MAS primary sources, then spot-checked against three statements before use; pre-2001 entries kept with their low/medium confidence flags | MAS published no statements before Feb 2001; the flags keep weak entries visible |
| 2026-10-27 | P1.1 | Session-drop retry: 3 attempts with 2 s then 4 s backoff, only for dropped/timed-out/unstartable sessions; never for security or field errors, service-open failures, synthetic-mode refusals, or caller-supplied sessions | Transient Terminal disconnects recover automatically; entitlement and ticker errors fail fast; a caller's session can't be reopened from inside the request function |
| 2026-10-27 | Q9 | Each X-13 call has a 300 s time limit; on expiry `x13as.exe` is killed and the series falls back to STL, recorded as `stl (x13 timed out)`; X-13 errors fall back as `stl (x13 error)`. X-13 settings unchanged; each call runs in its own temp directory | User choice. The reported hang was not reproducible (slowest series 74 s), so this is a safety net; statsmodels waits with no limit and left the child running when Python was killed |
| 2026-10-27 | P1.13a | Bank NIM: `T12_NET_INT_MARGIN` up to the end of its last run of ≥ 4 consecutive quarters, then `IS_NET_INT_MARGIN_COMP_BASIS` (registry role `post`) level-shifted by its mean gap over the overlap, per bank | User choice. T12 is reported only half-yearly from 2020; the company-basis series is quarterly from 2013 |
| 2026-10-27 | P1.13a / Q10 | CSI keeps the D3 blend; the spread-only and NIM-only segments are level-matched to the blend over the 4 quarters of the both-component period nearest them. The failed 1998/2001 stress check is recorded and the CSI definition reopened as Q10 (before P4) | User choice. Removes the 1.5 pp composition step at 2021Q3 without changing D3 before more evidence |
| 2026-10-27 | P1.13 | `LS` back-cast: the IMF NEER is ratio-matched to the BIS NEER over the first 4 overlap quarters (1994), not the whole 1994–2026 overlap (`splice(..., join=4)`). RS keeps the full-overlap rule (P1.11) | User choice. The two indices drift apart over 30 years; the full-overlap ratio left a −4.3 pp step at 1994Q1. RS's joins were already smooth |
| 2026-10-27 | P1.13 | India GDP: the base-year break in `INBGGDRQ` at 2022Q2 (registry key `break`) is bridged by rescaling earlier levels so growth over 2022Q2–2023Q1 matches the published y/y series `INBGDRQY` (geometric mean of the 4 implied factors: ×1.618) | User choice. Bloomberg joins the 2011-12 and 2022-23 bases without a link; the 2022Q2 jump (+49%) distorted India's gap and YF |
| 2026-10-27 | P1.13 | Taiwan GDP primary = `TWRGSARP` (SA chained-volume level); `TWRGSAAR` demoted to crosscheck; `TWGDCONY` (y/y) added as crosscheck | User choice. The chained SAAR series missed official annual growth (2008 −2.0% vs +0.7%; 2010 8.3% vs 10.3%); `TWRGSARP` reproduces it |
| 2026-10-27 | P1.13 | Indonesia GDP left as built (y/y chained from a flat anchor year), flagged in lineage and `known_gaps` | User choice. YF is provisional until P3.9 |
| 2026-10-27 | P1.13 | Provisional `YF` / `LCPIF` keep quarters only where countries covering ≥ 50% of the trade weight have data (YF from 1995Q1); `LCPIF` refuses to chain across a coverage gap | Records the rule already in the code (`MIN_WEIGHT`), which was missing from the log |
| 2026-10-27 | P1.10 | `sa_candidates()` = primary NSA GDP/CPI series, i.e. exactly the 21 series P1.13 adjusts (growth-rate forms after chaining); unused history series excluded | Keeps the timing list and the build consistent |
| 2026-10-27 | P1.11 | `to_quarterly`: a daily series' final quarter is dropped when its last observation is more than 7 days before the quarter end | The month-only check kept partial quarters for daily data ending mid-way through a quarter's last month |
| 2026-10-27 | P1.14 | QA anomaly = \|z\| > 4 on the quarterly change (annualised for 100·ln levels; on the level for output gaps); each is matched to a dated explanation in `KNOWN_EVENTS` (`data/qa_report.py`); unmatched ones are reported as unexplained | Makes "no unexplained anomalies" (Phase 1 exit) checkable and repeatable on every refresh |
| 2026-10-28 | Q10 | Keep the D3 CSI blend through Phases 2–3; before P4, search the Terminal for a market-based lending spread (e.g. SGD corporate bond spreads) and compare it with D3 on the 1998 / 2001 / 2008–09 stress check before estimation | User choice. The CSI only matters once estimation starts; the comparison needs a candidate series first |
| 2026-10-28 | Q8 | Expected US policy-rate path for P5.6 = fed funds futures (generic `FF1`…`FF12 Comdty`), read as of each forecast date | User choice. Long history and as-of values, so backtest variant (c) uses what was known at each origin; `ECPOUS` has no data |
| 2026-10-28 | P3.8 | NODX weights: NODX shares where available; Philippines and Australia NODX imputed as total exports × the average NODX / total-exports ratio of the other partners (India's NODX covers the replication sample) | User choice. Keeps every partner in `ω_i` on a domestic-exports basis without dropping ~6% of trade |
| 2026-10-28 | P1.7 | `CAPREQ_BAR` post-2019 minima reconfirmed (CET1 6.5 / Tier 1 8.0 / Total 10.0%, CCB 2.5%, no D-SIB buffer) from DBS's 30 Jun 2026 Pillar 3 disclosure on the Notice 637 Annex 11A template; no data change | Closes the P1.7 note; the 2024–26 Notice versions changed risk-weighting, the countercyclical-buffer calculation and AT1/Tier 2 instruments, not the minima |
| 2026-10-28 | Phase 2 | Phase 2 work on branch `phase-2/model-core` off `setup/phase-0` (`813b803`); uncommitted until the user asks | User choice |
| 2026-10-28 | P2.11 | Placeholder parameters live in `config/placeholder_params.yaml` (value + source per entry); `SMSParams.load()` takes steady states from `calibration.yaml` and fills its nulls (`RR_US_BAR_SS` = 0.5, θ3 = 2.0, θ4 = 10.5) from the placeholder file. Sources: GPM (Carabenciov et al. 2008, 2013), Berg–Karam–Laxton (2006), Parrado (2004), BCBS LEI (2010) for μ and θ2 | User choice. Keeps guesses apart from data-calibrated steady states (P3.5) and priors (P3); the file is in the run's config hashes |
| 2026-10-28 | P2.11 | Placeholder values tuned away from the cited starting values (marked `TUNED` in the YAML): λ1 0.35→0.83, λ2 0.10→0.36, λ3 0.20→0.46, β1 0.75→0.44, β2 0.10→0.33, β3 0.10→0.08, β4 0.15→0.27, γ1 0.70→0.18, γ2 1.5→1.1, γ3 0.10→0.91, γ4 0.5→0.36, κ 0.5→0.54, ψ1 0.6→0.42, α3 = α4 = ψ2 0.1→0.2 | Starting values were explosive (complex root pair of modulus ≈ 1.03 from the UIP-set real-rate loop) and missed Chart 5.2's timing; chosen from a random search over GPM-plausible ranges as a set passing BK under both policies, all 23 benchmark statements and return-to-baseline. Within the approved "tuned only as far as needed" scope; P3 replaces them |
| 2026-10-28 | Q11 | `dot_lz_ss` must be 0 (`SMSParams` raises otherwise) until Q11 is resolved; new row in the README inconsistencies table | User choice. Current calibration already has 0; avoids a silent non-zero steady-state gap |
| 2026-10-28 | P2.1 | ω (eq 12) placeholder −0.1 (countercyclical spreads); sign left free for the P3 priors. CSI_GAP feeds nothing back, so ω only affects CSI | User choice. PDF wording ("move in line with the future output gap" / "tightened … as a result of future economic conditions") fits either sign |
| 2026-10-28 | P2.6 | Foreign closures (GPM-style gap/trend split): `YF = ρ_YF·YF(-1) + RES_YF`; `RR_US_BAR = ρ·RR_US_BAR_SS + (1−ρ)·RR_US_BAR(-1) + RES_RR_US_BAR` (eq 5 form); `RR_US − RR_US_BAR` AR(1) with `RES_RR_US`; LCPIF keeps the README closure. 21 shocks in total; IRF engine reports the 18 `RES_*` by default | User choice |
| 2026-10-28 | P2.1 | PIETAR and PIETARF kept as model variables pinned to their steady states (Appendix B lists them as equations), giving exactly 37 core equations | Fidelity to the source listing; they are constants in deviation form |
| 2026-10-28 | P2.7 | Exact diffuse initialisation (Durbin–Koopman, univariate treatment); P∞ spans T's unit-root Schur block, P* from a Lyapunov solve on the stable block; diffuse log-likelihood as statsmodels (−½·log 2πF∞ for informative diffuse steps) | User choice. No arbitrary κ; accurate with no measurement error |
| 2026-10-28 | P2.7 | Smoother = Durbin–Koopman backward recursions (with the exact-diffuse extension) instead of literal RTS | User choice. Identical smoothed moments to RTS, no inversion of the singular predicted covariances; matches statsmodels |
| 2026-10-28 | P2.10 | Anticipated paths by news-shock expansion `Σ Φ^j R e_{t+j}` from the Klein solution; exogenised paths solved for the shock sequence; stacked-time solve used only as a test cross-check | User choice. Exact for the linear model, fast, reusable for conditional forecasts (P5.6) |
| 2026-10-28 | P2.9 | `policy="exogenous"` = a second solved model with eq 17 replaced by `DOT_LS = DOT_LS_BAR_ss + RES_DOT_LS` | User choice. Works for IRFs and simulations alike; equals an anticipated RES_DOT_LS path that holds LS (tested) |
| 2026-10-28 | P0.7 | Synthetic panel = one draw from the solved model at the placeholder parameters (levels anchored to GDP ≈ S$60bn/quarter and price indices ≈ 100, 20-quarter burn-in; CAPREQ_BAR step 6.0 → 6.5 in 2013Q1 as a single RES_CAPREQ_BAR shock); AR(1) generator removed; panel contract unchanged | User choice. Lets later phases test state and parameter recovery against known truth |
| 2026-10-28 | P2.4 | Levels solved as deviations from the analytic steady-state path; levels constant `c = x̄_1 − T x̄_0` | Klein works on deviations; the constant reproduces the balanced-growth path exactly (tested) |
| 2026-10-28 | P2.11 | Return-to-baseline check: at h = 40 every stationary response within 5% of its peak; levels settle (permanent shocks) or return; RES_CSI_BAR and RES_CAPREQ_BAR checked at h = 80 (eq 1's drag lasts exactly 40 quarters); under exogenous policy LS_GAP is non-stationary and RES_DOT_LS permanent. Benchmark statements encoded as sign/shape tests (`analysis/verification.py`), h = 0 = impact quarter | Makes the README's qualitative table and sanity checks testable; the exceptions follow from the model's structure |
| 2026-10-28 | P3.0 | New first Phase 3 task: steady states computed from the loaded panel (expanding window by default, HAC intervals, `as_of` cut-off, history for backfill) and used ahead of `calibration.yaml`; behavioural parameters float later through estimation (P4, P4.8, P5B.1) | User choice. Placeholder steady states differ visibly from the data (1995–2026: growth 4.8% vs 2.5%, unemployment 2.4% vs 3.0%, REER trend +0.39% p.a.); values should follow the data vintage. True point-in-time is not available (revised `PX_LAST`, one vintage), so backfills are pseudo-real-time |
| 2026-10-28 | P3.0 | Steady-state default sample start = common sample (first quarter with every panel column; 1995Q1 on the real panel) | User choice. One window for all steady states; P3.6 passes explicit starts |
| 2026-10-28 | P3.0 | HAC intervals: Bartlett kernel with the Andrews (1991) AR(1) plug-in bandwidth (|rho| capped at 0.99, bandwidth <= n) | User choice. Widens with persistence (UNR ±0.29 vs ±0.19 with Newey–West's 4 lags). Simulation shows it still undercovers for RR_US_BAR and θ3 (~60–70% for nominal 90%) |
| 2026-10-28 | P3.0 | rr_bar_ss = mean of RS_t − PIE_{t+1} (the model's RR identity); the as_of quarter drops out | User choice. Keeps no look-ahead; differs from RS_t − PIE_t by ~0.01 pp |
| 2026-10-28 | P3.0 | Precedence: calibration.yaml override ({value, override: true}) > data-based value > calibration fallback (plain number) > placeholder file; PIETAR_SS 2.0 and dot_lz_ss 0 are overrides; θ3 needs ≥ 8 quarters at θ4, else the window mean | Plan P3.0 wiring; PIETAR_SS per plan (MAS has no formal target); 8 quarters = 2 years at the prevailing requirement |
| 2026-10-28 | P3.0 | PyMuPDF 2.0 (`pdf` extra) installed into .venv | User approval, for P3.1 |
| 2026-10-28 | P3.1 | Charts extracted from the PDF's vector paths (no manual digitising): y calibrated on tick marks, step = closest nice value (1, 2, 2.5, 4, 5, 8 × 10^k) reproducing every label under Excel rounding; h = point index (41 points) | Exact (precision 0.1–0.3% of axis range from the 600 dpi grid); every label is a check |
| 2026-10-28 | P3.1 | Chart 5.1(c) excluded from the targets (copy of Chart 5.2(c)); README inconsistencies table updated | User choice. Identical values; the LZ = LS + LCPI identity holds only with Chart 5.2's CPI |
| 2026-10-28 | P3.1 | Charts 5.3(c)/5.4(c) 'S$NEER Appreciation' mapped to DOT_LS (% p.a.); P3.10 also fits the DOT_LS/4 reading and reports which matches better | User choice. The documents don't state the unit |
| 2026-10-28 | P3.3 | 2011 targets = Table 2 + the 2011 text numbers; 2011 Chart 1 not extracted | User choice. Earlier model version; year averages carry most of its information |
| 2026-10-28 | P3.2 | Quarter wording read as simulation quarters: 'first quarter' h = 0, 'after two quarters' h = 1, 'fourth/fifth quarter' h = 3/4; year 1 = mean of h 0–3, year 2 = h 4–7 | Chart 6.1 confirms the 2014 timings (GDP min at h = 1, CPI min at h = 4) |
| 2026-10-28 | P3.4 | Bands: charts ±2.5% of the panel's axis range; text ± half the last printed digit; timing exact; σ = band/2 in W | User choice. Vector precision is far too tight to define an acceptable region |
| 2026-10-28 | P3.6 / Q11 | Replication sample 1995Q1–2013Q4; current-use 1995Q1–latest; COVID 2020Q1–2021Q4 (`config/samples.yaml`). Q11 resolved: dot_lz_ss = 0 | User choices. Common start, last full year before the Oct-2014 document, clean θ4 = 6.0; every dot_lz_ss interval covers 0 |
| 2026-10-28 | P3.6 | Break test = Bai–Perron least-squares mean breaks, number by BIC, 15% trimming, max 5 breaks | Robustness check only; BIC avoids the sup-F critical-value tables |
| 2026-10-28 | P3.7 | Blocs from GPM6 (WP/13/87 fn 6–8) with China split out (GPM7, WP/13/256); RC7 = AU, CA, GB only; Singapore excluded | User choice (registry countries, no new Bloomberg pulls); Q6 closed |
| 2026-10-28 | P3.8 | NODX imputation extended to every partner without full 2003–2013 NODX coverage (PH, AU, BR, CL, CO, MX, PE, CA, GB): total exports × the year's mean NODX/TX ratio of partners with both; NODX 'EU' × euro-area/EU total exports | User choice; extends the 2026-10-28 PH/AU rule. The NODX EU series includes the UK before 2020 |
| 2026-10-28 | P3.8 | Weight variants: ω = NODX (primary), total exports, OECD TiVA (Singapore value added in partner final demand, fetched from the OECD SDMX API); ξ = total imports (retained imports by partner unavailable). Fixed = mean 2003–2013 shares, time-varying = trailing 3-year means; acceptable range = min–max over variants | User choices (TiVA fetch approved). 2003–2013 = replication years with every partner reporting |
| 2026-10-28 | P3.9 | Bloc GDP and gaps aggregated with IMF WEO PPP shares (2003–2013 mean); bloc CPI with Singapore's import shares within the bloc | User choices. PPP weights for CPI put India at 41% of EA7 and raised PIETARF_SS to 3.29% (now 2.61%) |
| 2026-10-28 | P3.9 | Gap methods: HP 1600 (primary), one-sided HP (first 20 quarters dropped), WEO gaps (projection years dropped, mid-year linear interpolation; YF_weo uses HP where no WEO gap: CH, EA7, LA7); ≥ 50% coverage rule for blocs and YF | WEO publishes gaps only for US, euro area, JA, KR, AU, CA, GB |
| 2026-10-28 | P3.9 | China GDP and CPI back-cast with their registry y/y `history` rows (CNGDPYOY to 1991, CNCPIYOY to 1987) before the primary series start; generic rule for any y/y history row that starts earlier and is not a break bridge | The registry already marks them 'back-cast before 2011/2001'; without it the CH bloc gap starts in 2011 |
| 2026-10-28 | P3.9 | IMF WEO (SDMX) and OECD TiVA are cached like SingStat under data/raw/{weo,tiva}/vintage=…; the panel build reads the latest cached copy offline (`python -m data.public_sources` fetches) | Keeps the build reproducible and offline; public-source vintages recorded in panel.json |
| 2026-10-28 | P3.10 | Matched: τ, β1–β5, λ1–λ5, γ1–γ4, κ, ψ1, α1, α2 and σ of RES_Y, RES_PIE, RES_DOT_LS, RES_RS_DIFF, RES_G, RES_LGDP_BAR (24); fixed at placeholders and given literature priors: α3, α4, ρ, ψ2, ω, θ1, θ2, μ, β6, λ6, closures, other σ's; steady states at P3.0 values | User choice. The charted shocks and the Chart 6.1 YF path cannot move the fixed ones |
| 2026-10-28 | P3.10 | W = diag(1/σ²) from the P3.4 bands; chart points h = 0–20; 2011 targets with variance × 4; timing targets as a penalty only when missed | User choice. Later horizons are ~0 and would dominate by count |
| 2026-10-28 | P3.10 | Chart 6.1 GDPF path: fit both anticipated and unanticipated, keep the better fit and record the comparison | User choice. The documents don't say |
| 2026-10-28 | P3.11 | Acceptable-range region by a quasi-Bayesian (Laplace-type, Chernozhukov–Hong) MCMC on exp(−½J) with wide sign-respecting bounds; RW-MH, 4 chains, proposal from the minimum-distance Hessian | User choice over ABC-SMC (fewer model solves) |
| 2026-10-28 | Git | P3.0 plan addition committed separately (7d2d357, no co-author line); session-4 work uncommitted until the user asks | User instruction |
| 2026-11-16 | P3.10 | Missed timing targets (argmin/argmax) cost ((x[h*] − extreme)/σ_ref)²; the 'below' inequality costs (max(0, mean − bound)/σ_ref)²; σ_ref = σ of the magnitude target on the same experiment and variable (same tier preferred, else the other tier's band, then the tier's σ scale) | User choice (smooth gap). Zero when met, continuous for the optimiser and MCMC |
| 2026-11-16 | P3.10 | All 25 listed parameters matched (19 structural + 6 σ), although the decision text says 24 (Q16) | The list is explicit; the count looks like an arithmetic slip |
| 2026-11-16 | P3.10 | Wide sign-respecting box: (0,1) parameters [0.001, 0.999], κ [0.001, 1], positive slopes [1e-4, 10], α2 [−10, −1e-4], σ [1e-4, 10]; no unique stable solution → residual 1e3 per target | 'Wide sign-respecting bounds' (P3.11 decision) made concrete; README sign table |
| 2026-11-16 | P3.10 | Optimiser: scipy least_squares (trf) in logit coordinates of the box, restarted while J falls > 0.01%; 16 starts per reading (placeholders + uniform draws in [θ/3, 3θ], (0.05, 0.95) for unit-interval parameters); 4 readings (Q12 × Q13) | Bounded trf stalled at the box edge; logit keeps the box without binding; least squares uses the residual structure |
| 2026-11-16 | P2.4 / P3.10 | `solve(..., financial=False)` drops the financial block and its three shocks for experiments that don't use them | Exact (tested to 1e-10; the dropped block's roots are stable/unit) and ~13× faster |
| 2026-11-16 | P3.10 | Diagnostic 2014-only fit (`--hard-only`) run alongside the decided fit; reported only, weights not changed | Separates the weighting conflict from structural misfit for the Q15 decision |
| 2026-11-16 | P3.10 | Stopped at the P3.10 boundary: 9 of 11 hard targets missed; MCMC (P3.11), final identification (P3.12) and priors (P3.15–16) not run | User instruction (exit criterion; don't loosen targets) |
| 2026-11-16 | P3.11 | Quasi-posterior sampler: flat prior on the box; proposal = scale² · (Jac'Jac)⁻¹ at the MD estimate (eigenvalues floored at 1e-8 of the largest, sd capped at ¼ box width); scale 2.38/√d adapted in burn-in only towards 25% acceptance; 4 chains × 10,000 after 5,000 burn-in by default; starts N(θ̂, 4·cov) | Follows the P3.11 decision and the P4.3 run lengths; adaptation only in burn-in keeps the chain valid |
| 2026-11-16 | P3.12 | Iskrev test on the Jacobian of the weighted magnitude targets (timing/inequality excluded), elasticity-scaled; rank tol 1e-6 relative; 'not identified' if null loading > 0.5, collinearity > 0.999 or relative sensitivity < 1e-4; 'weak' if collinearity > 0.99 or sensitivity < 1e-2 | Standard Iskrev (2010) measures; conventional thresholds |
| 2026-11-16 | P3.13 | Literature values in `config/literature_priors.yaml` (value, type, paper, table/page, form differences), separate from the final priors in `config/priors.yaml` | Keeps evidence apart from choices awaiting user approval (P3.15) |
| 2026-11-16 | P3.13 | Values gathered by a research subagent reading MC08, US08, GPM6, BKL (O, H) and Parrado WP/04/10 directly (tables rendered to check symbols); MAS Staff Paper 31 not read | Every number has a table/page; gaps reported as 'not found' rather than filled |
| 2026-11-16 | P3.14 | Single-equation checks: HP(1600) gaps/trends over each sample; 2SLS with lags 1–2 of the regressors' building blocks as instruments for leads and contemporaneous endogenous terms (Okun by OLS); Newey–West 4 lags; policy rule via its reduced form with delta-method γ2–γ4 (PIETAR 2.0); UIP with eq 19 substituted (κ, ψ1), RR_BAR = HP trend of RS − PIE(+1) | Plausibility checks per the plan; recovery verified on simulated true gaps |
| 2026-11-16 | P3.15 | Prior families parametrised by mean and sd (moment matching); `neg_gamma` for α2 < 0; a source is required for every entry | Prepares P3.15; families still to be confirmed by the user |
| 2026-11-16 | Q16 | 25 matched parameters | User confirmed |
| 2026-11-16 | Q15 | Diagnostic round: 2011 targets as timing-only or with the 2014 one-decimal band (±0.05, variance × 4 kept), each with and without ρ_yf freed (unanticipated readings only, since ρ_yf only shapes expectations of a surprise path); 16 starts each; results reported, not adopted | User request (run the round I recommended); separates the weighting conflict from the YF-expectations channel |
| 2026-12-19 | Q15 | Adopt the 2011 magnitudes at the 2014 band with ρ_yf matched (unanticipated readings); accept P3.10 at 8 of 11 hard targets with the 3 near-misses documented; P3.11 and P3.12 on the best fit (unanticipated / quarterly) | User decision |
| 2026-12-19 | P3.15 | Matched priors: centre P3.10, sd ≥ 25% of the centre and covering the P3.11 5–95% range and in-domain P3.14 estimates; γ2–γ4 centred on P3.10, wide enough to cover P3.14; unmatched parameters estimated in P4 with literature/placeholder priors (sd 50%) | User decision |
| 2026-12-19 | Q14 | RR_US_BAR and θ3 HAC interval half-widths × 1.5 | User decision |
| 2026-12-19 | P3.15 | σ(RES_LGDP_BAR) kept at the P3.10 value 0.83 after checking Chart 5.6 (one-sd shocks per §5.1.1; y/y growth +0.83 pp for 4 quarters); HP(1600) comparison for information only | User decision after the chart check |
| 2026-12-19 | P3.15 | Unmatched trend-shock σ's: wide uncalibrated priors (sd 100%), not scaled to HP(1600) smoothness — MAS's own GDP trend is not HP-smooth | User decision |
| 2026-12-19 | P3.16 | Benchmark criterion (~70% of draws) read per statement, not jointly: 20 of 23 pass; 3 statements below 70% documented; priors unchanged | User decision |
