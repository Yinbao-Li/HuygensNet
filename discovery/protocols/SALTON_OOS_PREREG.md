# Salton out-of-sample test (post-2018): pre-registration

> **Repository copy.** Scientific content (prediction, data rules, tests, amendments, results) is unchanged from the frozen protocol. Internal notes on publication planning were removed and are marked *[omitted]*; file paths were updated to this repository's layout.

**Written 2026-12-04, before any post-2018 waveform was downloaded or any β was computed.**
Only the event catalog (SCEDC FDSN, 2019-01-01 to 2025-12-31) and station metadata had been fetched when this file was written.
Any later change is listed in §7 with its date and the reason, and is made before looking at β for the new data.

## 1. Prediction under test (stated in the discovery write-up before this test, unchanged)

> For new SCSN paths after 2018 whose midpoint falls in the Salton cell (−116.375±0.125°, 33.375±0.125°), processed with the frozen pipeline, we predict a site-median same-station Δβ ≤ −0.02 at ≥ 8 stations, with the sign test at p < 0.05.

The Seattle half of the prediction needs PNSN data and is **not** tested here.

## 2. Data

| Item | Rule |
|---|---|
| Period | Origin time 2019-01-01 to 2025-12-31 (STEAD ends 2018) |
| Events | SCEDC catalog, event type `eq`, M ≥ 1.0, source box 32–36.5° N, 122–114° W (the STEAD SoCal box) |
| Ridgecrest rule | **Exclude** every source in 35.4–36.2° N, 118.0–117.2° W with origin time on or after 2019-07-04, for the whole period. Not analysed separately. |
| Stations | The 252 STEAD SoCal fixed sites used in the published analysis (`outputs/structure_residual_socal/traces_with_structure.csv`). No new stations. |
| Channel | The site's most common STEAD `receiver_type` (HH, EH, BH, HL…); fallback order HH > EH > BH > HN. Location code: lowest available. Channel epoch must cover the event. |
| Distance | Epicentral 20–120 km (frozen filter) |
| Pick requirement | The station must have a catalog P pick for the event (SCEDC phase file). This mirrors STEAD, which only contains picked traces. |
| Sampling | For each station: all in-cell pairs with a P pick (random subset of 200 if more), and a random subset of up to 150 control pairs (midpoint outside the Salton cell) with a P pick. Seed 42. Selection uses geometry, catalog and picks only. |
| Waveform source | CI: SCEDC FDSN dataselect. Other networks (AZ, PB, BK, …): EarthScope FDSN dataselect. |

## 3. Frozen processing (identical to the published STEAD pipeline wherever STEAD defines it)

1. Window: 60 s starting at (catalog P pick − offset). The offset is drawn per trace from the empirical `p_arrival_sample` distribution of the STEAD SoCal panel (`outputs/shape_labels_expanded/socal/panel_selection.csv`), seed 42.
2. STEAD-style preprocessing: merge, demean, linear detrend, 1–45 Hz Butterworth band-pass (4 poles, causal), resample to 100 Hz, raw counts (no response removal), 6000 samples × 3 components (E/1, N/2, Z). A single-component site has Z copied to all three channels. Traces with gaps > 1 % of the window are dropped; smaller gaps are zero-filled.
3. Frozen model `outputs/run28/28_ms_fresnel_phys_50ep_local/best.pt`, run on CPU, with the exact input path of `tools/expand_shape_labels_regional.py` (per-channel z-score, linear interpolation to 800 samples, t = 0–60 s), pick threshold 0.3, `has_valid_chain`, `causal_chain_features`.
4. β chain with **frozen STEAD coefficients** (no refit):
   - `coda_path_residual = coda_slope − (0.135456·log10(d+1) − 0.386047)`
   - `beta_resid = coda_path_residual − (0.076432 − 0.012933·log10(d+1) − 0.003376·clip(depth,0,80) + 0.001550·log1p(fault_km) − 0.002336·M)`
   - Fault distance from the same QFaults files and code as the published analysis.
   - The station fixed effect is omitted: it is constant within a station and cancels in the same-station Δ.

## 4. Primary test (PASS/FAIL)

- In-cell: path midpoint with floor-grid cell centre (−116.375, 33.375) (0.25° grid, same rule as the scan).
- Control: same station, midpoint in any other cell (the published 0.5-cell "buffer" on grid centres excludes only the cell itself; kept identical).
- Station eligible if ≥ 2 in-cell and ≥ 2 control traces. Station Δ = median(in) − median(control).
- **PASS** only if all three hold:
  1. n eligible stations ≥ 8;
  2. median of station Δ ≤ −0.02;
  3. two-sided sign test p < 0.05 with the majority negative.
- Anything else is **FAIL**. A pass of 1 and 3 with median between −0.02 and 0 is reported as "sign replicated, magnitude not".

## 5. Secondary analyses (reported, not gates)

a. Path-only: in-cell traces whose source lies outside the cell.
b. Refit variant: rerun the structure ridge (with station fixed effects) on the new data instead of frozen coefficients.
c. One-sided sign test; per-year stability (2019–2021 vs 2022–2025).
d. Same rule for the eastern Transverse Ranges cell (−116.375, 33.875), predicted sign positive (published Δ +0.025).
e. Scan-wide null on the new data (`coda_facies_scan_null.py` logic) as a check that path structure persists.
f. Calibration check: distribution of β on new data vs STEAD (to detect a processing shift). This does not change the primary rule.

## 6. What the outcomes mean

- PASS: the Salton result is confirmed by a true out-of-sample, out-of-time test. *[omitted]*
- Sign replicated, magnitude not: report honestly; Salton claim stands at reduced effect size. *[omitted]*
- FAIL: Salton result does not replicate after 2018; this must be reported and the core claim weakens to "path structure exists" (scan null).

## 7. Amendments

All amendments below were written before any post-2018 β was computed.

1. **2026-12-04, implementation detail (§3.2).** Each window is requested with 10 s padding on both sides; demean, detrend and band-pass are applied to the padded trace, which is then trimmed to the 60 s window. The coverage check (gaps > 1 %) is applied to the padded request. For 40-sps BH data the upper corner is min(45 Hz, 0.45·fs).
2. **2026-12-04, added fidelity check (§5 g).** Before the primary test, ~300 STEAD SoCal traces from 2015–2018 at the same networks are re-downloaded raw and pushed through this pipeline with STEAD's own `trace_start_time`. Their coda_slope is compared with the published STEAD-derived coda_slope (`outputs/shape_labels_expanded/socal/traces_labeled.csv`). Reported: Spearman ρ and median absolute difference. If ρ < 0.7 the pipeline is judged non-equivalent: the primary test is still run and reported, but labelled "processing not validated". The primary rule itself does not change.
3. **2026-12-04, sample counts (§2), geometry only.** 49 stations have ≥ 2 candidate in-cell pairs (2019–2025, after the Ridgecrest rule removed 43,730 of 97,015 M ≥ 1 events). Caps (200 in-cell / 150 control per station) unchanged.

## 8. Results (2026-12-04)

Outputs: `results/salton_oos.{log,json}`, `results/salton_oos_secondary.log`, `results/salton_oos_fidelity.log`; per-trace table `data/scedc_post2018/traces_beta_resid.csv`.

**Data.** 13,132 selected pairs → 13,083 processed windows → 9,508 with a valid P–S chain under the frozen model, at 48 stations, 2019–2025. Download: about 1.4 GB in total (raw miniSEED 0.5 GB, processed HDF5 0.9 GB, phase files 0.25 GB).

**Fidelity check (amendment 2).** 320 STEAD traces (2015–2018), re-downloaded raw and processed with this pipeline: coda_slope Spearman ρ = 0.976, median |diff| 0.005 (STEAD IQR 0.102); 254/320 kept a valid chain. **Pipeline validated.** Calibration: coda_path_residual median −0.004 (STEAD −0.001), IQR 0.082 (STEAD 0.082).

**Primary test — Salton cell, frozen coefficients.**

| Criterion | Required | Observed | Met |
|---|---|---|---|
| Eligible stations | ≥ 8 | 45 | yes |
| Median station Δβ | ≤ −0.02 | **−0.013** | **no** |
| Sign test | p < 0.05, majority negative | 35/45 negative, p = 2.5×10⁻⁴ | yes |

**Pre-registered verdict: SIGN REPLICATED, MAGNITUDE NOT.**

**Secondary analyses.**

| Analysis | Stations | Median Δβ | Negative/positive | Sign p (two-sided) |
|---|---|---|---|---|
| (a) Path-only (source outside cell) | 45 | −0.013 | 33/12 | 0.0025 |
| (b) Structure model refitted on new data | 45 | −0.019 | 36/9 | 6.6×10⁻⁵ |
| (c) 2019–2021 | 43 | −0.017 | 33/10 | 6.1×10⁻⁴ |
| (c) 2022–2025 | 43 | −0.014 | 32/11 | 0.0019 |
| (d) E. Transverse Ranges cell (predicted positive) | 20 | **+0.030** | 4/16 | 0.012 |
| (e) Scan null: 12 of 18 testable cells pass vs null mean 7.7 (95th pct 10) | | | | P < 0.01 (100 perms) |

Exploratory, not pre-registered: the 19 original STEAD Salton stations that still record after 2018 give median Δβ −0.019, 17/19 negative (p = 7×10⁻⁴).

**Reading.**
- The direction of the Salton anomaly replicates out of sample and out of time, at 45 stations. It holds in two independent time halves, for paths whose sources lie outside the cell, and under a refit structure model.
- The pre-registered magnitude threshold (−0.02) is not met: the frozen-coefficient effect is about 40 % of the published STEAD estimate (−0.032). Shrinkage of this size is expected for a cell chosen as the top of a scan (winner's curse). The published −0.032 should be treated as an overestimate, and the post-2018 value as the unbiased estimate.
- The E. Transverse Ranges cell, which was not part of the formal prediction, replicates with the published sign and size (+0.030 vs +0.025).
- Note on (e): with this targeted sample the trace-level loose rule passes many cells even under the null (mean 7.7), which again shows that this rule is weak. Only the station-level sign tests above should be cited.
