# Salton-cell mechanism tests: frequency and lapse-time dependence (pre-registration)

> **Repository copy.** Scientific content (prediction, data rules, tests, amendments, results) is unchanged from the frozen protocol. Internal notes on publication planning were removed and are marked *[omitted]*; file paths were updated to this repository's layout.

**Written 2026-12-05, before any band-limited or lapse-time coda slope was computed.**
Changes after this point are listed in §6 with date and reason.

## 0. Geography note (found while preparing this test)

The cell (116.5–116.25° W, 33.25–33.5° N) contains only the **Anza and Coyote Creek sections of the San Jacinto fault** in the QFaults database (184 and 105 polyline segments; one San Felipe segment). In-cell sources centre at 116.31° W, 33.27° N (Borrego Valley / Coyote Creek), and receivers centre on the Anza network (116.60° W, 33.60° N). The Imperial fault and the Salton Sea lie east of the cell. The working name "Salton Trough–Imperial junction" should therefore become something like **"southern San Jacinto fault zone (Anza–Coyote Creek, Borrego Valley)"**, on the western margin of the Salton Trough. This changes the name only, not any number.

## 1. Question

The cell's paths show faster coda decay (β_res < 0) than the same stations' other paths, while direct-wave Q_S is relatively high. Three candidate mechanisms predict different dependence on frequency and lapse time:

| Mechanism | Frequency dependence of Δβ | Lapse-time dependence of Δβ |
|---|---|---|
| A. Stronger intrinsic absorption in the coda-sampled volume (constant-Q-like) | \|Δ\| grows with frequency (decay-rate change ∝ f/Q) | roughly constant across lapse windows |
| B. Energy leakage out of the scattering volume (geometry, basin or fault-zone edges) | roughly frequency-independent | \|Δ\| grows with lapse time |
| C. Weaker scattering (less energy fed back into the coda) | not specified | \|Δ\| largest early, fading late |

## 2. Measurements

Applied identically to two datasets:
- **D1 (discovery):** the 8294 STEAD SoCal traces of the published analysis (1984–2018).
- **D2 (out-of-sample):** the 9508 post-2018 traces of the pre-registered Salton test (2019–2025).

For each trace:
- **S time:** catalogue S pick (STEAD `s_arrival_sample`; SCEDC phase file for D2). Traces without a catalogue S pick are dropped. Catalogue-timed and picker-timed slopes were already shown to agree (r = 0.96).
- **Envelope:** mean-square over components, smoothed with a 0.5 s boxcar.
- **Frequency bands:** 2–4, 4–8 and 8–16 Hz (4-pole Butterworth, zero-phase), each measured over S to S+8 s.
- **Lapse windows:** on the broadband (1–45 Hz) trace, W1 = S to S+4 s, W2 = S+4 to S+8 s, W3 = S+8 to S+16 s.
- **Slope:** least-squares slope of log10 energy against time within the window.
- **Noise guard:** mean energy in the measurement window ≥ 4 × mean energy in the pre-P noise window (P−4 s to P−0.5 s, same band). A measure failing the guard is set missing for that trace. Traces with < 2 s of pre-P noise are dropped.

Each measure is residualised within each dataset with the published design: ridge λ = 8 on log10(d+1), depth, log(1 + fault distance), magnitude and station fixed effects.

## 3. Same-station contrasts

- Same rule as the primary test: in-cell = midpoint in the cell; control = same station, midpoint in another cell; ≥ 2 traces on each side.
- Station Δ_m = median(in) − median(control) for each measure m.
- For contrasts between measures, a station enters only if it is eligible for both measures:
  - **T_F** (frequency trend): d_F = Δ(8–16 Hz) − Δ(2–4 Hz) per station.
  - **T_L** (lapse trend): d_L = Δ(W3) − Δ(W1) per station.
- Statistic: two-sided sign test on the station values, plus the station median with a 95 % station-bootstrap interval.
- **Sanity condition:** Δ(broadband, S to S+8 s) is negative in both datasets (sign-test p < 0.05). If it fails, the mechanism tests are reported but not interpreted.

## 4. Decision rule (applied to each dataset separately)

- **A (absorption-dominated):** T_F negative with p < 0.05, and T_L not significant (p ≥ 0.05).
- **B (leakage-dominated):** T_L negative with p < 0.05, and T_F not significantly negative.
- **C (weaker scattering):** T_L positive with p < 0.05.
- Anything else: **mixed / inconclusive**.

A mechanism is reported as supported only if D1 and D2 give the same classification. Otherwise we report the pattern as inconclusive and lists what each dataset shows.

The eastern Transverse Ranges cell is run with the same code as a comparator and is not interpreted against this rule.

## 5. Known caveats (stated in advance)

- Late windows approach the noise floor. The guard limits this, but residual noise biases late slopes toward flatter values; this affects in-cell and control traces at the same station alike, unless the amplitudes differ systematically.
- A constant-Q absorption model predicts the decay-rate change grows roughly fourfold from 2–4 to 8–16 Hz. Frequency-dependent Q would weaken that growth.
- Neither test separates absorption located in the fault zone from absorption in the surrounding basin.

## 6. Amendments

(none yet)

## 7. Results (2026-12-05)

Outputs: `results/salton_mechanism.{log,json}`; per-trace measures in `results/mech/d{1,2}_measures.csv`.
Traces with catalogue S pick and ≥ 2 s of pre-P noise: D1 8291, D2 7497. Late-window (W3) measures pass the noise guard for 60–70 % of traces.

**Salton cell: station-level same-station Δ of residualised slopes** (median; stations negative/positive; two-sided sign-test p)

| Measure | D1 (1984–2018) | D2 (2019–2025) |
|---|---|---|
| Broadband S–S+8 s (sanity) | −0.035; 16/3; 0.004 | −0.013; 33/11; 0.001 |
| 2–4 Hz | −0.034; 17/1; 1.4e-4 | −0.013; 29/15; 0.049 |
| 4–8 Hz | −0.033; 18/2; 4e-4 | −0.014; 32/12; 0.004 |
| 8–16 Hz | −0.025; 17/3; 0.003 | −0.015; 31/13; 0.010 |
| W1 (S to S+4 s) | +0.005; 9/11; 0.82 | +0.000; 22/22; 1 |
| W2 (S+4 to S+8 s) | −0.004; 12/7; 0.36 | −0.012; 29/15; 0.049 |
| W3 (S+8 to S+16 s) | +0.010; 4/15; 0.019 | −0.001; 23/21; 0.88 |
| **T_F** = Δ(8–16) − Δ(2–4) | +0.000; 8/10; 0.81 | −0.001; 22/22; 1 |
| **T_L** = Δ(W3) − Δ(W1) | +0.016; 7/12; 0.36 | +0.003; 21/23; 0.88 |

**Pre-registered verdict: mixed / inconclusive in both datasets** (sanity condition met; neither T_F nor T_L is significant).

**Reading (descriptive; not part of the decision rule).**
- **Frequency independence, replicated.** The effect is about the same size in all three bands in both datasets (ratio of medians 8–16/2–4 Hz: 0.72 and 1.20, against roughly 4 for constant-Q absorption). This disfavours a **constant-Q** intrinsic-absorption anomaly as the main cause. It does not exclude absorption with Q rising roughly in proportion to frequency, which also gives a frequency-independent decay-rate change.
- **Not a within-window decay-rate change, and not late-coda.** None of the three lapse windows carries the effect consistently: W1 is null in both datasets, W2 is weakly negative in D2 only, and W3 is null in D2 and opposite in sign in D1. The effect in the 0–8 s fit therefore comes mainly from how much energy remains a few seconds after S relative to the S arrival, not from a steady faster decay within the coda. This argues against leakage that grows with lapse time.
- **Eastern Transverse Ranges (comparator).** The positive effect is concentrated in W1 (+0.095 and +0.072, i.e. slower decay immediately after S), followed by negative W2/W3, with T_L negative in both datasets (p = 0.039). This is the signature of a delayed energy arrival a few seconds after S (also visible in the raw stacks, Fig. 1c), i.e. multipathing or a secondary phase, rather than a uniformly slower coda decay.

**Consequence:** the mechanism cannot be assigned. Two things can be stated with data behind them: the Salton anomaly is frequency-independent across 2–16 Hz in two independent datasets, and it is not a late-coda effect.
