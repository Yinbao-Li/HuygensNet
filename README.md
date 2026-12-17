<div align="center">

<img src="assets/huygens_wavefront.gif" width="100%" alt="A wavefront bending through a slow medium, rebuilt from Huygens secondary wavelets"/>

# HuygensNet

**A seismic phase picker built from learnable Huygens–Fresnel propagation kernels, and the crustal structure it helped find.**

[![Python](https://img.shields.io/badge/python-3.8%2B-3776AB?logo=python&logoColor=white)](#quick-start)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4-EE4C2C?logo=pytorch&logoColor=white)](#quick-start)
[![Params](https://img.shields.io/badge/params-0.60M-22c55e)](#part-i--the-model)
[![CPU](https://img.shields.io/badge/runs%20on-CPU-0ea5e9)](#quick-start)
[![Pre-registered](https://img.shields.io/badge/out--of--sample%20test-pre--registered-f59e0b)](discovery/protocols/SALTON_OOS_PREREG.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-a855f7)](LICENSE)

[Model](#part-i--the-model) · [Discovery](#part-ii--from-picks-to-crustal-structure) · [Quick start](#quick-start) · [Reproduce](#reproduce-every-figure) · [Layout](#repository-layout)

</div>

---

*Every point on a wavefront acts as a new source.* HuygensNet turns that 17th-century idea into a neural-network
layer: a **causal, learnable propagation kernel** that carries energy forward in time the way a wavefield does.
The repository has two parts:

| | Part | What it shows |
|:--:|---|---|
| 🧠 | **[I. The model](#part-i--the-model)** (`huygensnet/`, `picking/`) | A 0.6 M-parameter P/S picker whose physics path decides *whether* and *roughly where* a phase is, while a CNN may only nudge the time within a bounded margin. Matches EQTransformer and PhaseNet on STEAD, and transfers zero-shot from earthquakes to laboratory acoustic emissions **10⁵× faster**. |
| 🌍 | **[II. The discovery](#part-ii--from-picks-to-crustal-structure)** (`discovery/`) | Applied to 8,000+ southern-California records, the picks expose a coda-decay anomaly along the **San Jacinto fault zone**, and a **pre-registered 2019–2025 out-of-sample test** confirms its sign at 35 of 45 stations. |

---

## Part I · The model

<div align="center">
<img src="assets/picking_demo.gif" width="92%" alt="The picker sweeping a STEAD trace and firing P and S picks"/>
</div>

### How it works

<div align="center"><img src="picking/figures/arch.png" width="88%" alt="Architecture"/></div>

- **Physics path.** Three shared and three per-phase layers of causal Huygens–Fresnel kernels
  `K(τ) ∝ (ω / 2πτ) · ½(1 + cos θ) · e^{−γτ²} · e^{iωτ}` propagate features forward over a 15 s light-cone on a
  750-bin grid. Wave speed, damping, frequency and obliquity are all learned. This path proposes the pick.
- **CNN path.** A full-rate convolutional path may only shift that proposal by a bounded, proposal-gated amount:
  `w′ + σ(w′) · R · tanh(r/R)`.
- **Guarantee.** The refinement cannot create a pick the physics path does not support. This is provable from the fusion rule and holds empirically: **0 created picks in 7,000 validation windows**.
- **Readable.** Truncating the S branch's propagation memory hurts only S picks, and vice versa. The S branch learns the longest memory by itself.

### Results

| | HuygensNet | Notes |
|---|:--:|---|
| STEAD test F1, P / S @ 0.5 s | **0.988 / 0.975** | on par with EQTransformer and PhaseNet in-domain |
| STEAD test F1, P / S @ 0.1 s | 0.942 / 0.869 | |
| Parameters | **600,916** | `python picking/check_params.py` |
| Earthquakes → lab acoustic emissions, zero-shot (glass beads, 3.2 µs) | **F1 0.723, AP 0.685** | +4.3 F1 / +5.5 AP points over the best baseline retrained with the same augmentation; 95 % CI excludes zero |
| ETHZ, OBS, 2019 Ridgecrest | highest share of sub-0.1 s picks among hits | |

<table>
<tr>
<td width="50%"><img src="picking/figures/ae.png" alt="Lab acoustic emissions"/><br><sub><b>Zero-shot transfer across 10⁵ in time scale.</b> Seismic training only, laboratory AE test.</sub></td>
<td width="50%"><img src="picking/figures/interp.png" alt="Kernel interpretation"/><br><sub><b>Learned kernels are physical.</b> Kernel shapes, and the P/S memory-truncation test.</sub></td>
</tr>
<tr>
<td><img src="picking/figures/snr.png" alt="SNR"/><br><sub>F1 against signal-to-noise ratio.</sub></td>
<td><img src="picking/figures/ridgecrest.png" alt="Ridgecrest"/><br><sub>Continuous data, 2019 Ridgecrest sequence, scored against analyst picks.</sub></td>
</tr>
</table>

> **Limits, reported with equal weight.**
> - **Recall:** under identical augmentation, EQTransformer and PhaseNet recover more picks at 0.5 s on ETHZ and OBS, and degrade less at very low SNR.
> - **Speed:** HuygensNet is 10–40× slower at inference (≈ 900 traces/s, against ≈ 10,500 for EQTransformer and ≈ 33,500 for PhaseNet on one GPU).
> - **Physics prior:** a free causal kernel matches the Huygens parameterization on earthquake data. The cross-region robustness comes from the training recipe more than from the prior.

---

## Part II · From picks to crustal structure

<div align="center">
<img src="assets/discovery_demo.gif" width="92%" alt="Southern California relief with faults, earthquakes and stations; source-station paths colored by coda residual; the Salton cell and its out-of-sample replication"/>
</div>

**The idea.** With the frozen picker we measure, for every record, how fast the S coda decays, as a log-energy
slope from S to S + 8 s. Distance, depth, magnitude, fault proximity and station are regressed out, and the
leftover **β_res** is mapped at each path's midpoint. Every claim is a **same-station** comparison: a station's
paths through a cell against the same station's other paths. This cancels site and instrument effects.

**What it found.**
- **A scan-wide excess of structured cells.** More cells pass than within-station permutations allow.
- **A strong negative cell on the Anza–Coyote Creek San Jacinto fault zone (Borrego).** Coda decays faster there: median Δβ = −0.032, 16/20 stations negative, robust to path-only selection.
- **An opposite-sign cell in the eastern Transverse Ranges.**
- **Not explained by known structure.** Neither cell is explained by classical coda Q, Berg et al. upper-crust V_S, or Lin & Jordan Q_S.

**The test that matters.** Before downloading a single post-2018 waveform, we froze the pipeline and wrote
down a prediction ([protocol](discovery/protocols/SALTON_OOS_PREREG.md)). Then we processed 2019–2025 SCSN data:

| Salton cell | Discovery (STEAD ≤ 2018) | Pre-registered test (2019–2025) |
|---|:--:|:--:|
| Stations negative | 16 / 20 | **35 / 45** (sign test p = 2.5 × 10⁻⁴) |
| Median same-station Δβ | −0.032 | −0.013 |
| E. Transverse Ranges (opposite sign) | +0.025 | **+0.030** |

The **sign replicated**. The pre-registered **magnitude (≤ −0.02) did not**: the discovery estimate carried the
winner's-curse inflation expected from picking the strongest cell in a scan. A second pre-registered test
([protocol](discovery/protocols/SALTON_MECHANISM_PREREG.md)) found the anomaly equally strong at 2–4, 4–8 and
8–16 Hz. That argues against constant-Q absorption. Its mechanism is still open.

<table>
<tr>
<td width="50%"><img src="discovery/figures/fig2_socal.png" alt="SoCal map"/><br><sub><b>Path structure in southern California.</b> Cell map, scan-wide null, Salton station forest.</sub></td>
<td width="50%"><img src="discovery/figures/fig4_oos.png" alt="OOS test"/><br><sub><b>Pre-registered out-of-sample test.</b> Discovery against 2019–2025, station by station.</sub></td>
</tr>
<tr>
<td><img src="discovery/figures/fig1_method.png" alt="Method"/><br><sub>From waveform to β_res, and raw envelope stacks for both cells.</sub></td>
<td><img src="discovery/figures/fig3_independence.png" alt="Independence"/><br><sub>β_res against coda Q, V_S and Q_S.</sub></td>
</tr>
</table>

---

## Quick start

```bash
git clone https://github.com/Yinbao-Li/HuygensNet.git
cd HuygensNet
pip install -r requirements.txt
python demo/quickstart.py
```

```
HuygensNet c2f picker, 600,916 parameters
  P:   7.88 s  (p = 0.90)   analyst 8.00 s
  S:  23.70 s  (p = 0.91)   analyst 23.79 s
```

To pick on your own waveform:

```python
import numpy as np, torch
from picking.sweep_stead_c2f_threshold import load_model
from demo.quickstart import pick

model = load_model("checkpoints/huygensnet_c2f.pt", torch.device("cpu"))[0].eval()
picks, prob = pick(np.load("my_trace.npy"), model)   # (3, 6000): E, N, Z at 100 Hz
```

## Reproduce every figure

Every figure in this README is rebuilt from tables shipped in the repository, with no raw waveforms and no GPU:

```bash
python picking/figures/make_figures.py                                # Part I figures
for f in fig1_method fig2_socal fig3_independence fig4_oos; do
  (cd discovery/figures/src && python $f.py); done                    # Part II figures
python demo/make_gifs.py                                              # the three animations
```

Full re-runs (training, evaluation, the post-2018 download) need the public datasets listed below. Step-by-step
commands are in [`picking/README.md`](picking/README.md) and [`discovery/README.md`](discovery/README.md).

## Repository layout

```
HuygensNet/
├── huygensnet/            # the model: Huygens–Fresnel kernels, coarse-to-fine picker, datasets, augmentation
├── picking/               # Part I — training, evaluation, baselines, interpretability
│   ├── results/           #   saved evaluation outputs behind every Part I figure
│   └── figures/           #   figures + make_figures.py
├── discovery/             # Part II — coda residual pipeline, scan null, OOS test, mechanism test
│   ├── data/              #   derived tables (per-trace β_res, station lists, fault traces)
│   ├── results/           #   test outputs and logs
│   ├── protocols/         #   pre-registration documents (frozen before the tests)
│   └── figures/           #   figures + editable scripts in figures/src/
├── checkpoints/           # released weights (HuygensNet c2f, compact run28, augmented EQT / PhaseNet baselines)
├── configs/picking/       # training arguments and training lineage
├── demo/                  # quick start, example trace, animation builder
└── assets/                # README animations
```

## Data

| Dataset | Used for | Source / license |
|---|---|---|
| STEAD | training, in-domain test, discovery sample | Mousavi et al. 2019, CC BY 4.0 |
| ETHZ, OBS (via SeisBench) | cross-domain tests | SeisBench |
| 2019 Ridgecrest continuous data, SCSN 2019–2025 waveforms and picks | continuous picking, out-of-sample test | SCEDC / EarthScope FDSN |
| AEsNet laboratory acoustic emissions | zero-shot transfer | Zenodo 14639594 |
| Quaternary faults, coastline | maps | USGS (public domain), Natural Earth (public domain) |
| SRTM15+ relief (15 arc-second) | map background of the discovery animation | Tozer et al. 2019, via NOAA CoastWatch ERDDAP |
| Berg et al. 2021 V_S, Lin & Jordan 2023 Q | independence tests | IRIS EMC; github.com/yupinlin/SouthernCaliforniaQmodel |

Set `HUYGENSNET_STEAD=/path/to/STEAD` (with `chunk*.csv`, `chunk*.hdf5` and the official `test.npy` split), or place STEAD in `./STEAD`.

## License

Code and weights: [MIT](LICENSE). Data products in `discovery/data/` derive from the public datasets above and keep their original terms.
