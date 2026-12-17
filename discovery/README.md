# Part II · Model application and crustal discovery

The frozen compact picker (`checkpoints/huygensnet_run28.pt`) is used as a measuring instrument. For each record it
gives the P and S times, and from them we measure the S-coda decay rate (log10-energy slope over S → S + 8 s). The
part of that slope not explained by distance, depth, magnitude, fault distance and station is the **coda residual
β_res**. Every test compares a station's paths through a cell with **the same station's** other paths.

Commands run from the repository root. Derived tables are shipped in `discovery/data/`, so every figure and test
from step 3 onward runs without raw waveforms.

## Pipeline

| Step | Script | Output |
|---|---|---|
| 1. Picker features on STEAD | `reclassify_causal_physics.py`, `interpretable_ceiling.py` | per-trace picks, coda slope, morphology |
| 2. Regional panel | `expand_shape_labels_regional.py --regions socal` | `data/shape_labels/socal/` |
| 3. Coda residual and cell map | `analyze_structure_residual_anomalies.py --region socal` | `data/structure_residual_socal/` |
| 4. Is it more than known structure? | `compare_beta_vs_classical_qc.py`, `overlay_berg2021_vs.py`, `overlay_lin2023_q.py` | β_res against coda Q, V_S, Q_S |
| 5. Robustness audits | `jackknife_socal_cells.py`, `coda_facies_scan_null.py`, `coda_facies_source_vs_path.py` | `results/coda_facies_*.json` |
| 6. Pre-registered out-of-sample test (2019–2025) | `salton_oos_select.py` → `salton_oos_picks.py` → `salton_oos_waveforms.py` → `salton_oos_fidelity.py` → `salton_oos_analyze.py infer` / `test` | `results/salton_oos*` |
| 7. Pre-registered mechanism test | `salton_mechanism.py measure d1`, `measure d2`, `test` | `results/salton_mechanism.*` |

Steps 1–2 need STEAD. Step 6 downloads about 1 GB from the SCEDC and EarthScope FDSN services; `data/scedc_post2018/`
keeps the selected pairs and the per-trace β_res, so `salton_oos_analyze.py test` runs directly. Step 4 needs the
external models in `data/external_tomo/` (see the main README).

```bash
python discovery/coda_facies_source_vs_path.py        # path vs source-region split, four cells
python discovery/salton_oos_analyze.py test           # the pre-registered test on shipped β_res
python discovery/salton_mechanism.py test             # frequency and lapse-time contrasts
```

## Protocols

The two tests were written down and frozen **before** any new data were processed:

- [`protocols/SALTON_OOS_PREREG.md`](protocols/SALTON_OOS_PREREG.md): prediction, data rules, decision rule, dated amendments and results
- [`protocols/SALTON_MECHANISM_PREREG.md`](protocols/SALTON_MECHANISM_PREREG.md): frequency-band and lapse-time tests, and results

## Figures

```bash
cd discovery/figures/src
python fig1_method.py        # processing chain + raw envelope stacks (cache/envelope_stacks.npz)
python fig2_socal.py         # cell map, scan-wide null (cache/scan_null_socal.npz), Salton forest
python fig3_independence.py  # β_res vs q_c, V_S, Q_S
python fig4_oos.py           # out-of-sample test; also writes results/salton_oos_per_station.csv
```

Colors, fonts and widths live in `figures/src/common.py`. Delete a file in `figures/src/cache/` to recompute it.

## Data provenance

| Folder | Content |
|---|---|
| `data/structure_residual_socal/` | per-trace β_res with source and receiver coordinates (STEAD, to 2018), cell tables, overlays |
| `data/structure_residual_cascadia_volc/` | the same for Cascadia (used by the path/source audit) |
| `data/shape_labels/socal/` | regional STEAD panel and labels |
| `data/scedc_post2018/` | 2019–2025 selected pairs, per-trace β_res, station lists |
| `data/geo/` | USGS Quaternary faults (southern California), Natural Earth coastline |
| `data/topo/` | SRTM15+ relief subset (−118.9 to −115.0° E, 32.45 to 34.75° N), background of the README animation |
