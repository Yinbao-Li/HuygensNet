# Part I · Model and experiments

All commands run from the repository root. The model code lives in [`../huygensnet/`](../huygensnet).
The scripts here train it, evaluate it against EQTransformer and PhaseNet, and probe what it learned.

| | Needs |
|---|---|
| Figures from saved results | nothing (results in `picking/results/`) |
| STEAD training and evaluation | STEAD, `HUYGENSNET_STEAD=/path/to/STEAD` |
| ETHZ, OBS, baselines | `seisbench` (downloads its own caches) |
| Ridgecrest continuous test | SCEDC FDSN access (`picking/ridgecrest_download.py`) |
| Laboratory AE transfer | AEsNet (Zenodo 14639594) |

## Model code (`huygensnet/`)

| File | What it is |
|---|---|
| `kernel.py` | `HuygensKernel`: causal Huygens / Huygens–Fresnel propagation kernel with learnable speed, damping, frequency and obliquity |
| `fused_band.py`, `kernel_bank.py`, `layers.py` | banded causal propagation, kernel banks, wave layers |
| `picking_coarse_to_fine.py` | **the released picker**: physics path at 750 bins and a bounded full-rate CNN refinement (`fusion=propose_refine`) |
| `picking_model.py` | compact single-rate picker (`seq_len=800`, ≈ 192 k parameters), frozen for the Part II discovery |
| `stead_picking_dataset.py`, `robust_aug.py`, `shift_aug.py` | STEAD loader and the augmentation recipe |
| `pick_decode.py`, `picking_metrics.py` | pick decoding and F1 / residual metrics |

## Checkpoints (`checkpoints/`)

| File | Model |
|---|---|
| `huygensnet_c2f.pt` | coarse-to-fine HuygensNet, 600,916 parameters (all Part I results) |
| `huygensnet_run28.pt` | compact picker used by Part II |
| `eqt_aug.pt`, `phasenet_aug.pt` | EQTransformer / PhaseNet retrained with the same augmentation (controls) |

`sha256sum -c checkpoints/SHA256SUMS` verifies them.

## Train

The released model is the end of a six-stage chain (≈ 182 epochs). The stages are listed in
[`configs/picking/TRAINING_LINEAGE.md`](../configs/picking/TRAINING_LINEAGE.md), and the full arguments of the last stage
are in [`configs/picking/c2f_final_stage.args.json`](../configs/picking/c2f_final_stage.args.json). A single stage:

```bash
python picking/train_stead_c2f_picking.py --device cuda --output-dir outputs/c2f \
  --fine-len 6000 --coarse-len 750 --fusion propose_refine --refine-max 4 --refine-pool-sec 0.2 \
  --skip-bottleneck 8 --principle huygens_fresnel --epochs 80 --seed 42
```

Baselines under the same augmentation:

```bash
python picking/train_sb_stead_aug.py --model eqt      --output-dir outputs/sb_aug_eqt
python picking/train_sb_stead_aug.py --model phasenet --output-dir outputs/sb_aug_phasenet
```

## Evaluate

```bash
python picking/check_params.py --checkpoint checkpoints/huygensnet_c2f.pt \
  --expected configs/picking/expected/compute.json                        # smoke test, CPU
python picking/eval_c2f_ps_decode.py --checkpoint checkpoints/huygensnet_c2f.pt   # STEAD val / test
python picking/eval_ethz_cross.py --dataset ethz --c2f ours=checkpoints/huygensnet_c2f.pt \
  --sbc eqt_aug=checkpoints/eqt_aug.pt,pn_aug=checkpoints/phasenet_aug.pt  # also --dataset obs
python picking/eval_snr_curve.py --split test --c2f ours=checkpoints/huygensnet_c2f.pt \
  --sbc eqt_aug=checkpoints/eqt_aug.pt,pn_aug=checkpoints/phasenet_aug.pt --seisbench eqt,phasenet
python picking/eval_shift_invariance.py   --c2f ours=checkpoints/huygensnet_c2f.pt
python picking/eval_perturb_invariance.py --c2f ours=checkpoints/huygensnet_c2f.pt
python picking/eval_tolerance_sensitivity.py --help
python picking/compute_bench.py --ours checkpoints/huygensnet_c2f.pt       # needs a GPU
```

Continuous data (2019 Ridgecrest):

```bash
python picking/ridgecrest_download.py --t0 2019-07-06T08:00:00 --t1 2019-07-06T20:00:00
python picking/ridgecrest_pick.py --out outputs/ridgecrest/picks
python picking/ridgecrest_eval_picks.py --picks-dir outputs/ridgecrest/picks --output outputs/ridgecrest/pick_eval.json
```

Laboratory acoustic emissions (zero-shot and few-shot):

```bash
python picking/train_ae_picking.py --help
python picking/ae_zs_stats.py --root outputs/ae/zs_seeds --output outputs/ae/zs_seeds/stats.json
```

## Interpretability

```bash
python picking/analyze_kernel_params.py --c2f ours=checkpoints/huygensnet_c2f.pt   # learned kernels in physical units
python picking/analyze_cnn_role.py --checkpoint checkpoints/huygensnet_c2f.pt       # how far the CNN moves picks
python picking/eval_c2f_physics_suite.py --checkpoint checkpoints/huygensnet_c2f.pt # read-out ablations
python picking/eval_c2f_ps_decode.py --checkpoint checkpoints/huygensnet_c2f.pt --s-window-sec 3   # memory truncation
```

## Figures

`python picking/figures/make_figures.py` rebuilds `arch`, `interp`, `snr`, `ae` and `ridgecrest` from `picking/results/`.
`example` is rebuilt too when STEAD is available.
