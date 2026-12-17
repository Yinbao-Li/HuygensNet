#!/usr/bin/env python3
"""Double-difference relocation of each picker's Ridgecrest events and comparison with the SCEDC relocated catalogue.

Pre-registered design: outputs/ridgecrest/dd/PREREGISTRATION.md. Every picker (and the analyst picks) goes through
the same pipeline: PyOcto assignments + locations → ph2dt (catalogue differential times) → hypoDD (LSQR, the same 1D
model as association). Reference: Hauksson–Yang–Shearer waveform-CC GrowClust relocations (events flagged `gc`).

Primary metric: for events relocated by every picker, pairs with reference 3D separation ≤ 5 km;
error = |model inter-event vector − reference inter-event vector| (km), median. Paired event bootstrap for CIs.

  python discovery/ridgecrest_dd.py --variant main
  python discovery/ridgecrest_dd.py --variant damp40
  python discovery/ridgecrest_dd.py --variant sep5
  python discovery/ridgecrest_dd.py --variant main --pairwise
"""

from __future__ import annotations

import argparse
import json
import subprocess
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ["imp", "pn_aug", "eqt_aug", "EQT_STEAD", "PhaseNet_STEAD", "analyst"]
REF_MODEL = "imp"
LAYERS_TOP = [0.0, 5.5, 16.0, 32.0]
LAYERS_VP = [5.5, 6.3, 6.7, 7.8]
VARIANTS = {"main": {"damp": 70, "maxsep": 10}, "damp40": {"damp": 40, "maxsep": 10}, "sep5": {"damp": 70, "maxsep": 5}}
HDD = Path("third_party/HypoDD/src")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/ridgecrest"))
    p.add_argument("--assoc", type=Path, default=Path("outputs/ridgecrest/assoc"))
    p.add_argument("--out", type=Path, default=Path("outputs/ridgecrest/dd"))
    p.add_argument("--variant", default="main", choices=list(VARIANTS))
    p.add_argument("--pairwise", action="store_true", help="ours vs each baseline on their pairwise common event set")
    p.add_argument("--common-picks", action="store_true",
                   help="post-hoc control: keep only (event, station, phase) picked by every member and start all members "
                        "from the same (mean) initial hypocentre/origin, so members differ only in pick timing")
    p.add_argument("--max-sep-pair", type=float, default=5.0)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--workers", type=int, default=6)
    return p.parse_args()


def load_reference(path: Path) -> pd.DataFrame:
    rows = []
    for line in path.read_text().splitlines():
        tok = line.split()
        if "gc" in tok:
            rows.append((int(tok[6]), float(tok[7]), float(tok[8]), float(tok[9])))
    return pd.DataFrame(rows, columns=["event_id", "lat", "lon", "depth"]).drop_duplicates("event_id").set_index("event_id")


def to_xyz(lat, lon, depth, lat0, lon0):
    k = 111.19
    return np.stack([(np.asarray(lon) - lon0) * k * np.cos(np.radians(lat0)), (np.asarray(lat) - lat0) * k,
                     np.asarray(depth, float)], 1)


def write_inputs(wd: Path, ev: pd.DataFrame, asg: pd.DataFrame, stations: pd.DataFrame, cfg: dict):
    wd.mkdir(parents=True, exist_ok=True)
    with open(wd / "station.dat", "w") as f:
        for r in stations.itertuples():
            f.write(f"{r.station:<6s} {r.lat:.5f} {r.lon:.5f}\n")
    with open(wd / "phase.pha", "w") as f:
        for r in ev.itertuples():
            t = pd.Timestamp(r.t, unit="s")
            f.write(f"# {t.year} {t.month:2d} {t.day:2d} {t.hour:2d} {t.minute:2d} {t.second + t.microsecond / 1e6:6.3f} "
                    f"{r.latitude:9.5f} {r.longitude:10.5f} {max(r.depth, 0.0):7.3f} 0.00 0.00 0.00 0.00 {int(r.cat_match):10d}\n")
            for p in asg[asg.event_idx == r.idx].itertuples():
                tt = p.time - r.t
                if 0 < tt < 60:
                    f.write(f"{p.station:<6s} {tt:8.3f} 1.000 {p.phase}\n")
    (wd / "ph2dt.inp").write_text(
        "station.dat\nphase.pha\n* MINWGHT MAXDIST MAXSEP MAXNGH MINLNK MINOBS MAXOBS\n"
        f"0 200 {cfg['maxsep']} 10 8 8 50\n")
    d = cfg["damp"]
    (wd / "dt.cc").write_text("")
    (wd / "hypoDD.inp").write_text("\n".join([
        "hypoDD_2", "dt.cc", "dt.ct", "event.sel", "station.sel",
        "hypoDD.loc", "hypoDD.reloc", "hypoDD.sta", "hypoDD.res", "hypoDD.src",
        "* IDAT IPHA DIST", "2 3 200",
        "* OBSCC OBSCT MINDIST MAXDIST MAXGAP", "0 8 -999 -999 -999",
        "* ISTART ISOLV IAQ NSET", "2 2 1 3",
        "* NITER WTCCP WTCCS WRCC WDCC WTCTP WTCTS WRCT WDCT DAMP",
        f"4 -9 -9 -9 -9 1.0 0.5 -9 10 {d}",
        f"4 -9 -9 -9 -9 1.0 0.5 6 5 {d}",
        f"4 -9 -9 -9 -9 1.0 0.5 6 2.5 {d}",
        "* IMOD", "0",
        "* NLAY RATIO", f"{len(LAYERS_TOP)} 1.73",
        " ".join(f"{x:.2f}" for x in LAYERS_TOP), " ".join(f"{x:.2f}" for x in LAYERS_VP),
        "* CID", "0", "* ID"]) + "\n")


def run_hypodd(wd: Path) -> dict:
    root = Path.cwd()
    with open(wd / "run.log", "w") as log:
        subprocess.run([str(root / HDD / "ph2dt/ph2dt"), "ph2dt.inp"], cwd=wd, stdout=log, stderr=subprocess.STDOUT, check=True)
        subprocess.run([str(root / HDD / "hypoDD/hypoDD"), "hypoDD.inp"], cwd=wd, stdout=log, stderr=subprocess.STDOUT, check=True)
    reloc = wd / "hypoDD.reloc"
    out = {"n_input": sum(1 for line in open(wd / "phase.pha") if line.startswith("#"))}
    if not reloc.exists() or reloc.stat().st_size == 0:
        out["n_reloc"] = 0
        return out
    r = pd.read_csv(reloc, sep=r"\s+", header=None)
    out["n_reloc"] = int(len(r))
    out["rct_median_s"] = float(r[22].median())
    return out


def job(a):
    wd, ev, asg, stations, cfg = a
    write_inputs(wd, ev, asg, stations, cfg)
    return wd.name, run_hypodd(wd)


def read_reloc(wd: Path) -> pd.DataFrame:
    r = pd.read_csv(wd / "hypoDD.reloc", sep=r"\s+", header=None)
    return pd.DataFrame({"event_id": r[0].astype(int), "lat": r[1], "lon": r[2], "depth": r[3]}).set_index("event_id")


def pair_errors(locs: dict, ref: pd.DataFrame, ids: np.ndarray, max_sep: float, lat0, lon0):
    R = to_xyz(ref.loc[ids, "lat"], ref.loc[ids, "lon"], ref.loc[ids, "depth"], lat0, lon0)
    i, j = np.triu_indices(len(ids), 1)
    dref = R[i] - R[j]
    keep = np.linalg.norm(dref, axis=1) <= max_sep
    i, j, dref = i[keep], j[keep], dref[keep]
    err = {}
    for m, L in locs.items():
        X = to_xyz(L.loc[ids, "lat"], L.loc[ids, "lon"], L.loc[ids, "depth"], lat0, lon0)
        e = (X[i] - X[j]) - dref
        err[m] = {"3d": np.linalg.norm(e, axis=1), "h": np.linalg.norm(e[:, :2], axis=1), "v": np.abs(e[:, 2])}
    return i, j, err


def wmedian(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, 0.5 * c[-1])])


def compare(locs: dict, ref, ids, args, lat0, lon0, rng, ref_model=REF_MODEL):
    out = {}
    for sep in (args.max_sep_pair, 2.0):
        i, j, err = pair_errors(locs, ref, ids, sep, lat0, lon0)
        res = {"n_events": int(len(ids)), "n_pairs": int(len(i))}
        mult = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=args.n_boot)
        for comp in ("3d", "h", "v"):
            point = {m: float(np.median(e[comp])) for m, e in err.items()}
            boot = {m: np.array([wmedian(e[comp], (w[i] * w[j]).astype(float) + 1e-12) for w in mult]) for m, e in err.items()}
            res[comp] = {m: {"median_km": point[m], "ci": [float(np.percentile(boot[m], 2.5)), float(np.percentile(boot[m], 97.5))]}
                         for m in err}
            for m in err:
                if m != ref_model:
                    d = boot[ref_model] - boot[m]
                    res[comp][m]["ours_minus_this"] = {"diff_km": point[ref_model] - point[m],
                                                       "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
        out[f"sep{sep:g}"] = res
    return out


def main():
    args = parse_args()
    cfg = VARIANTS[args.variant]
    stations = pd.read_csv(args.data_dir / "stations.csv")
    ref = load_reference(args.data_dir / "reference/rc_20190706.gc")
    lat0, lon0 = float(ref.lat.median()), float(ref.lon.median())
    ev = {m: pd.read_csv(args.assoc / f"{m}_events.csv").dropna(subset=["cat_match"]) for m in MODELS}
    asg = {m: pd.read_csv(args.assoc / f"{m}_assign.csv") for m in MODELS}
    for m in MODELS:
        ev[m]["cat_match"] = ev[m].cat_match.astype(int)
        ev[m] = ev[m][ev[m].cat_match.isin(ref.index)]
    rng = np.random.default_rng(0)
    report = {"variant": args.variant, "config": cfg, "reference": "SCEDC HYS gc relocations"}

    groups = [("all", MODELS)] if not args.pairwise else [(f"pair_{b}", [REF_MODEL, b]) for b in MODELS if b != REF_MODEL]
    for gname, members in groups:
        common = set.intersection(*[set(ev[m].cat_match) for m in members])
        base = args.out / (args.variant + ("_cp" if args.common_picks else "")) / gname
        sel = {}
        for m in members:
            e = ev[m][ev[m].cat_match.isin(common)].drop_duplicates("cat_match")
            a = asg[m].merge(e[["idx", "cat_match"]], left_on="event_idx", right_on="idx")
            sel[m] = (e, a.drop_duplicates(["cat_match", "station", "phase"]))
        if args.common_picks:
            keys = set.intersection(*[set(zip(a.cat_match, a.station, a.phase)) for _, a in sel.values()])
            stack = pd.concat([e.set_index("cat_match")[["latitude", "longitude", "depth", "t"]] for e, _ in sel.values()])
            mean = stack.groupby(level=0).mean()
            for m, (e, a) in sel.items():
                a = a[[k in keys for k in zip(a.cat_match, a.station, a.phase)]]
                e = e.drop(columns=["latitude", "longitude", "depth", "t"]).join(mean, on="cat_match")
                sel[m] = (e, a)
            report.setdefault("common_pick_counts", {})[gname] = {"n_picks": len(keys)}
        jobs = [(base / m, e, a, stations, cfg) for m, (e, a) in sel.items()]
        with Pool(min(args.workers, len(jobs))) as pool:
            stats = dict(pool.map(job, jobs))
        relocs = {m: read_reloc(base / m) for m in members if stats[m]["n_reloc"] > 0}
        ids = np.array(sorted(set.intersection(*[set(r.index) for r in relocs.values()])))
        pre = {m: sel[m][0].set_index("cat_match").rename(columns={"latitude": "lat", "longitude": "lon"})[["lat", "lon", "depth"]]
               for m in members}
        g = {"n_common_detected": len(common), "hypodd": stats, "n_common_relocated": int(len(ids)),
             "dd": compare(relocs, ref, ids, args, lat0, lon0, rng),
             "pre_dd_pyocto": compare(pre, ref, ids, args, lat0, lon0, rng)}
        report[gname] = g
        line = " | ".join(f"{m} {g['dd'][f'sep{args.max_sep_pair:g}']['3d'][m]['median_km']:.3f} "
                          f"(pre {g['pre_dd_pyocto'][f'sep{args.max_sep_pair:g}']['3d'][m]['median_km']:.3f})" for m in members)
        print(f"[{args.variant}/{gname}] detected={len(common)} relocated_all={len(ids)} "
              f"reloc={ {m: stats[m]['n_reloc'] for m in members} }\n   rel.err 3D ≤{args.max_sep_pair:g}km: {line}", flush=True)
    name = f"result_{args.variant}{'_cp' if args.common_picks else ''}{'_pairwise' if args.pairwise else ''}.json"
    (args.out / name).write_text(json.dumps(report, indent=2))
    print(f"[done] → {args.out / name}", flush=True)


if __name__ == "__main__":
    main()
