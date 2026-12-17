#!/usr/bin/env python3
"""Ridgecrest hypothesis tests for the interpretability discovery program (outputs/discovery/PREREGISTRATION.md).

Features: discovery/discovery_extract_ridgecrest.py. Models are fitted on the exploration half (catalogue origin before
14:00 UTC) with internal CV for regularisation and scored once on the confirmation half; 95% CIs from a paired
bootstrap over events of the confirmation half.

  python discovery/discovery_ridgecrest.py h2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEAT = Path("outputs/discovery/ridgecrest_features")
OUT = Path("outputs/discovery")
SPLIT = "2019-07-06 14:00"
FM = ["fm_3", "fm_5", "fm_10", "fm_20", "fm_peak"]
CLASSIC_Q = ["snr_p", "log_amp_p", "onset_sharp", "stalta_p", "dom_freq_p"]


def load():
    d = pd.read_csv(FEAT.with_suffix(".csv"))
    z = np.load(FEAT.with_suffix(".npz"))
    d["t"] = pd.to_datetime(d.cat_time.str.replace("Z", ""))
    d["confirm"] = d.t >= pd.Timestamp(SPLIT)
    return d, {k: z[k] for k in z.files}


def boot_events(events, n_boot, rng):
    u = np.unique(events)
    pos = {e: np.flatnonzero(events == e) for e in u}
    for _ in range(n_boot):
        yield np.concatenate([pos[e] for e in rng.choice(u, len(u))])


def fit_predict(X, y, tr, kind, pca=0):
    steps = [StandardScaler()]
    if pca and X.shape[1] > pca:
        steps.append(PCA(pca, random_state=0))
    if kind == "clf":
        steps.append(LogisticRegressionCV(Cs=10, cv=5, max_iter=3000, scoring="roc_auc"))
        m = make_pipeline(*steps).fit(X[tr], y[tr])
        return m.predict_proba(X)[:, 1]
    steps.append(RidgeCV(alphas=np.logspace(-3, 4, 15)))
    m = make_pipeline(*steps).fit(X[tr], y[tr])
    return m.predict(X)


def compare(sets: dict, y, tr, te, events, kind, base="C", n_boot=1000, pca=0, seed=0):
    """sets: name → feature matrix. Returns point metrics, CIs, and increments over `base` (and their contrasts)."""
    metric = roc_auc_score if kind == "clf" else r2_score
    pred = {k: fit_predict(X, y, tr, kind, pca=pca if k != base else 0) for k, X in sets.items()}
    yt, ev = y[te], events[te]
    pt = {k: float(metric(yt, p[te])) for k, p in pred.items()}
    rng = np.random.default_rng(seed)
    bs = {k: [] for k in sets}
    for idx in boot_events(ev, n_boot, rng):
        if kind == "clf" and len(np.unique(yt[idx])) < 2:
            continue
        for k, p in pred.items():
            bs[k].append(metric(yt[idx], p[te][idx]))
    bs = {k: np.array(v) for k, v in bs.items()}
    res = {"n_train": int(tr.sum()), "n_test": int(te.sum()),
           "metric": {k: {"point": pt[k], "ci": np.percentile(bs[k], [2.5, 97.5]).tolist()} for k in sets}}
    inc = {}
    for k in sets:
        if k.startswith(base + "+"):
            d = bs[k] - bs[base]
            inc[k] = {"delta": pt[k] - pt[base], "ci": np.percentile(d, [2.5, 97.5]).tolist()}
    keys = list(inc)
    for a in keys:
        for b in keys:
            if a < b:
                d = (bs[a] - bs[base]) - (bs[b] - bs[base])
                inc[f"{a} − {b}"] = {"delta": inc[a]["delta"] - inc[b]["delta"], "ci": np.percentile(d, [2.5, 97.5]).tolist()}
    res["increments"] = inc
    return res


def show(name, res):
    print(f"== {name}  (train {res['n_train']}, test {res['n_test']})")
    for k, v in res["metric"].items():
        print(f"   {k:12s} {v['point']:.4f}  [{v['ci'][0]:.4f}, {v['ci'][1]:.4f}]")
    for k, v in res["increments"].items():
        print(f"   Δ {k:22s} {v['delta']:+.4f}  [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]")


def h2(d, z, args):
    """P first-motion polarity from the physics P-branch field (vs raw first-motion amplitudes; vs PhaseNet)."""
    m = d.polarity.isin(["positive", "negative"]).to_numpy()
    y = (d.polarity == "positive").to_numpy().astype(int)
    C = d[FM].to_numpy()
    O = z["pf"]
    PN = z["pn"][:, : z["pn"].shape[1] // 2]
    out = {}
    for sub, mask in (("all", m), ("impulsive", m & (d.onset == "impulsive").to_numpy()),
                      ("emergent", m & (d.onset == "emergent").to_numpy())):
        idx = np.flatnonzero(mask)
        tr = ~d.confirm.to_numpy()[idx]
        if min(tr.sum(), (~tr).sum()) < 200:
            print(f"== H2 [{sub}] skipped (n={len(idx)})")
            continue
        sets = {"C": C[idx], "O": O[idx], "PN": PN[idx], "C+O": np.hstack([C[idx], O[idx]]), "C+PN": np.hstack([C[idx], PN[idx]])}
        res = compare(sets, y[idx], tr, ~tr, d.event_id.to_numpy()[idx], "clf", n_boot=args.n_boot)
        show(f"H2 polarity [{sub}]", res)
        out[sub] = res
    return out


OURS_S = ["p_w", "p_r", "p_gate", "rho_p", "rho_pre", "rho_post", "det"]
CONF = CLASSIC_Q + ["log_hypo", "mag"]


def overlap_label(d, data_dir=Path("data/ridgecrest")):
    """1 if another event's analyst pick at the same station falls within [P−2 s, P+10 s]."""
    pk = pd.read_csv(data_dir / "picks.csv")
    pk = pk[pk["mode"] == "manual"]
    pk["ts"] = pd.to_datetime(pk.time.str.replace("Z", "")).astype("int64") / 1e9
    tp = pd.to_datetime(d.win_start.str.replace("Z", "")).astype("int64") / 1e9 + 15.0
    lab = np.zeros(len(d), int)
    for sta, g in pk.groupby("station"):
        rows = np.flatnonzero(d.station.to_numpy() == sta)
        if not len(rows):
            continue
        ts, ev = g.ts.to_numpy(), g.event_id.to_numpy()
        o = np.argsort(ts)
        ts, ev = ts[o], ev[o]
        for r in rows:
            a, b = np.searchsorted(ts, [tp.iloc[r] - 2, tp.iloc[r] + 10])
            lab[r] = int(np.any(ev[a:b] != d.event_id.iloc[r]))
    return lab


def split_half_cells(d, val, tr, cell_km=3.0, min_n=5):
    """Split-half reliability of station×source-cell means of `val` (exploration vs confirmation halves)."""
    k = 111.19
    lat = d.ref_lat.fillna(d.cat_lat)
    lon = d.ref_lon.fillna(d.cat_lon)
    cx = np.floor((lon - lon.mean()) * k * np.cos(np.radians(lat.mean())) / cell_km).astype(int)
    cy = np.floor((lat - lat.mean()) * k / cell_km).astype(int)
    key = d.station + ":" + cx.astype(str) + ":" + cy.astype(str)
    g = pd.DataFrame({"key": key, "v": val, "tr": tr})
    a = g[g.tr].groupby("key").v.agg(["mean", "count"])
    b = g[~g.tr].groupby("key").v.agg(["mean", "count"])
    j = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
    j = j[(j.count_a >= min_n) & (j.count_b >= min_n)]
    return float(np.corrcoef(j.mean_a, j.mean_b)[0, 1]), int(len(j))


def residualize(y, X, tr):
    from sklearn.linear_model import RidgeCV as R
    m = make_pipeline(StandardScaler(), R(alphas=np.logspace(-3, 4, 15))).fit(X[tr], y[tr])
    return y - m.predict(X)


def h3(d, z, args):
    """Gate / refinement as a marker of where simple propagation fails: analyst onset type, overlapping arrivals,
    and spatially coherent structure beyond classical quality."""
    d = d.copy()
    d["log_hypo"] = np.log10(d.hypo_km.clip(lower=1))
    d["overlap"] = overlap_label(d)
    ok = d[CONF].notna().all(1).to_numpy()
    sta = pd.get_dummies(d.station).to_numpy(float)
    C = np.hstack([d[CONF].to_numpy(), sta])
    Os = d[OURS_S].to_numpy()
    O = np.hstack([Os, z["pf"]])
    PN = z["pn"][:, : z["pn"].shape[1] // 2]
    tr_all = ~d.confirm.to_numpy()
    out = {"overlap_rate": float(d.overlap.mean())}
    for tgt, y in (("onset_impulsive", (d.onset == "impulsive").to_numpy().astype(int)), ("overlap", d.overlap.to_numpy())):
        idx = np.flatnonzero(ok)
        sets = {"C": C[idx], "C+Os": np.hstack([C[idx], Os[idx]]), "C+O": np.hstack([C[idx], O[idx]]),
                "C+PN": np.hstack([C[idx], PN[idx]])}
        res = compare(sets, y[idx], tr_all[idx], ~tr_all[idx], d.event_id.to_numpy()[idx], "clf", n_boot=args.n_boot)
        show(f"H3 {tgt}", res)
        out[tgt] = res
    idx = np.flatnonzero(ok)
    dd = d.iloc[idx].reset_index(drop=True)
    Xc = C[idx]
    trs = tr_all[idx]
    rel = {}
    for name in ("p_gate", "p_r", "p_w", "rho_post", "onset_sharp", "log_amp_p", "snr_p"):
        cols = [c for c in CONF if c != name]
        Xn = np.hstack([dd[cols].to_numpy(), Xc[:, len(CONF):]])
        r = residualize(dd[name].to_numpy(), Xn, trs)
        rel[name] = split_half_cells(dd, r, trs)
        print(f"   split-half cell reliability of {name:12s} residual: r={rel[name][0]:+.3f} (cells={rel[name][1]})")
    rg = residualize(dd.p_gate.to_numpy(), np.hstack([Xc, dd[["onset_sharp", "log_amp_p", "snr_p"]].to_numpy()]), trs)
    rel["p_gate_beyond_classical"] = split_half_cells(dd, rg, trs)
    print(f"   p_gate residual after all classical + station: r={rel['p_gate_beyond_classical'][0]:+.3f}")
    out["split_half"] = rel
    return out


EXT_P = [f"p_rel_{c}" for c in "ENZ"] + ["hv_p", "spec_hi_lo_p", "spec_centroid_p", "log_win_std"]
EXT_S = [f"s_rel_{c}" for c in "ENZ"]


def h3b(d, z, args):
    """Does the spatially coherent residual structure of our scalars survive classical energy-ratio / spectral
    controls (P- and S-window energy relative to the window, H/V, spectral ratio and centroid)?"""
    d = d.copy()
    d["log_hypo"] = np.log10(d.hypo_km.clip(lower=1))
    out = {}
    for tag, ext in (("P-ext", EXT_P), ("P+S-ext", EXT_P + EXT_S)):
        ok = d[CONF + ext].notna().all(1).to_numpy()
        dd = d[ok].reset_index(drop=True)
        trs = ~dd.confirm.to_numpy()
        sta = pd.get_dummies(dd.station).to_numpy(float)
        res = {"n": int(ok.sum())}
        for name in ("rho_post", "rho_pre", "rho_p", "p_gate", "p_r", "p_w", "onset_sharp", "snr_p"):
            base = [c for c in CONF if c != name]
            r0 = residualize(dd[name].to_numpy(), np.hstack([dd[base].to_numpy(), sta]), trs)
            r1 = residualize(dd[name].to_numpy(), np.hstack([dd[base + ext].to_numpy(), sta]), trs)
            a, b = split_half_cells(dd, r0, trs), split_half_cells(dd, r1, trs)
            m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 15)))
            X = np.hstack([dd[base + ext].to_numpy(), sta])
            m.fit(X[trs], dd[name].to_numpy()[trs])
            r2 = float(r2_score(dd[name].to_numpy()[~trs], m.predict(X[~trs])))
            res[name] = {"rel_base": a, "rel_ext": b, "r2_explained_by_classical_ext": r2}
            print(f"   [{tag}] {name:12s} rel base={a[0]:+.3f}  +ext={b[0]:+.3f}  (cells={b[1]})  "
                  f"classical R²(test)={r2:.3f}")
        out[tag] = res
    return out


def h3c(d, z, args):
    """G3 for the rho_post residual: is the same spatially coherent structure present in PhaseNet features?
    (a) PhaseNet top PCs residualised the same way; (b) how much of the rho_post residual PhaseNet / our fields predict."""
    d = d.copy()
    d["log_hypo"] = np.log10(d.hypo_km.clip(lower=1))
    ext = EXT_P
    ok = d[CONF + ext].notna().all(1).to_numpy()
    dd = d[ok].reset_index(drop=True)
    trs = ~dd.confirm.to_numpy()
    sta = pd.get_dummies(dd.station).to_numpy(float)
    Xc = np.hstack([dd[CONF + ext].to_numpy(), sta])
    PN = z["pn"][ok][:, : z["pn"].shape[1] // 2]
    PF = z["pf"][ok]
    out = {}
    for nm, F in (("PN", PN), ("ours_pf", PF)):
        pcs = make_pipeline(StandardScaler(), PCA(10, random_state=0)).fit(F[trs]).transform(F)
        rels = []
        for i in range(10):
            r = residualize(pcs[:, i], Xc, trs)
            rels.append(split_half_cells(dd, r, trs)[0])
        out[f"{nm}_pc_rel"] = rels
        print(f"   {nm:8s} PC1..10 residual cell reliability: " + " ".join(f"{v:+.2f}" for v in rels))
    r = residualize(dd.rho_post.to_numpy(), Xc, trs)
    for nm, F in (("PN", PN), ("ours_pf", PF), ("PN+classical", np.hstack([PN, Xc]))):
        m = make_pipeline(StandardScaler(), PCA(min(64, F.shape[1]), random_state=0), RidgeCV(alphas=np.logspace(-3, 4, 15)))
        m.fit(F[trs], r[trs])
        p = m.predict(F)
        r2 = float(r2_score(r[~trs], p[~trs]))
        rr = residualize(r, F, trs)
        rel = split_half_cells(dd, rr, trs)[0]
        out[f"rho_post_resid_from_{nm}"] = {"r2_test": r2, "rel_after": rel}
        print(f"   rho_post residual predicted by {nm:13s}: R²(test)={r2:.3f}; cell reliability after removing it={rel:+.3f}")
    return out


def radiation(strike, dip, rake, az, toa):
    """Aki & Richards far-field P / SV / SH radiation coefficients; angles in degrees, takeoff from downward vertical."""
    s, d, l, a, i = (np.radians(v) for v in (strike, dip, rake, az, toa))
    f = a - s
    fp = (np.cos(l) * np.sin(d) * np.sin(i) ** 2 * np.sin(2 * f) - np.cos(l) * np.cos(d) * np.sin(2 * i) * np.cos(f)
          + np.sin(l) * np.sin(2 * d) * (np.cos(i) ** 2 - np.sin(i) ** 2 * np.sin(f) ** 2)
          - np.sin(l) * np.cos(2 * d) * np.sin(2 * i) * np.sin(f))
    fsv = (np.sin(l) * np.cos(2 * d) * np.cos(2 * i) * np.sin(f) - np.cos(l) * np.cos(d) * np.cos(2 * i) * np.cos(f)
           + 0.5 * np.cos(l) * np.sin(d) * np.sin(2 * i) * np.sin(2 * f)
           - 0.5 * np.sin(l) * np.sin(2 * d) * np.sin(2 * i) * (1 + np.sin(f) ** 2))
    fsh = (np.cos(l) * np.cos(d) * np.cos(i) * np.sin(f) + np.cos(l) * np.sin(d) * np.sin(i) * np.cos(2 * f)
           + np.sin(l) * np.cos(2 * d) * np.cos(i) * np.cos(f) - 0.5 * np.sin(l) * np.sin(2 * d) * np.sin(i) * np.sin(2 * f))
    return fp, fsv, fsh


def azimuth(lat1, lon1, lat2, lon2):
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    return np.degrees(np.arctan2(np.sin(dl) * np.cos(p2), np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl))) % 360


def h3d(d, z, args, mech_path=Path("data/ridgecrest/reference/mechanisms.csv")):
    """Is the rho_post structure the P radiation pattern? Theoretical |F_P| and |F_S|/|F_P| from SCSN first-motion
    mechanisms vs rho_post (raw and residualised), with a polarity sanity check of the geometry."""
    d = d.copy()
    d["log_hypo"] = np.log10(d.hypo_km.clip(lower=1))
    mech = pd.read_csv(mech_path)
    mech["event_id"] = mech.comcat_id.str.replace("ci", "", regex=False).astype(int)
    ok = d[CONF + EXT_P].notna().all(1).to_numpy()
    dd = d[ok].reset_index(drop=True)
    trs = ~dd.confirm.to_numpy()
    sta = pd.get_dummies(dd.station).to_numpy(float)
    X0 = np.hstack([dd[CONF].to_numpy(), sta])
    Xe = np.hstack([dd[CONF + EXT_P].to_numpy(), sta])
    PN = z["pn"][ok][:, : z["pn"].shape[1] // 2]
    resid = {"raw": dd.rho_post.to_numpy(), "base": residualize(dd.rho_post.to_numpy(), X0, trs),
             "ext": residualize(dd.rho_post.to_numpy(), Xe, trs),
             "ext+PN": residualize(dd.rho_post.to_numpy(), np.hstack([Xe, PN]), trs)}
    resid_sharp = residualize(dd.onset_sharp.to_numpy(), np.hstack([dd[[c for c in CONF if c != "onset_sharp"]].to_numpy(), sta]), trs)
    j = dd.reset_index().merge(mech[["event_id", "strike", "dip", "rake"]], on="event_id")
    print(f"   rows with mechanism: {len(j)} ({j.event_id.nunique()} events)")
    lat = j.ref_lat.fillna(j.cat_lat)
    lon = j.ref_lon.fillna(j.cat_lon)
    dep = j.ref_depth.fillna(j.cat_depth).clip(lower=0.5)
    az = azimuth(lat, lon, j.sta_lat, j.sta_lon)
    out = {"n_rows": int(len(j)), "n_events": int(j.event_id.nunique())}
    rng = np.random.default_rng(0)
    ev = j.event_id.to_numpy()
    for toa_name, toa in (("straight", np.degrees(np.arctan2(j.epi_km, dep))), ("horizontal", np.full(len(j), 90.0)),
                          ("Pg_85", np.full(len(j), 85.0))):
        fp, fsv, fsh = radiation(j.strike, j.dip, j.rake, az, toa)
        pol = j.polarity.isin(["positive", "negative"]).to_numpy()
        agree = float(np.mean((np.sign(fp[pol]) > 0) == (j.polarity[pol] == "positive")))
        lfp = np.log10(np.abs(fp) + 0.05)
        lsp = np.log10(np.hypot(fsv, fsh) + 0.05) - lfp
        res = {"polarity_agreement": agree, "n_pol": int(pol.sum())}
        print(f"   [{toa_name}] polarity agreement with mechanism: {agree:.3f} (n={pol.sum()})")
        for rn, rv in list(resid.items()) + [("onset_sharp_base", resid_sharp)]:
            r = rv[j["index"].to_numpy()]
            row = {}
            for fn, fv in (("log|F_P|", lfp), ("log S/P rad", lsp)):
                c = float(np.corrcoef(r, fv)[0, 1])
                u = np.unique(ev)
                pos = {e: np.flatnonzero(ev == e) for e in u}
                bs = []
                for _ in range(1000):
                    ii = np.concatenate([pos[e] for e in rng.choice(u, len(u))])
                    bs.append(np.corrcoef(r[ii], fv[ii])[0, 1])
                row[fn] = {"r": c, "ci": np.percentile(bs, [2.5, 97.5]).tolist()}
            res[rn] = row
            print(f"      rho_post[{rn:16s}] r(log|F_P|)={row['log|F_P|']['r']:+.3f} "
                  f"[{row['log|F_P|']['ci'][0]:+.3f},{row['log|F_P|']['ci'][1]:+.3f}]  "
                  f"r(log S/P)={row['log S/P rad']['r']:+.3f} [{row['log S/P rad']['ci'][0]:+.3f},{row['log S/P rad']['ci'][1]:+.3f}]")
        out[toa_name] = res
    return out


def cell_keys(d, cell_km=3.0):
    k = 111.19
    lat = d.ref_lat.fillna(d.cat_lat)
    lon = d.ref_lon.fillna(d.cat_lon)
    cx = np.floor((lon - lon.mean()) * k * np.cos(np.radians(lat.mean())) / cell_km).astype(int)
    cy = np.floor((lat - lat.mean()) * k / cell_km).astype(int)
    return (cx.astype(str) + ":" + cy.astype(str)).to_numpy()


def split_half_key(key, val, tr, min_n=5):
    g = pd.DataFrame({"key": key, "v": val, "tr": tr})
    a = g[g.tr].groupby("key").v.agg(["mean", "count"])
    b = g[~g.tr].groupby("key").v.agg(["mean", "count"])
    j = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
    j = j[(j.count_a >= min_n) & (j.count_b >= min_n)]
    return float(np.corrcoef(j.mean_a, j.mean_b)[0, 1]), int(len(j))


def h3e(d, z, args):
    """Decompose the rho_post residual into a source-cell main effect (shared by all stations: source region /
    fault zone) and a station×cell interaction (path-specific), each with split-half reliability; plus geometry."""
    d = d.copy()
    d["log_hypo"] = np.log10(d.hypo_km.clip(lower=1))
    ok = d[CONF + EXT_P].notna().all(1).to_numpy()
    dd = d[ok].reset_index(drop=True)
    trs = ~dd.confirm.to_numpy()
    sta = pd.get_dummies(dd.station).to_numpy(float)
    Xe = np.hstack([dd[CONF + EXT_P].to_numpy(), sta])
    PN = z["pn"][ok][:, : z["pn"].shape[1] // 2]
    cell = cell_keys(dd)
    out = {}
    for tag, X in (("ext", Xe), ("ext+PN", np.hstack([Xe, PN]))):
        res = {}
        for name in ("rho_post", "onset_sharp", "p_gate"):
            r = residualize(dd[name].to_numpy(), X, trs)
            g = pd.DataFrame({"cell": cell, "sta": dd.station, "r": r, "tr": trs})
            cm = g.groupby(["cell", "tr"]).r.transform("mean")
            main = split_half_key(cell, r, trs, min_n=10)
            inter = split_half_key(dd.station.to_numpy() + ":" + cell, r - cm.to_numpy(), trs)
            res[name] = {"source_cell_main": main, "station_x_cell": inter}
            print(f"   [{tag:6s}] {name:12s} source-cell main effect r={main[0]:+.3f} (cells={main[1]})  "
                  f"station×cell interaction r={inter[0]:+.3f} (cells={inter[1]})")
        out[tag] = res
    r = residualize(dd.rho_post.to_numpy(), Xe, trs)
    lat = dd.ref_lat.fillna(dd.cat_lat)
    lon = dd.ref_lon.fillna(dd.cat_lon)
    dep = dd.ref_depth.fillna(dd.cat_depth)
    along = (lon - lon.mean()) * 111.19 * np.cos(np.radians(lat.mean())) * np.sin(np.radians(-40)) \
        + (lat - lat.mean()) * 111.19 * np.cos(np.radians(-40))
    geo = {}
    for nm, v in (("depth", dep), ("along_strike_NW", along), ("hypo_km", dd.hypo_km), ("baz", np.cos(np.radians(dd.baz)))):
        c = float(pd.Series(r).corr(pd.Series(v.to_numpy() if hasattr(v, "to_numpy") else v)))
        geo[nm] = c
        print(f"   rho_post[ext] residual vs {nm:16s} r={c:+.3f}")
    out["geometry"] = geo
    return out


def _cos(a, b):
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)


def _maxcc(a, b, max_lag=30):
    a = (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-9)
    b = (b - b.mean(1, keepdims=True)) / (b.std(1, keepdims=True) + 1e-9)
    n = a.shape[1]
    best = np.full(len(a), -1.0)
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            c = (a[:, lag:] * b[:, : n - lag]).mean(1)
        else:
            c = (a[:, : n + lag] * b[:, -lag:]).mean(1)
        best = np.maximum(best, np.abs(c))
    return best


def h4(d, z, args, pairs_per_station=6000, near_km=2.0):
    """Do representation similarities of two events at the same station encode their hypocentral separation,
    beyond waveform cross-correlation / envelope correlation / S−P difference?"""
    ok = (d.ref_lat.notna() & d.has_s & d.sp_time.notna()).to_numpy()
    idx_all = np.flatnonzero(ok)
    rng = np.random.default_rng(0)
    I, J = [], []
    conf = d.confirm.to_numpy()
    for s in d.station[ok].unique():
        rows = idx_all[d.station.to_numpy()[idx_all] == s]
        for half in (False, True):
            r = rows[conf[rows] == half]
            if len(r) < 20:
                continue
            a = rng.choice(r, pairs_per_station)
            b = rng.choice(r, pairs_per_station)
            m = a != b
            I.append(a[m])
            J.append(b[m])
    I, J = np.concatenate(I), np.concatenate(J)
    k = 111.19
    lat, lon, dep = d.ref_lat.to_numpy(), d.ref_lon.to_numpy(), d.ref_depth.to_numpy()
    sep = np.sqrt(((lon[I] - lon[J]) * k * np.cos(np.radians(lat[I]))) ** 2 + ((lat[I] - lat[J]) * k) ** 2
                  + (dep[I] - dep[J]) ** 2)
    snip = z["snip"][:, 1]
    env = np.abs(snip)
    env = np.stack([np.convolve(e, np.ones(10) / 10, "same") for e in env])
    C = np.column_stack([
        _maxcc(snip[I], snip[J]), _cos(env[I], env[J]),
        np.abs(d.sp_time.to_numpy()[I] - d.sp_time.to_numpy()[J]),
        np.abs(d.log_amp_p.to_numpy()[I] - d.log_amp_p.to_numpy()[J]),
        np.abs(d.mag.to_numpy()[I] - d.mag.to_numpy()[J]),
        np.minimum(d.snr_p.to_numpy()[I], d.snr_p.to_numpy()[J]),
        np.log10(d.hypo_km.clip(lower=1).to_numpy()[I]),
    ])
    pf, sf = z["pf"], z["sf"]
    h = z["pn"].shape[1] // 2
    pnp, pns = z["pn"][:, :h], z["pn"][:, h:]

    def sims(A, B):
        sA = (A - A.mean(0)) / (A.std(0) + 1e-6)
        sB = (B - B.mean(0)) / (B.std(0) + 1e-6)
        return np.column_stack([_cos(sA[I], sA[J]), np.linalg.norm(sA[I] - sA[J], axis=1) / np.sqrt(A.shape[1]),
                                _cos(sB[I], sB[J]), np.linalg.norm(sB[I] - sB[J], axis=1) / np.sqrt(B.shape[1])])

    O, PN = sims(pf, sf), sims(pnp, pns)
    tr = ~conf[I]
    ev = d.event_id.to_numpy()[I]
    sets = {"C": C, "C+O": np.hstack([C, O]), "C+PN": np.hstack([C, PN])}
    out = {"n_pairs": int(len(I)), "near_rate": float((sep < near_km).mean()),
           "median_sep_km": float(np.median(sep))}
    print(f"   pairs={len(I)}  median separation={np.median(sep):.2f} km  near(<{near_km} km)={np.mean(sep < near_km):.3f}")
    res = compare(sets, (sep < near_km).astype(int), tr, ~tr, ev, "clf", n_boot=args.n_boot)
    show(f"H4 near(<{near_km} km)", res)
    out["near"] = res
    res = compare(sets, np.log10(sep + 0.1), tr, ~tr, ev, "reg", n_boot=args.n_boot)
    show("H4 log separation", res)
    out["log_sep"] = res
    hc = C[:, 0] > np.percentile(C[:, 0], 75)
    res = compare({kk: v[hc] for kk, v in sets.items()}, np.log10(sep[hc] + 0.1), tr[hc], ~tr[hc], ev[hc], "reg",
                  n_boot=args.n_boot)
    show("H4 log separation | high-CC pairs (top 25%)", res)
    out["log_sep_highcc"] = res
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("hyp", choices=["h2", "h3", "h3b", "h3c", "h3d", "h3e", "h4"])
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args()
    d, z = load()
    res = globals()[args.hyp](d, z, args)
    (OUT / f"{args.hyp}_result.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
