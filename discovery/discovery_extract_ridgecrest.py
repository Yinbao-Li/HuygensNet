#!/usr/bin/env python3
"""Per-(event, station) features on Ridgecrest for the interpretability discovery program (outputs/discovery).

For every catalogue event with a manual analyst P pick at one of our stations, a 60 s window is cut with the analyst
P at 15 s (same 1–45 Hz preprocessing as picking/ridgecrest_pick.py). Exported:
  ours : physics proposal w, CNN refinement r, gate σ(w), final logit at the analyst P / S sample; ρ(t) summaries;
         P-branch complex field (real, imag; 96+96) at the P coarse bin and S-branch field at the S bin.
  pn   : PhaseNet (same-augmentation, ours-trained) multi-level decoder activations at the same samples.
  classical: first-motion amplitudes on raw (demeaned) Z, SNR, onset sharpness, STA/LTA, dominant frequency,
         S/P amplitude ratio, S−P time; and raw Z snippets for waveform cross-correlation.
Metadata: analyst polarity, catalogue magnitude, HYS reference hypocentre, distance, back-azimuth, origin time.

  python discovery/discovery_extract_ridgecrest.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from obspy import UTCDateTime, read
from scipy.signal import butter, sosfiltfilt

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from picking.eval_shift_invariance import load_sbc  # noqa: E402
from discovery.ridgecrest_dd import load_reference  # noqa: E402
from picking.sweep_stead_c2f_threshold import load_model  # noqa: E402

FS, T, P_AT = 100.0, 6000, 1500


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/ridgecrest"))
    p.add_argument("--ckpt", type=Path, default=Path("checkpoints/huygensnet_c2f.pt"))
    p.add_argument("--pn", type=Path, default=Path("checkpoints/phasenet_aug.pt"))
    p.add_argument("--out", type=Path, default=Path("outputs/discovery/ridgecrest_features.npz"))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def load_raw(path: Path):
    st = read(str(path))
    st.merge(method=1, fill_value=0)
    comps = {tr.stats.channel[-1]: tr for tr in st}
    if not all(c in comps for c in "ENZ"):
        return None
    t0 = max(comps[c].stats.starttime for c in "ENZ")
    t1 = min(comps[c].stats.endtime for c in "ENZ")
    raw = [comps[c].copy().trim(t0, t1).data.astype(np.float64) for c in "ENZ"]
    n = min(len(x) for x in raw)
    raw = np.stack([x[:n] - x[:n].mean() for x in raw])
    sos = butter(4, [1.0, 45.0], btype="bandpass", fs=FS, output="sos")
    return t0, raw.astype(np.float32), sosfiltfilt(sos, raw, axis=1).astype(np.float32)


@torch.no_grad()
def c2f_features(model, x):
    """x (B, 3, T) ENZ, per-channel standardised → dict of full-length outputs and coarse branch fields."""
    x = x.transpose(1, 2).contiguous()
    b = x.size(0)
    skip_hi, skip_mid, z = model.encoder(x)
    if z.size(1) != model.coarse_len:
        z = model._up(z, model.coarse_len)
    h_real = model.coarse_proj(z)
    h_imag = torch.zeros_like(h_real)
    rho = model.medium_from_h(h_real)
    t_c = model.t_coarse.expand(b, -1, -1)
    h_real, h_imag = model._propagate(h_real, h_imag, model.shared, t_c, rho)
    p_real, p_imag = model._propagate(h_real, h_imag, model.p_layers, t_c, rho)
    s_real, s_imag = model._propagate(h_real, h_imag, model.s_layers, t_c, rho)
    out = model(x)
    d = {k: out[k].float() for k in ("p_wave", "s_wave", "p_ref", "s_ref", "p", "s", "rho", "det")}
    d.update({"p_real": p_real.float(), "p_imag": p_imag.float(), "s_real": s_real.float(), "s_imag": s_imag.float()})
    return d


class PNHook:
    def __init__(self, model):
        self.acts = []
        for blk in model.up_branch:
            blk[3].register_forward_hook(lambda m, i, o: self.acts.append(o))
        model.down_branch[-1][1].register_forward_hook(lambda m, i, o: self.acts.append(o))

    @torch.no_grad()
    def run(self, model, x, idx):
        self.acts = []
        model(x)
        feats = []
        for a in self.acts:
            a = F.interpolate(a.float(), size=T, mode="linear", align_corners=False)
            feats.append(torch.stack([a[k, :, i] for k, i in enumerate(idx)]))
        return torch.cat(feats, 1)


def classical(raw_z, filt, p, s):
    """Classical descriptors around analyst P (index p) and S (index s or -1) within the window."""
    pre = filt[:, max(0, p - 300):p - 10]
    post = filt[:, p:p + 200]
    noise = float(np.sqrt((pre ** 2).mean()) + 1e-9)
    env = np.abs(filt[2])
    z0 = raw_z[max(0, p - 100):p - 5].mean()
    fm = {f"fm_{w}": float((raw_z[p:p + w] - z0).sum() / (np.abs(raw_z[p:p + 100] - z0).max() + 1e-9))
          for w in (3, 5, 10, 20)}
    fm["fm_peak"] = float(np.sign(raw_z[p + np.argmax(np.abs(raw_z[p:p + 20] - z0))] - z0))
    sta = np.convolve(env ** 2, np.ones(50) / 50, "same")
    lta = np.convolve(env ** 2, np.ones(500) / 500, "same") + 1e-12
    seg = filt[2, p:p + 100]
    zc = np.count_nonzero(np.diff(np.sign(seg)))
    rise = env[p:p + 100]
    d = {"snr_p": float(np.log10(np.sqrt((post ** 2).mean()) / noise)),
         "log_amp_p": float(np.log10(np.abs(post).max() + 1e-9)),
         "onset_sharp": float(np.argmax(rise >= 0.5 * rise.max()) / FS),
         "stalta_p": float(np.log10((sta / lta)[p - 20:p + 50].max())),
         "dom_freq_p": float(zc / 2.0),
         "sp_time": float((s - p) / FS) if s > 0 else np.nan,
         "log_sp_ratio": float(np.log10(np.abs(filt[:, s:s + 200]).max() / (np.abs(post).max() + 1e-9))) if s > 0 else np.nan}
    sd = filt.std(1) + 1e-9
    for ci, c in enumerate("ENZ"):
        d[f"p_rel_{c}"] = float(np.log10(np.sqrt((filt[ci, p:p + 200] ** 2).mean()) / sd[ci]))
        d[f"s_rel_{c}"] = float(np.log10(np.sqrt((filt[ci, s:s + 200] ** 2).mean()) / sd[ci])) if s > 0 else np.nan
    d["hv_p"] = float(np.log10(np.sqrt((filt[:2, p:p + 200] ** 2).mean()) / (np.sqrt((filt[2, p:p + 200] ** 2).mean()) + 1e-9)))
    spec = np.abs(np.fft.rfft(filt[2, p:p + 200] * np.hanning(200))) ** 2
    f = np.fft.rfftfreq(200, 1 / FS)
    d["spec_hi_lo_p"] = float(np.log10(spec[(f >= 10) & (f < 45)].sum() / (spec[(f >= 1) & (f < 5)].sum() + 1e-12)))
    d["spec_centroid_p"] = float((f * spec).sum() / (spec.sum() + 1e-12))
    d["log_win_std"] = float(np.log10(sd.mean()))
    fm.update(d)
    return fm


def main():
    args = parse_args()
    device = torch.device(args.device)
    stations = pd.read_csv(args.data_dir / "stations.csv").set_index("station")
    cat = pd.read_csv(args.data_dir / "catalog.csv").set_index("event_id")
    ref = load_reference(args.data_dir / "reference/rc_20190706.gc")
    picks = pd.read_csv(args.data_dir / "picks.csv")
    picks = picks[(picks["mode"] == "manual") & picks.station.isin(stations.index) & picks.phase.isin(["P", "S"])]
    picks = picks.drop_duplicates(["event_id", "station", "phase"])
    P = picks[picks.phase == "P"].set_index(["event_id", "station"])
    S = picks[picks.phase == "S"].set_index(["event_id", "station"])

    model = load_model(args.ckpt, device)[0].eval()
    _, pn = load_sbc(args.pn, device)
    hook = PNHook(pn)

    rows, F_ours, F_pn, snip = [], {k: [] for k in ("pf", "sf", "rho")}, [], []
    for sta in stations.index:
        files = list((args.data_dir / "wave").glob(f"*.{sta}.mseed"))
        if not files:
            continue
        loaded = load_raw(files[0])
        if loaded is None:
            continue
        t0, raw, filt = loaded
        sel = P.xs(sta, level="station") if sta in P.index.get_level_values(1) else None
        if sel is None:
            continue
        items = []
        for ev, r in sel.iterrows():
            ip = int(round((UTCDateTime(r.time) - t0) * FS))
            a = ip - P_AT
            if a < 0 or a + T > raw.shape[1]:
                continue
            s_idx = -1
            if (ev, sta) in S.index:
                s_idx = int(round((UTCDateTime(S.loc[(ev, sta)].time) - t0) * FS)) - a
                if not (P_AT < s_idx < T - 200):
                    s_idx = -1
            items.append((ev, a, s_idx, r.polarity, r.onset))
        for k0 in range(0, len(items), args.batch_size):
            chunk = items[k0:k0 + args.batch_size]
            w = np.stack([filt[:, a:a + T] for _, a, _, _, _ in chunk])
            x = torch.from_numpy(w).to(device)
            x = (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True).clamp_min(1e-6)
            o = c2f_features(model, x)
            sidx = [s if s > 0 else P_AT for _, _, s, _, _ in chunk]
            pn_p = hook.run(pn, x, [P_AT] * len(chunk)).cpu().numpy()
            pn_s = hook.run(pn, x, sidx).cpu().numpy()
            cb = lambda i: min(model.coarse_len - 1, i * model.coarse_len // T)
            for k, (ev, a, s_idx, pol, onset) in enumerate(chunk):
                si = s_idx if s_idx > 0 else P_AT
                rec = {"event_id": int(ev), "station": sta, "win_start": str(t0 + a / FS), "has_s": s_idx > 0,
                       "polarity": pol, "onset": onset}
                for ph, i in (("p", P_AT), ("s", si)):
                    wv, rf = float(o[f"{ph}_wave"][k, i]), float(o[f"{ph}_ref"][k, i])
                    rec.update({f"{ph}_w": wv, f"{ph}_r": rf, f"{ph}_gate": float(torch.sigmoid(torch.tensor(wv))),
                            f"{ph}_logit": float(o[ph][k, i]),
                            f"{ph}_argmax_off": float((int(o[ph][k, max(0, i - 100):i + 100].argmax()) + max(0, i - 100) - i) / FS),
                            f"{ph}_wave_argmax_off": float((int(o[f"{ph}_wave"][k, max(0, i - 100):i + 100].argmax()) + max(0, i - 100) - i) / FS)})
                rho = o["rho"][k].cpu().numpy()
                rec.update({"rho_p": float(rho[cb(P_AT)]), "rho_pre": float(rho[:cb(P_AT) - 5].mean()),
                        "rho_post": float(rho[cb(P_AT):cb(P_AT) + 25].mean()), "rho_s": float(rho[cb(si)]),
                        "det": float(torch.sigmoid(o["det"][k]))})
                rec.update(classical(raw[2, a:a + T], filt[:, a:a + T], P_AT, s_idx))
                rows.append(rec)
                F_ours["pf"].append(torch.cat([o["p_real"][k, cb(P_AT)], o["p_imag"][k, cb(P_AT)]]).cpu().numpy())
                F_ours["sf"].append(torch.cat([o["s_real"][k, cb(si)], o["s_imag"][k, cb(si)]]).cpu().numpy())
                F_ours["rho"].append(rho[::5].astype(np.float16))
                F_pn.append(np.concatenate([pn_p[k], pn_s[k]]))
                snip.append(np.stack([raw[2, a + P_AT - 50:a + P_AT + 150], filt[2, a + P_AT - 50:a + P_AT + 150]]).astype(np.float32))
        print(f"  [{sta}] n={len(items)}", flush=True)

    df = pd.DataFrame(rows)
    sxy = stations.loc[df.station]
    df["sta_lat"], df["sta_lon"] = sxy.lat.to_numpy(), sxy.lon.to_numpy()
    df["mag"] = cat.mag.reindex(df.event_id).to_numpy()
    df["cat_time"] = cat.time.reindex(df.event_id).to_numpy()
    for c in ("lat", "lon", "depth"):
        df[f"ref_{c}"] = ref[c].reindex(df.event_id).to_numpy()
        df[f"cat_{c}"] = cat[{"lat": "lat", "lon": "lon", "depth": "depth_km"}[c]].reindex(df.event_id).to_numpy()
    lat = df.ref_lat.fillna(df.cat_lat)
    lon = df.ref_lon.fillna(df.cat_lon)
    k = 111.19
    dx = (lon - df.sta_lon) * k * np.cos(np.radians(df.sta_lat))
    dy = (lat - df.sta_lat) * k
    df["epi_km"] = np.hypot(dx, dy)
    df["hypo_km"] = np.hypot(df.epi_km, df.ref_depth.fillna(df.cat_depth))
    df["baz"] = np.degrees(np.arctan2(dx, dy)) % 360
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out.with_suffix(".csv"), index=False)
    np.savez_compressed(args.out, pf=np.stack(F_ours["pf"]), sf=np.stack(F_ours["sf"]), rho=np.stack(F_ours["rho"]),
                        pn=np.stack(F_pn), snip=np.stack(snip))
    print(f"[done] {len(df)} rows → {args.out}", flush=True)


if __name__ == "__main__":
    main()
