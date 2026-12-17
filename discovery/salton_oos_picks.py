#!/usr/bin/env python3
"""Salton OOS step 2: sample pairs per station (seed 42) and keep those with a catalog P pick.
Rules: discovery/protocols/SALTON_OOS_PREREG.md §2 (in-cell cap 200, control cap 150 per station, stations with >=2 in-cell candidates).
Fetches SCEDC phase files (public S3) only for events that are needed, walking each station's random order."""
import sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, requests

D = Path("discovery/data/scedc_post2018"); PH = D / "phases"; PH.mkdir(exist_ok=True)
CAP = {True: 200, False: 150}
S3 = "https://scedc-pds.s3.amazonaws.com/event_phases/{y}/{y}_{doy:03d}/{evid}.phase"

def fetch(row):
    evid, t = row
    f = PH / f"{evid}.phase"
    if f.exists(): return
    url = S3.format(y=t.year, doy=t.dayofyear, evid=evid)
    for _ in range(3):
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 200: f.write_text(r.text); return
            if r.status_code == 404: f.write_text(""); return
        except Exception: time.sleep(1)

def p_picks(evid):
    f = PH / f"{evid}.phase"
    if not f.exists(): return None
    out = {}
    for ln in f.read_text().splitlines()[1:]:
        p = ln.split()
        if len(p) >= 12 and p[7] == "P":
            site = f"{p[0]}.{p[1]}"
            out.setdefault(site, float(p[-1]))
    return out

def main():
    c = pd.read_csv(D / "candidates.csv", parse_dates=["time"])
    k = c.groupby("site").in_cell.sum(); sites = k[k >= 2].index
    c = c[c.site.isin(sites)].copy()
    rng = np.random.default_rng(42)
    c["r"] = rng.random(len(c)); c = c.sort_values(["site", "in_cell", "r"])
    c["rank"] = c.groupby(["site", "in_cell"]).cumcount()
    evt = c.drop_duplicates("evid").set_index("evid").time
    chosen = {}; depth = 3
    while True:
        need = c[c["rank"] < depth * c.in_cell.map(CAP)]
        ev = [e for e in need.evid.unique() if not (PH / f"{e}.phase").exists()]
        print(f"depth x{depth}: fetching {len(ev)} phase files", flush=True)
        with ThreadPoolExecutor(32) as ex: list(ex.map(fetch, [(e, evt[e]) for e in ev]))
        cache = {}
        sel = []; short = []
        for (site, inc), g in need.groupby(["site", "in_cell"]):
            got = []
            for r in g.itertuples():
                if r.evid not in cache: cache[r.evid] = p_picks(r.evid) or {}
                tt = cache[r.evid].get(site)
                if tt is not None: got.append((r.Index, tt))
                if len(got) >= CAP[inc]: break
            if len(got) < CAP[inc] and len(g) == (c[(c.site == site) & (c.in_cell == inc)]["rank"] < depth * CAP[inc]).sum() and len(g) < (c.site.eq(site) & c.in_cell.eq(inc)).sum():
                short.append((site, inc))
            sel += got
        if not short or depth >= 12: break
        print(f"  {len(short)} station-classes short of cap; extending", flush=True)
        depth *= 2
    idx, tt = zip(*sel)
    s = c.loc[list(idx)].copy(); s["p_tt"] = tt
    s.drop(columns=["r", "rank"]).to_csv(D / "selected_pairs.csv", index=False)
    t = s.groupby("site").in_cell.agg(n_in="sum", n_all="size"); t["n_ctrl"] = t.n_all - t.n_in
    print(t.sort_values("n_in", ascending=False).to_string())
    print(f"selected pairs: {len(s)}; in-cell {int(s.in_cell.sum())}; stations with >=2 in & >=2 ctrl: {int(((t.n_in>=2)&(t.n_ctrl>=2)).sum())}")

if __name__ == "__main__":
    main()
