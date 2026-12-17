#!/usr/bin/env python3
"""Salton out-of-sample test, step 1: candidate (event, station) pairs from geometry + catalog only.
Frozen rules: discovery/protocols/SALTON_OOS_PREREG.md §2. No waveform and no beta is touched here.
Output: discovery/data/scedc_post2018/candidates.csv (+ per-station counts printed)."""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd

D = Path("discovery/data/scedc_post2018")
CELL = (-116.375, 33.375); G = 0.25

def load_catalog():
    fr = []
    for f in sorted(glob.glob(str(D / "catalog/cat_*.txt"))):
        df = pd.read_csv(f, sep="|", skipinitialspace=True)
        df.columns = [c.strip().lstrip("#") for c in df.columns]
        fr.append(df)
    c = pd.concat(fr, ignore_index=True)
    c = c.rename(columns={"EventID": "evid", "Time": "time", "Latitude": "lat", "Longtitude": "lon", "Depth/km": "depth", "Magnitude": "mag", "ET": "et"})
    c["et"] = c["et"].astype(str).str.strip()
    c = c[c.et == "eq"].copy()
    c["time"] = pd.to_datetime(c["time"].astype(str).str.strip(), format="%Y/%m/%d %H:%M:%S.%f")
    c = c[(c.time >= "2019-01-01") & (c.time < "2026-01-01") & (c.mag >= 1.0)]
    ridge = c.lat.between(35.4, 36.2) & c.lon.between(-118.0, -117.2) & (c.time >= "2019-07-04")
    print(f"catalog eq M>=1: {len(c)}; Ridgecrest-rule excluded: {int(ridge.sum())}")
    return c[~ridge].drop_duplicates("evid").reset_index(drop=True)

def load_stations():
    sites = pd.read_csv(D / "stead_socal_sites.csv")
    pref = pd.read_csv(D / "stead_site_rtype.csv").set_index("site").rtype.to_dict() if (D / "stead_site_rtype.csv").exists() else {}
    fr = []
    for f in glob.glob(str(D / "stations/*.txt")):
        if Path(f).stat().st_size == 0 or open(f).read(1) != "#": continue
        df = pd.read_csv(f, sep="|", skipinitialspace=True, dtype=str)
        if df.empty: continue
        df.columns = [c.strip().lstrip("#") for c in df.columns]
        fr.append(df)
    ch = pd.concat(fr, ignore_index=True)
    ch = ch.rename(columns={"Network": "net", "Station": "sta", "Location": "loc", "Channel": "cha", "Latitude": "lat", "Longitude": "lon", "SampleRate": "sr", "StartTime": "t0", "EndTime": "t1"})
    for k in ("net", "sta", "loc", "cha"): ch[k] = ch[k].fillna("").astype(str).str.strip()
    ch["site"] = ch.net + "." + ch.sta
    ch = ch[ch.site.isin(sites.site)]
    ch["band"] = ch.cha.str[:2]
    ch["t0"] = pd.to_datetime(ch.t0.str.strip().str.slice(0, 19).str.replace("T", " "), errors="coerce")
    t1 = ch.t1.fillna("").str.strip().str.slice(0, 19); t1 = t1.where(~(t1.eq("") | (t1.str[:4] >= "2200")), "2200-01-01 00:00:00")
    ch["t1"] = pd.to_datetime(t1.str.replace("T", " "), errors="coerce")
    ch["lat"] = ch.lat.astype(float); ch["lon"] = ch.lon.astype(float)
    ch = ch[ch.band.isin(["HH", "EH", "BH", "HL", "HN", "EL"]) & ch.cha.str[2].isin(list("ZNE12"))]
    ch["pref"] = ch.apply(lambda r: r.band == pref.get(r.site, ""), axis=1)
    return sites, ch

def haversine(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))

def main():
    cat = load_catalog(); sites, ch = load_stations()
    # one coordinate per site (latest epoch)
    sc = ch.sort_values("t0").groupby("site").agg(lat=("lat", "last"), lon=("lon", "last"), t0=("t0", "min"), t1=("t1", "max")).reset_index()
    print(f"STEAD sites: {len(sites)}; with post-2018 channel epochs: {len(sc)}")
    rows = []
    elat, elon = cat.lat.values, cat.lon.values
    for _, s in sc.iterrows():
        d = haversine(elat, elon, s.lat, s.lon)
        m = (d >= 20) & (d <= 120) & (cat.time.values >= np.datetime64(s.t0)) & (cat.time.values <= np.datetime64(s.t1))
        if not m.any(): continue
        sub = cat.loc[m, ["evid", "time", "lat", "lon", "depth", "mag"]].copy()
        sub["site"] = s.site; sub["rcv_lat"] = s.lat; sub["rcv_lon"] = s.lon; sub["dist_km"] = d[m]
        rows.append(sub)
    c = pd.concat(rows, ignore_index=True)
    c["mid_lon"] = 0.5 * (c.lon + c.rcv_lon); c["mid_lat"] = 0.5 * (c.lat + c.rcv_lat)
    gx = (np.floor(c.mid_lon / G) * G + G / 2).round(3); gy = (np.floor(c.mid_lat / G) * G + G / 2).round(3)
    c["in_cell"] = (gx == CELL[0]) & (gy == CELL[1])
    c["src_in_cell"] = c.lon.between(CELL[0] - G / 2, CELL[0] + G / 2, inclusive="left") & c.lat.between(CELL[1] - G / 2, CELL[1] + G / 2, inclusive="left")
    c.to_csv(D / "candidates.csv", index=False)
    k = c.groupby("site").in_cell.agg(["sum", "size"]).rename(columns={"sum": "n_in", "size": "n_all"})
    k = k[k.n_in >= 2].sort_values("n_in", ascending=False)
    print(f"candidate pairs: {len(c)}; in-cell: {int(c.in_cell.sum())}; stations with >=2 in-cell candidates: {len(k)}")
    print(k.to_string())
    print(f"unique events needed (in-cell, those stations): {c[c.in_cell & c.site.isin(k.index)].evid.nunique()}")

if __name__ == "__main__":
    main()
