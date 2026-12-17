#!/usr/bin/env python3
"""Download 2019 Ridgecrest continuous broadband data, SCEDC catalogue and analyst picks (SCEDC FDSN).

Outputs (under --out):
  stations.csv              network, station, lat, lon, elev (m)
  inventory.xml             channel-level inventory (HH?)
  wave/<NET>.<STA>.mseed    continuous HH? for [t0, t1), merged
  catalog.csv               event_id, time, lat, lon, depth_km, mag, mag_type
  picks.csv                 event_id, network, station, channel, phase, time, onset, polarity, mode, weight

  python picking/ridgecrest_download.py --t0 2019-07-06T08:00:00 --t1 2019-07-06T20:00:00
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from obspy import Stream, UTCDateTime
from obspy.clients.fdsn import Client

CENTER = (35.77, -117.60)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--t0", default="2019-07-06T08:00:00")
    p.add_argument("--t1", default="2019-07-06T20:00:00")
    p.add_argument("--radius", type=float, default=0.7, help="deg, stations and events")
    p.add_argument("--out", type=Path, default=Path("data/ridgecrest"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--skip-wave", action="store_true")
    p.add_argument("--skip-picks", action="store_true")
    return p.parse_args()


def download_station(client, net, sta, t0, t1, out):
    path = out / f"{net}.{sta}.mseed"
    if path.exists():
        return sta, "exists"
    st = Stream()
    t = t0
    while t < t1:
        te = min(t + 3600, t1)
        try:
            st += client.get_waveforms(net, sta, "*", "HH?", t, te)
        except Exception as e:  # noqa: BLE001
            print(f"  [warn] {sta} {t}: {str(e)[:80]}", flush=True)
        t = te
    if not st:
        return sta, "empty"
    st.merge(method=1, fill_value=0)
    st.trim(t0, t1)
    st.write(str(path), format="MSEED")
    return sta, f"{len(st)} traces"


def event_picks(client, eid):
    ev = client.get_events(eventid=eid, includearrivals=True)[0]
    org = ev.preferred_origin() or ev.origins[0]
    used = {a.pick_id.id: a.phase for a in org.arrivals}
    rows = []
    for pk in ev.picks:
        w = pk.waveform_id
        rows.append({"event_id": eid, "network": w.network_code, "station": w.station_code,
                     "channel": w.channel_code, "phase": used.get(pk.resource_id.id, pk.phase_hint),
                     "time": str(pk.time), "onset": pk.onset, "polarity": pk.polarity,
                     "mode": pk.evaluation_mode, "in_origin": pk.resource_id.id in used})
    return rows


def main():
    args = parse_args()
    t0, t1 = UTCDateTime(args.t0), UTCDateTime(args.t1)
    args.out.mkdir(parents=True, exist_ok=True)
    client = Client("SCEDC", timeout=120)

    inv = client.get_stations(network="CI", channel="HH?", latitude=CENTER[0], longitude=CENTER[1],
                              maxradius=args.radius, starttime=t0, endtime=t1, level="channel")
    inv.write(str(args.out / "inventory.xml"), format="STATIONXML")
    stas = [{"network": n.code, "station": s.code, "lat": s.latitude, "lon": s.longitude, "elev": s.elevation}
            for n in inv for s in n]
    pd.DataFrame(stas).to_csv(args.out / "stations.csv", index=False)
    print(f"[stations] {len(stas)}", flush=True)

    if not args.skip_wave:
        wdir = args.out / "wave"
        wdir.mkdir(exist_ok=True)
        with ThreadPoolExecutor(args.workers) as ex:
            futs = [ex.submit(download_station, Client("SCEDC", timeout=300), s["network"], s["station"], t0, t1, wdir)
                    for s in stas]
            for f in as_completed(futs):
                print("  [wave]", *f.result(), flush=True)

    cat = client.get_events(starttime=t0, endtime=t1, latitude=CENTER[0], longitude=CENTER[1],
                            maxradius=args.radius)
    rows = []
    for ev in cat:
        o = ev.preferred_origin() or ev.origins[0]
        m = ev.preferred_magnitude() or (ev.magnitudes[0] if ev.magnitudes else None)
        rows.append({"event_id": ev.resource_id.id.split("eventid=")[-1].split("/")[-1], "time": str(o.time),
                     "lat": o.latitude, "lon": o.longitude, "depth_km": (o.depth or 0) / 1000.0,
                     "mag": m.mag if m else None, "mag_type": m.magnitude_type if m else None})
    catdf = pd.DataFrame(rows).sort_values("time")
    catdf.to_csv(args.out / "catalog.csv", index=False)
    print(f"[catalog] {len(catdf)} events", flush=True)

    if not args.skip_picks:
        allp, n_err = [], 0
        with ThreadPoolExecutor(args.workers) as ex:
            futs = {ex.submit(event_picks, Client("SCEDC", timeout=120), e): e for e in catdf.event_id}
            for i, f in enumerate(as_completed(futs)):
                try:
                    allp += f.result()
                except Exception as e:  # noqa: BLE001
                    n_err += 1
                    print(f"  [warn] picks {futs[f]}: {str(e)[:80]}", flush=True)
                if (i + 1) % 200 == 0:
                    print(f"  [picks] {i + 1}/{len(futs)}", flush=True)
        pd.DataFrame(allp).to_csv(args.out / "picks.csv", index=False)
        print(f"[picks] {len(allp)} picks, {n_err} events failed", flush=True)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
