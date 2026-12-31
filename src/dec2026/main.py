from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

DATA = Path("../../data")
# Data are numpy arrays


def load_file(filepath: Path):
    return np.load(filepath, allow_pickle=True)


def split_windows(times, gap=60):
    """Split times (unix seconds) into sorted runs with no step longer than `gap`."""
    times = np.sort(np.asarray(times))
    return [
        w.tolist() for w in np.split(times, np.flatnonzero(np.diff(times) > gap) + 1)
    ]


def column_check(window, cols):
    """Averages (nT) that show which component is really north.

    `window` is a time-ordered list of (stations, features) readings, one per minute.
    For each component:
      dusk, dawn: mean at 60-75 MAGLAT for 15-21 and 0-6 MLT.
                  North should be positive at dusk and negative at dawn.
      low:        mean at 40-50 MAGLAT in four 6-hour MLT sectors (from 0 MLT),
                  for the hour when that component's average is furthest from zero.
                  In a storm, north should be negative in all four.
    """
    data = np.stack(window)  # (times, stations, features)
    lat, mlt = data[..., cols.index("MAGLAT")], data[..., cols.index("MLT")]
    auroral = (lat >= 60) & (lat < 75)
    low = (lat >= 40) & (lat < 50)

    out = {}
    for name in ("dbe_nez", "dbn_nez"):
        v = data[..., cols.index(name)]
        hours = []
        for i in range(0, len(v), 60):
            h = slice(i, i + 60)
            sectors = [
                v[h][low[h] & (mlt[h] >= q) & (mlt[h] < q + 6)] for q in (0, 6, 12, 18)
            ]
            # an hour only counts if every sector has a reading
            if all(np.isfinite(x).any() for x in sectors):
                hours.append([np.nanmean(x) for x in sectors])
        strongest = max(hours, key=lambda x: abs(np.mean(x)), default=[np.nan] * 4)
        out[name] = {
            "dusk": np.nanmean(v[auroral & (mlt >= 15) & (mlt < 21)]),
            "dawn": np.nanmean(v[auroral & (mlt < 6)]),
            "low": [float(x) for x in strongest],
        }
    return out


if __name__ == "__main__":
    omni_features = load_file(DATA / "omni_features.p")
    print(omni_features)

    supermag_features = load_file(DATA / "supermag_features.p")
    print(supermag_features)

    scalers = load_file(DATA / "scalers.p")
    print(scalers)

    val_data_2010 = load_file(DATA / "val_data_2010.p")
    print(val_data_2010[0].keys())

    cols = list(supermag_features)
    target = [cols.index("dbe_nez"), cols.index("dbn_nez")]  # east, north
    maglat = cols.index("MAGLAT")

    # reading at each future time: {unix seconds: (175 stations, 6 features)}
    readings = {
        int(s["future_dates"][0, 0]): s["future_supermag"][0] for s in val_data_2010
    }

    mlt = cols.index("MLT")
    errs, matched, total = [], 0, 0
    for t, now in readings.items():
        then = readings.get(t - 30 * 60)
        if then is None:
            continue
        a = now[~np.isnan(now[:, maglat])]  # stations present now
        b = then[~np.isnan(then[:, maglat])]  # stations present 30 min ago
        if not len(a) or not len(b):
            continue

        dlat = np.abs(a[:, None, maglat] - b[None, :, maglat])
        # MLT difference minus the expected 0.5 h, wrapped around midnight
        dmlt = np.abs((a[:, None, mlt] - b[None, :, mlt] - 0.5 + 12) % 24 - 12)
        cost = np.where((dlat < 0.05) & (dmlt < 0.25), dlat + dmlt, np.inf)

        j = cost.argmin(axis=1)  # best "then" for each "now"
        i = cost.argmin(axis=0)  # best "now" for each "then"
        n = np.arange(len(a))
        ok = np.isfinite(cost[n, j]) & (i[j] == n)
        errs.append(a[ok][:, target] - b[j[ok]][:, target])
        matched, total = matched + ok.sum(), total + len(a)

    errs = np.concatenate(errs)  # (station-times, 2)
    print("scored times:", len(readings), "readings:", len(errs))
    print(f"matched {matched / total:.1%} of station readings")
    print("MAE  east, north:", np.nanmean(np.abs(errs), axis=0))
    print("RMSE east, north:", np.sqrt(np.nanmean(errs**2, axis=0)))

    print("\nColumn check, mean nT (low = 40-50 MAGLAT, MLT 0-6, 6-12, 12-18, 18-24)")
    for window in split_windows(list(readings)):
        check = column_check([readings[t] for t in window], cols)
        print(pd.to_datetime(window[0], unit="s").date())
        for name, c in check.items():
            low = " ".join(f"{x:6.1f}" for x in c["low"])
            print(f"  {name}  dusk {c['dusk']:6.1f}  dawn {c['dawn']:6.1f}  low {low}")
