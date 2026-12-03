# Description {{{
"""
Nuclear entry in the confinement experiment (all 600 runs), from the time series of every run (ce_.csv, nu_.csv),
in model units:
    entry          first time the NE centroid passes row 1 (y = 2.0)
    P_n max        maximum NE perimeter before entry (the whole run when the NE never enters), over the rest value
    separation     g_c - g_n (vertical distance between the PM and NE centroids) at entry
    PM perimeter   at entry, over its rest value
    T_c            time_rear_y3 of the post-processed table; crossed = finite T_c
Runs: results/sensitivity/multi/hole_length_min_h_kt_nuce/ of this example (params/confinement/launcher.json).
Needs ../tables/confinement/hole_length_min_h_kt_nuce_ce.csv (post_processing_multi.py confinement).
Output: ../tables/confinement/confinement_entry.csv (one row per run)
Run: python3 entry_confinement.py
"""
# }}}

# Libraries {{{
import os, re, sys, glob
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
# }}}

# Parameters {{{
FOLDER = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(FOLDER, "..", "..", "results", "sensitivity", "multi", "hole_length_min_h_kt_nuce")
TABLES = os.path.join(FOLDER, "..", "tables", "confinement")
KEYS = ["hole_length", "min_h", "kt_nu_to_ce", "seed"]
# }}}

# Functions {{{
# One run: entry, deformation before entry, separation and PM perimeter at entry {{{
def One(d):
    m = re.search(r"hole_length_([\d.e+-]+)_min_h_([\d.e+-]+)_kt_nuce([\d.e+-]+)/seed_(\d+)", d)
    ell, f, kt, seed = float(m.group(1)), float(m.group(2)), float(m.group(3)), int(m.group(4))
    ce = pd.read_csv(os.path.join(d, "ce_.csv"), usecols = ["time", "centroid_y", "perimeter"])
    nu = pd.read_csv(os.path.join(d, "nu_.csv"), usecols = ["time", "centroid_y", "perimeter"])
    n = min(len(ce), len(nu))
    ce, nu = ce.iloc[:n], nu.iloc[:n]
    t, gy = ce.time.values, nu.centroid_y.values
    entered = (gy >= 2.0).any()
    k = int(np.argmax(gy >= 2.0)) if entered else n
    out = dict(hole_length = ell, min_h = f, kt_nu_to_ce = kt, seed = seed, entered = entered,
               t_entry = t[k] if entered else np.inf,
               pn_max = nu.perimeter.values[:max(k, 1)].max()/nu.perimeter.iloc[0],
               sep_entry = (ce.centroid_y.values[k] - gy[k]) if entered else np.nan,
               pc_entry = ce.perimeter.values[k]/ce.perimeter.iloc[0] if entered else np.nan)
    return out
def Collect():
    dirs = sorted(glob.glob(os.path.join(RAW, "*", "seed_*")))
    assert len(dirs) == 600, len(dirs)
    with ProcessPoolExecutor(8) as ex:
        e = pd.DataFrame(list(ex.map(One, dirs, chunksize = 10)))
    t = pd.read_csv(os.path.join(TABLES, "hole_length_min_h_kt_nuce_ce.csv"))[KEYS + ["time_rear_y3"]]
    e = e.merge(t, on = KEYS, validate = "one_to_one")
    e["crossed"] = np.isfinite(e.time_rear_y3)
    e.to_csv(os.path.join(TABLES, "confinement_entry.csv"), index = False)
    return e
# }}}
# }}}

if __name__ == "__main__":
    e = Collect()
    print(f"runs {len(e)}, crossers {int(e.crossed.sum())}, NE entered without crossing {int((e.entered & ~e.crossed).sum())}")
