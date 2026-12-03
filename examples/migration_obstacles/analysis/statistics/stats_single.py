# Libraries {{{
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import page_trend_test
from statsmodels.stats.multitest import multipletests
import os, sys
from itertools import combinations
# }}}

# Parameters {{{
# Treatment parameter (first argument) and its three levels
LEVELS = {"min_h" : [0.5, 1.0, 2.0],     # protrusion magnitude f_a
          "min_w" : [5.0, 10.0, 20.0],   # protrusion width l_a
          "prot_freq" : [1, 2, 4]}       # protrusion frequency
VALUE_COL = sys.argv[1] if len(sys.argv) > 1 else ""
if not VALUE_COL in LEVELS:
    raise SystemExit("Usage: python3 stats_single.py {min_h|min_w|prot_freq}")
VALUES = LEVELS[VALUE_COL]

VALUE_NAME = "value"
# Input tables (post-processing) and output folder, relative to this file
HERE = os.path.dirname(os.path.abspath(__file__))
TABLES = os.path.join(HERE, "..", "tables", "single")
OUTPUT = os.path.join(HERE, "single")
os.makedirs(OUTPUT, exist_ok = True)

ALPHA = 0.05
TESTS = {"ce" : [
         # 'time_rear_y1',
         # 'time_rear_y2',
         'time_rear_y3',
         # 'area_avg',
         'perimeter_avg',
         'bending_energy_avg',
         'force_ea_avg',
         ],
         "nu" : [
         # 'time_rear_y1',
         # 'time_rear_y2',
         'time_rear_y3',
         # 'area_avg',
         'perimeter_avg',
         'bending_energy_avg',
         ]}
# Monotonic assumption
MONOTONIC_LIST = []
# }}}

# Functions {{{
# Friedman test {{{
def FriedmanTest(df):
    # Get organised samples
    datas = [df[df[VALUE_NAME] == value].sort_values("seed") for value in VALUES]
    # For Kendall's W
    numValues = len(VALUES)
    numSeeds = len(datas[0])
    kendall_den = (numSeeds*(numValues - 1))
    # Compute Friedman test and Kendall's W
    friedmanValues = {}
    tests = ["perimeter_avg_ce", "perimeter_avg_nu",
             "bending_energy_avg_ce", "bending_energy_avg_nu",
             "time_rear_y3_ce", "force_ea_avg"]
    for key in tests:
        # Test for each key
        arrays = [data[key] for data in datas]
        stat, p = stats.friedmanchisquare(*arrays)
        W = stat/kendall_den
        friedmanValues[key] = [stat, p, W]
    friedmanValues = pd.DataFrame(friedmanValues, index = ["stat", "p", "W"]).transpose()
    friedmanValues = friedmanValues.sort_values("p")
    # Compute corrected p values
    significant, p_cor, _, _ = multipletests(friedmanValues["p"],
                                             alpha = 0.05, method = "holm")
    friedmanValues["p_cor"] = p_cor
    friedmanValues["significant"] = significant
    return friedmanValues
# }}}
# Add variables {{{
def AddVariables(df):
    df["time_front_rear_y1"] = df["time_rear_y1"] - df["time_front_y1"]
    df["time_front_rear_y2"] = df["time_rear_y2"] - df["time_front_y2"]
    df["time_front_rear_y3"] = df["time_rear_y3"] - df["time_front_y3"]
    return df
# }}}
# }}}

# Read cell and nucleus (one row per run in each)
KEYS = ["value", "seed"]
df_ce = pd.read_csv(os.path.join(TABLES, f"{VALUE_COL}_ce.csv")).drop(columns = "Unnamed: 0")
df_nu = pd.read_csv(os.path.join(TABLES, f"{VALUE_COL}_nu.csv")).drop(columns = "Unnamed: 0")
# Merge data frames: runs paired by their keys, shared columns suffixed _ce / _nu
df = df_ce.merge(df_nu, on = KEYS, suffixes = ("_ce", "_nu"), validate = "one_to_one")
assert len(df) == len(df_ce) == len(df_nu)

# Friedman test
friedmanValues = FriedmanTest(df)
friedmanValues.to_csv(os.path.join(OUTPUT, VALUE_COL + "_friedman.csv"))
# Post-hoc test: Wilcoxon
significant_vars = friedmanValues[friedmanValues.significant == True].index.tolist()
# Wilcoxon test
wilcoxon = []
pairs = list(combinations(VALUES, 2))
for var in significant_vars:
    for pair in pairs:
        values0 = df[df.value == pair[0]].sort_values("seed")[var].values
        values1 = df[df.value == pair[1]].sort_values("seed")[var].values
        stat, p = stats.wilcoxon(values0, values1, zero_method = 'zsplit')
        wilcoxon.append({'variable' : var,
                         'v1' : pair[0],
                         'v2' : pair[1],
                         'stat' : stat,
                         'p' : p})
wilcoxon = pd.DataFrame(wilcoxon)
if len(wilcoxon) > 0:
    # Correction
    _, p_cor, _, _ = multipletests(wilcoxon["p"], method = "holm")
    wilcoxon["p_cor"] = p_cor
    wilcoxon["significant"] = wilcoxon.p_cor < ALPHA
wilcoxon.to_csv(os.path.join(OUTPUT, VALUE_COL + "_wilcoxon.csv"))
