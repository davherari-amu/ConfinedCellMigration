# Libraries {{{
import os, sys

import numpy as np
import pandas as pd
import getopt, json
from statsmodels.stats.multitest import multipletests

import glob
from itertools import product

# From R
import rpy2.robjects as ro
from rpy2.robjects.packages import importr
from rpy2.robjects import pandas2ri, default_converter
from rpy2.robjects.conversion import localconverter

import warnings
# }}}

# Configuration {{{
artool = importr('ARTool')
converter = default_converter + pandas2ri.converter
warnings.filterwarnings("ignore", message="Error while trying to convert",
                        category = UserWarning)
# }}}

# Internal parameters {{{
# Hole row y
row_y1 = 2.0
row_y2 = 3.5
row_y3 = 5.0
exit_y = 5.5
# }}}

# Parameters {{{
# Input tables (post-processing) and output folder, relative to this file
HERE = os.path.dirname(os.path.abspath(__file__))
TABLES = os.path.join(HERE, "..", "tables", "confinement")
OUTPUT = os.path.join(HERE, "confinement")
os.makedirs(OUTPUT, exist_ok = True)

CASE = "hole_length_min_h_kt_nuce"
VARIABLE_NAMES = ["hole_length", "min_h", "kt_nu_to_ce"]
VALUES = [[4.0, 4.5, 5.0, 5.5], [0.5, 1.0, 2.0],
          [2.5, 5.0, 10.0, 20.0, 40.0]]
SEEDS = [0, 1, 2, 3, 4, 5, 7, 8, 9]

SURFS = ["ce", "nu"]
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
# }}}

# Functions {{{
# Art ANOVA {{{
def art_anova_one_variable(df, in_vars, response_var):
    subset = df[in_vars + ['seed', response_var]].rename(
        columns = {response_var: 'response'})

    with localconverter(converter):
        ro.globalenv['df_r'] = ro.conversion.py2rpy(subset)

        for var_name in in_vars:
            ro.r(f'df_r${var_name} <- factor(df_r${var_name})')
        ro.r('df_r$seed <- factor(df_r$seed)')

        product = " * ".join(in_vars)
        ro.r(f'model <- art(response ~ {product} + Error(seed), data = df_r)')

        anova_result = ro.r('anova(model)')

    return anova_result
# }}}
# Art Post-hoc {{{
def art_post_hoc(df, in_vars, response_var, factor, by=None,
                 adjust="none", interaction=False):
    subset = df[in_vars + ['seed', response_var]].rename(
        columns={response_var: 'response'})

    with localconverter(converter):
        ro.globalenv['df_r'] = ro.conversion.py2rpy(subset)

        for var_name in in_vars:
            ro.r(f'df_r${var_name} <- factor(df_r${var_name})')
        ro.r('df_r$seed <- factor(df_r$seed)')

        product = " * ".join(in_vars)

        if interaction and by is not None:
            # Use mixed-effects specification for simple effects
            ro.r(f'model <- art(response ~ {product} + (1|seed), data = df_r)')
            ro.r(f'm_lm <- artlm(model, "{factor}")')
            ro.r(f'emm <- emmeans::emmeans(m_lm, ~ {factor} | {by})')
            result = ro.r(f'as.data.frame(pairs(emm, adjust = "{adjust}"))')
        else:
            # Original repeated-measures form for main effects
            ro.r(f'model <- art(response ~ {product} + Error(seed), data = df_r)')
            cmd = f'art.con(model, "{factor}", adjust = "{adjust}")'
            result = ro.r(f'as.data.frame({cmd})')

    result['variable'] = response_var
    return result
# }}}
# art con (Post-hocs) {{{
def art_con(df, in_vars, response_var, term):
    subset = df[in_vars + ['seed', response_var]].rename(columns = {response_var: 'response'})
    with localconverter(converter):
        ro.globalenv['df_r'] = ro.conversion.py2rpy(subset)
        for var_name in in_vars:
            ro.r(f'df_r${var_name} <- factor(df_r${var_name})')
        ro.r('df_r$seed <- factor(df_r$seed)')
        product = " * ".join(in_vars)
        ro.r(f'model <- art(response ~ {product} + Error(seed), data = df_r)')
        result = ro.r(f'as.data.frame(art.con(model, "{term}", adjust = "none"))')
    factors = term.split(":")
    rows = []
    for _, row in result.iterrows():
        left, right = [side.split(",") for side in row["contrast"].split(" - ")]
        if len(factors) == 1:      # main-effect labels carry the factor name: "theta45 - theta90"
            left, right = [left[0].replace(term, "", 1)], [right[0].replace(term, "", 1)]
        differ = [k for k in range(len(factors)) if left[k] != right[k]]
        if len(differ) != 1:       # keep simple effects only
            continue
        k = differ[0]
        rows.append({"variable" : response_var, "term" : term, "factor" : factors[k],
                     **{factors[j] : float(left[j]) for j in range(len(factors)) if j != k},
                     "contrast" : f"{factors[k]}{left[k]} - {factors[k]}{right[k]}",
                     "estimate" : row["estimate"], "df" : row["df"], "p.value" : row["p.value"]})
    return pd.DataFrame(rows)
# }}}
# }}}

# Read cell and nucleus (one row per run in each)
KEYS = VARIABLE_NAMES + ["seed"]
df_ce = pd.read_csv(os.path.join(TABLES, f"{CASE}_ce.csv")).drop(columns = "Unnamed: 0")
df_nu = pd.read_csv(os.path.join(TABLES, f"{CASE}_nu.csv")).drop(columns = "Unnamed: 0")
# Merge data frames: runs paired by their keys, shared columns suffixed _ce / _nu
df = df_ce.merge(df_nu, on = KEYS, suffixes = ("_ce", "_nu"), validate = "one_to_one")
assert len(df) == len(df_ce) == len(df_nu)

# Clean data frame {{{
# Check how many cells leave with each combination
df_combinations = []
combinations = list(product(*VALUES))
for comb in combinations:
    df_1 = df[df[VARIABLE_NAMES[0]] == comb[0]]
    df_2 = df_1[df_1[VARIABLE_NAMES[1]] == comb[1]]
    df_3 = df_2[df_2[VARIABLE_NAMES[2]] == comb[2]]
    num_exit_cells = np.isfinite(df_3["time_rear_y3_ce"]).sum()
    df_combinations.append([*comb, num_exit_cells])
df_combinations = np.array(df_combinations)
df_combinations = pd.DataFrame({VARIABLE_NAMES[0] : df_combinations[:, 0],
                                VARIABLE_NAMES[1] : df_combinations[:, 1],
                                VARIABLE_NAMES[2] : df_combinations[:, 2],
                                "num_exit_cells" : df_combinations[:, 3]})
df_combinations.to_csv(os.path.join(OUTPUT, "confinement_exit.csv"))
# }}}

# ANOVAs
tests = ["perimeter_avg_ce", "perimeter_avg_nu",
         "bending_energy_avg_ce", "bending_energy_avg_nu",
         "time_rear_y3_ce", "force_ea_avg"]
# Compute ANOVA for A: ℓ {5.0, 5.5} × f_a {1, 2} × kt {2.5, 5, 10}	kt (3 levels)
df_A = df[df["min_h"].isin([1.0, 2.0])]
df_A = df_A[df_A["hole_length"].isin([5.0, 5.5])]
df_A = df_A[df_A["kt_nu_to_ce"].isin([2.5, 5.0, 10.0])]

anova_results = []
for var_name in tests:
    anova_result = art_anova_one_variable(df_A, VARIABLE_NAMES, var_name)
    anova_result['variable'] = var_name
    anova_results.append(anova_result)
anova_results = pd.concat(anova_results, ignore_index = True)
# Regroup responses by family name, the response term
families = anova_results["Term"].unique().tolist()
# Make a df_A for each term grouped in a dictionary
df_families = {key : anova_results[anova_results["Term"] == key] for key in families}
df_anova_summary = []
# Correction holm for each response family
for key, df_family in df_families.items():
    significant, p_cor, _, _ = multipletests(df_family["Pr(>F)"], method = "holm")
    df_family["significant"] = significant
    df_family["p_cor"] = p_cor
    df_anova_summary.append(df_family)
df_anova_summary = pd.concat(df_anova_summary, ignore_index = True)
# Add the eta_squared and save to csv the anova
df_anova_summary["eta_squared"] = df_anova_summary["Sum Sq"]/(df_anova_summary["Sum Sq"] + df_anova_summary["Sum Sq.res"])
df_anova_summary.to_csv(os.path.join(OUTPUT, "confinement_A_anova.csv"))

# Post-hocs
post_hocs = []
for response_var in tests:
    sig = df_anova_summary[(df_anova_summary.variable == response_var)
                           & df_anova_summary.significant].Term.tolist()
    terms = [t for t in sig
             if not any(set(t.split(":")) < set(u.split(":")) for u in sig)]
    for term in terms:
        post_hocs.append(art_con(df_A, VARIABLE_NAMES, response_var, term))
df_post_hoc = pd.concat(post_hocs, ignore_index = True)
df_post_hoc["p_cor"] = df_post_hoc.groupby("variable")["p.value"].transform(
    lambda p: multipletests(p, method = "holm")[1])
df_post_hoc["significant"] = df_post_hoc["p_cor"] < 0.05
df_post_hoc.to_csv(os.path.join(OUTPUT, "confinement_A_posthoc.csv"))

print(df_post_hoc["significant"].sum())





# Compute ANOVA for C: C: ℓ {4.5, 5.0, 5.5} × f_a {1, 2} × kt {2.5, 5}	ℓ (3 levels)
df_C = df[df["min_h"].isin([1.0, 2.0])]
df_C = df_C[df_C["hole_length"].isin([4.5, 5.0, 5.5])]
df_C = df_C[df_C["kt_nu_to_ce"].isin([2.5, 5.0])]

anova_results = []
for var_name in tests:
    anova_result = art_anova_one_variable(df_C, VARIABLE_NAMES, var_name)
    anova_result['variable'] = var_name
    anova_results.append(anova_result)
anova_results = pd.concat(anova_results, ignore_index = True)
# Regroup responses by family name, the response term
families = anova_results["Term"].unique().tolist()
# Make a df_C for each term grouped in a dictionary
df_families = {key : anova_results[anova_results["Term"] == key] for key in families}
df_anova_summary = []
# Correction holm for each response family
for key, df_family in df_families.items():
    significant, p_cor, _, _ = multipletests(df_family["Pr(>F)"], method = "holm")
    df_family["significant"] = significant
    df_family["p_cor"] = p_cor
    df_anova_summary.append(df_family)
df_anova_summary = pd.concat(df_anova_summary, ignore_index = True)
# Add the eta_squared and save to csv the anova
df_anova_summary["eta_squared"] = df_anova_summary["Sum Sq"]/(df_anova_summary["Sum Sq"] + df_anova_summary["Sum Sq.res"])
df_anova_summary.to_csv(os.path.join(OUTPUT, "confinement_C_anova.csv"))

# Post-hocs
post_hocs = []
for response_var in tests:
    sig = df_anova_summary[(df_anova_summary.variable == response_var)
                           & df_anova_summary.significant].Term.tolist()
    terms = [t for t in sig
             if not any(set(t.split(":")) < set(u.split(":")) for u in sig)]
    for term in terms:
        post_hocs.append(art_con(df_C, VARIABLE_NAMES, response_var, term))
df_post_hoc = pd.concat(post_hocs, ignore_index = True)
df_post_hoc["p_cor"] = df_post_hoc.groupby("variable")["p.value"].transform(
    lambda p: multipletests(p, method = "holm")[1])
df_post_hoc["significant"] = df_post_hoc["p_cor"] < 0.05
df_post_hoc.to_csv(os.path.join(OUTPUT, "confinement_C_posthoc.csv"))

print(df_post_hoc["significant"].sum())
