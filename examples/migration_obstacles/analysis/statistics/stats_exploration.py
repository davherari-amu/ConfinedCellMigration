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
TABLES = os.path.join(HERE, "..", "tables", "exploration")
OUTPUT = os.path.join(HERE, "exploration")
os.makedirs(OUTPUT, exist_ok = True)

CASE = "theta_shift_factor"
VARIABLE_NAMES = ["theta", "shift_factor"]
VALUES = [[45, 90, 135], [0.0, 0.25, 0.5]]
SEEDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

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
         # 'time_rear_y3',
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
# }}}

# Read cell
surf = SURFS[0]
data_file_ce = os.path.join(TABLES, f"{CASE}_{surf}.csv")
df_ce = pd.read_csv(data_file_ce)
df_ce = df_ce.rename(columns = {"perimeter_avg" : "perimeter_avg_ce",
                                "bending_energy_avg" : "bending_energy_avg_ce",
                                "time_rear_y3" : "time_rear_y3_ce"})
# Read nucleus
surf = SURFS[1]
data_file_nu = os.path.join(TABLES, f"{CASE}_{surf}.csv")
df_nu = pd.read_csv(data_file_nu)
df_nu = df_nu.rename(columns = {"perimeter_avg" : "perimeter_avg_nu",
                                "bending_energy_avg" : "bending_energy_avg_nu",
                                "time_rear_y3" : "time_rear_y3_nu"})
# Merge data frames
df = pd.concat([df_ce, df_nu], axis = 1)

# Compute artANOVA
tests = ["perimeter_avg_ce", "perimeter_avg_nu",
         "bending_energy_avg_ce", "bending_energy_avg_nu",
         "time_rear_y3_ce", "force_ea_avg"]
anova_results = []
for var_name in tests:
    anova_result = art_anova_one_variable(df, VARIABLE_NAMES, var_name)
    anova_result['variable'] = var_name
    anova_results.append(anova_result)
anova_results = pd.concat(anova_results, ignore_index = True)
# Regroup responses by family name, the response term
families = anova_results["Term"].unique().tolist()
# Make a df for each term grouped in a dictionary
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
df_anova_summary.to_csv(os.path.join(OUTPUT, CASE + "_anova_.csv"))

# Post-hocs
post_hocs = []
for response_var in tests:
    rows = df_anova_summary[(df_anova_summary.variable == response_var)
                            & df_anova_summary.significant]
    for factor in rows.Term:
        post_hocs.append(art_post_hoc(df, VARIABLE_NAMES, response_var, factor))
df_post_hoc = pd.concat(post_hocs, ignore_index = True)
df_post_hoc["p_cor"] = df_post_hoc.groupby("variable")["p.value"].transform(
    lambda p: multipletests(p, method = "holm")[1])
df_post_hoc["significant"] = df_post_hoc["p_cor"] < 0.05
df_post_hoc.to_csv(os.path.join(OUTPUT, CASE + "_posthoc.csv"))

