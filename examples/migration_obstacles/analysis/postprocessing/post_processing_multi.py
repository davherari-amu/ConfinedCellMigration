# Libraries {{{
import os, sys

import numpy as np
import pandas as pd
import getopt, json

from itertools import product
# }}}

# Internal parameters {{{
row_y1 = 2.0
hole_length_default = 0.5
num_obst_by_row = 7
obst_radius = 0.5
# }}}

# Functions {{{
# Get front and rear {{{
def GetFrontAndRear(nodes, axis = 1):
    front = []
    rear = []
    for nodes_i in nodes:
        front.append(nodes_i[:, axis].max())
        rear.append(nodes_i[:, axis].min())
    return np.array(front), np.array(rear)
# }}}
# Data summary {{{
def DataSummary(folder, values, value_names, seed):
    # Dictionary with data
    data_ce = {}
    data_nu = {}
    for value, name in zip(values, value_names):
        data_ce[name] = value
        data_nu[name] = value
    data_ce["seed"] = seed
    data_nu["seed"] = seed
    if "hole_length" in value_names:
        index_hole_length = value_names.index("hole_length")
        hole_length = values[index_hole_length]/10.0
        row_y2 = row_y1 + 1.0 + hole_length
        row_y3 = row_y1 + 2.0 + 2.0*hole_length
        exit_y = row_y3 + 0.5
    else:
        # Hole row y
        hole_length = hole_length_default
        row_y2 = 3.5
        row_y3 = 5.0
        exit_y = 5.5
    if "shift_factor" in value_names:
        index_shift_factor = value_names.index("shift_factor")
        shift_factor = values[index_shift_factor]
    else:
        shift_factor = SHIFT_FACTOR_DEFAULT
    border_x_max = obst_radius*num_obst_by_row + hole_length*(num_obst_by_row - 1)/2.0 + shift_factor*(hole_length + obst_radius*2.0)
    border_x_min = -(obst_radius*num_obst_by_row + hole_length*(num_obst_by_row - 1)/2.0)
    print(border_x_min, border_x_max)
    # Plot data
    plot_ce = {}
    plot_nu = {}
    # Read the csv files
    df_ce = pd.read_csv(os.path.join(folder, "ce_.csv"))
    df_nu = pd.read_csv(os.path.join(folder, "nu_.csv"))
    # Extract data at each hole centre {{{
    # Extract time and centroid
    time_ce = np.array(df_ce["time"])
    time_nu = np.array(df_nu["time"])
    centroid_y_ce = np.array(df_ce["centroid_y"])
    centroid_y_nu = np.array(df_nu["centroid_y"])
    centroid_x_nu = np.array(df_nu["centroid_x"])
    # Time of centroid at each row
    print(folder)
    # Front and rear
    front_ce = df_ce["front_y"]
    rear_ce = df_ce["rear_y"]
    front_nu = df_nu["front_y"]
    rear_nu = df_nu["rear_y"]
    # Time of front and rear at each row
    passage_array = np.argwhere(rear_nu >= row_y1)
    no_passage = passage_array.size == 0
    # Check border crossed
    # Off: no run in multi/ goes round the lattice (checked on the obstacle mesh, 21 october 2026),
    # and the borders above assume 7 columns, so they flag the 21-column re-runs wrongly.
    # Put it back for a new campaign, with ncols and shift_factor read from params.json
    border_crossed = False
    # border_crossed = any([(centroid_x_nu < border_x_min).any(),
    #                       (centroid_x_nu > border_x_max).any()])
    # if border_crossed:
    #     border_crossed_mask = np.logical_or(centroid_x_nu < border_x_min,
    #                                         centroid_x_nu > border_x_max)
    #     min_y_at_large_x = centroid_y_nu[border_crossed_mask].min()
    #     if min_y_at_large_x > exit_y:
    #         border_crossed = False
    data_ce["border_crossed"] = border_crossed
    data_nu["border_crossed"] = border_crossed
    if no_passage:
        data_ce["time_rear_y1"] = np.array([np.inf])
        data_ce["time_rear_y2"] = np.array([np.inf])
        data_ce["time_rear_y3"] = np.array([np.inf])
        data_nu["time_rear_y1"] = np.array([np.inf])
        data_nu["time_rear_y2"] = np.array([np.inf])
        data_nu["time_rear_y3"] = np.array([np.inf])
        data_ce["time_front_y1"] = np.array([np.inf])
        data_ce["time_front_y2"] = np.array([np.inf])
        data_ce["time_front_y3"] = np.array([np.inf])
        data_nu["time_front_y1"] = np.array([np.inf])
        data_nu["time_front_y2"] = np.array([np.inf])
        data_nu["time_front_y3"] = np.array([np.inf])
        data_ce["time_centroid_y1"] = np.array([np.inf])
        data_ce["time_centroid_y2"] = np.array([np.inf])
        data_ce["time_centroid_y3"] = np.array([np.inf])
        data_nu["time_centroid_y1"] = np.array([np.inf])
        data_nu["time_centroid_y2"] = np.array([np.inf])
        data_nu["time_centroid_y3"] = np.array([np.inf])
    else:
        passage_array_2 = np.argwhere(rear_nu >= row_y2)
        no_passage_2 = passage_array_2.size == 0
        if no_passage_2:
            passage_array_3 = np.argwhere(rear_ce >= row_y1)
            no_passage_3 = passage_array_3.size == 0
            if no_passage_3:
                data_ce["time_rear_y1"] = np.array([np.inf])
            else:
                data_ce["time_rear_y1"] = np.array([time_ce[np.argwhere(rear_ce >= row_y1).min()]])
            data_ce["time_rear_y2"] = np.array([np.inf])
            data_ce["time_rear_y3"] = np.array([np.inf])
            data_nu["time_rear_y1"] = np.array([time_nu[np.argwhere(rear_nu >= row_y1).min()]])
            data_nu["time_rear_y2"] = np.array([np.inf])
            data_nu["time_rear_y3"] = np.array([np.inf])
            data_ce["time_front_y1"] = np.array([time_ce[np.argwhere(front_ce >= row_y1).min()]])
            data_ce["time_front_y2"] = np.array([np.inf])
            data_ce["time_front_y3"] = np.array([np.inf])
            data_nu["time_front_y1"] = np.array([time_nu[np.argwhere(front_nu >= row_y1).min()]])
            data_nu["time_front_y2"] = np.array([np.inf])
            data_nu["time_front_y3"] = np.array([np.inf])
            data_ce["time_centroid_y1"] = np.array([time_ce[np.argwhere(centroid_y_ce >= row_y1).min()]])
            data_ce["time_centroid_y2"] = np.array([np.inf])
            data_ce["time_centroid_y3"] = np.array([np.inf])
            data_nu["time_centroid_y1"] = np.array([time_nu[np.argwhere(centroid_y_nu >= row_y1).min()]])
            data_nu["time_centroid_y2"] = np.array([np.inf])
            data_nu["time_centroid_y3"] = np.array([np.inf])
        else:
            data_ce["time_rear_y1"] = np.array([time_ce[np.argwhere(rear_ce >= row_y1).min()]])
            data_ce["time_rear_y2"] = np.array([time_ce[np.argwhere(rear_ce >= row_y2).min()]])
            data_ce["time_rear_y3"] = np.array([time_ce[np.argwhere(rear_ce >= row_y3).min()]])
            data_nu["time_rear_y1"] = np.array([time_nu[np.argwhere(rear_nu >= row_y1).min()]])
            data_nu["time_rear_y2"] = np.array([time_nu[np.argwhere(rear_nu >= row_y2).min()]])
            data_nu["time_rear_y3"] = np.array([time_nu[np.argwhere(rear_nu >= row_y3).min()]])
            data_ce["time_front_y1"] = np.array([time_ce[np.argwhere(front_ce >= row_y1).min()]])
            data_ce["time_front_y2"] = np.array([time_ce[np.argwhere(front_ce >= row_y2).min()]])
            data_ce["time_front_y3"] = np.array([time_ce[np.argwhere(front_ce >= row_y3).min()]])
            data_nu["time_front_y1"] = np.array([time_nu[np.argwhere(front_nu >= row_y1).min()]])
            data_nu["time_front_y2"] = np.array([time_nu[np.argwhere(front_nu >= row_y2).min()]])
            data_nu["time_front_y3"] = np.array([time_nu[np.argwhere(front_nu >= row_y3).min()]])
            data_ce["time_centroid_y1"] = np.array([time_ce[np.argwhere(centroid_y_ce >= row_y1).min()]])
            data_ce["time_centroid_y2"] = np.array([time_ce[np.argwhere(centroid_y_ce >= row_y2).min()]])
            data_ce["time_centroid_y3"] = np.array([time_ce[np.argwhere(centroid_y_ce >= row_y3).min()]])
            data_nu["time_centroid_y1"] = np.array([time_nu[np.argwhere(centroid_y_nu >= row_y1).min()]])
            data_nu["time_centroid_y2"] = np.array([time_nu[np.argwhere(centroid_y_nu >= row_y2).min()]])
            data_nu["time_centroid_y3"] = np.array([time_nu[np.argwhere(centroid_y_nu >= row_y3).min()]])
    # }}}
    # Extract maximum and average values {{{
    # Trim the time window
    if no_passage or no_passage_2:
        trim_id = -1
    else:
        trim_id = np.argwhere(rear_ce >= exit_y).min()
    df_ce_trim = df_ce[:trim_id]
    df_nu_trim = df_nu[:trim_id]
    # Area
    data_ce["area_max"] = np.array([np.max(df_ce_trim["area"])    ])
    data_ce["area_avg"] = np.array([np.average(df_ce_trim["area"])])
    data_nu["area_max"] = np.array([np.max(df_nu_trim["area"])    ])
    data_nu["area_avg"] = np.array([np.average(df_nu_trim["area"])])
    # Perimeter
    data_ce["perimeter_max"] = np.array([np.max(df_ce_trim["perimeter"])    ])
    data_ce["perimeter_avg"] = np.array([np.average(df_ce_trim["perimeter"])])
    data_nu["perimeter_max"] = np.array([np.max(df_nu_trim["perimeter"])    ])
    data_nu["perimeter_avg"] = np.array([np.average(df_nu_trim["perimeter"])])
    # Bending energy
    data_ce["bending_energy_max"] = np.array([np.max(df_ce_trim["bending_energy"])    ])
    data_ce["bending_energy_avg"] = np.array([np.average(df_ce_trim["bending_energy"])])
    data_nu["bending_energy_max"] = np.array([np.max(df_nu_trim["bending_energy"])    ])
    data_nu["bending_energy_avg"] = np.array([np.average(df_nu_trim["bending_energy"])])
    # Force ea
    data_ce["force_ea_max"] = np.array([np.max(df_ce_trim["force_ea"])    ])
    data_ce["force_ea_avg"] = np.array([np.average(df_ce_trim["force_ea"])])
    # }}}
    # Plot data {{{
    plot_ce["time"] = df_ce_trim["time"]
    plot_ce["centroid_y"] = df_ce_trim["centroid_y"]
    plot_ce["force_ea"] = df_ce_trim["force_ea"]
    plot_ce["force_ecm"] = df_ce_trim["force_ecm"]
    plot_ce["force_total"] = df_ce_trim["force_total"]
    plot_ce["force_memb_nuen"] = df_ce_trim["force_memb_nuen"]
    plot_ce["force_memb_nuen_spring"] = df_ce_trim["force_memb_nuen_spring"]
    plot_ce["force_osmo"] = df_ce_trim["force_osmo"]
    plot_nu["time"] = df_nu_trim["time"]
    plot_nu["centroid_y"] = df_nu_trim["centroid_y"]
    plot_nu["force_total"] = df_nu_trim["force_total"]
    plot_nu["force_memb_nuen"] = df_nu_trim["force_memb_nuen"]
    plot_nu["force_memb_nuen_spring"] = df_nu_trim["force_memb_nuen_spring"]
    plot_nu["force_osmo"] = df_nu_trim["force_osmo"]
    # }}}
    return pd.DataFrame(data_ce), pd.DataFrame(data_nu), pd.DataFrame(plot_ce), pd.DataFrame(plot_nu)
# }}}
# Merge data {{{
def MergeData(list_data):
    return
# }}}
# }}}

# Parameters {{{
# Campaign (first argument): case name, factors, levels, seeds and folder names, as written by launcher.py
CASES = {
    "exploration" : dict(
        CASE = "theta_shift_factor",
        VARIABLE_NAMES = ["theta", "shift_factor"],
        VALUES = [[45, 90, 135], [0.0, 0.25, 0.5]],
        SEEDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        FOLDER_FORMAT = "minthe_{:.2e}_maxthe_{:.2e}_shift_factor_{:.2e}/seed_{}/",
        SHIFT_FACTOR_DEFAULT = 0.0),
    "protrusions" : dict(
        CASE = "theta_min_T_min_h",
        VARIABLE_NAMES = ["theta", "min_T", "min_h"],
        VALUES = [[45, 90, 135], [5.0, 10.0, 20.0], [0.5, 1.0, 2.0]],
        SEEDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        FOLDER_FORMAT = "minthe_{:.2e}_maxthe_{:.2e}_min_T_{:.2e}_min_h_{:.2e}/seed_{}/",
        SHIFT_FACTOR_DEFAULT = 0.0),
    "confinement" : dict(
        CASE = "hole_length_min_h_kt_nuce",
        VARIABLE_NAMES = ["hole_length", "min_h", "kt_nu_to_ce"],
        VALUES = [[4.0, 4.5, 5.0, 5.5], [0.5, 1.0, 2.0], [2.5, 5.0, 10.0, 20.0, 40.0]],
        SEEDS = [0, 1, 2, 3, 4, 6, 5, 7, 8, 9],
        FOLDER_FORMAT = "hole_length_{:.2e}_min_h_{:.2e}_kt_nuce{:.2e}/seed_{}/",
        SHIFT_FACTOR_DEFAULT = 0.5), # The shift factor of the confinement case
    }
campaign = sys.argv[1] if len(sys.argv) > 1 else ""
if not campaign in CASES:
    raise SystemExit("Usage: python3 post_processing_multi.py {exploration|protrusions|confinement}")
CASE = CASES[campaign]["CASE"]
VARIABLE_NAMES = CASES[campaign]["VARIABLE_NAMES"]
VALUES = CASES[campaign]["VALUES"]
SEEDS = CASES[campaign]["SEEDS"]
FOLDER_FORMAT = CASES[campaign]["FOLDER_FORMAT"]
SHIFT_FACTOR_DEFAULT = CASES[campaign]["SHIFT_FACTOR_DEFAULT"]

# Runs written by launcher.py (params/<campaign>/launcher.json) and output tables, relative to this file
HERE = os.path.dirname(os.path.abspath(__file__))
BASEFOLDER = os.path.join(HERE, "..", "..", "results", "sensitivity", "multi") + "/"
OUTFOLDER = os.path.join(HERE, "..", "tables", campaign)
os.makedirs(OUTFOLDER, exist_ok = True)

FOLDER_STRUCTURE = os.path.join(BASEFOLDER, CASE, FOLDER_FORMAT)
CASE_ERRORS = [
        ]
# }}}

# Get folders {{{
cases = []
values_for_names = [vals for vals in VALUES]
if "theta" in VARIABLE_NAMES:
    # set theta limits
    theta_index = VARIABLE_NAMES.index("theta")
    thetas = VALUES[theta_index]
    min_thetas = [(1.0 - the/180.0)/2.0 for the in thetas]
    max_thetas = [1.0 - the for the in min_thetas]
    thetas = [[the_0, the_1] for the_0, the_1 in zip(min_thetas, max_thetas)]
    # Set values to insert into the folder name
    values_for_names[theta_index] = thetas
cases = list(product(*values_for_names))
if "theta" in VARIABLE_NAMES:
    new_cases = []
    for case in cases:
        new_case = []
        for k1, subcase in enumerate(case):
            if k1 == theta_index:
                new_case.append(subcase[0])
                new_case.append(subcase[1])
            else:
                new_case.append(subcase)
        new_cases.append(new_case)
    cases = new_cases
case_folders = [[FOLDER_STRUCTURE.format(*case, seed) for seed in SEEDS] for case in cases]
# }}}

# Get data {{{
case_values = list(product(*VALUES))
datas = []
for case_folder, case_value in zip(case_folders, case_values):
    for folder, seed in zip(case_folder, SEEDS):
        if not folder in CASE_ERRORS:
            datas.append(DataSummary(folder, case_value, VARIABLE_NAMES, seed))
# Create the dataframe for each surface
df_ce = pd.concat([data_i[0] for data_i in datas], ignore_index = True)
df_nu = pd.concat([data_i[1] for data_i in datas], ignore_index = True)
# Save to csv file
df_ce.to_csv(os.path.join(OUTFOLDER, CASE + "_ce.csv"))
df_nu.to_csv(os.path.join(OUTFOLDER, CASE + "_nu.csv"))
# }}}
