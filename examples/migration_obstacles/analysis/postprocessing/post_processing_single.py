# Libraries {{{
import os, sys

import numpy as np
import pandas as pd
import getopt, json
# }}}

# Internal parameters {{{
# Hole row y
row_y1 = 2.0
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
def DataSummary(folder, value, seed):
    # Dictionary with data
    data_ce = {"value" : value, "seed" : seed}
    data_nu = {"value" : value, "seed" : seed}
    if variable_name == "hole_length":
        row_y2 = row_y1 + 1.0 + value/10.0
        row_y3 = row_y1 + 2.0 + 2.0*value/10.0
        exit_y = row_y3 + 0.5
        print(row_y2, row_y3, exit_y, value)
    else:
        row_y2 = 3.5
        row_y3 = 5.0
        exit_y = 5.5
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
# Treatment parameter (first argument): folder names of the low and high levels, and the levels as
# [standard, low, high]
LEVELS = {"min_h" : (["5.00e-01", "2.00e+00"], [1.0, 0.5, 2.0]),       # protrusion magnitude f_a
          "min_w" : (["5.00e+00", "2.00e+01"], [10.0, 5.0, 20.0]),     # protrusion width l_a
          "prot_freq" : (["1.00e+00", "4.00e+00"], [2.0, 1.0, 4.0])}   # protrusion frequency
variable_name = sys.argv[1] if len(sys.argv) > 1 else ""
if not variable_name in LEVELS:
    raise SystemExit("Usage: python3 post_processing_single.py {min_h|min_w|prot_freq}")
values_txt, values = LEVELS[variable_name]
seeds = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
# Runs written by launcher.py (params/single/launcher_*.json) and output table, relative to this file
HERE = os.path.dirname(os.path.abspath(__file__))
MAIN_FOLDER = os.path.join(HERE, "..", "..", "results", "sensitivity", "single") + "/"
OUTFOLDER = os.path.join(HERE, "..", "tables", "single")
os.makedirs(OUTFOLDER, exist_ok = True)
# Folder names
folders_standard = [os.path.join(MAIN_FOLDER, f"standard/seed_{k1}/") for k1 in seeds]
folders_tests =  [[MAIN_FOLDER + variable_name + "/" + value_txt + f"_seed_{k1}/" for k1 in seeds] for value_txt in values_txt]
# }}}

data_standard = [DataSummary(folder, values[0], seed) for folder, seed in zip(folders_standard, seeds)]
data_values = [[DataSummary(folder, value, seed) for folder, seed in zip(folders, seeds)] for value, folders in zip(values[1:], folders_tests)]

df_ce = pd.concat([data[0] for data in data_standard],
                  ignore_index = True)
for data_value in data_values:
    df_value = pd.concat([data[0] for data in data_value],
                         ignore_index = True)
    df_ce = pd.concat([df_ce, df_value], ignore_index = True)
df_ce.to_csv(os.path.join(OUTFOLDER, variable_name + "_ce.csv"))

df_nu = pd.concat([data[1] for data in data_standard],
                  ignore_index = True)
for data_value in data_values:
    df_value = pd.concat([data[1] for data in data_value],
                         ignore_index = True)
    df_nu = pd.concat([df_nu, df_value], ignore_index = True)
df_nu.to_csv(os.path.join(OUTFOLDER, variable_name + "_nu.csv"))
