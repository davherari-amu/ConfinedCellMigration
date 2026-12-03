# Libraries {{{
import os, sys, shutil
import numpy as np
from datetime import datetime
import getopt, json
import copy


from multiprocessing import Pool

from cells import Cells_with_obstacles
# }}}

# Set environment variables to control parallelisation {{{
env = os.environ.copy()
env["OPENBLAS_NUM_THREADS"] = "1"
env["OMP_NUM_THREADS"] = "1"
env["MKL_NUM_THREADS"] = "1"
# }}}

# Get external parameters {{{
# Message error
message = 'Wrong call! The execution must have the following arguments:\n'
message += 'Indicate the parameter codes as:\n'
message += '-i file name with parameters (.json)\n'
# Get external variables
try:
    opts, args = getopt.getopt(sys.argv[1:], 'i:')
    if len(args)>0:
        raise getopt.GetoptError('Too many arguments!')
except getopt.GetoptError:
    print(message)
    raise getopt.GetoptError("Invalid arguments")
# Extract parameters
inParams = False
for opt, arg in opts:
    # File name
    if opt in ["-i"]:
        expFile = arg
        inParams = True
if not inParams:
    message = "Wrong call! The input file with the parameters is not present.\n Use -i 'fileName' (.json)"
    raise getopt.GetoptError(message)
# }}}

# Parameters {{{
# Read parameters of the experiment
with open(expFile, 'r') as inFile:
    exp_params = json.load(inFile)
# Extract parameters
numProcessors = exp_params["numProcessors"]
paramsFile = exp_params["paramsFile"]
modification_tuples = exp_params["modification_tuples"]
modification_places = exp_params["modification_places"]
folder_name = exp_params["folder_name"]
# }}}

# Functions to create the parameter cases {{{
# Change an item in nested dictionary
def item_in_dicc(dicc, places, val):
    if len(places) == 1:
        dicc[places[0]] = val
        return dicc
    else:
        return item_in_dicc(dicc[places[0]], places[1:], val)
# Modify the parameters for a specific case
def Modify(params, tup, modification_places, folder_name):
    params_copy = copy.deepcopy(params)
    for val, places in zip(tup, modification_places):
        item_in_dicc(params_copy, places, val)
    params_copy["files"]["folder"] = folder_name.format(*tup)
    return params_copy
# }}}

# Read parameters {{{
with open(paramsFile) as fle:
    common_params = json.load(fle)
# }}}

# List of cases to run {{{
cases = [Modify(common_params, tup, modification_places, folder_name) for tup in modification_tuples]
# }}}

# Run cases in parallel {{{
with Pool(processes = numProcessors) as pool:
    pool.map(Cells_with_obstacles, cases)
# }}}

