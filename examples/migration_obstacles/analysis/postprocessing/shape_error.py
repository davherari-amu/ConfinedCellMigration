# Description {{{
"""
Shape error between successive discretisations of the convergence campaign, at every stored frame.
    shape_error.csv     one row per surface, pair of runs and frame: t (min), e_s (um)
Error measure, computed with the functions of curves.py (ordered_curve, densify, min_dist_to_curve):
    e_s(t) = ( 1/N_H sum_k min_{y in Gamma^h(t)} |q_k^H(t) - y|^2 )^(1/2)
where q_k^H are all the P2 nodes of the coarse curve and Gamma^h is the fine curve rebuilt from the quadratic
geometry of its elements (48 samples per element), without centroid alignment. Both curves at the same time.
Runs: results/convergence/stif_nucl1.00e+01/ of this example, written by launcher.py with
params/convergence/launcher.json (baseline configuration, one protrusion schedule, Ttot 350 min).
    space   dt = 1e-3 min (production), h = 0.2 / 0.1 / 0.05 / 0.025 / 0.0125 um, successive pairs
    time    h = 0.1 um (production), dt = 2e-3 / 1e-3 / 5e-4 / 2.5e-4 / 1.25e-4 min, successive pairs
Truncated runs are compared over their common frames.
Frame k is at t = 0.05 k tau = 0.5 k min.
Lengths in um (x_ref = 10 um), times in min (tau = 10 min).
Run: python3 shape_error.py   (fenics-env: pyvista, scipy; about 5 min on 16 cores)
Output: ../tables/convergence/shape_error.csv
"""
# }}}

# Libraries {{{
import os, sys, glob
from multiprocessing import Pool
import numpy as np
import pandas as pd
FOLDER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, FOLDER)
import curves
# }}}

# Parameters {{{
RESULTS = os.path.join(FOLDER, "..", "..", "results", "convergence", "stif_nucl1.00e+01") + "/"
XREF = 10.0         # um per model length
TREF = 10.0         # min per model time
FRAME = 0.05        # model time between stored frames
DT_PROD, H_PROD = 1.0e-3, 0.1
H_LEVELS = [0.2, 0.1, 0.05, 0.025, 0.0125]
DT_LEVELS = [2.0e-3, 1.0e-3, 5.0e-4, 2.5e-4, 1.25e-4]
PAIRS = ([("space", (DT_PROD, a), (DT_PROD, b)) for a, b in zip(H_LEVELS[:-1], H_LEVELS[1:])] +
         [("time", (a, H_PROD), (b, H_PROD)) for a, b in zip(DT_LEVELS[:-1], DT_LEVELS[1:])])
SURFACES = {"ce" : "PM", "nu" : "NE"}
os.makedirs(os.path.join(FOLDER, "..", "tables", "convergence"), exist_ok = True)
OUTPUT = os.path.join(FOLDER, "..", "tables", "convergence", "shape_error.csv")
# }}}

# Functions {{{
# Folder of a run, as written by the launcher {{{
def RunFolder(dt, h):
    print_each_report = int(round(0.05/dt))
    return RESULTS + "dt_{:.2e}_prints_{:.0e}_{:.0e}/meshSize_{:.2e}/vtk/".format(dt, print_each_report,
                                                                                  10*print_each_report, h)
# }}}
# Stored frames of a run: frame index -> file {{{
def Frames(dt, h, surf):
    files = glob.glob(RunFolder(dt, h) + surf + "_*.pvtu")
    return {int(os.path.basename(f)[len(surf) + 1:-5]) : f for f in files}
# }}}
# Shape error of a pair at every common frame {{{
def ShapeError(job):
    refinement, coarse, fine, surf = job
    frames_coarse, frames_fine = Frames(*coarse, surf), Frames(*fine, surf)
    rows = []
    for k in sorted(set(frames_coarse) & set(frames_fine)):
        curve_coarse = curves.ordered_curve(frames_coarse[k])
        curve_fine = curves.ordered_curve(frames_fine[k])
        distance = curves.min_dist_to_curve(curve_coarse[:-1], curves.densify(curve_fine))
        rows.append(dict(surface = SURFACES[surf], refinement = refinement,
                         dt_coarse = coarse[0], h_coarse = coarse[1], dt_fine = fine[0], h_fine = fine[1],
                         t = k*FRAME*TREF, e_s = XREF*np.sqrt(np.mean(distance**2))))
    return rows
# }}}
# }}}

if __name__ == "__main__":
    jobs = [(refinement, coarse, fine, surf) for refinement, coarse, fine in PAIRS for surf in SURFACES]
    with Pool(min(len(jobs), os.cpu_count())) as pool:
        rows = [row for result in pool.map(ShapeError, jobs) for row in result]
    df = pd.DataFrame(rows).sort_values(["surface", "refinement", "dt_coarse", "h_coarse", "t"],
                                        ascending = [True, True, False, False, True])
    df.to_csv(OUTPUT, index = False, float_format = "%.6e")
    print(df.groupby(["surface", "refinement", "dt_coarse", "h_coarse"]).agg(frames = ("t", "size"),
                                                                          t_end = ("t", "max")))
