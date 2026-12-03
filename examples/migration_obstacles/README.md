# Cell migration through a lattice of obstacles

**Authors:** David Hernandez-Aristizabal, Francesca Ballatore, Anotida Madzvamuse, Rachele Allena  
**Status:** in preparation (title and reference to be added)

**Code:** the library in `src/` is by David Hernandez-Aristizabal; the simulation script `cells.py` and the statistical analysis in `analysis/` are by David Hernandez-Aristizabal and Francesca Ballatore.

This folder holds everything needed to repeat the numerical experiments of the article: the simulation script, the parameter files of every campaign, the post-processing and statistical scripts, and the post-processed tables on which the statistical analysis was run.

```
migration_obstacles/
├── cells.py                 # Simulation script: one cell with its nucleus crossing a lattice of obstacles
├── launcher.py              # Runs a campaign (many parameter files) on a pool of processes
├── params/<campaign>/       # params.json (one simulation) and launcher*.json (the whole campaign)
├── Movies/                  # Supplementary Movie S1: the baseline case
└── analysis/
    ├── postprocessing/      # Simulation outputs -> one row per run
    ├── tables/<campaign>/   # Post-processed tables used in the article
    └── statistics/          # Statistical scripts and, in <campaign>/, their results
```

---

## Running the simulations

Use the environment described in [`doc/installation.md`](../../doc/installation.md) and run from this folder.

One simulation (the baseline configuration of a campaign):

```bash
conda activate fenics-env
cd examples/migration_obstacles/
python3 cells.py -i params/confinement/params.json
```

A whole campaign (set the number of parallel processes with `numProcessors` in the launcher file):

```bash
python3 launcher.py -i params/confinement/launcher.json
```

Each run writes to `results/<folder>/`, the folder being given by `files.folder` in its parameters: `ce_.csv` and `nu_.csv` (time series of the plasma membrane and of the nuclear envelope), `vtk/` (shapes, readable with ParaView), and copies of `params.json` and `cells.py`. A run stops when the rear of the plasma membrane is half a cell radius beyond the third row of obstacles, or at the final time `Ttot`.

Lengths are in µm and times in min in the parameter files; the outputs are in model units (10 µm and 10 min).

Movie S1 (`Movies/Movie_S1.mp4`) shows the baseline case: `params/single/params.json` run with `time.print_each` set to 100, which writes the shapes every 100 time steps instead of every 10 000.

### Campaigns

| Campaign | Runs | Factors (parameter keys) | Launcher files |
|---|---|---|---|
| `convergence` | 23 | time step `dt` × mesh size `meshSize` | `launcher.json` |
| `single` | 70 | baseline, protrusion magnitude f_a (`min_h`), width l_a (`min_w`) and frequency ω_a (`prot_freq`), one at a time, 10 seeds | `launcher_standard.json`, `launcher_min_h.json`, `launcher_min_w.json`, `launcher_prot_freq.json` |
| `exploration` | 90 | angular span θ_a (`min_theta`, `max_theta`) × lattice shift s (`shift_factor`), 10 seeds | `launcher.json` |
| `protrusions` | 270 | angular span θ_a × lifetime T_a (`min_T`) × magnitude f_a (`min_h`), 10 seeds | `launcher.json` |
| `confinement` | 600 | hole length ℓ (`hole_length`) × magnitude f_a (`min_h`) × tension ratio σ_n/σ_c (`kt_nu_to_ce`), 10 seeds | `launcher.json` |

Each launcher file lists the runs of the campaign as they were computed, one line per run, ordered by seed. The seed fixes the random draws of the protrusion schedule.

The convergence, single-parameter, exploration and protrusion campaigns were computed with development versions of the code that predate a correction of the contact force on the nuclear envelope; the confinement campaign was computed with the code of this release. Simulations run with this release therefore reproduce the confinement campaign and may differ from the other four.

---

## Post-processing

The scripts in `analysis/postprocessing/` read the outputs in `results/` and write the tables of `analysis/tables/`. Run them in the simulation environment:

```bash
conda activate fenics-env
python3 analysis/postprocessing/post_processing_single.py min_h      # also min_w and prot_freq
python3 analysis/postprocessing/post_processing_multi.py confinement # also exploration and protrusions
python3 analysis/postprocessing/entry_confinement.py                 # after post_processing_multi.py confinement
python3 analysis/postprocessing/shape_error.py                       # convergence campaign
```

The tables have one row per run (one file for the plasma membrane, `_ce`, one for the nuclear envelope, `_nu`), in model units: the factors and the seed; the times at which the rear, the front and the centroid of the surface pass each row of obstacles (`time_rear_y1` to `time_rear_y3`, …; `inf` when it never does); the maximum and the time average, until the cell leaves the lattice, of the area, the perimeter and the bending energy; and, for the plasma membrane, of the norm of the protrusive force (`force_ea_*`). `confinement_entry.csv` holds the deformation of the nucleus before it enters the first row; `shape_error.csv` the shape error between successive discretisations.

The tables shipped here are the ones on which the statistics of the article were computed. In `fenics-env`, the scripts reproduce their values exactly, except the time averages (`*_avg`) of `protrusions/` and `confinement/`, which differ in the last digit (relative difference below 10⁻¹⁴); run in `stats-env` (below), `post_processing_multi.py` reproduces these as well. Either version of the tables gives the same statistical results.

---

## Statistical analysis

The scripts in `analysis/statistics/` read the tables and write their results in `analysis/statistics/<campaign>/`. The responses are the crossing time T_c (`time_rear_y3`, plasma membrane), the protrusive force (`force_ea_avg`), and the time averages of the bending energy and of the perimeter of both surfaces.

- `stats_single.py <parameter>`: Friedman test across the three levels of the parameter (runs paired by seed), Holm's correction across the six responses; for each significant response, two-sided Wilcoxon signed-rank tests on the three pairs of levels, Holm's correction across all pairs of the parameter.
- `stats_exploration.py`, `stats_protrusions.py`, `stats_confinement.py`: aligned rank transform ANOVA (R package ARTool) with the seed as the subject of the repeated-measures design, Holm's correction of each term across the six responses, and ART-C post hoc contrasts with Holm's correction. The ANOVA is computed on the complete factorial grid where every run crosses the lattice: f_a ∈ {1, 2} in `protrusions`; the sub-grids A (ℓ ∈ {5, 5.5} µm × f_a ∈ {1, 2} × σ_n/σ_c ∈ {2.5, 5, 10}) and C (ℓ ∈ {4.5, 5, 5.5} µm × f_a ∈ {1, 2} × σ_n/σ_c ∈ {2.5, 5}) in `confinement`. The `*_exit.csv` files count, for every combination, the seeds whose cell crosses the lattice.

The statistics use their own environment (Python 3.11 with R 4.5.3 through rpy2):

```bash
conda create --name stats-env --file analysis/environment-analysis.txt
conda activate stats-env
pip install -r analysis/environment-analysis-pip.txt
Rscript analysis/environment-analysis-R.R
```

The last step installs ARTool 0.11.2 and the other R packages that conda does not provide, at the versions used in the article, compiling each from its CRAN source (several minutes).

Then, with the environment activated (rpy2 needs the R of the environment):

```bash
python3 analysis/statistics/stats_single.py min_h        # also min_w and prot_freq
python3 analysis/statistics/stats_exploration.py
python3 analysis/statistics/stats_protrusions.py
python3 analysis/statistics/stats_confinement.py
```

Run on the shipped tables, these scripts reproduce the shipped results exactly.
