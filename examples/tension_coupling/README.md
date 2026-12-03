# Membrane tension and cell–nucleus mechanical coupling regulate confined cell migration

**Authors:** David Hernandez-Aristizabal, Anotida Madzvamuse, Rachele Allena  
**Published in:** *PLOS Computational Biology* 22(11): e1014909, 2026. [https://doi.org/10.1371/journal.pcbi.1014909](https://doi.org/10.1371/journal.pcbi.1014909)

This folder holds the simulation script, the parameter files and the supplementary videos of the article.

The figures of the article were produced with version [v2.0.1](https://github.com/davherari-amu/ConfinedCellMigration/tree/v2.0.1) of this repository (`git checkout v2.0.1`), archived on Zenodo: [https://doi.org/10.5281/zenodo.23156945](https://doi.org/10.5281/zenodo.23156945). Later versions include corrections of the library, hence their results may differ from the published ones.

```
tension_coupling/
├── single_cell.py                      # Simulation script
├── parameters.md                       # Description of the parameter files
├── params_mecha_cons.json              # Mechanical consistency (Fig 4)
├── params_peri_cont.json               # Perimeter control (Fig 5)
├── params_migr_with_nucl.json          # Migration with nucleus (Fig 6)
├── params_conf_disc.json               # Active migration through disc obstacles (Figs 7 and 8)
├── params_conf_channel.json            # Passive migration through a channel (Fig 9)
├── params_transient_release.json       # Channel crossing, transient release of S (Fig 10)
├── params_delayed_reinforcement.json   # Channel crossing, delayed reinforcement of S (Fig 10)
└── videos/                             # Supplementary videos S1 to S7
```

---

## Running a simulation

Each simulation is launched with `single_cell.py`, which takes a single JSON parameter file as input. Run it from this folder, in the environment described in [`doc/installation.md`](../../doc/installation.md):

```bash
conda activate fenics-env
cd examples/tension_coupling/
python3 single_cell.py -i <params_file.json>
```

For example, to run the mechanical consistency test:

```bash
python3 single_cell.py -i params_mecha_cons.json
```

---

## Output

Results are written to a `results/` subdirectory of this folder, organised by the folder name specified in the parameter file under the `"files"` key. For instance, `params_mecha_cons.json` writes to:

```
examples/tension_coupling/results/dimless_tests/mechanical_consistency/area_stiffness_32/
```

Each run produces:
- **VTK files** (`.pdv` format, readable by ParaView) containing the mesh geometry and all field variables at each saved time step. Two sets are written: one for the PM (`ce_`) and one for the NE (`nu_`) when the nucleus is included.
- **CSV files** containing scalar time-series data (area, perimeter, energies, force norms, centroid position, velocity) written at every reported time step.
- A copy of the parameter file (`params.json`) for traceability.

### Field variables in the VTK output

| Name | Description |
|---|---|
| `u` | Position (displacement from initial configuration) |
| `H` | Signed mean curvature |
| `normal` | Outward-pointing unit normal |
| `Fs` | Self-repulsive contact force |
| `Fb` | Barrier force (contact with NE or obstacles) |
| `Ftot` | Total external force |
| `Vn` | Normal velocity |
| `opre` | Osmotic pressure + perimeter control force |
| `ea` | Active (protrusion) force magnitude |
| `memb_nuen_force` | PM–NE contact force |
| `memb_nuen_spring` | PM–NE elastic force |

### CSV time-series columns

| Column | Description |
|---|---|
| `time` | Simulation time (dimensionless) |
| `centroid_x`, `centroid_y` | Centroid coordinates |
| `area` | Enclosed area |
| `perimeter` | Curve perimeter |
| `energy` | Total Helfrich energy |
| `bending_energy` | Pure bending energy |
| `force_osmo` | L2 norm of osmotic pressure force |
| `force_ea` | L2 norm of active protrusion force |
| `force_memb_nuen` | L2 norm of PM–NE contact force |
| `force_memb_nuen_spring` | L2 norm of PM–NE elastic force |

---

## Examples of the article

| Parameter file | Description |
|---|---|
| `params_mecha_cons.json` | Mechanical consistency: curve-shortening flow with and without osmotic pressure |
| `params_peri_cont.json` | Effect of perimeter control on randomly migrating cell |
| `params_migr_with_nucl.json` | Directed migration with nucleus, varying PM–NE elasticity |
| `params_conf_disc.json` | Active migration through two-disc confinement |
| `params_conf_channel.json` | Passive migration through a confining channel |
| `params_transient_release.json` | Channel crossing with a transient release of the PM–NE elasticity $S$ |
| `params_delayed_reinforcement.json` | Channel crossing with a delayed reinforcement of the PM–NE elasticity $S$ |

---

## Modifying a simulation

The simplest way to explore different configurations is to copy an existing parameter file and modify the relevant entries. See [`parameters.md`](parameters.md) for a full description of all parameters.

For instance, to change the PM–NE elasticity in the directed migration example, copy `params_migr_with_nucl.json` and modify the `"spring_stiffness"` entry under `"nucleus"`.
