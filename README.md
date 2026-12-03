# ConfinedCellMigration

A geometric surface PDE framework for simulating cell migration, coupling the plasma membrane (PM) and the nuclear envelope (NE) through biophysically motivated forces.

---

## Articles

Each article has its own folder in `examples/`, with the script that runs its simulations, its parameter files and a README naming its authors.

| Article | Folder | Exact version |
|---|---|---|
| Hernandez-Aristizabal, Madzvamuse, Allena. *Membrane tension and cell–nucleus mechanical coupling regulate confined cell migration*. PLOS Comput Biol 22(11): e1014909, 2026. [doi:10.1371/journal.pcbi.1014909](https://doi.org/10.1371/journal.pcbi.1014909) | [`examples/tension_coupling/`](examples/tension_coupling/) | [v2.0.1](https://github.com/davherari-amu/ConfinedCellMigration/tree/v2.0.1) |
| Hernandez-Aristizabal, Ballatore, Madzvamuse, Allena. In preparation. | [`examples/migration_obstacles/`](examples/migration_obstacles/) | v3.0.0 |

The last column gives the version that produced the results of each article. Later versions include corrections and improvements, hence their results may differ from the published ones.

---

## Overview

The framework models the PM and NE as evolving closed curves in 2D, governed by a system of geometric surface partial differential equations (GS-PDEs) derived from the Helfrich energy functional. The numerical solution uses the evolving surface finite element method, implemented with [FEniCSx](https://fenicsproject.org/) (DOLFINx 0.9.0).

The model accounts for:
- Curvature-dependent bending and tension forces (Helfrich energy)
- Osmotic pressure for area regulation
- Perimeter-dependent membrane tension for surface area regulation
- Active forces representing actin-driven protrusions
- Elastic PM–NE coupling (LINC complex)
- Passive external pressure
- Repulsive contact forces (self-contact, PM–NE contact, contact with external obstacles)

## Repository structure

```
ConfinedCellMigration/
├── doc/                          # Documentation of the library
│   ├── installation.md
│   └── code_structure.md
├── examples/                     # One folder per article
│   ├── tension_coupling/         # Membrane tension and cell–nucleus mechanical coupling...
│   └── migration_obstacles/      # Migration through a lattice of obstacles (in preparation)
├── src/
│   └── python_utils/             # The library
│       ├── gspde/                # Core GS-PDE library
│       ├── mesh_utils.py
│       ├── misc_utils.py
│       └── output_utils.py
├── package-fenics-env.txt        # Exact conda environment snapshot
├── package-fenics-env-pip.txt    # Packages installed with pip in that environment
├── CITATION.cff                  # Citation metadata (read by GitHub and Zenodo)
└── LICENSE
```

## Quick start

```bash
# 1. Create the conda environment and add the pip packages
conda create --name fenics-env --file package-fenics-env.txt
conda activate fenics-env
pip install -r package-fenics-env-pip.txt

# 2. Run an example from its folder
cd examples/tension_coupling/
python3 single_cell.py -i params_mecha_cons.json
```

Results are written to a `results/` folder inside the example folder, as VTK files readable with [ParaView](https://www.paraview.org/) and CSV time series.

See [`doc/installation.md`](doc/installation.md) and the README of each example for full instructions.

## Requirements

| Package | Version |
|---|---|
| Python | 3.13 |
| FEniCSx (DOLFINx) | 0.9.0 |
| PETSc | 3.22.2 |
| petsc4py | 3.22.1 |
| mpi4py | 4.0.1 |
| numpy | 2.2.0 |
| scipy | 1.14.1 |
| shapely | 2.1.0 |
| numba | 0.65.1 |
| gmsh | 4.13.1 |
| matplotlib | 3.10.0 |
| MPICH | 4.2.3 |

A full exact environment snapshot is provided in `package-fenics-env.txt` (conda) and `package-fenics-env-pip.txt` (pip).

## Licence

This project is licensed under the MIT Licence — see the [LICENSE](LICENSE) file for details.

## Citation

If you use this code, please cite the article whose example you use (see [Articles](#articles)) and the software itself (see `CITATION.cff`).

## Collaborators

- David Hernandez-Aristizabal (Université Côte d'Azur) — main author of the library
- Francesca Ballatore (Université Côte d'Azur) — simulation script and statistical analysis of `examples/migration_obstacles/`
- Anotida Madzvamuse (University of British Columbia)
- Rachele Allena (Université Côte d'Azur)

## Contact

David Hernandez-Aristizabal  
Université Côte d'Azur, LJAD UMR CNRS 7351, Nice, France  
david.hernandez-aristizabal@univ-cotedazur.fr  
ORCID: [0000-0003-4041-3785](https://orcid.org/0000-0003-4041-3785)

## Acknowledgment
This project has been supported by the Institut national de la santé et de la recherche médicale (INSERM) through project INSERM-MIC2024-LSP 296457, led by Rachele Allena and Frédéric Luton, and by the Agence Nationale de la Recherche (ANR) through the MultiPhysC2M project (ANR-24-CE45-0690-03 grant).
