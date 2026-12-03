# Assumed reference units {{{
# Space: µm
# Time: min
# Membrane tension: nN/µm
# }}}

# Libraries {{{
import os, sys, shutil

from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import log, io

import numpy as np

import copy

from datetime import datetime
import getopt, json

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src")))

from python_utils.gspde import Dynamics, forces
from python_utils.gspde.Dynamics import SizeControlDynamics, MembraneNucleusDynamics, RandomFilopodiaDynamics, ECMBarrierPointDynamics
from python_utils.gspde.multi_gspde import Cell
from python_utils.mesh_utils import MakeCircle
from python_utils.misc_utils import mprint, PlotCircles, CombineClasses
from python_utils.gspde.ecm_funcs import ECMPoints
# }}}

# Main function {{{
def Cells_with_obstacles(params):
    # Setting {{{
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    log.set_log_level(log.LogLevel.WARNING)
    seed = params.get("seed", 0)
    np.random.seed(seed)
    PETSc.Sys.popErrorHandler()  # make PETSc throw exceptions instead of aborting
    # }}}

    # Internal parameters {{{
    # Basic dynamics
    cell_dynamics = ["SizeControlDynamics"]
    nucl_dynamics = ["SizeControlDynamics", "NucleusToPMDynamics"]
    # Hole row y
    row_y1 = 2.0
    # }}}

    # Organise parameters {{{
    params_copy = copy.deepcopy(params)
    # Reference values {{{
    refParams = params["reference"]
    xref = refParams["xref"]
    if "tref" in refParams:
        tref = refParams["tref"]
    else:
        vref = refParams["vref"]
        tref = xref/vref
    # }}}
    # Mesh {{{
    meshParams = params["mesh"]
    radius_ce = meshParams["radius_ce"]/xref
    radius_nu = meshParams.get("radius_nu", meshParams["radius_ce"]/2.0)/xref
    meshSize = meshParams["meshSize"]/xref
    meshOrder = meshParams.get("meshOrder", 2)
    # }}}
    # Time {{{
    timeParams = params["time"]
    Ttot = timeParams["Ttot"]/tref
    dt = timeParams["dt"]/tref
    print_each = timeParams["print_each"]
    print_each_report = timeParams.get("print_each_report", 1)
    # }}}
    # Properties {{{
    materialParams = params["material"]
    # Surface elastic properties
    kv_cell = materialParams["kv_cell"]
    kt_cell = materialParams["tensionStiffness_cell"]
    kb_cell = materialParams["bendingStiffness_cell"]
    kv_nu_to_ce = materialParams["kv_nu_to_ce"]
    kt_nu_to_ce = materialParams["kt_nu_to_ce"]
    kb_nu_to_ce = materialParams["kb_nu_to_ce"]

    tensionStiffness_cell = kt_cell*tref/(kv_cell*xref**2.0)
    bendingStiffness_cell = kb_cell/(kt_cell*xref**2.0)

    tensionStiffness_nucl = tensionStiffness_cell*kt_nu_to_ce/kv_nu_to_ce
    bendingStiffness_nucl = bendingStiffness_cell*kb_nu_to_ce/kt_nu_to_ce
    # Area and perimeter stiffness
    peri_stiffness_cell = materialParams["peri_stiffness_cell"]*xref/(kt_cell)
    area_stiffness_cell = materialParams["area_stiffness_cell"]*xref**3.0/(kt_cell)
    # NE perimeter modulus is physical and converted like the PM one
    peri_stiffness_nucl = materialParams["peri_stiffness_nucl"]*xref/(kt_cell)
    # NE area modulus scales with the NE tension, so the area change under tension alone is the
    # same percentage as for the PM, about 1% (meeting 21 april 2026)
    area_stiffness_nucl = area_stiffness_cell*((radius_ce/radius_nu)**3.0*kt_nu_to_ce)
    peri_max_factor_cell = materialParams.get("peri_max_factor_cell", 1.0)
    peri_max_factor_nucl = materialParams.get("peri_max_factor_nucl", 1.0)
    # }}}
    # Barrier forces {{{
    barrierParams = params["barrier"]
    # Self-contact
    self_tol = barrierParams["self_tol"]/xref
    self_stiffness = barrierParams["self_stiffness"]*xref/(kt_cell)
    # Membrane nucleus
    memb_nuen = barrierParams.get("memb_nuen", None)
    if not memb_nuen is None:
        memb_nuen_dynamics = memb_nuen["dynamics"]
        cell_dynamics.append(memb_nuen_dynamics)
        memb_nuen_tol = memb_nuen["tol"]/xref
        memb_nuen_stiffness = memb_nuen["stiffness"]/(kt_cell/xref)
        memb_nuen_spring = memb_nuen["spring"]/(kt_cell/xref)
    # Extracellular matrix parameters
    ecm = barrierParams["ecm"]
    ecm_dynamics = ecm["dynamics"]
    cell_dynamics.append(ecm_dynamics)
    ecm_tol = ecm["tol"]/xref
    ecm_stiffness = ecm["stiffness"]*xref/(kt_cell)
    nrows = ecm["distribution"]["nrows"]
    ncols = ecm["distribution"]["ncols"]
    shift_factor = ecm["distribution"]["shift_factor"]
    hole_length = ecm["distribution"]["hole_length"]/xref
    y_start = ecm["distribution"]["y_start"]/xref
    # }}}
    # Protrusions {{{
    protrusionsParams = params.get("protrusions", None)
    if not protrusionsParams is None:
        prot_dynamics = protrusionsParams["dynamics"]
        cell_dynamics.append(prot_dynamics)
        prot_min_T = protrusionsParams["min_T"]/tref
        prot_max_T = protrusionsParams.get("max_T", protrusionsParams["min_T"])/tref
        prot_min_h = protrusionsParams["min_h"]*xref/kt_cell
        prot_max_h = protrusionsParams.get("max_h", protrusionsParams["min_h"])*xref/kt_cell
        prot_min_w = protrusionsParams["min_w"]/xref
        prot_max_w = protrusionsParams.get("max_w", protrusionsParams["min_w"])/xref
        prot_min_theta = protrusionsParams["min_theta"]
        prot_max_theta = protrusionsParams.get("max_theta", prot_min_theta)
        if "prot_freq" in protrusionsParams:
            prot_freq = protrusionsParams["prot_freq"]
            prot_mean_T = 0.5*(prot_min_T + prot_max_T)
            prot_num = int(prot_freq*Ttot/prot_mean_T)
        else:
            prot_num = protrusionsParams["prot_num"]
        # Define force class
        force_class_list = [protrusionsParams["force_class"]]
        ForceClass = CombineClasses(force_class_list, forces)
        # Get ea_params initialisation
        ea_params = protrusionsParams.get("ea_params", {})
    # }}}
    # Files {{{
    fileParams = params["files"]
    folder = fileParams["folder"]
    # }}}
    # Solver {{{
    solverParams = params.get("solver", {})
    quadrature_degree = solverParams.get("quadrature_degree", 8)
    def SetSolverOpt(solver):
        # Newton solver
        solver.convergence_criterion = solverParams.get("convergence_criterion", "incremental")
        solver.rtol = solverParams.get("rtol", 1.0e-8)
        solver.atol = solverParams.get("atol", 1.0e-8)
        solver.max_it = solverParams.get("max_it", 25)
        solver.report = solverParams.get("report", True)
        solver.relaxation_parameter = solverParams.get("relaxation_parameter", 1.0)
        # Krylov solver
        ksp = solver.krylov_solver
        opts = PETSc.Options()
        option_prefix = ksp.getOptionsPrefix()
        opts[f"{option_prefix}ksp_type"]   = "preonly"
        opts[f"{option_prefix}pc_type"]    = "lu"
        opts[f"{option_prefix}pc_factor_mat_solver_type"] = "mumps"
        opts[f"{option_prefix}ksp_max_it"] = 1000
        ksp.setFromOptions()
        return
    # }}}
    # }}}

    # Exit {{{
    row_y2 = row_y1 + 1.0 + hole_length # 2 + 1 + 0.5 = 3.5
    row_y3 = row_y1 + 2.0 + 2.0*hole_length # 2 + 2 + 1 = 5
    exit_y = row_y3 + 0.5
    # }}}

    # Define dynamics {{{
    MembraneDynamics = CombineClasses(cell_dynamics, Dynamics)
    NucleusDynamics = CombineClasses(nucl_dynamics, Dynamics)
    # }}}

    # Cell parameters {{{
    # Set protrusions {{{
    Ts = np.random.uniform(prot_min_T, prot_max_T, prot_num)
    hs = np.random.uniform(prot_min_h, prot_max_h, prot_num)
    ws = np.random.uniform(prot_min_w, prot_max_w, prot_num)
    t0s = np.random.rand(prot_num)*Ttot
    thetas = np.random.uniform(prot_min_theta, prot_max_theta, prot_num)*np.pi

    ea_params["N"] = prot_num
    ea_params["Ts"] = Ts
    ea_params["hs"] = hs
    ea_params["ws"] = ws
    ea_params["t0s"] = t0s
    ea_params["thetas"] = thetas
    ea_params["ForceClass"] = ForceClass
    # }}}
    x_length = (hole_length + 2.0*ecm_tol)*(ncols - 1.0)
    y_length = (hole_length + 2.0*ecm_tol)*(nrows - 1.0)
    ecm_points = ECMPoints(nrows, ncols, x_length, y_length, y_start,
                           shift_factor)
    ecm_params = {
            "ecm_tol" : ecm_tol,
            "ecm_stiffness" : ecm_stiffness,
            "ecm_points" : ecm_points,
            }
    cell_params = {
            "ecm_params" : ecm_params,
            "ea_params" : ea_params,
            "comm" : comm,
            "Dynamics" : MembraneDynamics,
            "model_mesh" : io.gmshio.model_to_mesh(
                MakeCircle(radius_ce, meshSize, meshOrder = meshOrder),
                           comm, 0, gdim = 2),
            "self_tol" : self_tol,
            "self_stiffness" : self_stiffness,
            "peri_stiffness" : peri_stiffness_cell,
            "area_stiffness" : area_stiffness_cell,
            "tensionStiffness" : tensionStiffness_cell,
            "bendingStiffness" : bendingStiffness_cell,
            "peri_max_factor" : peri_max_factor_cell,
            "spring_stiffness" : memb_nuen_spring,
            "dt" : dt,
            "periRef" : 2.0*np.pi*radius_ce,
            "aRef" : np.pi*radius_ce**2.0,
            "Href" : 1.0/radius_ce,
            "meshOrder" : meshOrder,
            "SetSolverOpt" : SetSolverOpt,
            "filename" : folder + "ce_",
            "quadrature_degree" : quadrature_degree
            }
    # }}}

    # Nucleus parameters {{{
    nucl_params = {
            "comm" : comm,
            "Dynamics" : NucleusDynamics,
            "model_mesh" : io.gmshio.model_to_mesh(
                MakeCircle(radius_nu, meshSize, meshOrder = meshOrder),
                           comm, 0, gdim = 2),
            "self_tol" : self_tol,
            "self_stiffness" : self_stiffness,
            "tensionStiffness" : tensionStiffness_nucl,
            "bendingStiffness" : bendingStiffness_nucl,
            "peri_max_factor" : peri_max_factor_nucl,
            "peri_stiffness" : peri_stiffness_nucl,
            "area_stiffness" : area_stiffness_nucl,
            "viscosityRatio": 1.0/kv_nu_to_ce,
            "bendingRatio": 1.0/kb_nu_to_ce,
            "tensionRatio": 1.0/kt_nu_to_ce,
            "spring_stiffness" : memb_nuen_spring,
            "dt" : dt,
            "periRef" : 2.0*np.pi*radius_nu,
            "aRef" : np.pi*radius_nu**2.0,
            "Href" : 1.0/radius_nu,
            "meshOrder" : meshOrder,
            "SetSolverOpt" : SetSolverOpt,
            "filename" : folder + "nu_",
            "quadrature_degree" : quadrature_degree
            }
    # }}}

    # Set up output {{{
    # Report
    if rank == 0:
        # Create folder to save results
        folder_path = os.path.dirname("results/" + folder)
        os.makedirs(folder_path, exist_ok = True)
        # Make a copy of the script
        script_name = os.path.basename(__file__)
        shutil.copy2(__file__, os.path.join(folder_path, script_name))
        # Plot ecm points
        PlotCircles(ecm_points, ecm_tol, "results/" + folder + "ecm_barrier.vtk")
        # Save parameters
        params_path = os.path.join(folder_path, "params.json")
        with open(params_path, 'w') as fle:
            json.dump(params_copy, fle, indent = 4)
    # }}}

    # Make cell {{{
    cell = Cell(cell_params, nucl_params, memb_nuen_stiffness, memb_nuen_tol)
    # Add to report
    def Front_y(surf):
        y = surf.nodes[:, 1]
        return y.max()
    def Rear_y(surf):
        y = surf.nodes[:, 1]
        return y.min()
    # Register in the dictionary that set_report reads, it rebuilds the names
    # and the functions from it and then writes the header of the csv file
    cell.memb.output_reports["rear_y"]  = lambda t: Rear_y(cell.memb)
    cell.memb.output_reports["front_y"] = lambda t: Front_y(cell.memb)
    cell.nuen.output_reports["rear_y"]  = lambda t: Rear_y(cell.nuen)
    cell.nuen.output_reports["front_y"] = lambda t: Front_y(cell.nuen)
    # Set report
    cell.memb.Dynamics.set_report()
    cell.nuen.Dynamics.set_report()
    # }}}

    # Calculation loop {{{
    # Initialisation
    t = 0.0
    cell.WriteResults(t = t)
    cell.WriteReport(t = t)
    mprint("------------------------------------", rank = rank)
    mprint("Simulation Start", rank = rank)
    mprint("------------------------------------", rank = rank)
    startTime = datetime.now()
    printTime0 = datetime.now()
    # Time stepping solution procedure loop
    k1 = 0
    continue_run = round(t + dt, 9) <= Ttot
    while continue_run:
        # Update iteration
        k1 += 1
        # Solution
        t += dt
        cell.SolveIteration(t)
        # Print progress
        printTime1 = datetime.now()
        cpu_time = printTime1 - printTime0
        printTime0 = printTime1
        mprint("------------------------------------", rank = rank)
        mprint("Increment: {} | CPU time: {}".format(k1, cpu_time), rank = rank)
        mprint("dt: {} s | Simulation time {} s of {} s".format(round(dt, 4), round(t, 4), Ttot), rank = rank)
        mprint("------------------------------------", rank = rank)
        # For next step
        continue_run = round(t + dt, 9) <= Ttot
        # Write output results
        if k1%print_each_report == 0:
            cell.WriteReport(t)
        if k1%print_each == 0:
            cell.WriteResults(t)
            # Check if the cell is out
            if Rear_y(cell.memb) > exit_y:
                continue_run = False
    # Close files
    cell.CloseResults()
    # End analysis
    mprint("-----------------------------------------", rank = rank)
    mprint("End computation", rank = rank)
    # Report elapsed real time for the analysis
    endTime = datetime.now()
    elapseTime = endTime - startTime
    mprint("------------------------------------------", rank = rank)
    mprint("Elapsed real time:  {}".format(elapseTime))
    mprint("------------------------------------------", rank = rank)
    # }}}
    return
# }}}

# Execute if main file {{{
if __name__ == "__main__":
    # Read external parameters {{{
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
            parFile = arg
            inParams = True
    if not inParams:
        message = "Wrong call! The input file with the parameters is not present.\n Use -i 'fileName' (.json)"
        raise getopt.GetoptError(message)
    # }}}
    # Read parameters
    with open(parFile, 'r') as inFile:
        params = json.load(inFile)
    # Run single_cell
    Cells_with_obstacles(params)
# }}}

