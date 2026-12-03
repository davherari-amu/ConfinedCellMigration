# Libraries {{{
from petsc4py import PETSc
from dolfinx.fem import Constant, Function, Expression, form, assemble_scalar
import ufl
from ufl import grad, inner, derivative
from ufl import TestFunctions, TrialFunction, dot, div, grad

import numpy as np
from shapely import centroid
from scipy.signal import find_peaks, savgol_filter
from scipy.ndimage import gaussian_filter1d

from pdb import set_trace
import os
import csv

from .curvature import InitialCurvature
from .forces import (Compute_SelfRepulsiveForce, eaSumNodal,
                     ContactToECMPoints, ContactToECMPolygons)
from ..output_utils import Output
from ..misc_utils import FromVectorToMatrix, mprint
# }}}

# Set basic dynamics class {{{
class BasicDynamics(object):
    # __init__ {{{
    def __init__(self, gspde):
        self.gspde = gspde
        # Set basic variables
        self._set_basic_variables()
        # Set basic expressions
        self._set_basic_expressions()
        # Set basic initialisation
        self._set_basic_initialisation()
        # Add new variables, expressions and initialisations
        self.add_variables()
        self.add_expressions()
        self.add_initialisation()
        # Create total force expression
        gspde.barrierForce_expr = Expression(gspde.barrierForce_raw,
                                            gspde.V_scalar.element.interpolation_points())
        gspde.totalForce_expr = Expression(gspde.totalForce_raw,
                                            gspde.V_scalar.element.interpolation_points())
        # Set output
        self.set_output(gspde.kwargs["filename"])
        gspde.csvfile = os.path.join("results", gspde.kwargs["filename"] + ".csv")
        self.set_report()
        return
    # }}}
    # Set basic variables {{{
    def _set_basic_variables(self):
        gspde = self.gspde
        Href = gspde.kwargs["Href"]
        aRef = gspde.kwargs["aRef"]
        periRef = gspde.kwargs["periRef"]
        dt = gspde.kwargs["dt"]
        t = gspde.kwargs.get("t", 0.0)
        # Floats
        gspde.dt = dt
        gspde.aRef = aRef
        gspde.periRef = periRef
        gspde.Href = Href
        # Constants
        gspde.dk = Constant(gspde.domain, PETSc.ScalarType(dt))
        gspde.t_constant = Constant(gspde.domain, PETSc.ScalarType(t))
        # Main functions
        gspde.w = Function(gspde.V_mixed)
        gspde.u, gspde.H = ufl.split(gspde.w)
        gspde.u_test, gspde.H_test = TestFunctions(gspde.V_mixed)
        gspde.dw = TrialFunction(gspde.V_mixed)
        # Scalar functions
        gspde.H_old = Function(gspde.V_scalar)
        gspde.selfRepuForce = Function(gspde.V_scalar)
        gspde.bendingTensionRatio = Function(gspde.V_scalar)
        gspde.barrierForce = Function(gspde.V_scalar)
        gspde.totalForce = Function(gspde.V_scalar)
        gspde.arclen = Function(gspde.V_scalar)
        gspde.velocity = Function(gspde.V_scalar)
        # Closest self approach, set by SelfRepulsiveForce
        gspde.self_gap_min = np.inf
        # Vector functions
        gspde.x_old = Function(gspde.V_u)
        gspde.x_k = Function(gspde.V_u)
        gspde.x0 = Function(gspde.V_u)
        gspde.disp = Function(gspde.V_u)
        gspde.normal = Function(gspde.V_u)
        gspde.grad_H = Function(gspde.V_u)
        # Estimate reference radius
        r_ref = np.sqrt(gspde.aRef/np.pi)
        # List of output fields to vtk
        gspde.output_fields = {}
        gspde.output_fields["u"] = gspde.disp
        gspde.output_fields["H"] = gspde.H_old
        gspde.output_fields["Fs"] = gspde.selfRepuForce
        gspde.output_fields["Fb"] = gspde.barrierForce
        # Ftot is the total EXTERNAL force: it excludes tension, adhesion and bending
        gspde.output_fields["Ftot"] = gspde.totalForce
        gspde.output_fields["Vn"] = gspde.velocity
        gspde.output_fields["grad_H"] = gspde.grad_H
        gspde.output_fields["normal"] = gspde.normal
        # List of report variables
        gspde.output_reports = {}
        energy_form = form((1.0 + 0.5*gspde.bendingTensionRatio*(gspde.H - 1.0)**2.0)*gspde.dx)
        bending_energy_form = form(((gspde.H - 1.0/r_ref)**2.0)*gspde.dx)
        memb_tension_form = form((-gspde.H)**2.0*gspde.dx)
        memb_bending_form = form((gspde.bendingTensionRatio*(div(grad(gspde.H)) + 0.5*gspde.H**3.0))**2.0*gspde.dx)
        force_self_form = form((gspde.selfRepuForce)**2.0*gspde.dx)
        force_total_form = form((gspde.totalForce)**2.0*gspde.dx)
        force_net_form = form((gspde.velocity)**2.0*gspde.dx)
        energy_bending_form = form((0.5*gspde.bendingTensionRatio
                                    *(gspde.H - 1.0/r_ref)**2.0)*gspde.dx)
        grad_H_form = form(dot(gspde.grad_H, gspde.grad_H)*gspde.dx)
        gspde.output_reports["time"]           = lambda t : t
        gspde.output_reports["centroid_x"]     = lambda t : centroid(gspde.GetPolygon()).coords[0][0]
        gspde.output_reports["centroid_y"]     = lambda t : centroid(gspde.GetPolygon()).coords[0][1]
        gspde.output_reports["area"]           = lambda t : gspde.area
        gspde.output_reports["perimeter"]      = lambda t : gspde.perimeter
        gspde.output_reports["memb_tension"]   = lambda t : np.sqrt(assemble_scalar(memb_tension_form))
        gspde.output_reports["memb_bending"]   = lambda t : np.sqrt(assemble_scalar(memb_bending_form))
        gspde.output_reports["force_self"]     = lambda t : np.sqrt(assemble_scalar(force_self_form))
        gspde.output_reports["force_total"]    = lambda t : np.sqrt(assemble_scalar(force_total_form))
        gspde.output_reports["velocity"]       = lambda t : np.sqrt(assemble_scalar(force_net_form))
        gspde.output_reports["self_gap_min"]   = lambda t : gspde.self_gap_min
        gspde.output_reports["grad_H"]         = lambda t : np.sqrt(assemble_scalar(grad_H_form)/gspde.perimeter)
        gspde.output_reports["energy"]         = lambda t : assemble_scalar(energy_form)
        gspde.output_reports["bending_energy"] = lambda t : assemble_scalar(bending_energy_form)
        gspde.output_reports["energy_bending"] = lambda t : assemble_scalar(energy_bending_form)
        return
    # }}}
    # Set basic expressions {{{
    def _set_basic_expressions(self):
        gspde = self.gspde
        normalDirection = gspde.normalDirection
        gspde.normal_expr = Expression(gspde.n, gspde.V_u.element.interpolation_points())
        gspde.x_expr_id = Expression(gspde.x, gspde.V_u.element.interpolation_points())
        gspde.x_expr = Expression(gspde.w.sub(0), gspde.V_u.element.interpolation_points())
        gspde.H_expr = Expression(gspde.w.sub(1), gspde.V_scalar.element.interpolation_points())
        gspde.grad_H_expr = Expression(grad(gspde.H) - gspde.normal*dot(gspde.normal, grad(gspde.H)), gspde.V_u.element.interpolation_points())
        gspde.disp_expr = Expression(gspde.x_old - gspde.x0, gspde.V_u.element.interpolation_points())
        gspde.totalForce_raw = gspde.selfRepuForce - normalDirection*gspde.barrierForce
        gspde.barrierForce_raw = Constant(gspde.domain, PETSc.ScalarType(0.0))
        return
    # }}}
    # Set basic initialisation {{{
    def _set_basic_initialisation(self):
        gspde = self.gspde
        bendingTensionRatio = gspde.kwargs.get("bendingTensionRatio", 1.0e-6)
        # Initial normal vector
        gspde.normal.interpolate(gspde.normal_expr)
        # Initial x (identity map)
        gspde.x_old.interpolate(gspde.x_expr_id)
        gspde.x0.interpolate(gspde.x_expr_id)
        # Initial curvature
        InitialCurvature(gspde.H_old, gspde.normal, gspde.x_old, gspde.dx,
                         comm = gspde.comm)
        # Bending tension ratio
        gspde.bendingTensionRatio.x.array[:] = bendingTensionRatio
        return
    # }}}
    # Add variables {{{
    def add_variables(self):
        return
    # }}}
    # Add expressions {{{
    def add_expressions(self):
        return
    # }}}
    # Add initialisation {{{
    def add_initialisation(self):
        return
    # }}}
    # Tension weak form {{{
    def tension_weak_form(self):
        gspde = self.gspde
        return inner(gspde.H, gspde.H_test)
    # }}}
    # Set weak form of velocity {{{
    def set_velocity_weak_form(self):
        gspde = self.gspde
        Href = gspde.Href
        B = gspde.bendingTensionRatio
        Mu = (1.0/gspde.dk)*inner(inner(gspde.u - gspde.x_old, gspde.normal),
                                  gspde.H_test)
        Su = inner(grad(gspde.H), grad(gspde.H_test))
        Hpow2 = gspde.H**2.0 - Href**2.0
        Qu = 0.5*inner(Hpow2*gspde.H, gspde.H_test)
        Tu = self.tension_weak_form()
        Fu = inner(gspde.totalForce, gspde.H_test)
        Res_u = (Mu + Tu + B*(Su - Qu) - Fu)*gspde.dx
        return Res_u
    # }}}
    # Set weak form of curvature {{{
    def set_curvature_weak_form(self):
        gspde = self.gspde
        MH = inner(gspde.H*gspde.normal, gspde.u_test)
        SH = inner(grad(gspde.u), grad(gspde.u_test))
        Res_H = (MH - SH)*gspde.dx # H = div(x)
        return Res_H
    # }}}
    # Set weak form {{{
    def set_weak_form(self):
        gspde = self.gspde
        Res_u = self.set_velocity_weak_form()
        Res_H = self.set_curvature_weak_form()
        gspde.Res = Res_u + Res_H
        gspde.tangent = derivative(gspde.Res, gspde.w, gspde.dw)
        return
    # }}}
    # Set output {{{
    def set_output(self, filename):
        gspde = self.gspde
        # Keep only the requested fields, all of them if no list is given
        vtk_fields = gspde.kwargs.get("vtk_fields", None)
        if vtk_fields is None:
            output_fields = gspde.output_fields
        else:
            output_fields = {key : gspde.output_fields[key] for key in vtk_fields
                             if key in gspde.output_fields}
        gspde.output_variables = list(output_fields.values())
        gspde.output_names = list(output_fields.keys())
        gspde.output = Output(gspde.domain, gspde.output_variables,
                gspde.output_names,
                filename, gspde.comm)
        return
    # }}}
    # Set report {{{
    def set_report(self):
        gspde = self.gspde
        # Drop the requested columns, all of them are kept if nothing is given
        report_exclude = gspde.kwargs.get("report_exclude", [])
        gspde.report_names = [key for key in gspde.output_reports.keys() if not key in report_exclude]
        report_funcs = [gspde.output_reports[key] for key in gspde.report_names]
        gspde.report_list_func = lambda t : [func(t) for func in report_funcs]
        with open(gspde.csvfile, 'w', newline = "") as fle:
            writer = csv.writer(fle)
            writer.writerow(gspde.report_names)
        return
    # }}}
    # Write report {{{
    def WriteReport(self, time):
        gspde = self.gspde
        report_list = gspde.report_list_func(time)
        with open(gspde.csvfile, 'a', newline = "") as fle:
            writer = csv.writer(fle)
            writer.writerow(report_list)
        return
    # }}}
    # Self-repulsive force {{{
    def SelfRepulsiveForce(self):
        gspde = self.gspde
        tol = gspde.kwargs["self_tol"]
        stiffness  = gspde.kwargs["self_stiffness"]
        normalArray = FromVectorToMatrix(gspde.normal.x.array, gspde.dimSpa)
        xArray = gspde.domain.geometry.x[:, :gspde.dimSpa]
        repuForce = Compute_SelfRepulsiveForce(xArray, normalArray,
                                              tol, stiffness)
        gspde.selfRepuForce.x.array[:] = repuForce
        # The penalty is linear, force = stiffness*(tol - distance), so it inverts exactly
        peak = repuForce.max()
        gspde.self_gap_min = tol - peak/stiffness if peak > 0.0 else np.inf
        return
    # }}}
    # Update loads {{{
    def UpdateLoads(self):
        gspde = self.gspde
        # Self-repulsive force
        self.SelfRepulsiveForce()
        return
    # }}}
    # Update variables {{{
    def UpdateVariables(self):
        gspde = self.gspde
        equidistribute = gspde.kwargs.get("equidistribute", True)
        # Update current position and curvature
        gspde.x_old.interpolate(gspde.x_expr)
        gspde.H_old.interpolate(gspde.H_expr)
        gspde.grad_H.interpolate(gspde.grad_H_expr)
        # Update mesh
        uMat = FromVectorToMatrix(gspde.x_old.x.array, gspde.dimSpa)
        gspde.domain.geometry.x[:, :gspde.dimSpa] = uMat
        # Mesh tangential movement for equidistribution
        if equidistribute:
            gspde.Equidistribute()
        # Update total displacement
        gspde.disp.interpolate(gspde.disp_expr)
        # Update normal
        gspde.normal.interpolate(gspde.normal_expr)
        # Update arclen
        delta_arclen = gspde.perimeter/gspde.numNods
        arclen = np.arange(gspde.numNods)*delta_arclen
        gspde.arclen.x.array[gspde.orderedNodeIds[:-1]] = arclen
        return
    # }}}
    # Solve iteration {{{
    def SolveIteration(self, t):
        self.SolveOne(t)
        self.Commit(t)
        return
    # }}}
    # Compute residual {{{
    def ComputeResidual(self, t):
        gspde = self.gspde
        # Update time
        gspde.t_constant.value = t
        # Update loads
        self.UpdateLoads()
        # Interpolate barrier force
        gspde.barrierForce.interpolate(gspde.barrierForce_expr)
        # Interpolate total force
        gspde.totalForce.interpolate(gspde.totalForce_expr)
        # Solve FEM — geometry is NOT changed here
        gspde.Solve()
        gspde.w.x.scatter_forward()
        gspde.x_k.interpolate(gspde.x_expr)
        uMat = FromVectorToMatrix(gspde.x_k.x.array, gspde.dimSpa)
        # Residual = FEM-predicted position minus current position
        self._picard_res = uMat - gspde.domain.geometry.x[:, :gspde.dimSpa]
        return np.linalg.norm(self._picard_res), self._picard_res.flatten()
    # }}}
    # Apply relaxation {{{
    def ApplyRelaxation(self, omega):
        gspde = self.gspde
        gspde.domain.geometry.x[:, :gspde.dimSpa] += omega*self._picard_res
        return
    # }}}
    # Solve one {{{
    def SolveOne(self, t, omega=1.0):
        norm, res_flat = self.ComputeResidual(t)
        self.ApplyRelaxation(omega)
        return norm, res_flat
    # }}}
    # Commit solution {{{
    def Commit(self, t):
        gspde = self.gspde
        # Normal velocity, x_old and normal still hold the previous step here
        xNew = gspde.domain.geometry.x[:, :gspde.dimSpa]
        xOld = FromVectorToMatrix(gspde.x_old.x.array, gspde.dimSpa)
        normalArray = FromVectorToMatrix(gspde.normal.x.array, gspde.dimSpa)
        gspde.velocity.x.array[:] = np.sum((xNew - xOld)*normalArray, axis = 1)/gspde.dk.value
        # Update variables
        self.UpdateVariables()
        return
    # }}}
# }}}

# Size conservation {{{
class SizeControlDynamics(BasicDynamics):
    # Add variables {{{
    def add_variables(self):
        super().add_variables()
        gspde = self.gspde
        kwargs = gspde.kwargs
        # Floats
        gspde.area_stiffness = kwargs["area_stiffness"]
        gspde.peri_stiffness = kwargs["peri_stiffness"]
        gspde.peri_max_factor = kwargs.get("peri_max_factor", 1.0)
        # Constants
        gspde.opre_area = Constant(gspde.domain, PETSc.ScalarType(0.0))
        gspde.opre_peri = Constant(gspde.domain, PETSc.ScalarType(0.0))
        # Scalar functions
        gspde.opre = Function(gspde.V_scalar)
        gspde.smoothed_H = Function(gspde.V_scalar)
        # List of output
        gspde.output_fields["opre"] = gspde.opre
        # List to report
        force_osmo_form = form((gspde.opre)**2.0*gspde.dx)
        # The area part is a uniform constant, so the rest of opre is the perimeter part
        force_peri_form = form((gspde.opre - gspde.opre_area)**2.0*gspde.dx)
        gspde.output_reports["force_osmo"] = lambda t : np.sqrt(assemble_scalar(force_osmo_form))
        gspde.output_reports["force_area"] = lambda t : abs(gspde.opre_area.value)*np.sqrt(gspde.perimeter)
        gspde.output_reports["force_peri"] = lambda t : np.sqrt(assemble_scalar(force_peri_form))
        gspde.output_reports["energy_area"] = lambda t : 0.5*gspde.area_stiffness*(gspde.aRef - gspde.area)**2.0
        return
    # }}}
    # Add expressions {{{
    def add_expressions(self):
        super().add_expressions()
        gspde = self.gspde
        # Modify total force
        op = gspde.opre_peri
        sigmoid = lambda x: 1.0/(1.0 + ufl.exp(-x))
        # opre_H = sigmoid(10.0*(gspde.smoothed_H - gspde.Href))*sigmoid(-10.0*op)*gspde.smoothed_H*op
        opre_H = sigmoid(-10.0*op)*gspde.smoothed_H*op
        opre_total = (opre_H + gspde.opre_area)
        gspde.opre_expr = Expression(opre_total, gspde.V_scalar.element.interpolation_points())
        gspde.totalForce_raw += gspde.opre
        return
    # }}}
    # Osmotic pressure {{{
    def OsmoticPressure(self):
        gspde = self.gspde
        self.SmoothCurvature()
        area_stiffness = gspde.area_stiffness
        peri_stiffness = gspde.peri_stiffness
        max_peri = gspde.peri_max_factor*gspde.periRef
        # lambda_peri = (-1.0 - peri_stiffness*(gspde.perimeter - gspde.periRef))
        lambda_peri = peri_stiffness*(max_peri - gspde.perimeter)
        lambda_area = area_stiffness*(gspde.aRef - gspde.area)
        gspde.opre_peri.value = lambda_peri
        gspde.opre_area.value = lambda_area
        return
    # }}}
    # Update loads {{{
    def UpdateLoads(self):
        super().UpdateLoads()
        gspde = self.gspde
        # Osmotic pressure
        self.OsmoticPressure()
        gspde.opre.interpolate(gspde.opre_expr)
        return
    # }}}
    # Compute smoothed curvature {{{
    def SmoothCurvature(self):
        gspde = self.gspde
        # Smoothing parameters
        window_length = 5  # Must be odd
        polyorder = 2       # Order of polynomial
        orderedArray = gspde.H_old.x.array[gspde.orderedNodeIds]
        # smoothed_array = savgol_filter(orderedArray, window_length, polyorder)
        smoothed_array = gaussian_filter1d(orderedArray, 10)
        gspde.smoothed_H.x.array[gspde.orderedNodeIds] = smoothed_array
        return
    # }}}
# }}}

# Random filopodia dynamics {{{
class RandomFilopodiaDynamics(BasicDynamics):
    # Add variables {{{
    def add_variables(self):
        super().add_variables()
        gspde = self.gspde
        kwargs = gspde.kwargs
        # Scalar functions
        gspde.ea = Function(gspde.V_scalar)
        gspde.distance_from_centroid = Function(gspde.V_scalar)
        # Vector functions
        gspde.filoDir = Function(gspde.V_u)
        # List of output
        gspde.output_fields["ea"] = gspde.ea
        gspde.output_fields["filoDir"] = gspde.filoDir
        gspde.output_fields["distance_from_centroid"] = gspde.distance_from_centroid
        # Functions
        ea_params = gspde.kwargs["ea_params"]
        gspde.eaFunc = eaSumNodal(**ea_params)
        gspde.ea_intersection = ea_params.get("ea_intersection", "sum")
        # Function options
        gspde.protrusion_direction = ea_params.get("direction", "source")
        gspde.max_peri_factor = ea_params.get("max_peri_factor", None)
        # List to report
        force_ea_form = form((gspde.ea)**2.0*gspde.dx)
        # Net protrusion force vector: ea * (filoDir·n) * n integrated over membrane
        # Used to compute coherence index = |net| / magnitude and radial impulse in post
        force_ea_net_x_form = form(gspde.ea*dot(gspde.filoDir, gspde.normal)*gspde.normal[0]*gspde.dx)
        force_ea_net_y_form = form(gspde.ea*dot(gspde.filoDir, gspde.normal)*gspde.normal[1]*gspde.dx)
        gspde.output_reports["force_ea"]       = lambda t : np.sqrt(assemble_scalar(force_ea_form))
        gspde.output_reports["force_ea_net_x"] = lambda t : assemble_scalar(force_ea_net_x_form)
        gspde.output_reports["force_ea_net_y"] = lambda t : assemble_scalar(force_ea_net_y_form)
        gspde.output_reports["num_filo_peaks"] = lambda t : self.MeasurePeaks()[0]
        gspde.output_reports["length_filos"]   = lambda t : self.MeasurePeaks()[1]
        return
    # }}}
    # Add expressions {{{
    def add_expressions(self):
        super().add_expressions()
        gspde = self.gspde
        # Modify total force
        gspde.totalForce_raw += gspde.ea*dot(gspde.filoDir, gspde.normal)
        return
    # }}}
    # Update loads {{{
    def UpdateLoads(self):
        super().UpdateLoads()
        gspde = self.gspde
        # Filopodia force
        self.FilopodiaForce()
        # Penalise force by maximum perimeter
        if not gspde.max_peri_factor is None:
            maxPeri = gspde.max_peri_factor*gspde.periRef
            pena_peri = 1.0/(1.0 + np.exp(10.0*(gspde.perimeter - maxPeri)))
            gspde.ea.x.array[:] *= pena_peri
        # Penalise ea by memb_memb_force
        ea_params = gspde.kwargs["ea_params"]
        memb_memb_pena = ea_params.get("memb_memb_pena", 1.0)
        if hasattr(gspde, 'memb_memb_force'):
            penalise_at = np.abs(gspde.memb_memb_force.x.array) > 0.0
            gspde.ea.x.array[penalise_at] *= memb_memb_pena
        return
    # }}}
    # Filopodia force {{{
    def FilopodiaForce(self):
        gspde = self.gspde
        meshOrder = gspde.kwargs["meshOrder"]
        ea_params = gspde.kwargs["ea_params"]
        typ = ea_params.get("typ", "pressure")
        maxLen = ea_params.get("maxLen", None)
        # Initialisation
        gspde.ea.x.array[:] = 0.0
        eaFunc = gspde.eaFunc
        # Global force
        nodes = gspde.domain.geometry.x[:, :gspde.dimSpa]
        normalArray = FromVectorToMatrix(gspde.normal.x.array, gspde.dimSpa)
        indices, forces, directions = eaFunc(nodes, gspde.t_constant,
                                             h = gspde.perimeter/(gspde.numEles*meshOrder),
                                             centroid = gspde.centroid,
                                             typ = typ,
                                             maxLen = maxLen,
                                             normal = normalArray)
        # Local force
        for k2 in range(len(indices)):
            index = indices[k2]
            force = forces[k2]
            direction = directions[k2]
            # Assign values
            if gspde.ea_intersection == "sum":
                gspde.ea.x.array[index] += force
            elif gspde.ea_intersection == "max":
                ea_index = gspde.ea.x.array[index]
                gspde.ea.x.array[index] = np.max(np.column_stack([ea_index, force]), axis = 1)
            else:
                raise ValueError("Invalid ea_intersection, use 'sum' or 'max'")
            gspde.filoDir.x.array[index*2] = direction[:, 0]
            gspde.filoDir.x.array[index*2 + 1] = direction[:, 1]
        if gspde.protrusion_direction == "normal":
            gspde.filoDir.x.array[:] = gspde.normal.x.array[:]
        elif gspde.protrusion_direction == "source":
            pass
        else:
            raise ValueError("Wrong protrusion_direction.")
        return
    # }}}
    # Update variables {{{
    def UpdateVariables(self):
        super().UpdateVariables()
        gspde = self.gspde
        centroid = gspde.centroid
        nodes = gspde.nodes
        # Distances from centroid to nodes
        distances = np.linalg.norm(nodes - centroid, axis = 1)
        gspde.distance_from_centroid.x.array[:] = distances[:]
        return
    # }}}
    # Measure peaks {{{
    def MeasurePeaks(self, prominence_factor = 0.05):
        gspde = self.gspde
        # Find peaks
        orderedArray = gspde.distance_from_centroid.x.array[gspde.orderedNodeIds]
        peaks, props = find_peaks(orderedArray,
                                  prominence = prominence_factor*orderedArray.max())
        numPeaks = peaks.shape[0]
        lenPeaks = props["prominences"]
        return [numPeaks, lenPeaks]
    # }}}
# }}}

# Plasma-membrane + nuclear envelope {{{
class MembraneNucleusDynamics(BasicDynamics):
    # Add variables {{{
    def add_variables(self):
        super().add_variables()
        gspde = self.gspde
        kwargs = gspde.kwargs
        # Scalar functions
        gspde.memb_nuen_force = Function(gspde.V_scalar)
        gspde.memb_nuen_spring = Function(gspde.V_scalar)
        gspde.dot_dis_nor = Function(gspde.V_scalar)
        # Constants
        gspde.memb_nuen_distance = Constant(gspde.domain,
                                            np.array([0.0, 0.0],
                                            dtype = np.float64))
        spring_stiffness = kwargs["spring_stiffness"]
        gspde.spring_stiffness = Constant(gspde.domain, spring_stiffness)
        # List of output
        gspde.output_fields["memb_nuen_force"] = gspde.memb_nuen_force
        gspde.output_fields["memb_nuen_spring"] = gspde.memb_nuen_spring
        # List to report
        force_memb_nuen_form = form((gspde.memb_nuen_force)**2.0*gspde.dx)
        force_memb_nuen_spring_form = form((gspde.memb_nuen_spring)**2.0*gspde.dx)
        force_memb_nuen_spring_net_x_form = form((gspde.memb_nuen_spring*gspde.normal[0])*gspde.dx)
        force_memb_nuen_spring_net_y_form = form((gspde.memb_nuen_spring*gspde.normal[1])*gspde.dx)
        gspde.force_memb_nuen_spring_net_x_form = force_memb_nuen_spring_net_x_form
        gspde.force_memb_nuen_spring_net_y_form = force_memb_nuen_spring_net_y_form
        gspde.output_reports["force_memb_nuen"]          = lambda t : np.sqrt(assemble_scalar(force_memb_nuen_form))
        gspde.output_reports["force_memb_nuen_spring"]   = lambda t : np.sqrt(assemble_scalar(force_memb_nuen_spring_form))
        gspde.output_reports["force_memb_nuen_spring_x"] = lambda t : assemble_scalar(force_memb_nuen_spring_net_x_form)
        gspde.output_reports["force_memb_nuen_spring_y"] = lambda t : assemble_scalar(force_memb_nuen_spring_net_y_form)
        return
    # }}}
    # Add expressions {{{
    def add_expressions(self):
        super().add_expressions()
        gspde = self.gspde
        # Forms
        gspde.dot_dis_nor_form = form(gspde.dot_dis_nor*gspde.dx)
        # Expressions
        gspde.dot_dis_nor_expr = Expression(dot(gspde.memb_nuen_distance, gspde.normal),
                                            gspde.V_scalar.element.interpolation_points())
        # Modify total force
        gspde.barrierForce_raw += gspde.memb_nuen_force
        gspde.totalForce_raw += gspde.memb_nuen_spring
        return
    # }}}
# }}}

# Nucleus dynamics with respect to plasma-membrane {{{
class NucleusToPMDynamics(MembraneNucleusDynamics):
    # Add variables {{{
    def add_variables(self):
        super().add_variables()
        gspde = self.gspde
        kwargs = gspde.kwargs
        # Constants
        gspde.viscosityRatio = Constant(gspde.domain, kwargs["viscosityRatio"])
        gspde.tensionRatio = Constant(gspde.domain, kwargs["tensionRatio"])
        gspde.bendingRatio = Constant(gspde.domain, kwargs["bendingRatio"])
        return
    # }}}
    # Set weak form of velocity {{{
    def set_velocity_weak_form(self):
        gspde = self.gspde
        Href = gspde.Href
        B = gspde.bendingTensionRatio
        Rvisco = gspde.viscosityRatio
        Rtension = gspde.tensionRatio
        Rbending = gspde.bendingRatio
        Mu = (Rtension/Rvisco)*(1.0/gspde.dk)*inner(inner(gspde.u - gspde.x_old, gspde.normal),
                                  gspde.H_test)
        Su = inner(grad(gspde.H), grad(gspde.H_test))
        Hpow2 = gspde.H**2.0 - Href**2.0
        Qu = 0.5*inner(Hpow2*gspde.H, gspde.H_test)
        Tu = inner(gspde.H, gspde.H_test)
        Fu = inner(gspde.totalForce, gspde.H_test)
        Res_u = (Mu + Tu + (Rtension/Rbending)*B*(Su - Qu) - Rtension*Fu)*gspde.dx
        return Res_u
    # }}}
# }}}

# Extracellular matrix barrier dynamics {{{
# Base dynamics {{{
class ECMBarrierDynamics(BasicDynamics):
    # Add variables {{{
    def add_variables(self):
        super().add_variables()
        gspde = self.gspde
        kwargs = gspde.kwargs
        ecm_params = kwargs["ecm_params"]
        # Scalar functions
        gspde.ecm_force = Function(gspde.V_scalar)
        # List of output
        gspde.output_fields["ecm_force"] = gspde.ecm_force
        # Functions
        self.ecm_function = ContactToECMPoints(**ecm_params)
        # List to report
        force_ecm_form = form((gspde.ecm_force)**2.0*gspde.dx)
        gspde.output_reports["force_ecm"] = lambda t : np.sqrt(assemble_scalar(force_ecm_form))
        return
    # }}}
    # Add expressions {{{
    def add_expressions(self):
        super().add_expressions()
        gspde = self.gspde
        # Modify total force
        gspde.barrierForce_raw += gspde.ecm_force
        return
    # }}}
    # Update loads {{{
    def UpdateLoads(self):
        super().UpdateLoads()
        gspde = self.gspde
        # ECM force
        self.Update_ecm_force()
        return
    # }}}
    # Update extracellular matrix point force on surface {{{
    def Update_ecm_force(self):
        ecm_function = self.ecm_function
        gspde = self.gspde
        force = ecm_function(self.gspde)
        gspde.ecm_force.x.array[:] = force[:]
        return
    # }}}
# }}}
# Extracellular matrix barrier point dynamics {{{
class ECMBarrierPointDynamics(ECMBarrierDynamics):
    # Add variables {{{
    def add_variables(self):
        super().add_variables()
        gspde = self.gspde
        kwargs = gspde.kwargs
        ecm_params = kwargs["ecm_params"]
        # Functions
        self.ecm_function = ContactToECMPoints(**ecm_params)
        return
    # }}}
# }}}
# Extracellular matrix barrier polygon dynamics {{{
class ECMBarrierPolygonDynamics(ECMBarrierDynamics):
    # Add variables {{{
    def add_variables(self):
        super().add_variables()
        gspde = self.gspde
        kwargs = gspde.kwargs
        ecm_params = kwargs["ecm_params"]
        # Functions
        self.ecm_function = ContactToECMPolygons(**ecm_params)
        return
    # }}}
# }}}
# }}}

# External pressure gradient {{{
class ExternalPressureGradient(BasicDynamics):
    # Add variables {{{
    def add_variables(self):
        super().add_variables()
        gspde = self.gspde
        kwargs = gspde.kwargs
        # Scalar functions
        gspde.pressureGradient = Function(gspde.V_scalar)
        # Function
        gspde.pressure_func = kwargs["pressure_func"]
        # List of output
        gspde.output_fields["pressure_gradient"] = gspde.pressureGradient
        # List to report
        pressureGradient_form = form((gspde.pressureGradient)**2.0*gspde.dx)
        gspde.output_reports["pressure_gradient"] = lambda t : np.sqrt(assemble_scalar(pressureGradient_form))
        return
    # }}}
    # Add expressions {{{
    def add_expressions(self):
        super().add_expressions()
        gspde = self.gspde
        # Modify total force
        gspde.totalForce_raw += gspde.pressureGradient
        return
    # }}}
    # Update loads {{{
    def UpdateLoads(self):
        super().UpdateLoads()
        gspde = self.gspde
        # Pressure gradient
        pressure = gspde.pressure_func(gspde)
        gspde.pressureGradient.x.array[:] = pressure[:]
        return
    # }}}
# }}}
