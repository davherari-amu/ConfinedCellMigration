# Libraries {{{
from dolfinx import log
from dolfinx.fem import assemble_scalar

from scipy.spatial import KDTree
import numpy as np
import numba

from abc import ABC, abstractmethod
import copy

from pdb import set_trace

from mpi4py import MPI
from ..misc_utils import FromVectorToMatrix, mprint
from ..mesh_utils import ChebyshevCenter
# }}}

# Self repulsive force using numba {{{
@numba.njit(cache = True)
def Compute_SelfRepulsiveForce(xArray, normalArray, tol, stiffness,
                               normal_tol = -0.7, normal_st = 20.0):
    # Get number of points
    numPoints = xArray.shape[0]
    # Initialise output force array
    repuForce = np.zeros(numPoints)
    tol2 = tol*tol
    for k1 in range(numPoints):
        # Get coordinates and normal of point k1
        px = xArray[k1, 0]
        py = xArray[k1, 1]
        nx = normalArray[k1, 0]
        ny = normalArray[k1, 1]
        # Track the contribution with the largest absolute value
        best_abs = 0.0
        best_val = 0.0
        for k2 in range(numPoints):
            if k2 == k1:
                continue
            # Compute distance from k1 to k2, rejecting early on each coordinate
            dx = xArray[k2, 0] - px
            if dx > tol or dx < -tol:
                continue
            dy = xArray[k2, 1] - py
            dist2 = dx*dx + dy*dy
            if dist2 > tol2:
                continue
            dist = dist2**0.5
            # Distance contribution: positive only when dist < tol
            dist_contrib = -(dist - tol)*stiffness
            # Normal contribution: sigmoid-like weight based on alignment of normals
            dot_nn = normalArray[k2, 0]*nx + normalArray[k2, 1]*ny
            normal_contrib = (np.tanh(-normal_st*(dot_nn - normal_tol)) + 1.0)/2.0
            # Sign: negative if k2 is in the direction of the normal of k1
            sign = -1.0 if dx*nx + dy*ny > 0.0 else 1.0
            # Full contribution
            val = normal_contrib*dist_contrib*sign
            # Keep the contribution with the largest absolute value
            if abs(val) > best_abs:
                best_abs = abs(val)
                best_val = val
        repuForce[k1] = best_val
    return repuForce
# }}}

# Protruding forces {{{
# Class to sum eas defined by nodes {{{
class eaSumNodal(object):
    # Properties {{{
    @property
    def eas(self):
        return self._eas
    @property
    def N(self):
        return self._N
    @property
    def t0_array(self):
        return self._t0_array
    @property
    def tend_array(self):
        return self._tend_array
    # }}}
    # __init__ {{{
    def __init__(self, **kwargs):
        self._N = kwargs["N"]
        if self._N == 0:
            raise ValueError("eaSumNodal: N=0, no protrusions defined. "
                             "Check that Ttot is large enough relative to prot_tim.")
        hs = kwargs["hs"]
        Ts = kwargs["Ts"]
        t0s = kwargs["t0s"]
        thetas = kwargs["thetas"]
        ws = kwargs["ws"]
        ForceClass = kwargs["ForceClass"]
        startAt = kwargs.get("startAt", 0.0)
        sourceDia = kwargs.get("sourceDia", 1.0)
        # New kwargs
        keys_to_remove = {"N", "hs", "Ts", "t0s", "thetas", "ws",
                          "ForceClass", "startAt", "sourceDia"}
        new_kwargs = {key : arg for key, arg in kwargs.items() if key not in keys_to_remove}
        # Create random parameters
        t0s = t0s - t0s.min() + startAt
        # Create eas
        eas = [None]*self.N
        for k1 in range(self.N):
            theta = thetas[k1]
            source = np.array([np.cos(theta), np.sin(theta)])*sourceDia
            eas[k1] = ForceClass(source = source,
                                 t0 = t0s[k1],
                                 width = ws[k1],
                                 period = Ts[k1],
                                 magnitude = hs[k1],
                                 **new_kwargs)
        self._eas = eas
        # Pre-build activity arrays for fast vectorised check in __call__
        self._t0_array = t0s
        self._tend_array = t0s + Ts
        return
    # }}}
    # __call__ {{{
    def __call__(self, xArray, t, **kwargs):
        t_val = t.value
        # Get active filopodia
        active = np.where((self.t0_array <= t_val) & (t_val <= self.tend_array))[0]
        indices = []
        forces = []
        directions = []
        for k1 in active:
            indices_k1, force_k1, direction_k1 = self.eas[k1](xArray, t, **kwargs)
            indices.append(indices_k1)
            forces.append(force_k1)
            directions.append(direction_k1)
        return indices, forces, directions
    # }}}
# }}}
# ea_Dotpro: Class to define ea by dot product with source direction {{{
class ea_Dotpro(object):
    # Properties {{{
    @property
    def magnitude(self):
        return self._magnitude
    @property
    def width(self):
        return self._width
    @property
    def source(self):
        return self._source
    @property
    def t0(self):
        return self._t0
    @property
    def period(self):
        return self._period
    # }}}
    # __init__ {{{
    def __init__(self, **kwargs):
        self._magnitude = kwargs["magnitude"]
        self._width = kwargs["width"]
        self._source = kwargs["source"]
        self._t0 = kwargs["t0"]
        self._period = kwargs["period"]
        return
    # }}}
    # Active state {{{
    def active(self, time):
        return time >= self.t0 and time < self.t0 + self.period
    # }}}
    # Space functions {{{
    def eaSpaceFunc(self, xArray, h, centroid = np.zeros(2),
                    typ = "force", maxLen = None, **kwargs):
        movedArray = xArray - centroid
        # Define the number of points and effective force
        numForcePoints = np.ceil(self.width/h)
        if typ == "pressure":
            effForce = self.magnitude
        elif typ == "force":
            effForce = self.magnitude*h/self.width
        else:
            raise TypeError("Incorrect 'typ', use 'pressure' or 'force'")
        # Find the point which is best aligned with the source direction
        norm_x = np.linalg.norm(movedArray, axis = 1)
        unit_x = movedArray/norm_x[:, None]
        dots = np.dot(unit_x, self.source)
        norm_x_at_max_dots = np.where(dots > dots.max()*0.999, norm_x, 0.0)
        filCentre = movedArray[np.argmax(norm_x_at_max_dots)]
        node_id = np.argmax(dots)
        filCentre = movedArray[node_id]
        # Check if filopodia are too long
        if not maxLen is None:
            # Compute length from geometry centre
            filLength = np.linalg.norm(filCentre)
            # Reduce force if necessary
            lenDiff = filLength - maxLen
            if lenDiff >= 0.0:
                effForce = np.exp(-lenDiff/(0.1*maxLen))*effForce
        # Find the nearest using KDTree
        tree = KDTree(movedArray)
        distance, indices = tree.query(filCentre, k = numForcePoints)
        # Find direction
        if isinstance(indices, np.int64):
            direction = np.zeros_like(xArray[[indices]])
        else:
            direction = np.zeros_like(xArray[indices])
        direction[:, 0] = self.source[0]
        direction[:, 1] = self.source[1]
        # Compute force by distance
        minDis = distance.min()
        maxDis = distance.max()
        normalisedDis = (1.0/(minDis - maxDis))*(distance - maxDis)
        sigmoid = lambda x, steepness, x0: 1.0/(1.0 + np.exp(-steepness*(x - x0)))
        effForce = sigmoid(normalisedDis, 50.0, 0.1)*effForce
        return indices, effForce, direction
    # }}}
    # Time function {{{
    def eaTimeFunc(self, t):
        # Compute value
        if self.active(t.value):
            return 1.0
        else:
            return 0.0
    # }}}
    # __call__ {{{
    def __call__(self, xArray, t, **kwargs):
        indices = []
        forces = []
        directions = []
        eaTime = 0.0
        if self.active(t.value):
            eaTime = self.eaTimeFunc(t)
            indices, effForce, direction = self.eaSpaceFunc(xArray, **kwargs)
        return indices, effForce*eaTime, direction
    # }}}
# }}}
# ea_DotLoc_NorDir {{{
class ea_DotLoc_NorDir(ea_Dotpro):
    # Properties {{{
    @property
    def direction(self):
        return self._direction
    @property
    def ini_point(self):
        return self._ini_point
    @property
    def loc(self):
        return self._loc
    # }}}
    # __init__ {{{
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Initialise initial point and direction
        self._ini_point = None
        self._direction = None
        self._loc = kwargs.get("loc", "min")
        return
    # }}}
    # Space functions {{{
    def eaSpaceFunc(self, xArray, h, centroid = np.zeros(2),
                    typ = "force", maxLen = None,
                    **kwargs):
        normal = kwargs["normal"]
        # Define the number of points and effective force
        numForcePoints = np.ceil(self.width/h)
        if typ == "pressure":
            effForce = self.magnitude
        elif typ == "force":
            effForce = self.magnitude*h/self.width
        else:
            raise TypeError("Incorrect 'typ', use 'pressure' or 'force'")
        # Does ini_point and direction exist? Define the if not
        if (self.ini_point is None) or (self.direction is None):
            self.Assign_ini_point_and_direction(xArray, centroid, normal, self.loc)
        ini_point = self.ini_point
        direction = self.direction
        movedArray = xArray - ini_point
        # Find the point which is best aligned with the source direction and at the farthest location
        norm_x = np.linalg.norm(movedArray, axis = 1)
        unit_x = movedArray/(norm_x[:, None] + 1.0e-6)
        dots = np.dot(unit_x, direction)
        norm_x_at_max_dots = np.where(dots > dots.max()*0.999, norm_x, 0.0)
        filCentre = movedArray[np.argmax(norm_x_at_max_dots)]
        # Check if filopodia are too long
        if not maxLen is None:
            # Compute length from geometry centre
            filLength = np.linalg.norm(filCentre)
            # Reduce force if necessary
            lenDiff = filLength - maxLen
            if lenDiff >= 0.0:
                effForce = np.exp(-lenDiff/(0.1*maxLen))*effForce
        # Find the nearest using KDTree
        tree = KDTree(movedArray)
        distance, indices = tree.query(filCentre, k = numForcePoints)
        # Find direction
        if isinstance(indices, np.int64):
            directionArray = np.zeros_like(xArray[[indices]])
        else:
            directionArray = np.zeros_like(xArray[indices])
        directionArray[:, 0] = direction[0]
        directionArray[:, 1] = direction[1]
        # Compute force by distance
        minDis = distance.min()
        maxDis = distance.max()
        normalisedDis = (1.0/(minDis - maxDis))*(distance - maxDis)
        sigmoid = lambda x, steepness, x0: 1.0/(1.0 + np.exp(-steepness*(x - x0)))
        effForce = sigmoid(normalisedDis, 50.0, 0.1)*effForce
        return indices, effForce, directionArray
    # }}}
    # Assign ini_point and direction {{{
    def Assign_ini_point_and_direction(self, xArray, centroid, normal,
                                       loc):
        point, direction = self.BestAlignedPointToSource(xArray, centroid, normal, loc)
        self._direction = direction
        self._ini_point = point - 1.0*self.direction
        return
    # }}}
    # Best aligned point to the source {{{
    def BestAlignedPointToSource(self, xArray, centroid, normal, loc):
        movedArray = xArray - centroid
        # Find the point which is best aligned with the source direction
        norm_x = np.linalg.norm(movedArray, axis = 1)
        unit_x = movedArray/(norm_x[:, None] + 1.0e-6)
        dots = np.dot(unit_x, self.source)
        mask = dots > dots.max()*0.99
        norm_x_at_max_dots = norm_x[mask]
        xArray_reduced = xArray[mask]
        normal_reduced = normal[mask]
        # Select the point closest or farthest to the centroid
        if loc == "min":
            p_id = np.argmin(norm_x_at_max_dots)
        elif loc == "max":
            p_id = np.argmax(norm_x_at_max_dots)
        else:
            raise ValueError("Incorrect 'loc', use either 'min' or 'max'")
        return xArray_reduced[p_id], normal_reduced[p_id]
    # }}}
# }}}
# }}}

# Contact inner-outer surfaces {{{
def ContactInnerOuterSurfaces(inner, outer, stiffness, tol = 0.0):
    # Description {{{
    """
    Compute the contact forces between two surfaces where one is inside
    the other.
    """
    # }}}
    # Get coords arrays
    poly_inner = inner.GetCoordsArray()
    poly_outer = outer.GetCoordsArray()
    # Get surface points
    xArray_inner = inner.domain.geometry.x[:, :inner.dimSpa]
    xArray_outer = outer.domain.geometry.x[:, :outer.dimSpa]
    # Inner nodes against outer polygon
    signDist_inner = -SignDistance(xArray_inner, poly_outer) - tol
    inner_ids = signDist_inner < 0.0
    contForce_inner = np.zeros(inner.numNods)
    contForce_inner[inner_ids] = -signDist_inner[inner_ids]*stiffness
    # Outer nodes against inner polygon
    signDist_outer = -SignDistance(xArray_outer, poly_inner) + tol
    outer_ids = signDist_outer > 0.0
    contForce_outer = np.zeros(outer.numNods)
    contForce_outer[outer_ids] = -signDist_outer[outer_ids]*stiffness
    return contForce_inner, contForce_outer
# }}}

# Contact outer-outer surfaces {{{
def ContactOuterOuterSurfaces(surf1, surf2, stiffness, tol = 0.0):
    # Description {{{
    """
    Compute the contact forces between two surfaces not intersecting one
    another.
    """
    # }}}
    # Get coords arrays
    poly_surf1 = surf1.GetCoordsArray()
    poly_surf2 = surf2.GetCoordsArray()
    # Initialisation of contact forces
    contForce_surf1 = np.zeros(surf1.numNods)
    contForce_surf2 = np.zeros(surf2.numNods)
    # Get surface points
    xArray_surf1 = surf1.domain.geometry.x[:, :surf1.dimSpa]
    xArray_surf2 = surf2.domain.geometry.x[:, :surf2.dimSpa]
    # Get points of surf1 inside surf2
    signDist_surf1 = -SignDistance(xArray_surf1, poly_surf2) + tol
    surf1_ids = signDist_surf1 > 0.0
    contForce_surf1[surf1_ids] = signDist_surf1[surf1_ids]*stiffness
    # Get points of surf2 inside surf1
    signDist_surf2 = -SignDistance(xArray_surf2, poly_surf1) + tol
    surf2_ids = signDist_surf2 > 0.0
    contForce_surf2[surf2_ids] = signDist_surf2[surf2_ids]*stiffness
    return contForce_surf1, contForce_surf2
# }}}

# Contact point array with a closed surface {{{
def ContactWithClosedSurface(xArray_surf1, poly_surf2, stiffness, tol = 0.0,
                             signDist_xArray = None):
    # Description {{{
    """
    Compute the contact forces on a point array (xArray_surf1) due to
    the presence of a closed curve (poly_surf2).
    """
    # }}}
    # Get number of nodes
    numNods_surf1 = xArray_surf1.shape[0]
    # Initialisation of contact force
    contForce_surf1 = np.zeros(numNods_surf1)
    # Get points of surf1 inside surf2
    if signDist_xArray is None:
        signDist_xArray = SignDistance(xArray_surf1, poly_surf2)
    signDist_surf1 = -signDist_xArray + tol
    surf1_ids = signDist_surf1 > 0.0
    contForce_surf1[surf1_ids] = signDist_surf1[surf1_ids]*stiffness
    return contForce_surf1
# }}}

# Sign distance with numba {{{
def SignDistance(xArray, poly_coords):
    signed_distance, _, _ = SignDistance_withEdge(xArray, poly_coords)
    return signed_distance
def SignDistance_withEdge(xArray, poly_coords):
    # Use numba winding-number test for inside/outside and numba segment distance
    inside = PointsInPolygon(xArray, poly_coords)
    dist, closest_edges, closest_point_fractions = DistanceToPolygon_withEdge(xArray, poly_coords)
    signed_distance = np.where(inside, -dist, dist)
    return signed_distance, closest_edges, closest_point_fractions
# }}}

# Contact to extracellular matrix {{{
# Base {{{
class ContactToECM(object):
    # Properties {{{
    @property
    def stiffness(self):
        return self._stiffness
    @property
    def tol(self):
        return self._tol
    # }}}
    # __init__ {{{
    def __init__(self, **kwargs):
        self._tol = kwargs.get("ecm_tol")
        self._stiffness = kwargs["ecm_stiffness"]
        return
    # }}}
# }}}
# Contact to ecm points {{{
class ContactToECMPoints(ContactToECM):
    # Properties {{{
    @property
    def points(self):
        return self._points
    # }}}
    # __init__ {{{
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._points = kwargs["ecm_points"]
        return
    # }}}
    # __call__ {{{
    def __call__(self, gspde):
        points = self.points
        tol = self.tol
        stiffness = self.stiffness
        poly_coords = gspde.GetCoordsArray()
        nodes = gspde.nodes
        # Get ecm points in contact
        signDist = SignDistance(points, poly_coords)
        signDist_tol = signDist - tol
        points_in_contact_ids = np.where(signDist_tol < 0.0)[0]
        if points_in_contact_ids.shape[0] == 0:
            return np.zeros(gspde.numNods)
        points_in_contact = points[points_in_contact_ids]
        points_distance = signDist_tol[points_in_contact_ids]
        # Get distance at each point of the surface to each point of the ecm
        diff = points_in_contact[:, None, :] - nodes[None, :, :]
        distances = np.linalg.norm(diff, axis = 2)
        # Consider tolerance offset and keep the minimum
        distances = distances + points_distance[:, None] - tol
        distances = distances.min(axis = 0)
        # Keep only negative distances
        distances = np.where(distances < 0.0, distances, 0.0)
        # Define force
        force = distances*stiffness
        return -force
    # }}}
# }}}
# Contact to ecm polygons {{{
class ContactToECMPolygons(ContactToECM):
    # Properties {{{
    @property
    def polygons(self):
        return self._polygons
    # }}}
    # __init__ {{{
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Convert Shapely polygons to closed (M+1, 2) numpy arrays once at init
        raw = kwargs["ecm_points"]
        self._polygons = [np.array(poly.exterior.coords) for poly in raw]
        return
    # }}}
    # __call__ {{{
    def __call__(self, gspde):
        polygons = self.polygons
        tol = self.tol
        stiffness = self.stiffness
        nodes = gspde.nodes
        # Compute signed distance from nodes to each ECM polygon
        distances = [SignDistance(nodes, poly_coords) - tol for poly_coords in polygons]
        distances = np.min(np.column_stack(distances), axis = 1)
        # Keep only negative distances
        distances = np.where(distances < 0.0, distances, 0.0)
        # Define force
        force = distances*stiffness
        return -force
    # }}}
# }}}
# }}}

# Spring force from surface to surface centroid {{{
def _geometric_centroid(gspde):
    # Geometric centroid computed directly from the polygon (bypasses centroid_function).
    # Used by SpringForceCentroidToCentroid to get the true centroid of each surface.
    coords = gspde.GetCoordsArray()
    x0 = coords[:-1, 0]; y0 = coords[:-1, 1]
    x1 = coords[1:,  0]; y1 = coords[1:,  1]
    cross = x0*y1 - x1*y0
    signed_area = 0.5*np.sum(cross)
    cx = np.sum((x0 + x1)*cross)/(6.0*signed_area)
    cy = np.sum((y0 + y1)*cross)/(6.0*signed_area)
    return np.array([cx, cy])

def SpringForceCentroidToCentroid(inner, outer):
    # Compute true geometric centroids of each surface independently.
    # We must NOT use the .centroid property here because memb.centroid_function
    # is overridden to return nuen.centroid, which would make the distance zero.
    inner_centre = _geometric_centroid(inner)
    outer_centre = _geometric_centroid(outer)
    # outer_centre = ChebyshevCenter(poly_outer, tol = 1.0e-3)
    # Get distance vector
    distance = outer_centre - inner_centre
    inner.memb_nuen_distance.value[:] = distance[:]
    outer.memb_nuen_distance.value[:] = -distance[:]
    # Total force
    dis_mag = np.sqrt(distance[0]**2.0 + distance[1]**2.0)
    total_force = dis_mag*inner.spring_stiffness.value
    # Initialisation and check
    inner.memb_nuen_spring.x.array[:] = 0.0
    outer.memb_nuen_spring.x.array[:] = 0.0
    if dis_mag < 1.0e-6 or total_force < 1.0e-12:
        return
    # Compute the length on inner and outer {{{
    inner_centre_to_inner_nodes = inner.nodes - inner_centre
    inner_projected_distance = np.dot(inner_centre_to_inner_nodes, distance/dis_mag)
    inner_mask = inner_projected_distance > 0.0
    inner_centre_to_outer_nodes = outer.nodes - inner_centre
    outer_projected_distance = np.dot(inner_centre_to_outer_nodes, distance/dis_mag)
    outer_mask = outer_projected_distance > 0.0
    # }}}
    # Compute the force {{{
    inner.dot_dis_nor.interpolate(inner.dot_dis_nor_expr)
    outer.dot_dis_nor.interpolate(outer.dot_dis_nor_expr)
    inner.memb_nuen_spring.x.array[inner_mask] = total_force*inner.dot_dis_nor.x.array[inner_mask]
    outer.memb_nuen_spring.x.array[outer_mask] = total_force*outer.dot_dis_nor.x.array[outer_mask]
    inner_naive_force_x = assemble_scalar(inner.force_memb_nuen_spring_net_x_form)
    inner_naive_force_y = assemble_scalar(inner.force_memb_nuen_spring_net_y_form)
    inner_naive_force = np.sqrt(inner_naive_force_x**2.0 + inner_naive_force_y**2.0)
    inner_M = inner_naive_force/total_force
    outer_naive_force_x = assemble_scalar(outer.force_memb_nuen_spring_net_x_form)
    outer_naive_force_y = assemble_scalar(outer.force_memb_nuen_spring_net_y_form)
    outer_naive_force = np.sqrt(outer_naive_force_x**2.0 + outer_naive_force_y**2.0)
    outer_M = outer_naive_force/total_force
    inner.memb_nuen_spring.x.array[inner_mask] /= inner_M
    outer.memb_nuen_spring.x.array[outer_mask] /= outer_M
    # }}}
    return
# }}}

# Pressure gradient {{{
class PressureGradient(object):
    # Properties {{{
    @property
    def gradient(self):
        return self._gradient
    @property
    def direction(self):
        return self._direction
    # }}}
    # __init__ {{{
    def __init__(self, gradient, direction):
        self._gradient = gradient
        self._direction = direction
        return
    # }}}
    # __call__ {{{
    def __call__(self, gspde):
        # Initialisation of pressure
        pressure = np.zeros_like(gspde.pressureGradient.x.array)
        # Get normal array
        normalArray = FromVectorToMatrix(gspde.normal.x.array, gspde.dimSpa)
        # Compute dot product between normal and direction
        normal_dot_direction = np.dot(normalArray, self.direction)
        # Only consider points whose normal is opposite to the direction
        mask = normal_dot_direction < 0.0
        # Pressure is then gradient*normal\cdot direction
        pressure[mask] = self.gradient*normal_dot_direction[mask]
        return pressure
    # }}}
# }}}

# Distance to polygon {{{
@numba.njit(cache = True)
def DistanceToPolygon_withEdge(points, poly_coords):
    # Get number of points and polygon nodes
    numPoints = points.shape[0]
    numNodes = poly_coords.shape[0] - 1
    # Compute distances
    distance = np.empty(numPoints)
    closest_point_fractions = np.zeros(numPoints)
    closest_edges = np.zeros(numPoints, dtype = np.int64)
    for k1 in range(numPoints):
        # Get k1th point
        px = points[k1, 0]
        py = points[k1, 1]
        # Initialise minimum distance, closest edge and its fraction of point k1
        min_dist2 = np.inf
        edge_id = 0
        edge_frac = 0.0
        for k2 in range(numNodes):
            # Get nodes of the k2th polygon segment, from a to b
            ax = poly_coords[k2, 0]
            ay = poly_coords[k2, 1]
            bx = poly_coords[k2 + 1, 0]
            by = poly_coords[k2 + 1, 1]
            # Get k2th segment vector and its squared norm
            abx = bx - ax
            aby = by - ay
            len_ab2 = abx*abx + aby*aby
            # Check validity of the segment
            if len_ab2 < 1.0e-12:
                raise ValueError("Invalid segment length, less than 1.0e-12")
            # Compute vector from a to p
            apx = px - ax
            apy = py - ay
            len_ap2 = apx*apx + apy*apy
            # Compute dot product between ap and ab
            dotpro = apx*abx + apy*aby
            if dotpro < 0.0:
                dist2 = len_ap2
                frac = 0.0
            else:
                proj_ap_on_ab2 = dotpro*dotpro/len_ab2
                # If the projection of ap on the direction of ab is larger than ab, then the distance is given by the vector from bp
                if proj_ap_on_ab2 >= len_ab2:
                    bpx = px - bx
                    bpy = py - by
                    dist2 = bpx*bpx + bpy*bpy
                    frac = 1.0
                else:
                    # If the projection is lower than ab, then the distance is given by the line perpendicular to the segment and passing on p, compute by the right angle triangle
                    dist2 = len_ap2 - proj_ap_on_ab2
                    len_ab = np.sqrt(len_ab2)
                    proj_ap_on_ab = np.sqrt(proj_ap_on_ab2)
                    frac = proj_ap_on_ab/len_ab
            # Keep the edge and the fraction of the closest point together
            if dist2 < min_dist2:
                min_dist2 = dist2
                edge_id = k2
                edge_frac = frac
        distance[k1] = np.sqrt(min_dist2)
        closest_edges[k1] = edge_id
        closest_point_fractions[k1] = edge_frac
    return distance, closest_edges, closest_point_fractions
# }}}

# Points in polygon using winding number {{{
@numba.njit(cache = True)
def PointsInPolygon(points, poly_coords):
    # Get number of points and polygon segments
    numPoints = points.shape[0]
    numNodes  = poly_coords.shape[0] - 1
    # Initialise output boolean array
    result = np.empty(numPoints, numba.boolean)
    for k1 in range(numPoints):
        # Get coordinates of query point k1
        px = points[k1, 0]
        py = points[k1, 1]
        # Count signed ray crossings to obtain the winding number
        winding = 0
        for k2 in range(numNodes):
            ax = poly_coords[k2,     0]
            ay = poly_coords[k2,     1]
            bx = poly_coords[k2 + 1, 0]
            by = poly_coords[k2 + 1, 1]
            if ay <= py:
                # Upward crossing: valid if p is to the left of the edge
                if by > py:
                    cross = (bx - ax)*(py - ay) - (by - ay)*(px - ax)
                    if cross > 0.0:
                        winding += 1
            else:
                # Downward crossing: valid if p is to the right of the edge
                if by <= py:
                    cross = (bx - ax)*(py - ay) - (by - ay)*(px - ax)
                    if cross < 0.0:
                        winding -= 1
        # Point is inside if the winding number is non-zero
        result[k1] = winding != 0
    return result
# }}}
