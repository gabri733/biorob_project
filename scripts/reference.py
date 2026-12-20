"""

Axisymmetric finite-strain extension and inflation of a thick circular cylindrical tube.

Gent incompressible hyperelastic material.

 

 

Extended version with:

- Full 3D strain tensor output (6 components in R-Theta-Z basis)

- Full 3D stress tensors (6 components) including Cauchy stress

- Corrected strain energy density with proper stretch calculation

- Right stretch tensor U (full 3D)

- Y-axis as cylinder axis (R-X, Theta-Y, Z-Z coordinate system)

 

 

Reference domain (meridional plane):

    Ri <= R <= Ro

    0  <= Y <= L

 

 

Unknowns:

    u_R(R, Y): radial displacement

    u_Y(R, Y): axial displacement

    p(R, Y)  : Lagrange multiplier (pressure) for incompressibility

 

 

Material:

    Incompressible Gent solid:

        W = -mu * Jm / 2 * ln(1 - (I1 - 3) / Jm)

        with I1 = tr(C), C = F^T F.

        mu: shear modulus at small strains

        Jm: limiting value for I1 - 3 (chain extensibility parameter)

 

 

Kinematics:

    r = R + u_R

    y = Y + u_Y

 

 

    F in cylindrical (R, Theta, Y) coordinates:

        F_RR       = 1 + d(u_R)/dR

        F_RY       = d(u_R)/dY

        F_YR       = d(u_Y)/dR

        F_YY       = 1 + d(u_Y)/dY

        F_ThetaTheta = r / R

 

 

    det(F) = (F_RR*F_YY - F_RY*F_YR) * (r / R)

 

 

Boundary conditions:

    - Inner cylindrical surface (R = Ri): uniform internal pressure p_in (follower load).

    - Outer cylindrical surface (R = Ro): traction-free.

    - Bottom end (Y = 0): u_Y = 0.

    - Top end (Y = L): u_Y = prescribed axial displacement to impose stretch lambda_z.

    - Radial displacement u_R is free on all boundaries.

 

 

Solver:

    dolfinx.fem.petsc.NonlinearProblem with PETSc SNES.

    Mixed (vector displacement in 2D, scalar pressure) formulation.

 

 

Outputs:

    tube_axisymmetric_Gent.xdmf      (all load steps: u, p, E, S, T_Biot, psi, U, sigma)

    tube_axisymmetric_Gent_results.csv

    tube_axisymmetric_Gent_plots.png  (pressure vs r_inner, W/lambda^2 vs lambda)

"""

 

 

 

from mpi4py import MPI

 

 

 

import gmsh

import numpy as np

import ufl

import matplotlib.pyplot as plt

 

 

 

import basix.ufl

 

 

 

from dolfinx import default_scalar_type, fem, io, mesh

from dolfinx.fem.petsc import NonlinearProblem

from dolfinx.io import gmsh as gmshio

 

 

 

 

# ---------------------------------------------------------------------

# User parameters

# ---------------------------------------------------------------------

Ri = 0.010                         # Reference inner radius

Ro = 0.011                         # Reference outer radius

L = 0.025                          # Reference length

 

 

 

mesh_size = 0.0001                  # Element size in the meridional plane

degree_u = 2                     # Displacement polynomial degree

degree_p = 1                     # Pressure polynomial degree

 

 

 

# Gent material parameters.

# mu: shear modulus at small strains

# Jm: limiting value for I1 - 3 (dimensionless, typically 50-200 for rubber)

# For comparison with neo-Hookean: Gent reduces to neo-Hookean as Jm -> infinity

mu_val = 4.0e5         # Shear modulus (same as Mooney-Rivlin: mu = 2*(c1+c2) = 4e5)

Jm_val = 30.0         # Limiting chain extensibility parameter (typical range: 50-200)

 

 

 

p_final = 3.8e4                  # Final internal pressure

lambda_z_final = 1.20            # Final axial stretch ratio

num_load_steps = 30              # Number of load increments

 

 

 

solution_xdmf = "tube_axisymmetric_GENT.xdmf"

results_csv = "tube_axisymmetric_GENT_results.csv"

plot_png = "tube_axisymmetric_GENT_plots.png"

 

 

 

# Gmsh physical tags

TUBE_AREA_TAG = 1

INNER_EDGE_TAG = 11

OUTER_EDGE_TAG = 12

BOTTOM_EDGE_TAG = 21

TOP_EDGE_TAG = 22

 

 

 

 

# ---------------------------------------------------------------------

# Build a 2D structured quadrilateral mesh of the meridional rectangle

# ---------------------------------------------------------------------

comm = MPI.COMM_WORLD

model_rank = 0

 

 

 

if comm.rank == model_rank:

    gmsh.initialize()

    gmsh.option.setNumber("General.Terminal", 1)

 

 

 

    gmsh.model.add("tube_meridional")

 

 

 

    # Create the rectangle [Ri, Ro] x [0, L] in the (R, Y) plane.

    # Y-axis is the cylinder axis

    p1 = gmsh.model.occ.addPoint(Ri, 0.0, 0.0)

    p2 = gmsh.model.occ.addPoint(Ro, 0.0, 0.0)

    p3 = gmsh.model.occ.addPoint(Ro, L, 0.0)

    p4 = gmsh.model.occ.addPoint(Ri, L, 0.0)

 

 

 

    l1 = gmsh.model.occ.addLine(p1, p2)  # bottom: Y = 0

    l2 = gmsh.model.occ.addLine(p2, p3)  # outer: R = Ro

    l3 = gmsh.model.occ.addLine(p3, p4)  # top: Y = L

    l4 = gmsh.model.occ.addLine(p4, p1)  # inner: R = Ri

 

 

 

    ll = gmsh.model.occ.addCurveLoop([l1, l2, l3, l4])

    surf = gmsh.model.occ.addPlaneSurface([ll])

 

 

 

    gmsh.model.occ.synchronize()

 

 

 

    # Physical groups.

    gmsh.model.addPhysicalGroup(2, [surf], TUBE_AREA_TAG)

    gmsh.model.setPhysicalName(2, TUBE_AREA_TAG, "tube_area")

 

 

 

    gmsh.model.addPhysicalGroup(1, [l4], INNER_EDGE_TAG)

    gmsh.model.setPhysicalName(1, INNER_EDGE_TAG, "inner_edge")

 

 

 

    gmsh.model.addPhysicalGroup(1, [l2], OUTER_EDGE_TAG)

    gmsh.model.setPhysicalName(1, OUTER_EDGE_TAG, "outer_edge")

 

 

 

    gmsh.model.addPhysicalGroup(1, [l1], BOTTOM_EDGE_TAG)

    gmsh.model.setPhysicalName(1, BOTTOM_EDGE_TAG, "bottom_edge")

 

 

 

    gmsh.model.addPhysicalGroup(1, [l3], TOP_EDGE_TAG)

    gmsh.model.setPhysicalName(1, TOP_EDGE_TAG, "top_edge")

 

 

 

    # Transfinite (structured) mesh for pure quadrilaterals.

    n_R = max(2, int(round((Ro - Ri) / mesh_size)) + 1)

    n_Y = max(2, int(round(L / mesh_size)) + 1)

 

 

 

    gmsh.model.mesh.setTransfiniteCurve(l1, n_R, "Progression", 1.0)

    gmsh.model.mesh.setTransfiniteCurve(l3, n_R, "Progression", 1.0)

    gmsh.model.mesh.setTransfiniteCurve(l2, n_Y, "Progression", 1.0)

    gmsh.model.mesh.setTransfiniteCurve(l4, n_Y, "Progression", 1.0)

 

 

 

    gmsh.model.mesh.setTransfiniteSurface(surf, "Alternate")

    gmsh.model.mesh.setRecombine(2, surf)

 

 

 

    # 2D mesh (quadrilaterals).

    gmsh.model.mesh.generate(2)

 

 

 

 

# Import mesh and physical tags into DOLFINx.

mesh_data = gmshio.model_to_mesh(

    gmsh.model,

    comm,

    model_rank,

    gdim=2,

)

 

 

 

domain = mesh_data.mesh

cell_tags = mesh_data.cell_tags

facet_tags = mesh_data.facet_tags

 

 

 

if comm.rank == model_rank:

    gmsh.finalize()

 

 

 

domain.name = "tube_meridional"

 

 

 

if cell_tags is None or facet_tags is None:

    raise RuntimeError("Failed to import Gmsh physical tags.")

 

 

 

 

# ---------------------------------------------------------------------

# Mixed function space: (vector displacement in 2D, scalar pressure)

# ---------------------------------------------------------------------

gdim = 2  # (R, Y)

 

 

 

cell_name = domain.topology.cell_name()

 

 

 

# Displacement element: vector-valued Lagrange in 2D.

element_u = basix.ufl.element(

    "Lagrange",

    cell_name,

    degree_u,

    shape=(gdim,),

)

 

 

 

# Pressure element: scalar Lagrange.

element_p = basix.ufl.element(

    "Lagrange",

    cell_name,

    degree_p,

)

 

 

 

# Mixed element.

mixed_element = basix.ufl.mixed_element([element_u, element_p])

 

 

 

# Mixed function space.

W = fem.functionspace(domain, mixed_element)

 

 

 

# Trial and test functions.

w_trial = ufl.TrialFunction(W)

w_test = ufl.TestFunction(W)

 

 

 

# Current solution and previous converged solution.

w = fem.Function(W, name="state")

w_prev = fem.Function(W, name="state_prev")

 

 

 

# Split into displacement (2D vector) and pressure.

u_sol, p_sol = ufl.split(w)

v_test, q_test = ufl.split(w_test)

 

 

 

u_R = u_sol[0]

u_Y = u_sol[1]

 

 

 

 

# ---------------------------------------------------------------------

# Axisymmetric finite-strain kinematics

# ---------------------------------------------------------------------

X = ufl.SpatialCoordinate(domain)

R_ref = X[0]  # R

Y_ref = X[1]  # Y (cylinder axis)

 

 

 

# Current coordinates:

r_curr = R_ref + u_R

y_curr = Y_ref + u_Y

 

 

 

# Displacement gradient in 2D.

gradu = ufl.grad(u_sol)

 

 

 

duR_dR = gradu[0, 0]

duR_dY = gradu[0, 1]

duY_dR = gradu[1, 0]

duY_dY = gradu[1, 1]

 

 

 

# In-plane part of F (R–Y block):

F_RR = 1.0 + duR_dR

F_RY = duR_dY

F_YR = duY_dR

F_YY = 1.0 + duY_dY

 

 

 

# Circumferential stretch:

lambda_theta = r_curr / R_ref

 

 

 

# Full 3D determinant for incompressibility:

J = (F_RR * F_YY - F_RY * F_YR) * lambda_theta

 

 

 

# Build 3x3 F in the basis (R, Theta, Y).

F_axis = ufl.as_matrix(

    [

        [F_RR, 0.0, F_RY],

        [0.0, lambda_theta, 0.0],

        [F_YR, 0.0, F_YY],

    ]

)

 

 

 

# Right Cauchy-Green tensor and invariants.

C = F_axis.T * F_axis

I1 = ufl.tr(C)

I2 = 0.5 * (I1**2 - ufl.tr(C * C))

 

 

 

# Inverse transpose of F (needed for pressure term).

F_inv_T = ufl.inv(F_axis).T

 

 

 

# Gent material parameters.

mu = fem.Constant(domain, default_scalar_type(mu_val))

Jm = fem.Constant(domain, default_scalar_type(Jm_val))

 

 

 

# Gent strain energy density:

# W = -mu * Jm / 2 * ln(1 - (I1 - 3) / Jm)

# Note: I1 must satisfy I1 < Jm + 3 for the logarithm to be defined

psi_Gent = -mu * Jm / 2.0 * ufl.ln(1.0 - (I1 - 3.0) / Jm)

 

 

 

# First Piola-Kirchhoff stress (deviatoric part) for Gent model:

# P = dW/dF = -mu * Jm / 2 * d/dF[ln(1 - (I1 - 3)/Jm)]

# d/dF[ln(1 - (I1 - 3)/Jm)] = 1/(1 - (I1-3)/Jm) * (-1/Jm) * dI1/dF

# dI1/dF = 2F (since I1 = tr(F^T F))

# P_dev = mu / (1 - (I1 - 3)/Jm) * F

denom_Gent = 1.0 - (I1 - 3.0) / Jm

P_dev = mu / denom_Gent * F_axis

 

 

 

# Cauchy stress (deviatoric part) for output

# sigma_dev = (1/J) * P_dev * F^T

# For incompressible material, full Cauchy stress: sigma = sigma_dev - p*I

sigma_dev = (1.0 / J) * (P_dev * F_axis.T)

 

 

 

# Measures (without axisymmetric weight).

dx_axis = ufl.Measure("dx", domain=domain)

ds_axis = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)

 

 

 

 

# ---------------------------------------------------------------------

# Weak form: mechanical + pressure + incompressibility + internal pressure

# ---------------------------------------------------------------------

# Test function components.

v_R = v_test[0]

v_Y = v_test[1]

 

 

 

# Test function gradients.

gradu_test = ufl.grad(v_test)

dvR_dR = gradu_test[0, 0]

dvR_dY = gradu_test[0, 1]

dvY_dR = gradu_test[1, 0]

dvY_dY = gradu_test[1, 1]

 

 

 

# Mechanical virtual work density.

P_dev_RR = P_dev[0, 0]

P_dev_RY = P_dev[0, 2]

P_dev_YR = P_dev[2, 0]

P_dev_YY = P_dev[2, 2]

P_dev_ThetaTheta = P_dev[1, 1]

 

 

 

residual_mech = (

    P_dev_RR * dvR_dR

    + P_dev_RY * dvR_dY

    + P_dev_YR * dvY_dR

    + P_dev_YY * dvY_dY

    + P_dev_ThetaTheta * (v_R / R_ref)

)

 

 

 

# Pressure contribution: -p J F^{-T} : grad(v)

F_inv_T_RR = F_inv_T[0, 0]

F_inv_T_RY = F_inv_T[0, 2]

F_inv_T_YR = F_inv_T[2, 0]

F_inv_T_YY = F_inv_T[2, 2]

F_inv_T_ThetaTheta = F_inv_T[1, 1]

 

 

 

residual_pressure_vol = (

    p_sol * J * (

        F_inv_T_RR * dvR_dR

        + F_inv_T_RY * dvR_dY

        + F_inv_T_YR * dvY_dR

        + F_inv_T_YY * dvY_dY

        + F_inv_T_ThetaTheta * (v_R / R_ref)

    )

)

 

 

 

# Incompressibility constraint:

residual_incomp = (J - 1.0) * q_test

 

 

 

# Internal pressure as a follower load on the inner cylindrical surface.

p_internal = fem.Constant(domain, default_scalar_type(0.0))

 

 

 

N_inner = ufl.FacetNormal(domain)  # (N_R, N_Y) in 2D.

N3 = ufl.as_vector([N_inner[0], 0.0, N_inner[1]])

v3 = ufl.as_vector([v_R, 0.0, v_Y])

 

 

 

t_ref = p_internal * J * ufl.dot(F_inv_T, N3)

residual_pressure_surf = ufl.dot(t_ref, v3)

 

 

 

# Complete residual with axisymmetric weight 2*pi*R.

residual = (

    (residual_mech + residual_pressure_vol + residual_incomp)

    * (2.0 * np.pi * R_ref)

    * dx_axis

    + residual_pressure_surf * (2.0 * np.pi * R_ref) * ds_axis(INNER_EDGE_TAG)

)

 

 

 

# Jacobian.

jacobian = ufl.derivative(residual, w, ufl.TrialFunction(W))

 

 

 

 

# ---------------------------------------------------------------------

# Boundary conditions

# ---------------------------------------------------------------------

facet_dim = domain.topology.dim - 1

 

 

 

bottom_facets = facet_tags.find(BOTTOM_EDGE_TAG)

top_facets = facet_tags.find(TOP_EDGE_TAG)

 

 

 

if len(bottom_facets) == 0 or len(top_facets) == 0:

    raise RuntimeError("Top or bottom edge not found in facet tags.")

 

 

 

W_u = W.sub(0)  # 2D displacement subspace

 

 

 

dofs_bottom = fem.locate_dofs_topological(

    W_u.sub(1),

    facet_dim,

    bottom_facets,

)

 

 

 

dofs_top = fem.locate_dofs_topological(

    W_u.sub(1),

    facet_dim,

    top_facets,

)

 

 

 

u_y_zero = fem.Constant(domain, default_scalar_type(0.0))

u_y_top = fem.Constant(domain, default_scalar_type(0.0))

 

 

 

bc_bottom = fem.dirichletbc(

    u_y_zero,

    dofs_bottom,

    W.sub(0).sub(1),

)

 

 

 

bc_top = fem.dirichletbc(

    u_y_top,

    dofs_top,

    W.sub(0).sub(1),

)

 

 

 

bcs = [bc_bottom, bc_top]

 

 

 

 

# ---------------------------------------------------------------------

# PETSc SNES options

# ---------------------------------------------------------------------

petsc_options = {

    "snes_type": "newtonls",

    "snes_linesearch_type": "bt",

    "snes_rtol": 1.0e-8,

    "snes_atol": 1.0e-9,

    "snes_stol": 1.0e-10,

    "snes_max_it": 40,

    "snes_error_if_not_converged": True,

 

 

 

    "ksp_type": "preonly",

    "pc_type": "lu",

 

 

 

    # Remove if PETSc has no MUMPS.

    "pc_factor_mat_solver_type": "mumps",

}

 

 

 

problem = NonlinearProblem(

    residual,

    w,

    bcs=bcs,

    J=jacobian,

    petsc_options_prefix="tube_axis_Gent_",

    petsc_options=petsc_options,

)

 

 

 

 

# ---------------------------------------------------------------------

# Post-processing helpers

# ---------------------------------------------------------------------

def mean_inner_radius_axis():

    """

    Approximate mean current inner radius on the inner cylindrical surface.

    """

    r_curr_edge = r_curr

 

 

 

    local_integral_r = fem.assemble_scalar(

        fem.form(r_curr_edge * (2.0 * np.pi * R_ref) * ds_axis(INNER_EDGE_TAG))

    )

    local_area = fem.assemble_scalar(

        fem.form(1.0 * (2.0 * np.pi * R_ref) * ds_axis(INNER_EDGE_TAG))

    )

 

 

 

    integral_r = comm.allreduce(local_integral_r, op=MPI.SUM)

    area = comm.allreduce(local_area, op=MPI.SUM)

 

 

 

    return integral_r / area

 

 

 

 

def mean_jacobian_axis():

    """

    Approximate mean J on the inner cylindrical surface.

    """

    local_integral_J = fem.assemble_scalar(

        fem.form(J * (2.0 * np.pi * R_ref) * ds_axis(INNER_EDGE_TAG))

    )

    local_area = fem.assemble_scalar(

        fem.form(1.0 * (2.0 * np.pi * R_ref) * ds_axis(INNER_EDGE_TAG))

    )

 

 

 

    integral_J = comm.allreduce(local_integral_J, op=MPI.SUM)

    area = comm.allreduce(local_area, op=MPI.SUM)

 

 

 

    return integral_J / area

 

 

 

 

# ---------------------------------------------------------------------

# Gent energy density and W/lambda^2

# ---------------------------------------------------------------------

def gent_W(lambda_theta, lambda_z, mu_val, Jm_val):

    """

    Incompressible Gent strain energy density for combined

    extension and inflation.

    

    Parameters:

        lambda_theta: circumferential stretch = r/R

        lambda_z: axial stretch (prescribed)

        mu_val: shear modulus

        Jm_val: limiting chain extensibility parameter

    

    Returns:

        W: strain energy density

    

    Principal stretches:

        lambda_r = 1/(lambda_theta * lambda_z)  [from incompressibility]

        lambda_theta = r/R

        lambda_z = prescribed axial stretch

    """

    # Radial stretch from incompressibility

    lambda_r = 1.0 / (lambda_theta * lambda_z)

    

    # First invariant in terms of principal stretches

    I1_gent = lambda_r**2 + lambda_theta**2 + lambda_z**2

    

    # Gent strain energy density

    # W = -mu * Jm / 2 * ln(1 - (I1 - 3) / Jm)

    return -mu_val * Jm_val / 2.0 * np.log(1.0 - (I1_gent - 3.0) / Jm_val)

 

 

 

 

# ---------------------------------------------------------------------

# Output function spaces and XDMF file

# ---------------------------------------------------------------------

element_u_out = basix.ufl.element(

    "Lagrange",

    cell_name,

    1,

    shape=(gdim,),

)

W_u_out = fem.functionspace(domain, element_u_out)

 

 

 

element_p_out = basix.ufl.element(

    "Lagrange",

    cell_name,

    1,

)

W_p_out = fem.functionspace(domain, element_p_out)

 

 

 

u_out = fem.Function(W_u_out, name="displacement")

p_out = fem.Function(W_p_out, name="pressure")

 

 

 

# ---------------------------------------------------------------------

# Full 3D Green-Lagrange strain tensor E = 0.5*(C - I)

# Store as 6-component vector in (R, Theta, Y) basis:

# (E_RR, E_ThetaTheta, E_YY, E_RY, E_RTheta, E_ThetaY)

# For axisymmetry: E_RTheta = E_ThetaY = 0

# ---------------------------------------------------------------------

element_E6 = basix.ufl.element(

    "Lagrange",

    cell_name,

    1,

    shape=(6,),

)

W_E6 = fem.functionspace(domain, element_E6)

E_out = fem.Function(W_E6, name="green_lagrange_strain_3D")

 

 

 

# Full 3D Green-Lagrange strain

I3 = ufl.Identity(3)

E_3D = 0.5 * (C - I3)

 

 

 

# Extract components in (R, Theta, Y) order

E_RR = E_3D[0, 0]

E_ThetaTheta = E_3D[1, 1]  # Tangential/hoop strain

E_YY = E_3D[2, 2]          # Axial strain

E_RY = E_3D[0, 2]

E_RTheta = E_3D[0, 1]  # = 0 for axisymmetry

E_ThetaY = E_3D[1, 2]  # = 0 for axisymmetry

 

 

 

E_vec_6 = ufl.as_vector([E_RR, E_ThetaTheta, E_YY, E_RY, E_RTheta, E_ThetaY])

E_expr_6 = fem.Expression(E_vec_6, W_E6.element.interpolation_points)

 

 

 

 

# ---------------------------------------------------------------------

# Second Piola-Kirchhoff stress (deviatoric part) - full 3D

# Store as 6-component vector: (S_RR, S_ThetaTheta, S_YY, S_RY, S_RTheta, S_ThetaY)

# For Gent model: S_dev = dW/dE = 2 * dW/dC

# S = 2 * dW/dC = 2 * (dW/dI1) * (dI1/dC) = 2 * (dW/dI1) * I

# dW/dI1 = mu / (2 * (1 - (I1-3)/Jm))

# S_dev = mu / (1 - (I1-3)/Jm) * I

# ---------------------------------------------------------------------

element_S6 = basix.ufl.element(

    "Lagrange",

    cell_name,

    1,

    shape=(6,),

)

W_S6 = fem.functionspace(domain, element_S6)

S_out = fem.Function(W_S6, name="second_piola_kirchhoff_stress_3D")

 

 

 

# S_dev for Gent model

S_dev = mu / denom_Gent * I3

 

 

 

S_RR = S_dev[0, 0]

S_ThetaTheta = S_dev[1, 1]  # Tangential/hoop stress

S_YY = S_dev[2, 2]          # Axial stress

S_RY = S_dev[0, 2]

S_RTheta = S_dev[0, 1]  # = 0 for axisymmetry

S_ThetaY = S_dev[1, 2]  # = 0 for axisymmetry

 

 

 

S_vec_6 = ufl.as_vector([S_RR, S_ThetaTheta, S_YY, S_RY, S_RTheta, S_ThetaY])

S_expr_6 = fem.Expression(S_vec_6, W_S6.element.interpolation_points)

 

 

 

 

# ---------------------------------------------------------------------

# Biot stress tensor (deviatoric part) - full 3D

# Store as 6-component vector: (T_RR, T_ThetaTheta, T_YY, T_RY, T_RTheta, T_ThetaY)

# ---------------------------------------------------------------------

element_TBiot6 = basix.ufl.element(

    "Lagrange",

    cell_name,

    1,

    shape=(6,),

)

W_TBiot6 = fem.functionspace(domain, element_TBiot6)

T_Biot_out = fem.Function(W_TBiot6, name="biot_stress_3D")

 

 

 

# T_Biot_dev = F^{-T} * P_dev

T_Biot_dev = F_inv_T * P_dev

 

 

 

T_RR = T_Biot_dev[0, 0]

T_ThetaTheta = T_Biot_dev[1, 1]  # Tangential/hoop Biot stress

T_YY = T_Biot_dev[2, 2]          # Axial Biot stress

T_RY = T_Biot_dev[0, 2]

T_RTheta = T_Biot_dev[0, 1]  # = 0 for axisymmetry

T_ThetaY = T_Biot_dev[1, 2]  # = 0 for axisymmetry

 

 

 

T_vec_6 = ufl.as_vector([T_RR, T_ThetaTheta, T_YY, T_RY, T_RTheta, T_ThetaY])

T_expr_6 = fem.Expression(T_vec_6, W_TBiot6.element.interpolation_points)

 

 

 

 

# ---------------------------------------------------------------------

# Cauchy stress tensor (full, including pressure) - full 3D

# Store as 6-component vector: (sigma_RR, sigma_ThetaTheta, sigma_YY, sigma_RY, sigma_RTheta, sigma_ThetaY)

# sigma = (1/J) * P * F^T = sigma_dev - p*I

# ---------------------------------------------------------------------

element_sigma6 = basix.ufl.element(

    "Lagrange",

    cell_name,

    1,

    shape=(6,),

)

W_sigma6 = fem.functionspace(domain, element_sigma6)

sigma_out = fem.Function(W_sigma6, name="cauchy_stress_3D")

 

 

 

# Full Cauchy stress: sigma = sigma_dev - p*I

sigma_3D = sigma_dev + p_sol * I3

 

 

 

sigma_RR = sigma_3D[0, 0]

sigma_ThetaTheta = sigma_3D[1, 1]  # Tangential/hoop Cauchy stress

sigma_YY = sigma_3D[2, 2]          # Axial Cauchy stress

sigma_RY = sigma_3D[0, 2]

sigma_RTheta = sigma_3D[0, 1]  # = 0 for axisymmetry

sigma_ThetaY = sigma_3D[1, 2]  # = 0 for axisymmetry

 

 

 

sigma_vec_6 = ufl.as_vector([sigma_RR, sigma_ThetaTheta, sigma_YY, sigma_RY, sigma_RTheta, sigma_ThetaY])

sigma_expr_6 = fem.Expression(sigma_vec_6, W_sigma6.element.interpolation_points)

 

 

 

 

# ---------------------------------------------------------------------

# Strain energy density (scalar)

# ---------------------------------------------------------------------

element_psi = basix.ufl.element(

    "Lagrange",

    cell_name,

    1,

)

W_psi = fem.functionspace(domain, element_psi)

psi_out = fem.Function(W_psi, name="strain_energy_density")

 

 

 

psi_expr = fem.Expression(psi_Gent, W_psi.element.interpolation_points)

 

 

 

 

# ---------------------------------------------------------------------

# Right stretch tensor U = sqrt(C) - full 3D

# Store as 6-component vector: (U_RR, U_ThetaTheta, U_YY, U_RY, U_RTheta, U_ThetaY)

# ---------------------------------------------------------------------

element_U6 = basix.ufl.element(

    "Lagrange",

    cell_name,

    1,

    shape=(6,),

)

W_U6 = fem.functionspace(domain, element_U6)

U_out = fem.Function(W_U6, name="right_stretch_tensor_3D")

 

 

 

# For the axisymmetric case, C has the structure:

# C = [[C_RR, 0, C_RY],

#      [0, C_ThetaTheta, 0],

#      [C_YR, 0, C_YY]]

# where C_ThetaTheta = lambda_theta^2

 

 

 

# The square root U also has the same structure due to symmetry:

# U = [[U_RR, 0, U_RY],

#      [0, U_ThetaTheta, 0],

#      [U_YR, 0, U_YY]]

 

 

 

# For the Theta component: U_ThetaTheta = sqrt(C_ThetaTheta) = lambda_theta

U_ThetaTheta = lambda_theta

 

 

 

# For the R-Y block, compute U_2D = sqrt(C_2D) analytically

C_2D = ufl.as_matrix([

    [C[0, 0], C[0, 2]],

    [C[2, 0], C[2, 2]]

])

 

 

 

det_C_2D = C_2D[0, 0] * C_2D[1, 1] - C_2D[0, 1] * C_2D[1, 0]

tr_C_2D = C_2D[0, 0] + C_2D[1, 1]

 

 

 

sqrt_det_C_2D = ufl.sqrt(det_C_2D)

sqrt_tr_plus_2sqrt_det = ufl.sqrt(tr_C_2D + 2.0 * sqrt_det_C_2D)

 

 

 

U_RR = (C_2D[0, 0] + sqrt_det_C_2D) / sqrt_tr_plus_2sqrt_det

U_YY = (C_2D[1, 1] + sqrt_det_C_2D) / sqrt_tr_plus_2sqrt_det

U_RY = C_2D[0, 1] / sqrt_tr_plus_2sqrt_det

U_YR = U_RY  # symmetry

 

 

 

U_vec_6 = ufl.as_vector([U_RR, U_ThetaTheta, U_YY, U_RY, 0.0, 0.0])

U_expr_6 = fem.Expression(U_vec_6, W_U6.element.interpolation_points)

 

 

 

 

# ---------------------------------------------------------------------

# Principal stretches for verification

# Store as 3-component vector: (lambda_R, lambda_Theta, lambda_Y)

# ---------------------------------------------------------------------

element_lambda = basix.ufl.element(

    "Lagrange",

    cell_name,

    1,

    shape=(3,),

)

W_lambda = fem.functionspace(domain, element_lambda)

lambda_out = fem.Function(W_lambda, name="principal_stretches")

 

 

 

# For the axisymmetric deformation:

# lambda_Theta = r/R (circumferential stretch)

# The R-Y block requires eigenvalue decomposition of U_2D

# Approximate: lambda_R ≈ U_RR, lambda_Y ≈ U_YY (diagonal dominance)

# For exact values, use eigenvalue solver (not available in UFL)

 

 

 

# Use the diagonal components as approximations

lambda_Theta = lambda_theta

lambda_R_approx = U_RR

lambda_Y_approx = U_YY

 

 

 

lambda_vec = ufl.as_vector([lambda_R_approx, lambda_Theta, lambda_Y_approx])

lambda_expr = fem.Expression(lambda_vec, W_lambda.element.interpolation_points)

 

 

 

 

# Open XDMF file once.

xdmf_file = io.XDMFFile(comm, solution_xdmf, "w")

xdmf_file.write_mesh(domain)

 

 

 

 

# ---------------------------------------------------------------------

# Combined extension and inflation loading

# ---------------------------------------------------------------------

lambda_z_values = np.linspace(1.0, lambda_z_final, num_load_steps)

p_values = np.linspace(0.0, p_final, num_load_steps)

 

 

 

history = []

 

 

 

# Initial state: undeformed.

w.x.array[:] = 0.0

w_prev.x.array[:] = 0.0

 

 

 

w_sol_u, w_sol_p = w.split()

 

 

 

for step in range(1, num_load_steps + 1):

    lambda_z = lambda_z_values[step - 1]

    p_val = p_values[step - 1]

 

 

 

    # Prescribed axial displacement at the top: u_Y = (lambda_z - 1)*L

    u_y_top.value = default_scalar_type((lambda_z - 1.0) * L)

 

 

 

    # Internal pressure.

    p_internal.value = default_scalar_type(p_val)

 

 

 

    # Use previous converged state as initial guess.

    w.x.array[:] = w_prev.x.array[:]

 

 

 

    problem.solve()

    w.x.scatter_forward()

 

 

 

    reason = problem.solver.getConvergedReason()

    iters = problem.solver.getIterationNumber()

 

 

 

    if reason <= 0:

        raise RuntimeError(

            f"SNES failed at step {step}; "

            f"lambda_z = {lambda_z:.4f}, p = {p_val:.6e}; "

            f"reason = {reason}."

        )

 

 

 

    # Update previous state.

    w_prev.x.array[:] = w.x.array[:]

 

 

 

    # Write displacement and pressure to XDMF.

    u_out.interpolate(w_sol_u)

    p_out.interpolate(w_sol_p)

    u_out.x.scatter_forward()

    p_out.x.scatter_forward()

 

 

 

    # Use a floating-point time parameter (e.g. lambda_z).

    t_val = float(step)

 

 

 

    xdmf_file.write_function(u_out, t_val)

    xdmf_file.write_function(p_out, t_val)

 

 

 

    # Compute and write full 3D Green-Lagrange strain field.

    E_out.interpolate(E_expr_6)

    E_out.x.scatter_forward()

    xdmf_file.write_function(E_out, t_val)

 

 

 

    # Compute and write full 3D Second Piola-Kirchhoff stress.

    S_out.interpolate(S_expr_6)

    S_out.x.scatter_forward()

    xdmf_file.write_function(S_out, t_val)

 

 

 

    # Compute and write full 3D Biot stress.

    T_Biot_out.interpolate(T_expr_6)

    T_Biot_out.x.scatter_forward()

    xdmf_file.write_function(T_Biot_out, t_val)

 

 

 

    # Compute and write full 3D Cauchy stress.

    sigma_out.interpolate(sigma_expr_6)

    sigma_out.x.scatter_forward()

    xdmf_file.write_function(sigma_out, t_val)

 

 

 

    # Compute and write strain energy density.

    psi_out.interpolate(psi_expr)

    psi_out.x.scatter_forward()

    xdmf_file.write_function(psi_out, t_val)

 

 

 

    # Compute and write full 3D right stretch tensor.

    U_out.interpolate(U_expr_6)

    U_out.x.scatter_forward()

    xdmf_file.write_function(U_out, t_val)

 

 

 

    # Compute and write principal stretches (approximate).

    lambda_out.interpolate(lambda_expr)

    lambda_out.x.scatter_forward()

    xdmf_file.write_function(lambda_out, t_val)

 

 

 

    # Post-process.

    r_inner_mean = mean_inner_radius_axis()

    J_mean = mean_jacobian_axis()

 

 

 

    if comm.rank == 0:

        history.append(

            (

                float(lambda_z),

                float(p_val),

                float(r_inner_mean),

                float(J_mean),

                int(iters),

            )

        )

 

 

 

        print(

            f"Step {step:3d}/{num_load_steps}: "

            f"lambda_z = {lambda_z:.4f}, "

            f"p = {p_val:10.3e}, "

            f"<r_inner> = {r_inner_mean:10.5f}, "

            f"<J>_inner = {J_mean:10.5f}, "

            f"SNES iters = {iters}"

        )

 

 

 

# Close XDMF file.

xdmf_file.close()

 

 

 

 

# ---------------------------------------------------------------------

# CSV and plots

# ---------------------------------------------------------------------

if comm.rank == 0:

    history_arr = np.asarray(history)

    lambda_hist = history_arr[:, 0]

    p_hist = history_arr[:, 1]

    r_inner_hist = history_arr[:, 2]

    J_hist = history_arr[:, 3]

 

 

 

    np.savetxt(

        results_csv,

        history_arr,

        delimiter=",",

        header=(

            "axial_stretch,"

            "internal_pressure,"

            "mean_inner_radius,"

            "mean_J_inner,"

            "snes_iterations"

        ),

        comments="",

    )

 

 

 

    # -------------------------

    # Plot 1: p vs r_inner

    # -------------------------

    fig1, ax1 = plt.subplots(figsize=(7.0, 5.0))

 

 

 

    ax1.plot(

        r_inner_hist,

        p_hist,

        "o-",

        linewidth=1.5,

        markersize=4.0,

        label="Axisymmetric tube (Gent)",

    )

 

 

 

    ax1.set_xlabel("Mean inner radius $\\langle r_i \\rangle$")

    ax1.set_ylabel("Internal pressure $p$")

    ax1.set_title("Pressure vs inner radius (Gent)")

    ax1.grid(True, alpha=0.3)

    ax1.legend()

    fig1.tight_layout()

 

 

 

    # -------------------------

    # Plot 2: W/lambda^2 vs lambda

    # -------------------------

    # Use the circumferential stretch at the inner surface as lambda.

    lambda_inner = r_inner_hist / Ri

 

 

 

    W_vals = np.array(

        [gent_W(lam, lamz, mu_val, Jm_val) for lam, lamz in zip(lambda_inner, lambda_z_values)]

    )

    W_over_lambda2 = W_vals / (lambda_inner**2)

 

 

 

    fig2, ax2 = plt.subplots(figsize=(7.0, 5.0))

 

 

 

    ax2.plot(

        lambda_inner,

        W_over_lambda2,

        "s-",

        linewidth=1.5,

        markersize=4.0,

        color="tab:green",

        label=r"$W/\lambda^2$ (inner surface, Gent)",

    )

 

 

 

    ax2.set_xlabel(r"Circumferential stretch $\lambda = r_i/R_i$")

    ax2.set_ylabel(r"$W(\lambda)/\lambda^2$")

    ax2.set_title(r"Gent: $W/\lambda^2$ vs $\lambda$")

    ax2.grid(True, alpha=0.3)

    ax2.legend()

    fig2.tight_layout()

 

 

 

    # Save both plots in one file.

    fig_all, axs_all = plt.subplots(1, 2, figsize=(14.0, 5.0))

 

 

 

    ax_p_r = axs_all[0]

    ax_p_r.plot(

        r_inner_hist,

        p_hist,

        "o-",

        linewidth=1.5,

        markersize=4.0,

        label="Axisymmetric tube (Gent)",

    )

    ax_p_r.set_xlabel("Mean inner radius $\\langle r_i \\rangle$")

    ax_p_r.set_ylabel("Internal pressure $p$")

    ax_p_r.set_title("Pressure vs inner radius")

    ax_p_r.grid(True, alpha=0.3)

    ax_p_r.legend()

 

 

 

    ax_W = axs_all[1]

    ax_W.plot(

        lambda_inner,

        W_over_lambda2,

        "s-",

        linewidth=1.5,

        markersize=4.0,

        color="tab:green",

        label=r"$W/\lambda^2$ (Gent)",

    )

    ax_W.set_xlabel(r"Circumferential stretch $\lambda = r_i/R_i$")

    ax_W.set_ylabel(r"$W(\lambda)/\lambda^2$")

    ax_W.set_title(r"$W/\lambda^2$ vs $\lambda$")

    ax_W.grid(True, alpha=0.3)

    ax_W.legend()

 

    fig_all.tight_layout()

    fig_all.savefig(plot_png, dpi=200)

    plt.close(fig_all)

 

 

    # ---------------------------------------------------------------------

    # Extract Radial Data for Comparison Script

    # ---------------------------------------------------------------------

    from dolfinx import geometry

 

    print("Extracting final radial data along the mid-plane, my g...")

 

    n_pts_probe = 200

    R_vals = np.linspace(Ri, Ro, n_pts_probe)

    points = np.zeros((3, n_pts_probe))

    points[0] = R_vals

    points[1] = L / 2.0  # Y coordinate

    points = points.T

 

    bb_tree = geometry.bb_tree(domain, domain.topology.dim)

    cell_candidates = geometry.compute_collisions_points(bb_tree, points)

    colliding_cells = geometry.compute_colliding_cells(domain, cell_candidates, points)

 

    valid_points, cells = [], []

    for i, point in enumerate(points):

        if len(colliding_cells.links(i)) > 0:

            valid_points.append(point)

            cells.append(colliding_cells.links(i)[0])

            

    valid_points = np.array(valid_points, dtype=np.float64)

 

    # Rip the values straight from the active memory interpolations, my g

    u_eval = u_out.eval(valid_points, cells)

    E_eval = E_out.eval(valid_points, cells)

    sigma_eval = sigma_out.eval(valid_points, cells)

 

    # Sort them from inner to outer radius, my g

    sort_idx = np.argsort(valid_points[:, 0])

 

    # Stack the arrays and save to CSV, my g

    export_data = np.column_stack((

        valid_points[sort_idx, 0],

        u_eval[sort_idx, 0],

        E_eval[sort_idx, 0],

        E_eval[sort_idx, 1],

        sigma_eval[sort_idx, 0],

        sigma_eval[sort_idx, 1],

        sigma_eval[sort_idx, 2]

    ))

 

    np.savetxt(

        "fem_radial_data.csv",

        export_data,

        delimiter=",",

        header="R,u_R,E_RR,E_ThetaTheta,sigma_RR,sigma_ThetaTheta,sigma_YY",

        comments=""

    )

    print("Radial data saved to fem_radial_data.csv, my g!")

 

 

    print("\nSimulation completed successfully.")

    print(f"XDMF output (all load steps): {solution_xdmf}")

    print(f"CSV results: {results_csv}")

    print(f"Combined plots: {plot_png}")