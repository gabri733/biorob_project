"""

3D Geometric snap-through of a bistable thin shell subject to an applied magnetic field.
Ogden incompressible hyperelastic material with residual magnetization.

 
Extended version with:

- Full 3D strain tensor output (6 components in R-Theta-Z basis)
- Full 3D stress tensors (6 components) including Cauchy stress
- Corrected strain energy density with proper stretch calculation
- Right stretch tensor U (full 3D)
- Y-axis as cylinder axis (R-X, Theta-Y, Z-Z coordinate system)

Reference domain:

    -Re - S <= X <= Re + S
    -Re - S <= Y <= Re + S
    - H  <= Z <= H

Unknowns:

    u_x(x, y, z): x displacement
    u_y(x, y, z): y displacement
    u_z(x, y, z): z displacement
    p(x, y, z)  : Lagrange multiplier (pressure) for incompressibility

Material:

    Incompressible Ogden solid:

        W = sum_{i=1}^N (mu_i / alpha_i) * (lambda_1^(alpha_i) + lambda_2^(alpha_i) + (lambda_1 * lambda_2)^(-alpha_i) -3) 


Boundary conditions:

    - Lower surface R = sqrt(x^2 + y^2) >= Re fixed. 

Solver:

    dolfinx.fem.petsc.NonlinearProblem with PETSc SNES.
    Mixed (vector displacement in 2D, scalar pressure) formulation.

Outputs:

    Shell_Ogden.xdmf      (all load steps: u, p, E, S, T_Biot, psi, U, sigma)

    Shell_Ogden_results.csv

    Shell_Ogden_plots.png  (pressure vs r_inner, W/lambda^2 vs lambda)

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
import argparse, json, ast
from pathlib import Path

# ---------------------------------------------------------------------
# Input parameters
# ---------------------------------------------------------------------

def float_list(s):
    """'[1.35e4, -3.41e4, 192]' -> [13500.0, -34100.0, 192.0]"""
    try:
        v = ast.literal_eval(s)
        v = list(v) if isinstance(v, (list, tuple)) else [v]
        return [float(x) for x in v]
    except (ValueError, SyntaxError, TypeError):
        raise argparse.ArgumentTypeError(f"lista non valida: {s!r} (es. \"[2.08, 1.5, -6.89]\")")
    
def parse_args():
    p = argparse.ArgumentParser(description="Snap-through of a bistable shell (FEniCSx)")
    g = p.add_argument_group("geometry")
    g.add_argument("--Re", type=float, default=2.0, help="dome radius")
    g.add_argument("--S", type=float, default=1.0, help="flange width")
    g.add_argument("--H", type=float, default=0.5, help="dome height")
    g.add_argument("--t", type=float, default=0.25, help="thickness")
    g.add_argument("--alpha", type=float_list, default=[2.08, 1.50, -6.89, 14.7, 3.37], help="Ogden parameters alpha_i (list)")
    g.add_argument("--mu", type=float_list, default=[1.35e4, 1.93e-2, -3.41e4, 1.2e-3, 1.92e2], help="Ogden parameters mu_i (list)")
    g.add_argument("--geo-order", type=int, default=1, help="ordine degli elementi per la geometria")
    g.add_argument("--Ba", type=float_list, default=[0.0,0.0,0.0], help="Applied Constant Magnetic Field (Ba_x, Ba_y, Ba_z) in Tesla")
    g.add_argument("--Br", type=float_list, default=[0.0,0.0,0.0], help="Residual Magnetization (Br_x, Br_y, Br_z) in Tesla")
    m = p.add_argument_group("mesh e carico")
    m.add_argument("--mesh-size", type=float, default=0.2, help="dimensione elementi nel piano")
    m.add_argument("--n-layers", type=int, default=4, help="elementi nello spessore")
    p.add_argument("--out", type=Path, default=None, help="cartella di output")
    f = p.add_argument_group("simulazione")
    f.add_argument("--steps", type=int, default=30, help="incrementi di carico")
    f.add_argument("--u-order", type=int, default=2, help="ordine elementi spostamenti")
    f.add_argument("--p-order", type=int, default=1, help="ordine elementi pressione")
    return p.parse_args()

args = parse_args()
# Model Params
Re, S, H, t, alpha, mu, geo_order, Ba, Br = args.Re, args.S, args.H, args.t, args.alpha, args.mu, args.geo_order, args.Ba, args.Br
# Mesh and Solver Params
mesh_size, n_layers  = args.mesh_size, args.n_layers
num_load_steps, degree_u, degree_p = args.steps, args.u_order, args.p_order

mu_0 = 4*np.pi*1e-7  # vacuum permeability

comm = MPI.COMM_WORLD
model_rank = 0

if args.out is None:
    args.out = Path(f"results/Re{Re:g}_S{S:g}_H{H:g}_t{t:g}_h{mesh_size:g}_n{n_layers}")
if comm.rank == 0:
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "params.json").write_text(json.dumps(
        {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2))
comm.barrier()

solution_xdmf = str(args.out / "Shell_Ogden.xdmf")
results_csv = str(args.out / "Shell_Ogden_results.csv")
plot_png = str(args.out / "Shell_Ogden_plots.png")

# ---------------------------------------------------------------------
# Build a 3D unstructured mesh of the bistable shell using Gmsh.
# ---------------------------------------------------------------------

if comm.rank == model_rank:

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1)
    gmsh.model.add("shell")

    # Create the shell profile
    # Z-axis is the cylinder axis
    resolution = 20 # number of points in the polynomial profile
    xs = np.linspace(0.0, Re, resolution)
    pts = []

    for x in xs:
        z1 = H*(1 + 2*(x/Re)**3 - 3*(x/Re)**2)  # Bistable shell lower profile
        pts.append(gmsh.model.occ.addPoint(float(x), 0.0, float(z1)))

    # tangents to guarantee C1 continuity for revolving and adding fixed end
    tangents = [
    1.0, 0.0, 0.0,
    1.0, 0.0, 0.0,
    ]   

    curve1 = gmsh.model.occ.addSpline(pts[0:resolution], tag=-1, tangents=tangents)
    pts.append(gmsh.model.occ.addPoint(float(Re+S), 0.0, 0.0))
    line1 = gmsh.model.occ.addLine(pts[-2], pts[-1])

    lower_surface = gmsh.model.occ.revolve([(1, curve1),(1,line1)], 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2*np.pi)
    surfs = [(dim, tag) for (dim, tag) in lower_surface if dim == 2]
    gmsh.model.occ.synchronize() # update gmsh model with the new geometry before using the geo kernel
    
    gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size)
    gmsh.option.setNumber("Mesh.ElementOrder", geo_order)
    gmsh.model.mesh.generate(2)

    out = gmsh.model.geo.extrudeBoundaryLayer(surfs, numElements=[n_layers], heights = [-t])
    vols = [tag for d, tag in out if d == 3]
    gmsh.model.geo.synchronize() 

    # Physical groups.
    gmsh.model.addPhysicalGroup(2, [surfs[1][1]], tag=-1, name="fixed_surface")
    gmsh.model.addPhysicalGroup(3, vols, name="shell_volume")

    gmsh.model.mesh.generate(3)  

    # gmsh.fltk.run()  used to check the mesh visually, but it blocks the execution of the script until the GUI is closed
    # raise SystemExit

# Import mesh and physical tags into DOLFINx.

mesh_data = gmshio.model_to_mesh(
    gmsh.model,
    comm,
    model_rank,
    gdim=3,
)

domain = mesh_data.mesh
cell_tags = mesh_data.cell_tags
facet_tags = mesh_data.facet_tags

if comm.rank == model_rank:
    gmsh.finalize()

domain.name = "shell_domain"

if cell_tags is None or facet_tags is None:
    raise RuntimeError("Failed to import Gmsh physical tags.")

# ---------------------------------------------------------------------
# Mixed function space: (vector displacement in 3D, scalar pressure)
# ---------------------------------------------------------------------
gdim = 3  # (x,y,z)

cell_name = domain.topology.cell_name()

# Displacement element: vector-valued Lagrange in 3D.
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

# Split into displacement (3D vector) and pressure.

u_sol, p_sol = ufl.split(w)
v_test, q_test = ufl.split(w_test)

u_x = u_sol[0]
u_y = u_sol[1]
u_z = u_sol[2]

# ---------------------------------------------------------------------
# Finite-strain kinematics
# ---------------------------------------------------------------------
X = ufl.SpatialCoordinate(domain)

# Displacement gradient in 3D.
gradu = ufl.grad(u_sol)
F = ufl.variable(gradu + ufl.Identity(gdim))  # Deformation gradient

# Full 3D determinant for incompressibility:
J = ufl.det(F) 

# Right Cauchy-Green tensor and invariants.
C = F.T * F

# eigenvalues calculation (3x3 symmetric matrix) for principal stretches
eps, delta = 1e-12, 1e-9
c1 = ufl.tr(C)
c2 = 0.5 * (c1**2 - ufl.tr(C * C))
c3 = ufl.det(C)

P_c = c2 - c1**2 / 3
Q_c = (-2*c1**3 + 9*c1*c2 - 27*c3) / 27

def clamp(x, a, b):
    return ufl.max_value(ufl.min_value(x, b), a)

m = ufl.sqrt(ufl.max_value(-P_c / 3, 0.0) + eps)
phi = ufl.acos(clamp(-Q_c / (2 * m**3), -1.0 + delta, 1.0 - delta))

lambda_1 = ufl.sqrt(c1/3 + 2*m*ufl.cos(phi/3))
lambda_2 = ufl.sqrt(c1/3 + 2*m*ufl.cos((phi - 2*ufl.pi)/3))
lambda_3 = ufl.sqrt(c1/3 + 2*m*ufl.cos((phi - 4*ufl.pi)/3))

# Inverse transpose of F (needed for pressure term).

F_inv_T = ufl.inv(F).T

# Ogden strain energy density:
# W = sum_{i=1}^N (mu_i / alpha_i) * (lambda_1^(alpha_i) + lambda_2^(alpha_i) + lambda_3^(alpha_i) - 3)

W_Ogden = 0

for ai, mi in zip(alpha, mu):
    W_Ogden += (mi / ai) * (lambda_1**ai + lambda_2**ai + lambda_3**ai - 3)
 
# First Piola-Kirchhoff stress for Ogden model:
# P = dW/dF 

P_const = ufl.diff(W_Ogden, F)
P_incomp = -p_sol * J * F_inv_T

B_rem = ufl.as_vector(Br)
B_app = fem.Constant(domain, np.zeros(3, dtype=default_scalar_type))
P_mag = -1/mu_0 * (ufl.outer(B_app, B_rem))  # Magnetic contribution

# Measure (quadrature degree indicates the order of quadrature points per element for integration).
dx_axis = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": 4})

# ---------------------------------------------------------------------
# Weak form: mechanical + pressure + incompressibility
# ---------------------------------------------------------------------

# Test function components.
v_x = v_test[0]
v_y = v_test[1]
v_z = v_test[2]

# Test function gradients.
gradv_test = ufl.grad(v_test)

# Hyperelastic + incompressible + magnetoelastic contribution to the residual
residual_mech = ufl.inner((P_const+P_incomp+P_mag), gradv_test)

# Incompressibility constraint:
residual_incomp = -(J - 1.0) * q_test

# Complete residual

residual = (residual_mech + residual_incomp) * dx_axis

# Jacobian.
tangent = ufl.derivative(residual, w, ufl.TrialFunction(W))

# ---------------------------------------------------------------------
# Boundary conditions
# ---------------------------------------------------------------------
facet_dim = domain.topology.dim - 1

fixed_facets = facet_tags.find(mesh_data.physical_groups["fixed_surface"].tag)

if comm.allreduce(len(fixed_facets), op=MPI.SUM) == 0:   
    raise RuntimeError("Fixed surface not found in facet tags.")

W_u = W.sub(0)  # 3D displacement subspace: it has W original numeration, so it needs to be collapsed
V_u, _ = W_u.collapse() # Creates a new space with consistent numbering of dofs
v_u = fem.Function(V_u) # Creates the coefficients array on the new space and initialize it at 0

dofs_bottom = fem.locate_dofs_topological((W_u, V_u), facet_dim, fixed_facets) # Creates two arrays with shape [dofs, 1] connecting the dofs of the original subspace with the new collapsed subspace, restricted to the fixed facets
bc_bottom = fem.dirichletbc(v_u,dofs_bottom, W_u)  # Assigns the value of v_u (default 0) to the dofs of the original subspace corresponding to the fixed facets
bcs = [bc_bottom]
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
    J=tangent,
    petsc_options_prefix="shell_",
    petsc_options=petsc_options,
)

# ---------------------------------------------------------------------
# Post-processing helpers
# ---------------------------------------------------------------------

# ---------------------------------------------------------------------
# Ogden energy density and W/lambda^2
# ---------------------------------------------------------------------

def Ogden_W(lambda_1, lambda_2, lambda_3, mu, alpha):

    """
    Incompressible Ogden strain energy density for combined
    extension and inflation.
    Parameters:
        lambda_1: first principal stretch
        lambda_2: second principal stretch
        lambda_3: third principal stretch
        mu: shear modulus
        alpha: Ogden material parameter
    Returns:
        W: strain energy density
    """
    W_Ogden = 0

    for ai, mi in zip(alpha, mu):
        W_Ogden += (mi / ai) * (lambda_1**ai + lambda_2**ai + lambda_3**ai - 3)
    
    return W_Ogden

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