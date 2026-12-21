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
    g.add_argument("--geo-order", type=int, default=2, help="ordine degli elementi per la geometria")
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

# Test functions
w_test = ufl.TestFunction(W)

# Current solution and previous converged solution.

w = fem.Function(W, name="state")
w_prev = fem.Function(W, name="state_prev")

# Split into displacement (3D vector) and pressure.

u_sol, p_sol = ufl.split(w)
v_test, q_test = ufl.split(w_test)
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
P_u, _ = W.sub(1).collapse() # Pressure space, will be used in postproc
v_fixed = fem.Function(V_u) # Creates the coefficients array on the new space and initialize it at 0

dofs_bottom = fem.locate_dofs_topological((W_u, V_u), facet_dim, fixed_facets) # Creates two arrays with shape [dofs] connecting the dofs of the original subspace with the new collapsed subspace, restricted to the fixed facets
bc_bottom = fem.dirichletbc(v_fixed,dofs_bottom, W_u)  # Assigns the value of v_fixed (default 0) to the dofs of the original subspace corresponding to the fixed facets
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
# Output functions and XDMF file
# ---------------------------------------------------------------------
# XDMF needs to have the same order for elements in the function space and the elements in the domain
V_out = fem.functionspace(domain, ("Lagrange", geo_order, (gdim,)))
Q_out = fem.functionspace(domain, ("Lagrange", geo_order))
u_out = fem.Function(V_out, name="displacement")
p_out = fem.Function(Q_out, name="pressure")
# ---------------------------------------------------------------------
# Full 3D Green-Lagrange strain tensor E = 0.5*(C - I)
# ---------------------------------------------------------------------

element_tensor = basix.ufl.element(
    "DG",
    cell_name,
    0,
    shape=(3,3),
)

W_tensor = fem.functionspace(domain, element_tensor)
E_out = fem.Function(W_tensor, name="green_lagrange_strain_3D")

# Full 3D Green-Lagrange strain
I3 = ufl.Identity(3)
E_3D = 0.5 * (C - I3)
E_expr = fem.Expression(E_3D, W_tensor.element.interpolation_points)

# ---------------------------------------------------------------------
# Cauchy stress tensor (full, including pressure) - full 3D
# sigma = (1/J) * P * F^T 
# ---------------------------------------------------------------------

sigma_out = fem.Function(W_tensor, name="cauchy_stress_3D")
# Full Cauchy stress
sigma_3D = 1/J * (P_const + P_incomp + P_mag) * F.T
sigma_expr = fem.Expression(sigma_3D, W_tensor.element.interpolation_points)

# ---------------------------------------------------------------------
# Strain energy density (scalar)
# ---------------------------------------------------------------------

element_phi = basix.ufl.element(
    "DG",
    cell_name,
    0,
)
W_phi = fem.functionspace(domain, element_phi)
phi_out = fem.Function(W_phi, name="strain_energy_density")
phi_expr = fem.Expression(W_Ogden, W_phi.element.interpolation_points)

# ---------------------------------------------------------------------
# Principal stretches for verification
# Store as 3-component vector: (lambda_1, lambda_2, lambda_3)
# ---------------------------------------------------------------------

element_lambda = basix.ufl.element(
    "DG",
    cell_name,
    0,
    shape=(3,),
)

W_lambda = fem.functionspace(domain, element_lambda)
lambda_out = fem.Function(W_lambda, name="principal_stretches")

lambda_vec = ufl.as_vector([lambda_1, lambda_2, lambda_3])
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

 

 

 
