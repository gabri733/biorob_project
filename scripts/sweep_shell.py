"""
Sweep of dome height H, thickness t and applied field Ba for the bistable shell.

Same physics as bistable_shell.py (incompressible Ogden + hard-magnetic stress
P_mag = -Ba (x) Br / mu_0, lower flange face clamped), but axisymmetric, so a
geometry costs seconds and the snap can be followed with a damped solver.

For every (H, t):
  1. Is it bistable?  Start from the mirrored dome, relax with no field, and see
     whether it stays inverted.
  2. p_on / p_off: pressure on the dome that pops it to the inverted state / back,
     with no field. This says how firmly each state is held.
  3. B_on : smallest field that inverts the dome so that it STAYS inverted at Ba=0.
     B_off: smallest reversed field that brings it back.

A thinner, flatter shell always needs less field but also holds its state less
firmly, so "lowest field" alone just picks a corner of the grid. Sweet spot =
the firmest latch (largest min(p_on, p_off)) among the shells that
switch both ways with |Ba| <= --B-avail and stretch <= --max-stretch. The whole
field / latch trade-off is printed too.

Finished geometries are reused from sweep.csv if the physics options are the
same, so --B-avail and --max-stretch can be changed at no cost.

Limits:
  - B_on is searched with Ba parallel to Br (axial) only. With a uniform Br the shell
    snaps when the fields are OPPOSITE, through a tilting mode that needs 3D: use
    sweep_fields.py for that. Bistability, p_on and p_off do not depend on Br.
  - only axisymmetric deformation: tilting / wrinkling modes are not seen, so
    check the winner in 3D.
  - only the product Ba*Br matters: with half the Br, twice the Ba is needed.
  - the physics has no length scale: only H/Re, t/Re and S/Re matter.

Example:
  python scripts/sweep_shell.py --H 0.3:1.6:14 --t 0.05:0.3:11 --Br-pattern radial
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")   # one core per geometry

import argparse
import csv
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

# FEniCSx compiles its forms with the gcc of the conda env: find it even if the env is not activated
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")

import numpy as np

MU0 = 4e-7 * np.pi
ALPHA = [2.08, 1.50, -6.89, 14.7, 3.37]          # same Ogden set as bistable_shell.py
MU = [1.35e4, 1.93e-2, -3.41e4, 1.2e-3, 1.92e2]
G0 = 0.5 * sum(a * m for a, m in zip(ALPHA, MU))  # small-strain shear modulus [Pa]

FIELDS = ["H", "t", "status", "bistable", "w2_over_H", "p_on", "p_off",
          "B_on", "B_off", "B_req", "max_stretch", "seconds"]


class Unsolved(RuntimeError):
    """The damped solver did not reach equilibrium."""


class AxiShell:
    def __init__(self, H, t, a):
        import basix.ufl
        import ufl
        from dolfinx import fem, mesh
        from dolfinx.fem.petsc import NonlinearProblem
        from mpi4py import MPI

        self.fem, self.H, self.t = fem, H, t
        Re, S = a["Re"], a["S"]

        # --- mesh: rectangle (s, n) mapped on profile + n * normal
        nr, nf = a["n_dome"], max(2, round(a["n_dome"] * S / Re / 2))
        dom = mesh.create_rectangle(MPI.COMM_SELF, [[0, 0], [nr + nf, 1]],
                                    [nr + nf, a["n_layers"]], mesh.CellType.quadrilateral)
        s, n = dom.geometry.x[:, 0].copy(), dom.geometry.x[:, 1].copy()
        r = np.where(s <= nr, Re * s / nr, Re + S * (s - nr) / nf)
        x = np.minimum(r / Re, 1.0)
        z = H * (1 + 2 * x**3 - 3 * x**2)
        dz = H / Re * (6 * x**2 - 6 * x)
        q = np.sqrt(1 + dz**2)
        dom.geometry.x[:, 0] = r - n * t * dz / q
        dom.geometry.x[:, 1] = z + n * t / q
        self.dom = dom

        # --- spaces
        cell = dom.basix_cell()
        W = fem.functionspace(dom, basix.ufl.mixed_element([
            basix.ufl.element("Lagrange", cell, 2, shape=(2,)),
            basix.ufl.element("Lagrange", cell, 1)]))
        self.w, self.w0 = fem.Function(W), fem.Function(W)
        u, p = ufl.split(self.w)
        u0, _ = ufl.split(self.w0)
        v, qt = ufl.TestFunctions(W)
        X = ufl.SpatialCoordinate(dom)
        R = X[0]

        def grad_axi(f):
            g = ufl.grad(f)
            return ufl.as_tensor([[g[0, 0], 0, g[0, 1]], [0, f[0] / R, 0], [g[1, 0], 0, g[1, 1]]])

        F = ufl.variable(ufl.Identity(3) + grad_axi(u))
        J = ufl.det(F)
        # principal stretches: theta decouples, the rest is a 2x2 problem
        Fm = ufl.as_tensor([[F[0, 0], F[0, 2]], [F[2, 0], F[2, 2]]])
        Cm = Fm.T * Fm
        mean = ufl.tr(Cm) / 2
        dev = ufl.sqrt(((Cm[0, 0] - Cm[1, 1]) / 2)**2 + Cm[0, 1]**2 + 1e-12)
        lams = [ufl.sqrt(mean + dev), ufl.sqrt(ufl.max_value(mean - dev, 1e-8)), F[1, 1]]
        psi = sum(m / al * (sum(l**al for l in lams) - 3) for al, m in zip(ALPHA, MU))

        self.Ba = fem.Constant(dom, 0.0)      # axial field [T]
        self.p = fem.Constant(dom, 0.0)       # pressure on the lower face of the dome, > 0 pushes up [Pa]
        self.eta = fem.Constant(dom, 0.0)     # numerical damping
        br = fem.Constant(dom, np.array([a["Br"], 0, 0] if a["Br_pattern"] == "radial"
                                        else [0, 0, a["Br"]], dtype=float))
        P = (ufl.diff(psi, F) - p * J * ufl.inv(F).T
             - self.Ba / MU0 * ufl.outer(ufl.as_vector([0, 0, 1]), br))
        dx = ufl.Measure("dx", dom, metadata={"quadrature_degree": 4})
        res = (ufl.inner(P, grad_axi(v)) - (J - 1) * qt + self.eta * ufl.dot(u - u0, v)) * R * dx
        dom.topology.create_connectivity(1, 2)
        eps = 1e-6 * Re
        # lower face = dome profile (compared at the vertices, where the mapping is exact)
        def on_profile(y):
            x = np.minimum(y[0] / Re, 1.0)
            return (y[0] <= Re + eps) & (np.abs(y[1] - H * (1 + 2 * x**3 - 3 * x**2)) < eps)
        under = mesh.locate_entities_boundary(dom, 1, on_profile)
        tags = mesh.meshtags(dom, 1, np.sort(under), np.ones(len(under), dtype=np.int32))
        ds = ufl.Measure("ds", dom, subdomain_data=tags, metadata={"quadrature_degree": 4})
        nrm = ufl.FacetNormal(dom)
        nrm = ufl.as_vector([nrm[0], 0, nrm[1]])
        # pressure follows the deformed surface
        res += self.p * ufl.dot(J * ufl.inv(F).T * nrm, ufl.as_vector([v[0], 0, v[1]])) * R * ds(1)
        DG = fem.functionspace(dom, ("DG", 0))
        # cell averages through a form: unlike fem.Expression it is compiled once for all geometries
        c = ufl.TestFunction(DG)
        self.lam_form = fem.form(ufl.max_value(lams[0], lams[2]) * c * dx)
        self.area = fem.assemble_vector(fem.form(c * dx)).array.copy()

        # --- boundary conditions
        clamp = mesh.locate_entities_boundary(dom, 1, lambda y: (y[0] >= Re - eps) & (np.abs(y[1]) < eps))
        axis = mesh.locate_entities_boundary(dom, 1, lambda y: np.abs(y[0]) < eps)
        Vu, self.map_u = W.sub(0).collapse()
        Vr, _ = W.sub(0).sub(0).collapse()
        Vz, map_z = W.sub(0).sub(1).collapse()
        bcs = [fem.dirichletbc(fem.Function(Vu), fem.locate_dofs_topological((W.sub(0), Vu), 1, clamp), W.sub(0)),
               fem.dirichletbc(fem.Function(Vr), fem.locate_dofs_topological((W.sub(0).sub(0), Vr), 1, axis),
                               W.sub(0).sub(0))]
        apex = fem.locate_dofs_geometrical((W.sub(0).sub(1), Vz),
                                           lambda y: (np.abs(y[0]) < eps) & (np.abs(y[1] - H) < eps))
        self.apex = int(apex[0][0])
        self.Vu = Vu
        self.map_z, self.xz = np.asarray(map_z), Vz.tabulate_dof_coordinates()

        opts = {"snes_type": "newtonls", "snes_linesearch_type": "bt", "snes_rtol": 1e-9,
                "snes_atol": 1e-7 * G0 * t * Re, "snes_stol": 1e-10, "snes_max_it": 12,
                "ksp_type": "preonly", "pc_type": "lu", "pc_factor_mat_solver_type": "mumps"}
        Jac = ufl.derivative(res, self.w, ufl.TrialFunction(W))
        self.free = NonlinearProblem(res, self.w, bcs=bcs, J=Jac, petsc_options=opts,
                                     petsc_options_prefix="free_")
        # damping that balances bending stiffness
        self.eta0 = G0 * t**2 / Re**4 * 10

    # --- state helpers
    def state(self):
        return self.w.x.array.copy()

    def restore(self, s):
        self.w.x.array[:] = s

    @property
    def wa(self):                       # apex displacement
        return float(self.w.x.array[self.apex])

    def stretch(self):
        return float((self.fem.assemble_vector(self.lam_form).array / self.area).max())

    def _newton(self):
        old = self.state()
        try:
            self.free.solve()
            ok = self.free.solver.getConvergedReason() > 0 and np.isfinite(self.w.x.array).all()
        except Exception:
            ok = False
        if not ok:
            self.restore(old)
        return ok

    def settle(self, max_solves=800):
        """Damped descent to a stable equilibrium.

        Steps that move more than 0.2 H are rejected: a large implicit step can
        jump over the energy landscape and land on the wrong equilibrium.
        """
        eta, cut = self.eta0, 4.0
        for _ in range(max_solves):
            self.w0.x.array[:] = self.w.x.array
            self.eta.value = eta
            ok = self._newton()
            du = np.abs(self.w.x.array[self.map_u] - self.w0.x.array[self.map_u]).max()
            if not ok or du > 0.2 * self.H:
                self.w.x.array[:] = self.w0.x.array
                eta *= 6
                cut = 1.5                     # hard region: lower the damping gently
                continue
            if eta < 1e-2 * self.eta0 and du < 1e-5 * self.H:
                return
            eta /= cut
            cut = min(4.0, cut * 1.15)
        raise Unsolved("no equilibrium")

    def invert(self):
        """Displacement that mirrors the dome (guess for the second state)."""
        r = np.minimum(self.xz[:, 0], self.Re) / self.Re
        self.w.x.array[:] = 0
        self.w.x.array[self.map_z] = -2 * self.H * (1 + 2 * r**3 - 3 * r**2)

    def switch_load(self, load, start, sign, target, b_max, n, tol=0.02):
        """Smallest load (self.Ba or self.p) that leads from `start` to `target`
        ('inv' or 'up') and leaves the shell there once the load is removed."""
        def arrived():
            return self.wa < -self.H if target == "inv" else self.wa > -0.5 * self.H

        def latches(b):
            load.value = sign * b
            self.settle()
            here = self.state()
            lam = self.stretch()
            ok = arrived()
            if ok:
                load.value = 0.0
                self.settle()
                ok = arrived()
            self.restore(here)
            return ok, here, lam

        self.restore(start)
        lo, s_lo = 0.0, start
        for b in np.geomspace(b_max / 200, b_max, n):
            ok, here, lam = latches(b)
            if ok:
                hi = b
                while hi - lo > tol * hi:
                    mid = 0.5 * (lo + hi)
                    self.restore(s_lo)
                    ok, here, lam_mid = latches(mid)
                    if ok:
                        hi, lam = mid, lam_mid
                    else:
                        lo, s_lo = mid, here
                load.value = 0.0
                return hi, lam
            lo, s_lo = b, here
        load.value = 0.0
        return None, None


def run_one(job):
    H, t, a = job
    t0 = time.time()
    out = dict.fromkeys(FIELDS)
    out.update(H=H, t=t, bistable=False)
    try:
        # offsetting by t folds the mesh if t exceeds the smallest concave radius
        if t > 0.9 * a["Re"]**2 / (6 * H):
            out["status"] = "geometry_folds"
            return out
        sh = AxiShell(H, t, a)
        sh.Re = a["Re"]
        up = sh.state()                       # undeformed = stress-free first state
        sh.invert()
        sh.settle()
        out["w2_over_H"] = sh.wa / H
        if sh.wa > -H:
            out["status"] = "monostable"
            return out
        out["bistable"] = True
        inv = sh.state()
        out["max_stretch"] = sh.stretch()

        b_on, lam_on = sh.switch_load(sh.Ba, up, +1, "inv", a["B_max"], a["n_B"])
        b_off = None
        if b_on is not None:
            b_off, lam_off = sh.switch_load(sh.Ba, inv, -1, "up", a["B_max"], a["n_B"])
            out["max_stretch"] = max(x for x in (out["max_stretch"], lam_on, lam_off) if x)
        out.update(B_on=b_on, B_off=b_off)
        if b_on is not None and b_off is not None:
            out["B_req"] = max(b_on, b_off)

        p_max = 30 * G0 * (t / a["Re"])**2     # well above the buckling pressure of these shells
        out["p_on"], _ = sh.switch_load(sh.p, up, -1, "inv", p_max, a["n_B"])
        out["p_off"], _ = sh.switch_load(sh.p, inv, +1, "up", p_max, a["n_B"])
        out["status"] = ("no_switch_below_B_max" if out["B_req"] is None else
                         "ok" if out["p_on"] and out["p_off"] else "no_pressure_limit_found")
    except Unsolved as e:
        out["status"] = f"solver_failed: {e}"
    except Exception as e:                    # one bad geometry must not stop the sweep
        out["status"] = f"error: {type(e).__name__}: {e}"
    finally:
        out["seconds"] = round(time.time() - t0, 1)
    return out


def values(s):
    """'0.3:1.2:10' -> linspace, '0.1,0.2' -> list"""
    if ":" in s:
        lo, hi, n = s.split(":")
        return [round(float(v), 6) for v in np.linspace(float(lo), float(hi), int(n))]
    return [float(v) for v in s.split(",")]


def read_rows(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            for k, v in r.items():
                if k == "bistable":
                    r[k] = v == "True"
                elif k != "status":
                    r[k] = float(v) if v else None
            rows.append(r)
    return rows


def latch(r):
    """Pressure that pops the shell out of its weaker state."""
    return min(r["p_on"], r["p_off"])


def plot(rows, best, a, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Hs, ts = sorted({r["H"] for r in rows}), sorted({r["t"] for r in rows})
    if len(Hs) < 2 or len(ts) < 2 or not any(r["status"] == "ok" for r in rows):
        return
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for ax, key, title in ((axs[0], "B_req", "Field to switch both ways [T]"),
                           (axs[1], "latch", "Latch: pressure to pop out of the weaker state [Pa]")):
        Z = np.full((len(Hs), len(ts)), np.nan)
        for r in rows:
            if r["status"] == "ok":
                Z[Hs.index(r["H"]), ts.index(r["t"])] = latch(r) if key == "latch" else r[key]
        im = ax.pcolormesh(ts, Hs, Z, cmap="viridis", norm="log" if np.nanmin(Z) > 0 else None, shading="nearest")
        fig.colorbar(im, ax=ax)
        for flag, mark, lab in (("monostable", "x", "monostable"), ("geometry_folds", "s", "impossible geometry"),
                                ("no_", "o", "bistable, but no switch found"),
                                ("solver", "^", "not solved"), ("error", "^", None)):
            pts = [(r["t"], r["H"]) for r in rows if r["status"].startswith(flag)]
            if pts:
                ax.scatter(*zip(*pts), marker=mark, s=16, c="0.6", label=lab)
        if best:
            ax.scatter(best["t"], best["H"], marker="*", s=220, c="red", edgecolors="white", label="sweet spot")
        ax.set(title=title, xlabel="thickness t", ylabel="dome height H")
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=3, fontsize=8, frameon=False)
    fig.suptitle(f"Re={a['Re']:g}, S={a['S']:g}, Br={a['Br']:g} T ({a['Br_pattern']})")
    fig.savefig(path, dpi=150)


def main():
    p = argparse.ArgumentParser(description="Sweep H, t and Ba of the bistable shell",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--H", type=values, default="0.3:1.6:14", help="dome heights, min:max:n or a,b,c")
    p.add_argument("--t", type=values, default="0.05:0.3:11", help="thicknesses, min:max:n or a,b,c")
    p.add_argument("--B-max", type=float, default=0.5, help="largest |Ba| tried [T]")
    p.add_argument("--n-B", type=int, default=12, help="load steps before bisection")
    p.add_argument("--Br", type=float, default=0.1, help="residual magnetisation [T]")
    p.add_argument("--Br-pattern", choices=["radial", "axial"], default="radial")
    p.add_argument("--Re", type=float, default=2.0)
    p.add_argument("--S", type=float, default=1.0)
    p.add_argument("--B-avail", type=float, default=0.05, help="field you can really apply [T], for the sweet spot")
    p.add_argument("--max-stretch", type=float, default=2.0, help="max principal stretch for the sweet spot")
    p.add_argument("--n-dome", type=int, default=40, help="elements along the dome")
    p.add_argument("--n-layers", type=int, default=2, help="elements through the thickness")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--out", type=Path, default=Path("results/sweep"))
    p.add_argument("--fresh", action="store_true", help="ignore results already in --out")
    args = p.parse_args()
    a = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    args.out.mkdir(parents=True, exist_ok=True)
    csv_path, par_path = args.out / "sweep.csv", args.out / "params.json"

    # reuse finished geometries if everything that affects the numbers is unchanged
    physics = {k: a[k] for k in ("B_max", "n_B", "Br", "Br_pattern", "Re", "S", "n_dome", "n_layers")}
    rows = []
    if csv_path.exists() and not args.fresh:
        old = json.loads(par_path.read_text()) if par_path.exists() else {}
        if any(old.get(k) != v for k, v in physics.items()):
            p.error(f"{args.out} holds a sweep with other options: use another --out, or --fresh to overwrite it")
        rows = [r for r in read_rows(csv_path) if not r["status"].startswith("error")]
    par_path.write_text(json.dumps(a, indent=2))
    done = {(r["H"], r["t"]) for r in rows}
    jobs = [(H, t, a) for H in args.H for t in args.t if (H, t) not in done]
    print(f"{len(jobs)} geometries to run on {args.workers} workers, {len(rows)} reused", flush=True)
    with open(csv_path, "w", newline="") as f, \
            mp.get_context("spawn").Pool(max(1, min(args.workers, len(jobs)))) as pool:
        wr = csv.DictWriter(f, FIELDS)
        wr.writeheader()
        wr.writerows(rows)
        f.flush()
        for i, r in enumerate(pool.imap_unordered(run_one, jobs), 1):
            rows.append(r)
            wr.writerow(r)
            f.flush()
            extra = f"B_on={r['B_on']:.4f} B_off={r['B_off']:.4f}" if r["B_req"] else ""
            print(f"[{i}/{len(jobs)}] H={r['H']:g} t={r['t']:g} {r['status']} {extra} ({r['seconds']}s)", flush=True)
        pool.close()                          # let workers exit: killing them makes PETSc print errors
        pool.join()

    count = {}
    for r in rows:
        k = r["status"].split(":")[0]
        count[k] = count.get(k, 0) + 1
    print("\nstatus:", count)
    failed = [r for r in rows if r["status"].startswith(("error", "solver_failed"))]
    if failed:
        print(f"WARNING: {len(failed)} geometries failed, the result below may miss the best one. "
              f"First: H={failed[0]['H']:g} t={failed[0]['t']:g} {failed[0]['status']}")

    good = [r for r in rows if r["status"] == "ok" and r["max_stretch"] <= args.max_stretch]
    good.sort(key=lambda r: (r["B_req"], -latch(r)))
    front = []                                # each entry latches more firmly than all cheaper ones
    for r in good:
        if not front or latch(r) > latch(front[-1]):
            front.append(r)
    line = ("H={H:<7g} t={t:<7g} B_on={B_on:.4f} T  B_off={B_off:.4f} T  "
            "p_on/p_off={p_on:.0f}/{p_off:.0f} Pa  max stretch={max_stretch:.2f}")
    print("trade-off, from least field to firmest latch:")
    for r in front:
        print("  " + line.format(**r))
    usable = [r for r in front if r["B_req"] <= args.B_avail]
    best = usable[-1] if usable else None
    print(f"\nSWEET SPOT for {args.B_avail:g} T: " + (line.format(**best) if best else "none"))
    if best and (best["H"] in (min(args.H), max(args.H)) or best["t"] in (min(args.t), max(args.t))):
        print("  note: it is on the edge of the grid, extend the ranges")
    plot(rows, best, a, args.out / "sweep.png")
    print("written:", args.out / "sweep.csv")


if __name__ == "__main__":
    main()
