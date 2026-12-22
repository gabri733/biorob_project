"""
Sweep of H, thickness, applied field Ba and residual field Br, run with the
unmodified bistable_shell.py (one process per simulation, several at a time).

The direction of Br is the same in the whole shell; only its strength changes.
Directions are chosen with --Ba-dir and --Br-dir, strengths with --Ba and --Br.

Example:
  python scripts/sweep_fields.py --H 0.4,0.6,0.8 --t 0.1,0.15 --Ba 0.05,0.1 --Br 0.1,0.2

Written in --out:
  results.csv   one row per (H, t, Ba, Br)
  REPORT.md     main findings + the full table
  report.png    apex motion over the sweep
  runs/<case>/  everything bistable_shell.py saves (xdmf/h5 for ParaView), run.log, history.csv

Notes
  - In bistable_shell.py the fields only enter as the product Ba*Br, so cases with
    the same product are the same simulation: it is run once and shared (column "run").
  - bistable_shell.py has no damping. When the shell buckles or snaps the solver
    usually stops: the row says "stopped" and Ba_reached is the last converged field.
    A stop is a sign of instability, not a proof of a snap. If another run of the
    same shell converged beyond that field, the stop came from a load step that was
    too large, and the row says "step_too_big" instead.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

SOLVER = Path(__file__).resolve().with_name("bistable_shell.py")
FIELDS = ["H", "t", "Ba", "Br", "status", "steps_done", "Ba_reached", "apex_over_H", "umax_over_H",
          "inverted", "max_stretch", "max_von_mises_kPa", "seconds", "run"]


def numbers(s):
    """'0.1:0.3:3' (min:max:n) or '0.1,0.2,0.3'"""
    if ":" in s:
        lo, hi, n = s.split(":")
        return [round(float(v), 9) for v in np.linspace(float(lo), float(hi), int(n))]
    return [float(v) for v in s.split(",")]


def direction(s):
    v = np.array([float(x) for x in s.split(",")])
    if v.shape != (3,) or not np.linalg.norm(v):
        raise argparse.ArgumentTypeError("a direction is three numbers, e.g. 0,0,1")
    return (v / np.linalg.norm(v)).tolist()


def read_history(folder, H):
    """Per-step summary from the h5 file of bistable_shell.py."""
    import h5py
    rows = []
    with h5py.File(folder / "Shell_Ogden.h5", "r") as f:
        x = f["Mesh/shell_domain/geometry"][:]
        fn = f["Function"]
        apex = np.argmin(np.linalg.norm(x - [0, 0, H], axis=1))       # top of the lower face
        # the last field written in a step is principal_stretches: use only complete steps
        for key in sorted(fn["principal_stretches"], key=lambda k: float(k.replace("_", "."))):
            u = fn["displacement"][key][:]
            s = fn["cauchy_stress_3D"][key][:].reshape(-1, 3, 3)
            dev = s - np.trace(s, axis1=1, axis2=2)[:, None, None] / 3 * np.eye(3)
            rows.append({
                "step": int(float(key.replace("_", "."))),
                "apex_over_H": u[apex, 2] / H,
                "umax_over_H": np.linalg.norm(u, axis=1).max() / H,
                "max_stretch": fn["principal_stretches"][key][:].max(),
                "max_von_mises_kPa": np.sqrt(1.5 * (dev**2).sum(axis=(1, 2))).max() / 1e3,
            })
    return rows


def simulate(folder, H, t, Ba, Br, a):
    """Run bistable_shell.py once (or reuse a finished run) and return its summary."""
    done = folder / "summary.json"
    if done.exists():
        return json.loads(done.read_text())
    folder.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MPLBACKEND="Agg",
               PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""))
    vec = lambda b, d: json.dumps([b * c for c in d])
    cmd = [sys.executable, "-u", str(SOLVER), f"--H={H}", f"--t={t}", f"--Ba={vec(Ba, a.Ba_dir)}",
           f"--Br={vec(Br, a.Br_dir)}", f"--mesh-size={a.mesh_size}", f"--n-layers={a.n_layers}",
           f"--steps={a.steps}", f"--out={folder}"]
    t0 = time.time()
    with open(folder / "run.log", "w") as log:
        try:
            code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=a.timeout).returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    sec = round(time.time() - t0, 1)
    try:
        hist = read_history(folder, H)
    except (OSError, KeyError):
        hist = []
    log = (folder / "run.log").read_text(errors="replace")
    if code == 0 and len(hist) == a.steps:
        status = "completed"
    elif code == "timeout":
        status = "timeout"
    elif "error code 91" in log or "SNES failed" in log:      # PETSc 91 = not converged
        status = "stopped"
    else:
        status = "error"                                      # anything else is a real failure
    if hist:
        with open(folder / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, ["step", "Ba"] + list(hist[0])[1:])
            w.writeheader()
            w.writerows({**h, "Ba": Ba * h["step"] / a.steps} for h in hist)
    out = {"status": status, "steps_done": len(hist), "seconds": sec}
    if hist:
        out.update({k: float(v) for k, v in hist[-1].items() if k != "step"})
        out["max_stretch"] = float(max(h["max_stretch"] for h in hist))
        out["max_von_mises_kPa"] = float(max(h["max_von_mises_kPa"] for h in hist))
    if status in ("completed", "stopped"):                    # errors and timeouts are tried again next time
        done.write_text(json.dumps(out, indent=2))
    return out


def md_table(rows, cols):
    def cell(v):
        if v is None:
            return "-"
        if isinstance(v, bool):
            return "yes" if v else "no"
        return f"{v:.4g}" if isinstance(v, float) else str(v)
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
                     + ["| " + " | ".join(cell(r.get(c)) for c in cols) + " |" for r in rows])


def report(rows, a, path):
    n = {s: sum(r["status"] == s for r in rows) for s in ("completed", "stopped", "step_too_big", "timeout", "error")}
    ok = [r for r in rows if r["apex_over_H"] is not None]
    inv = [r for r in ok if r["inverted"]]
    L = ["# Field sweep of the bistable shell", "",
         f"- Solver: `bistable_shell.py`, mesh {a.mesh_size:g}, {a.n_layers} layer(s), {a.steps} load steps",
         f"- Direction of Ba: {np.round(a.Ba_dir, 3).tolist()}, direction of Br: {np.round(a.Br_dir, 3).tolist()} "
         "(the same in the whole shell)",
         f"- {len(rows)} combinations, {len({r['run'] for r in rows})} different simulations "
         "(cases with the same Ba x Br are the same simulation)",
         f"- Completed: {n['completed']}, stopped (probable buckling): {n['stopped']}, "
         f"stopped because the load step was too big: {n['step_too_big']}, timeout: {n['timeout']}, "
         f"error: {n['error']}", "", "## Main results", ""]
    if inv:
        L.append(f"- **{len(inv)} combinations end inverted** (apex below the flange plane, apex_over_H < -1).")
    else:
        L.append("- **No combination ends inverted** (it would need apex_over_H < -1).")
    if n["stopped"]:
        b = min((r for r in rows if r["status"] == "stopped"), key=lambda r: r["Ba_reached"] * r["Br"])
        L.append(f"- {n['stopped']} combinations stopped before full field: the shell probably buckles there. "
                 f"Earliest: H={b['H']:g}, t={b['t']:g} at Ba={b['Ba_reached']:.4g} T with Br={b['Br']:g} T.")
    if n["step_too_big"]:
        L.append(f"- {n['step_too_big']} combinations need more load steps: ignore their values, or rerun with a larger --steps.")
    if ok:
        for key, text in (("umax_over_H", "Largest displacement"), ("max_stretch", "Largest stretch"),
                          ("max_von_mises_kPa", "Largest von Mises stress [kPa]")):
            b = max(ok, key=lambda r: r[key])
            L.append(f"- {text}: {b[key]:.3g} for H={b['H']:g}, t={b['t']:g}, Ba={b['Ba']:g} T, Br={b['Br']:g} T.")
        unique = list({r["run"]: r for r in ok}.values())
        cols = ["H", "t", "Ba", "Br", "status", "Ba_reached", "apex_over_H", "umax_over_H", "max_stretch"]
        L += ["", "## Ten simulations that move most", "",
              md_table(sorted(unique, key=lambda r: -r["umax_over_H"])[:10], cols)]
    L += ["", "![apex motion](report.png)", "", "## How to read the columns", "",
          "- `Ba`, `Br`: final field strengths [T]. `Ba_reached`: last field that converged [T].",
          "- `status`: *completed* = all steps solved, which does not prove the shape is stable: without damping the solver can follow an unstable shape past the snap; *stopped* = the solver did not converge, usually because the "
          "shell became unstable; *step_too_big* = it stopped at a field that another run of the same shell passed. "
          "The values are then those of the last solved step.",
          "- `apex_over_H`: vertical motion of the dome top / H (0 = original, -1 = flat, -2 = mirrored).",
          "- `umax_over_H`: largest displacement anywhere / H. Much larger than |apex_over_H| = the shell tilts.",
          "- `max_stretch`, `max_von_mises_kPa`: largest value over all steps (element averages on a coarse mesh).",
          "- These runs keep the field on: they do not test whether the shape stays when the field is removed.",
          "", "## All results", "", md_table(rows, FIELDS), ""]
    path.write_text("\n".join(L))


def plot(rows, a, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ts = sorted({r["t"] for r in rows})
    Hs = sorted({r["H"] for r in rows})
    fig, axs = plt.subplots(1, len(ts), figsize=(3.4 * len(ts) + 1.2, 3.8), sharey=True, squeeze=False,
                            layout="constrained")
    cmap = plt.get_cmap("viridis")
    for ax, t in zip(axs[0], ts):
        for i, H in enumerate(Hs):
            pts = sorted({(r["Ba_reached"] * r["Br"], r["umax_over_H"], r["status"]) for r in rows
                          if r["t"] == t and r["H"] == H and r["umax_over_H"] is not None})
            if not pts:
                continue
            c = cmap(0.9 * i / max(1, len(Hs) - 1))
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", color=c, lw=1.5, label=f"H={H:g}")
            for st, mk in (("completed", "o"), ("stopped", "X"), ("step_too_big", "|")):
                q = [p for p in pts if p[2] == st]
                ax.plot([p[0] for p in q], [p[1] for p in q], mk, color=c, ms=6)
        ax.set(title=f"t = {t:g}", xlabel="Ba reached x Br [T²]")
        ax.grid(alpha=0.25)
    axs[0][0].set_ylabel("largest displacement / H")
    axs[0][0].legend(fontsize=8, frameon=False)
    fig.suptitle("Displacement at the last solved step (X = probable buckling, | = load step too big)")
    fig.savefig(path, dpi=150)


def main():
    p = argparse.ArgumentParser(description="Sweep H, t, Ba, Br with bistable_shell.py",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--H", type=numbers, default="0.4:1.2:5", help="dome heights, a,b,c or min:max:n")
    p.add_argument("--t", type=numbers, default="0.1,0.15,0.2,0.25", help="thicknesses")
    p.add_argument("--Ba", type=numbers, default="0.1,0.2,0.4", help="applied field strengths [T]")
    p.add_argument("--Br", type=numbers, default="0.05,0.1,0.2", help="residual field strengths [T]")
    p.add_argument("--Ba-dir", type=direction, default="1,0,0", help="direction of Ba; write --Ba-dir=-1,0,0 if negative")
    p.add_argument("--Br-dir", type=direction, default="0,0,1", help="direction of Br, same in the whole shell")
    p.add_argument("--mesh-size", type=float, default=0.4)
    p.add_argument("--n-layers", type=int, default=1)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="simulations at the same time")
    p.add_argument("--timeout", type=float, default=900, help="max seconds for one simulation")
    p.add_argument("--out", type=Path, default=Path("results/field_sweep"))
    a = p.parse_args()
    if min(a.H + a.t + a.Ba + a.Br) <= 0:
        p.error("H, t, Ba and Br must be > 0; use --Ba-dir / --Br-dir for the sign")
    a.out = a.out.resolve()
    a.out.mkdir(parents=True, exist_ok=True)

    # finished runs are reused, so everything that is not in the folder name must match
    fixed = {k: getattr(a, k) for k in ("Ba_dir", "Br_dir", "mesh_size", "n_layers", "steps")}
    cfg = a.out / "sweep.json"
    if cfg.exists() and json.loads(cfg.read_text()) != fixed:
        p.error(f"{a.out} holds a sweep with other directions or mesh: use another --out")
    cfg.write_text(json.dumps(fixed, indent=2))

    cases, runs = [], {}
    for H in a.H:
        for t in a.t:
            for Ba in a.Ba:
                for Br in a.Br:
                    name = f"H{H:g}_t{t:g}_BaBr{Ba * Br:.6g}"
                    cases.append((H, t, Ba, Br, name))
                    runs.setdefault(name, (H, t, Ba, Br))
    print(f"{len(cases)} combinations, {len(runs)} simulations, {a.workers} at a time", flush=True)

    res = {}
    with ThreadPoolExecutor(a.workers) as ex:
        fut = {ex.submit(simulate, a.out / "runs" / n, *c, a): n for n, c in runs.items()}
        for i, f in enumerate(as_completed(fut), 1):
            n = fut[f]
            res[n] = r = f.result()
            print(f"[{i}/{len(runs)}] {n}: {r['status']}, {r['steps_done']}/{a.steps} steps, "
                  f"apex/H={r.get('apex_over_H', float('nan')):.2f}, {r['seconds']}s", flush=True)

    rows = []
    for H, t, Ba, Br, n in cases:
        r = res[n]
        row = dict.fromkeys(FIELDS)
        row.update({k: v for k, v in r.items() if k in FIELDS}, H=H, t=t, Ba=Ba, Br=Br, run=n,
                   Ba_reached=Ba * r["steps_done"] / a.steps)
        if row["apex_over_H"] is not None:
            row["inverted"] = row["apex_over_H"] < -1
        rows.append(row)
    # a stop below a field that another run of the same shell passed is numerical, not physical
    for r in rows:
        if r["status"] == "stopped":
            passed = max(q["Ba_reached"] * q["Br"] for q in rows if (q["H"], q["t"]) == (r["H"], r["t"]))
            failed_at = r["Ba"] * (r["steps_done"] + 1) / a.steps * r["Br"]
            if passed >= failed_at * (1 - 1e-9):
                r["status"] = "step_too_big"
    with open(a.out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    plot(rows, a, a.out / "report.png")
    report(rows, a, a.out / "REPORT.md")
    print("written:", a.out / "REPORT.md")


if __name__ == "__main__":
    main()
