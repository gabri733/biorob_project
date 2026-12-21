"""
Which direction of a uniform Br makes the shell unstable at the lowest field?

Br is tilted from the shell axis (0 deg = z, 90 deg = in plane) and Ba is opposite to
it, or off by +-30 deg. Uses bistable_shell.py unmodified; "stopped" = probable buckling.

  python scripts/scan_directions.py
"""
import csv
import types
from concurrent.futures import ThreadPoolExecutor
from math import cos, radians, sin
from pathlib import Path

from sweep_fields import simulate

BR, STEPS, OUT = 0.1, 20, Path("results/direction_scan").resolve()
SHELLS = [(0.5, 0.1, 0.16), (0.9, 0.125, 0.3)]          # H, t, largest Ba [T]


def run(job):
    (H, t, Ba), tilt, off = job
    a = types.SimpleNamespace(Br_dir=[sin(radians(tilt)), 0, cos(radians(tilt))],
                              Ba_dir=[-sin(radians(tilt + off)), 0, -cos(radians(tilt + off))],
                              mesh_size=0.4, n_layers=1, steps=STEPS, timeout=900)
    r = simulate(OUT / f"H{H:g}_t{t:g}_Br{tilt}_off{off}", H, t, Ba, BR, a)
    return {"H": H, "t": t, "Br_tilt_deg": tilt, "Ba_off_opposite_deg": off, "status": r["status"],
            "Ba_last": round(Ba * r["steps_done"] / STEPS, 4), "apex_over_H": round(r.get("apex_over_H", float("nan")), 3),
            "umax_over_H": round(r.get("umax_over_H", float("nan")), 3), "seconds": r["seconds"]}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(s, tilt, off) for s in SHELLS for tilt in (0, 30, 60, 90) for off in (0, 30, -30)
            if not (tilt == 0 and off < 0)]              # mirror image of +30
    with ThreadPoolExecutor(8) as ex, open(OUT / "results.csv", "w", newline="") as f:
        w = None
        for row in ex.map(run, jobs):
            w = w or csv.DictWriter(f, row)
            if f.tell() == 0:
                w.writeheader()
            w.writerow(row)
            print(*row.values(), flush=True)
