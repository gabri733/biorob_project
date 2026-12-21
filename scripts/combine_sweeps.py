"""
Rank the shells for a uniform Br: field needed to snap vs. how firmly the inverted state holds.

  snap field : bracket on Ba*Br from sweep_fields.py runs that stopped (probable buckling),
               i.e. last solved product and the next one tried
  latch      : pressure p_off that pops the inverted shell back, from sweep_shell.py.
               It is measured without field, so it does not depend on the magnetisation.
Shells that sweep_shell.py found monostable cannot stay inverted and are left out.

  python scripts/combine_sweeps.py            (needs both sweeps in results/)
"""
import argparse
from pathlib import Path

import pandas as pd

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--fields", type=Path, default=Path("results/field_sweep"))
p.add_argument("--shells", type=Path, default=Path("results/sweep/sweep.csv"))
p.add_argument("--directions", nargs="+", default=["Ba-x_Br+x", "Ba-z_Br+z"], help="folders with opposite fields")
a = p.parse_args()

shell = pd.read_csv(a.shells)
shell = shell[shell.bistable & shell.p_off.notna()][["H", "t", "p_off"]].round({"H": 4, "t": 4})
out = []
for d in a.directions:
    f = pd.read_csv(a.fields / d / "results.csv").round({"H": 4, "t": 4})
    steps = pd.read_json(a.fields / d / "sweep.json", typ="series")["steps"]
    f = f[f.status == "stopped"].assign(solved=lambda r: r.Ba_reached * r.Br, dP=lambda r: r.Ba * r.Br / steps)
    f = f.sort_values("dP").groupby(["H", "t"], as_index=False).first()      # finest load step
    f["snap"] = f.solved + f.dP
    out.append(f.assign(direction=d)[["direction", "H", "t", "solved", "snap"]])
r = pd.concat(out).merge(shell, on=["H", "t"])
r["latch_per_field"] = r.p_off / r.snap / 1000
r["best_tradeoff"] = [not ((r.snap <= q.snap) & (r.p_off >= q.p_off) & ((r.snap < q.snap) | (r.p_off > q.p_off))).any()
                      for q in r.itertuples()]
r = r.sort_values("snap").round(5)
r.columns = ["direction", "H", "t", "BaBr_solved_T2", "BaBr_snap_T2", "p_off_Pa", "Pa_per_mT.T", "best_tradeoff"]
r.to_csv(a.fields / "ranking.csv", index=False)
print(r.to_string(index=False))
print("written:", a.fields / "ranking.csv")
