"""
Run bistable_shell.py for every combination of the given parameter values.

Any option of bistable_shell.py can be given, with one or more values:

    python scripts/sweep.py --H 0.4 0.5 0.6 --t 0.1 0.2 --Br "[0,0,0.1]" --Ba "[0,0,0.05]" "[0,0,-0.05]"

Each run is saved in its own folder inside --out (default: results/sweeps).

--jobs N runs N simulations at the same time (default: 1). With N > 1 the output of
each run goes to run.log in its folder instead of the terminal.
"""
import itertools
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SCRIPT = Path(__file__).with_name("bistable_shell.py")

# {"H": ["0.4", "0.5"], ...}
params = {}
for arg in sys.argv[1:]:
    if arg.startswith("--"):
        name, _, value = arg[2:].partition("=")
        values = params[name] = [value] if value else []
    elif params:
        values.append(arg)
    else:
        sys.exit(__doc__)

out = Path(params.pop("out", ["results/sweeps"])[0])
jobs = params.pop("jobs", ["1"])
jobs = int(jobs[0]) if jobs and jobs[0].isdigit() else 0
if jobs < 1 or not params or "help" in params or not all(params.values()):
    sys.exit(__doc__)

runs = list(itertools.product(*params.values()))
env = dict(os.environ)
if jobs > 1:  # share the cores between the runs, unless the user already chose
    env.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 1) // jobs)))


def run(combo):
    """Run one simulation, return its name and whether it succeeded."""
    # all the given parameters are in the name, so different runs never share a folder
    name = "_".join(f"{k}{v}" for k, v in zip(params, combo)).replace(" ", "")
    options = [f"--{k}={v}" for k, v in zip(params, combo)]
    command = [sys.executable, str(SCRIPT), *options, f"--out={out / name}"]
    if jobs == 1:
        print(f"\n=== {name}", flush=True)
        return name, subprocess.run(command, env=env).returncode == 0
    (out / name).mkdir(parents=True, exist_ok=True)
    with open(out / name / "run.log", "w") as log:
        return name, subprocess.run(command, env=env, stdout=log, stderr=log).returncode == 0


failed = []
with ThreadPoolExecutor(jobs) as pool:
    futures = [pool.submit(run, combo) for combo in runs]
    try:
        for i, future in enumerate(as_completed(futures), 1):
            name, ok = future.result()
            print(f"[{i}/{len(runs)}] {'done' if ok else 'FAILED'}: {name}", flush=True)
            if not ok:
                failed.append(name)
    except KeyboardInterrupt:
        pool.shutdown(wait=False, cancel_futures=True)  # do not start the remaining runs
        sys.exit("\nInterrupted")

print(f"\n{len(runs) - len(failed)}/{len(runs)} runs completed")
for name in failed:
    print(f"FAILED: {name}")
sys.exit(1 if failed else 0)
