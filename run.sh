#!/usr/bin/env bash
# Esegue uno script FEniCSx dentro l'ambiente conda "fenicsx".
# L'output (xdmf, csv, png) finisce in results/<nome_script>/, che git ignora.
#
# Uso:   ./run.sh scripts/reference.py        # seriale
#        ./run.sh scripts/reference.py 4      # in parallelo con 4 processi MPI
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Uso: $0 <script.py> [n_processi]" >&2
    exit 1
fi

script="$(realpath "$1")"
nproc="${2:-1}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
outdir="$root/results/$(basename "$script" .py)"

# Attiva conda/ambiente se non è già attivo
if [ "${CONDA_DEFAULT_ENV:-}" != "fenicsx" ]; then
    conda_base="$(conda info --base 2>/dev/null || echo /opt/miniforge)"
    # shellcheck disable=SC1091
    source "$conda_base/etc/profile.d/conda.sh"
    conda activate fenicsx
fi

mkdir -p "$outdir"
cd "$outdir"
echo ">> output in: $outdir"

if [ "$nproc" -gt 1 ]; then
    mpirun -n "$nproc" python "$script"
else
    python "$script"
fi
